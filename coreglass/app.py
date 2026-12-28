"""`coreglass app`: the desktop GUI. A local server plus an app window (Omarchy web-app style).

One session at a time (live, scripted run, or replay) streams into the embedded dashboard.
Captures and rendered frames live under $XDG_DATA_HOME/coreglass.
"""

import hmac
import json
import math
import mimetypes
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import airgap, app_screens, app_tools, apppage, build, compare, export, hawkeye, livepage, remote, theme, xray
from .live import LiveHandler, Session

DATA = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "coreglass"
PREFS = Path.home() / ".config/coreglass/app.json"
ICON = Path(__file__).with_name("icon.svg")
NO_KEY = "this window cannot run commands: open Coreglass from the app launcher, or with `coreglass app`"


class App:
    def __init__(self):
        (DATA / "captures").mkdir(parents=True, exist_ok=True)
        (DATA / "out").mkdir(parents=True, exist_ok=True)
        (DATA / "xray").mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.session, self.mode, self.target, self.capture = None, "idle", None, None
        self.log, self.error, self.cancel = [], None, threading.Event()
        prefs = json.loads(PREFS.read_text()) if PREFS.exists() else {}
        self.theme_name = prefs.get("theme", "synthwave")
        from .__main__ import build_parser  # it imports this module
        self.key = app_tools.app_key(DATA / "app.key")
        self.tools = app_tools.Tools(DATA / "tools", build_parser())

    # -- state -------------------------------------------------------------------------------
    def palette(self):
        return theme.get(self.theme_name)

    def state(self):
        p = self.palette()
        return {"mode": self.mode, "target": self.target, "capture": self.capture, "log": self.log[-12:],
                "error": self.error, "theme": self.theme_name, "palette": p["name"],
                "samples": self.session.hub.count if self.session else 0,
                "png": build.browser() is not None, "omarchy": theme.omarchy() is not None, "runs": self.tools.runs()}

    def set_theme(self, name):
        self.theme_name = name if name in ("synthwave", "omarchy") else "synthwave"
        PREFS.parent.mkdir(parents=True, exist_ok=True)
        PREFS.write_text(json.dumps({"theme": self.theme_name}))

    def say(self, msg, *, cancel=None):
        with self.lock:
            if cancel is None or (self.cancel is cancel and not cancel.is_set()):
                self._log_locked(msg)

    def _log_locked(self, msg):
        self.log.append(f"{datetime.now():%H:%M:%S}  {msg}")

    # -- sessions ----------------------------------------------------------------------------
    def _begin(self, mode, target, capture=None):
        self.stop()
        with self.lock:
            self.mode, self.target, self.capture, self.error, self.log = mode, target, capture, None, []
            self.cancel = threading.Event()
            return self.cancel

    def _record(self, name):
        return str(DATA / "captures" / f"{name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl")

    def _thread(self, fn, cancel=None):
        cancel = self.cancel if cancel is None else cancel

        def wrapped():
            failed, error = True, None
            try:
                if not cancel.is_set():
                    fn()
                failed = False
            except SystemExit as e:
                error = str(e)
            except Exception as e:  # surface any failure in the UI instead of a dead thread
                error = f"{type(e).__name__}: {e}"
                traceback.print_exc()  # the page has the reason; where it happened is in the output of the app
            finally:
                with self.lock:
                    # A cancelled worker may return after another target is already streaming.
                    if self.cancel is cancel and not cancel.is_set():
                        if error is not None:
                            self.error = error
                            self._log_locked(error)
                        if failed or self.mode not in ("live", "replay"):
                            self.mode = "idle"
        threading.Thread(target=wrapped, daemon=True).start()

    def start_live(self, name):
        host, record = remote.resolve(name), self._record(name)
        cancel = self._begin("live", name, Path(record).name)

        def go():
            self.say(f"connecting to {host['ssh']} …", cancel=cancel)
            if self._adopt(Session(host["ssh"], 10, record).start(), cancel):
                self.say("streaming · recording " + Path(record).name, cancel=cancel)
        self._thread(go, cancel)

    def start_run(self, name):
        record = self._record(name)
        cancel = self._begin("run", name, Path(record).name)
        # the run stops its own session when cancelled, so a late one is only left unshown
        self._thread(lambda: remote.run_cmd(name, [], [], True, 10, None, False, False, 8, 4, 10, record,
                                            attach=lambda s: self._adopt(s, cancel, own=False),
                                            log=lambda msg: self.say(msg, cancel=cancel), cancel=cancel, wait=600),
                     cancel)

    def start_replay(self, capture):
        path = DATA / "captures" / Path(capture).name
        if not path.is_file():  # else it waits 30 s and blames the sampler
            raise SystemExit(f"no such capture: {path.name}")
        cancel = self._begin("replay", path.stem, path.name)

        def go():
            if self._adopt(Session("replay", 10, None, None, str(path), 1.0).start(), cancel):
                self.say(f"replaying {path.name}", cancel=cancel)
        self._thread(go, cancel)

    def _adopt(self, s, cancel, own=True):
        """Show `s` unless the user moved on while it connected; a cancelled session we own is stopped, not leaked."""
        with self.lock:
            if self.cancel is cancel and not cancel.is_set():
                self.session = s
                return True
        if own:
            s.stop()
        return False

    def stop(self):
        with self.lock:
            self.cancel.set()
            s, self.session = self.session, None
            was_live, self.mode = self.mode == "live", "idle"
            if was_live:
                self._log_locked("stopped")
        if s:
            s.stop()

    # -- data --------------------------------------------------------------------------------
    def hosts(self):
        hosts, path = remote.load_hosts()
        names = list(hosts)

        def one(n):
            h = remote.resolve(n)
            pf = remote.preflight(h)
            return {"name": n, "ssh": h["ssh"], "chip": h.get("chip", ""), "mlx": bool(remote.mlx_python(h)),
                    "ane": bool(h.get("ane_cmd")), "turn": bool(h.get("gpu_turn")),
                    "preflight": pf,
                    "blockers": remote.blockers(pf, h), "cautions": remote.cautions(pf, h)}
        with ThreadPoolExecutor(max_workers=8) as ex:
            return {"file": str(path), "hosts": list(ex.map(one, names))}

    def captures(self):
        out = []
        for p in sorted((DATA / "captures").glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
            man = p.with_suffix(".run.json")
            with p.open(errors="replace") as f:
                first = f.readline()
            if not first.startswith('{"meta"'):  # a run stopped before the sampler spoke; nothing to show
                continue
            built = DATA / "out" / p.stem / "index.html"
            try:
                info = json.loads(man.read_text()) if man.exists() else {}
                meta = json.loads(first)["meta"]
            except ValueError:  # one damaged file must not take the whole list away
                out.append({"name": p.name, "host": "?", "model": "", "seconds": 0, "steps": [], "kind": "damaged",
                            "bytes": p.stat().st_size, "built": built.exists(),
                            "when": datetime.fromtimestamp(p.stat().st_mtime).strftime("%b %d %H:%M")})
                continue
            out.append({"name": p.name, "host": meta.get("host", "?"), "model": meta.get("model", ""),
                        "seconds": round(info.get("seconds", 0), 1), "steps": [s["label"] for s in info.get("steps", [])],
                        "kind": "run" if info else "live", "bytes": p.stat().st_size,
                        "built": built.exists(), "when": datetime.fromtimestamp(p.stat().st_mtime).strftime("%b %d %H:%M")})
        return out

    def phases(self, capture):
        return remote.phases(DATA / "captures" / Path(capture).name)

    def build(self, capture, reference=True, anonymize=False):
        path = DATA / "captures" / Path(capture).name
        if not path.is_file():
            raise SystemExit(f"no such capture: {path.name}")
        inputs = (["reference"] if reference else []) + [str(path)]
        return build.build(inputs, DATA / "out" / path.stem, anonymize=anonymize, theme_name=self.theme_name)

    def compare(self, names, anonymize=False):
        """One capture: its engines side by side. Several: the same step from each (prefer `LLM`)."""
        paths = [DATA / "captures" / Path(n).name for n in names]
        for p in paths:
            if not p.is_file():
                raise SystemExit(f"no such capture: {p.name}")
        if len(set(paths)) < len(paths):
            raise SystemExit("a capture is in the comparison twice")
        specs = [str(p) for p in paths]
        if len(paths) > 1:
            steps = [{r["label"] for r in run["results"]} for run in remote.phases_many(paths)]
            common = set.intersection(*steps)
            if not common:
                raise SystemExit("the marked captures share no LLM step")
            step = "LLM" if "LLM" in common else sorted(common)[0]
            specs = [f"{p}#{step}={label}" for p, label in zip(paths, run_labels(paths, anonymize))]
        out = DATA / "out" / ("compare-" + "-".join(p.stem.rsplit("-", 1)[-1] for p in paths))
        r = compare.compare(specs, out, png=build.browser() is not None, anonymize=anonymize,
                            theme_name=self.theme_name)
        rel = out.relative_to(DATA)
        # `coreglass compare` leaves the numbers next to the image; the page links them
        return {**r, "svg": f"/{rel}/compare.svg", "png": f"/{rel}/compare.png" if build.browser() else None,
                "json": f"/{rel}/compare.json", "md": f"/{rel}/compare.md"}

    # -- tools -------------------------------------------------------------------------------
    def tools_menu(self):
        """Every command with its options, the dedicated screens, the receipt types, and files to pick from."""
        menu = app_tools.catalog(self.tools.parser)
        files = [p for d in ("xray", "captures", "tools") for p in (DATA / d).glob("*") if p.is_file()]
        return {"groups": menu, "screens": app_screens.screens({c["command"] for g in menu for c in g["commands"]}),
                "receipts": app_tools.receipts(Path(xray.__file__).read_text()),
                "files": [str(p) for p in sorted(files)], "folder": str(self.tools.folder),
                # a command that a signal ended has the number of the signal as its exit code, below zero
                "signals": {str(int(s)): s.name for s in signal.Signals}}

    # -- x-ray receipts ----------------------------------------------------------------------
    def _xray_path(self, name):
        """Resolve a receipt name inside the drop dir; Path(name).name also blocks traversal."""
        p = DATA / "xray" / Path(name).name
        if not p.is_file():
            raise SystemExit(f"no such xray receipt: {name}")
        return p

    def xray_receipts(self):
        files = [{"name": p.name, "bytes": p.stat().st_size,
                  "when": datetime.fromtimestamp(p.stat().st_mtime).strftime("%b %d %H:%M")}
                 for p in sorted((DATA / "xray").glob("*"), key=lambda p: p.stat().st_mtime,
                                 reverse=True) if p.is_file()]
        return {"dir": str(DATA / "xray"), "files": files}

    def xray_ingest(self, src):
        """Copy an existing receipt file into the xray drop dir and relist.
        Only files that parse to at least one row are accepted - the endpoint
        must not become an arbitrary file-copy primitive. An ANE package or a
        dispatch plan has compile and headroom rows and no attribution. A
        `cuobjdump -res-usage` listing with local memory has a caveat and no
        row of numbers, and `coreglass xray` reports on it all the same."""
        p = Path(src)
        if not p.is_file():
            raise SystemExit(f"no such file: {src}")
        try:
            rep = xray.load_report(p)
        except SystemExit:
            raise
        except (ValueError, KeyError, OSError) as e:
            raise SystemExit(f"not a parseable xray receipt: {e}") from e
        if not any(rep.get(rows) for rows in ("attribution", "headroom", "compile", "kernels", "timeline", "flags")):
            raise SystemExit(f"not a parseable xray receipt: {src}")
        if rep.get("litertlm") and xray.litertlm.is_bundle(p):
            # Keep only the portable header receipt, not a copy of the model.
            snapshot = dict(rep["litertlm"][0])
            snapshot.pop("src")
            payload = json.dumps(snapshot, indent=1).encode()
            name = p.name + ".json"
            dest, n = DATA / "xray" / name, 1
            while dest.exists() and dest.read_bytes() != payload:
                n += 1
                dest = DATA / "xray" / f"{p.name}-{n}.json"
            if not dest.exists():
                dest.write_bytes(payload)
            return {**self.xray_receipts(), "name": dest.name}
        dest, n = DATA / "xray" / p.name, 1
        # The receipts of two runs often have one name. The first one stays, or there is no before to compare with.
        while dest.exists() and p.resolve() != dest.resolve() and p.read_bytes() != dest.read_bytes():
            n += 1
            dest = DATA / "xray" / f"{p.stem}-{n}{p.suffix}"
        if not dest.exists():
            shutil.copy2(p, dest)
        return {**self.xray_receipts(), "name": dest.name}

    def xray_report(self, name):
        """The normalized xray report for one receipt (coreglass/xray-report/v2)."""
        return xray.load_report(self._xray_path(name))

    def xray_diff(self, before, after, top=None, gate=None, counter_gate=None):
        """The before/after diff of two receipts (coreglass/xray-diff/v1), with
        the optional gate verdict evaluated over every diff row. `gate` is the
        CLI's --ci-gate and `counter_gate` its --counter-gate: a kernel whose
        registers grew is no row of the first and a failure of the second."""
        b_path = self._xray_path(before)
        a_path = self._xray_path(after)
        cache_dir = DATA / "xray-cache"  # outside DATA/xray: xray_receipts never lists it
        sides = {"before": xray.load_report(b_path, cache_dir=cache_dir),
                 "after": xray.load_report(a_path, cache_dir=cache_dir)}
        for side, rep in sides.items():
            if not rep["attribution"] and rep.get("skipped"):
                reasons = "; ".join(s.get("error", "?") for s in rep["skipped"])
                raise SystemExit(f"{side}: no attribution rows parsed ({reasons})")
        with xray.reading(b_path, a_path):  # a saved report that was cut or edited fails in here
            d = xray.diff(sides["before"], sides["after"], top)
            if gate is not None:
                if not (gate == gate and 0 <= gate < float("inf")):
                    raise SystemExit("--gate must be a finite non-negative percent")
                worst = xray.diff_gate(d)
                d["gate"] = {"threshold": gate, "tripped": bool(worst and worst[0] > gate),
                             "worst": ({"pct": worst[0], "row": worst[1]} if worst else None)}
            if counter_gate is not None:
                if not (counter_gate == counter_gate and 0 <= counter_gate < float("inf")):
                    raise SystemExit("--counter-gate must be a finite non-negative percent")
                why = xray.counter_gate_failure(d, counter_gate)
                d["counter_gate"] = {"threshold": counter_gate, "tripped": why is not None, "why": why}
        return d

    def export(self, view, p):
        """Render one view to an image under DATA/out; returns its /out/ URL(s)."""
        if view == "live":
            spec = {"view": "live", "state": self.state()}
        elif view in ("run", "replay"):
            cap = DATA / "captures" / Path(p["name"]).name
            if not cap.is_file() and not cap.suffix:
                cap = cap.with_suffix(".jsonl")  # replay state carries the stem
            if not cap.is_file():
                raise SystemExit(f"no such capture: {p['name']}")
            spec = {"view": view, "capture": str(cap)}
        elif view == "compare":
            spec = {"view": "compare", "names": p["names"].split(","), "capture_dir": DATA / "captures"}
        elif view == "xray":
            spec = {"view": "xray", "name": str(self._xray_path(p["name"])), "top": _rows(p.get("top"))}
        elif view == "diff":
            spec = {"view": "diff",
                    "before": str(self._xray_path(p["before"])),
                    "after": str(self._xray_path(p["after"])),
                    "gate": float(p["gate"]) if p.get("gate") else None,
                    "counter_gate": float(p["counter_gate"]) if p.get("counter_gate") else None,
                    "top": _rows(p.get("top"))}
        else:
            raise SystemExit(f"export: unknown view {view!r}")
        fmt = p.get("fmt", "svg")
        if fmt not in ("svg", "png", "json", "md"):  # fmt lands in the output path: only real formats
            raise SystemExit(f"export: unknown fmt {fmt!r}")
        out = DATA / "out" / f"{view}-{datetime.now():%Y%m%d-%H%M%S}.{fmt}"
        if fmt in ("json", "md"):
            out.write_text(self.receipt_text(view, p, fmt), encoding="utf-8")
            return {fmt: "/out/" + out.name, "file": str(out)}
        return {k: "/out/" + Path(v).name for k, v in
                export.export(spec, out, theme_name=self.theme_name).items()}

    def receipt_text(self, view, p, fmt):
        """An X-Ray report or diff as the text that the CLI writes: `xray RECEIPT --json` or its Markdown, and
        `xray --diff BEFORE AFTER` or its `--compare` table. A gate that the page judged is in the JSON as on the page,
        and under the table in the words of the CLI."""
        if view == "xray":
            report = self.xray_report(p["name"])
            with xray.reading(self._xray_path(p["name"])):
                text = json.dumps(_jsonable(report), indent=1, allow_nan=False) if fmt == "json" else xray.markdown(report)
            return text if text.endswith("\n") else text + "\n"
        if view != "diff":
            raise SystemExit(f"export: the {view} view has no {fmt} file. The views of a receipt and of a diff have one")
        d = self.xray_diff(p["before"], p["after"], _rows(p.get("top")),
                           float(p["gate"]) if p.get("gate") else None,
                           float(p["counter_gate"]) if p.get("counter_gate") else None)
        if fmt == "json":
            return json.dumps(_jsonable(d), indent=1, allow_nan=False) + "\n"
        gate, counter = d.pop("gate", None), d.pop("counter_gate", None)
        said = []
        if gate:
            worst = gate["worst"]
            said.append(f"ci-gate: '{xray.diff_label(worst['row'])}' regressed {worst['pct']:.1f}% of its "
                        f"{worst['row'].get('unit')} baseline (threshold {gate['threshold']}%)" if gate["tripped"]
                        else f"ci-gate: clear at {gate['threshold']}%"
                             + (" on checked comparisons only" if d.get("flags") else ""))
        if counter:
            said.append(f"counter-gate: {counter['why']}" if counter["tripped"]
                        else f"counter-gate: clear at {counter['threshold']}%")
        with xray.reading(self._xray_path(p["before"]), self._xray_path(p["after"])):
            text = xray.diff_markdown(d)
        return text + ("" if text.endswith("\n") else "\n") + "".join(f"\n{line}\n" for line in said)

    # -- hawkeye matrix ---------------------------------------------------------------------
    def hawkeye_matrix(self):
        """The chips x strategies coverage grid (coreglass/hawkeye-matrix/v1)."""
        ms = hawkeye.matrix_summary()
        return {"schema": "coreglass/hawkeye-matrix/v1",
                "chips": [{"id": k, **v} for k, v in ms["chips"].items()],
                "strategies": ms["strategies"], "cells": ms["cells"],
                "problems": ms["problems"]}

    def _hawkeye_cell_args(self, chip, strategy):
        if not isinstance(chip, str) or chip not in hawkeye.CHIPS:
            raise SystemExit(f"unknown chip: {chip}")
        if not isinstance(strategy, str) or strategy not in hawkeye.strategy_ids():
            raise SystemExit(f"unknown strategy: {strategy}")
        return chip, strategy

    def hawkeye_cell(self, chip, strategy):
        """One cell's config, check contract, and guide text."""
        chip, strategy = self._hawkeye_cell_args(chip, strategy)
        detail = hawkeye.cell_detail(chip, strategy)
        guide = Path(detail["dir"]) / "guide.md"
        return {"chip": chip, "strategy": strategy, "config": detail["config"],
                "problems": detail["problems"],
                "guide": guide.read_text() if guide.is_file() else ""}

    def hawkeye_check(self, chip, strategy, receipt):
        """Score a hawkeye-check receipt file against a cell."""
        chip, strategy = self._hawkeye_cell_args(chip, strategy)
        p = Path(receipt).expanduser()  # typed into the page, where no shell knows what ~ is
        if not p.is_file():
            raise SystemExit(f"no such file: {receipt}")
        return hawkeye.check_cell(chip, strategy, p)


STAMPED = re.compile(r"(.+)-(\d{8})T(\d\d)(\d\d)(\d\d)Z")


def run_labels(paths, anonymize=False):
    """The name of each capture in a comparison of runs: the time of the run. Two runs of one minute, or of two targets
    at one time, get as much more as tells them apart. An anonymized frame gets no name of a target or of a file."""
    stamps = [STAMPED.fullmatch(p.stem) for p in paths]

    def label(i, detail):
        if not stamps[i]:
            return f"run {i + 1}" if anonymize else paths[i].stem
        host, day, hh, mm, ss = stamps[i].groups()
        return [f"{hh}:{mm}Z run", f"{hh}:{mm}:{ss}Z run", f"{day[4:6]}-{day[6:]} {hh}:{mm}:{ss}Z run",
                f"run {i + 1}" if anonymize else f"{host} {day[4:6]}-{day[6:]} {hh}:{mm}:{ss}Z"][detail]
    for detail in range(4):
        labels = [label(i, detail) for i in range(len(paths))]
        if len(set(labels)) == len(labels):
            break
    return labels


def _rows(text):
    """--top of `xray --diff` and of `export`: a whole number of 1 or more, or nothing for the default."""
    if not text:
        return None
    if not text.strip().isdecimal() or int(text) < 1:
        raise ValueError(f"the number of rows must be a whole number of 1 or more, not {text!r}")
    return int(text)


class _Query(dict):
    """The values of a request. A value that the request lacks is named as such. A KeyError from deeper code is a
    failure of the app, and is not reported as a missing value."""
    def __missing__(self, name):
        raise _Missing(name)


class _Missing(KeyError):
    pass


def _answers(serve):
    """`serve` with an answer for every failure that comes before its own answer began. Without one the page waits, or
    says that the app does not answer, and the reason is nowhere. The page gets the reason, and the output of the app gets
    the place. A failure after the answer began, as in the stream of `/events`, has the place only."""
    def answered(self, *args):
        try:
            return serve(self, *args)
        except ConnectionError:  # the page went away
            raise
        except _Missing as e:
            self.json({"error": f"missing value: {e}"}, 400)
        except SystemExit as e:  # the reason that a command of the CLI gives; in a request it would end the thread in silence
            self.json({"error": str(e)}, 400)
        except Exception as e:
            # A file is at fault and no code of the app, as in `main` of the CLI: a path that is too long to be one, as
            # when the text of a receipt is pasted where its path belongs, or a folder that cannot be read.
            if isinstance(e, OSError) and e.filename is not None:
                return self.json({"error": str(e)}, 400)
            traceback.print_exc()
            try:
                self.json({"error": f"the app failed: {type(e).__name__}: {e}", "crash": True}, 500)
            except OSError:  # a part of an answer was sent already
                pass
    return answered


def _jsonable(o):
    """Strict-JSON copy: non-finite floats (a gate trip on a zero baseline is
    an infinite percent) become None so the body parses in a real browser."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def handler(app):
    class Handler(LiveHandler):
        def hub(self):
            return app.session.hub if app.session else None

        def title(self):
            return app.target or "coreglass"

        def json(self, obj, code=200):
            # allow_nan=False fails loud if anything non-finite survives _jsonable.
            self.send_body(json.dumps(_jsonable(obj), allow_nan=False), "application/json", code)

        def read(self, get):
            """Send what `get` returns. A file that it cannot read is a message on the page: without an answer the page
            waits for ever and gives no reason."""
            try:
                found = get()
            except SystemExit as e:
                return self.json({"error": str(e)}, 500)
            except Exception as e:
                return self.json({"error": f"{type(e).__name__}: {e}"}, 500)
            self.json(found)

        def do_GET(self):
            url = urlparse(self.path)
            q = _Query({k: v[0] for k, v in parse_qs(url.query).items()})
            path = url.path
            if path == "/":
                return self.send_body(apppage.render(app.palette()), "text/html; charset=utf-8")
            if path == "/live":
                return self.send_body(livepage.render(self.title(), app.palette()), "text/html; charset=utf-8")
            if path == "/events":
                return self.serve_events()
            if path == "/icon.svg":
                return self.send_body(ICON.read_bytes(), "image/svg+xml")
            if path == "/api/state":
                return self.json(app.state())
            if path == "/api/tools":
                return self.json(app.tools_menu())
            if path == "/api/tools/job":
                if self._loopback_only() or not self._keyed():
                    return self.json({"error": NO_KEY}, 403)
                try:
                    return self.json(app.tools.status(q.get("id", "")))
                except ValueError as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/hosts":
                return self.read(app.hosts)
            if path == "/api/captures":
                return self.read(app.captures)
            if path == "/api/phases":
                if q.get("name") is None:
                    return self.json({"error": "missing query param: name"}, 400)
                return self.read(lambda: app.phases(q["name"]))
            if path == "/api/xray":
                return self.json(app.xray_receipts())
            if path == "/api/xray/report":
                if q.get("name") is None:
                    return self.json({"error": "missing query param: name"}, 400)
                try:
                    return self.json(app.xray_report(q["name"]))
                except SystemExit as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/hawkeye":
                return self.json(app.hawkeye_matrix())
            if path == "/api/hawkeye/cell":
                if q.get("chip") is None or q.get("strategy") is None:
                    return self.json({"error": "missing query params: chip, strategy"}, 400)
                try:
                    return self.json(app.hawkeye_cell(q["chip"], q["strategy"]))
                except SystemExit as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/xray/diff":
                if q.get("before") is None or q.get("after") is None:
                    return self.json({"error": "missing query params: before, after"}, 400)
                try:
                    top = _rows(q.get("top"))
                    gate = float(q["gate"]) if q.get("gate") else None
                    counter_gate = float(q["counter_gate"]) if q.get("counter_gate") else None
                    return self.json(app.xray_diff(q["before"], q["after"], top, gate, counter_gate))
                except (SystemExit, ValueError) as e:
                    return self.json({"error": str(e)}, 400)
            if path == "/api/export":
                if self._loopback_only():
                    return self.send_error(403)
                try:
                    return self.json(app.export(q["view"], q))
                except _Missing as e:
                    return self.json({"error": f"missing query param: {e}"}, 400)
                except (SystemExit, ValueError) as e:
                    return self.json({"error": str(e)}, 400)
            raw = os.path.normpath(unquote(path))  # resolve ".." before the prefix check sees the name
            if raw.startswith("/out/"):  # the folder above holds the key of the app
                f = (DATA / raw[1:]).resolve()
                if DATA.resolve() in f.parents and f.is_file():
                    kind = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
                    # the files are UTF-8; a text without a charset shows "·" and "→" as two wrong letters
                    return self.send_body(f.read_bytes(), kind + "; charset=utf-8" if kind.startswith("text/") else kind)
            self.send_error(404)

        def _loopback_only(self):
            """The app binds 127.0.0.1; reject cross-origin/DNS-rebind calls:
            Host must be this server's loopback host:port, and a present Origin
            must be the same origin."""
            port = self.server.server_address[1]
            ok = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
            if self.headers.get("Host") not in ok:
                return True
            origin = self.headers.get("Origin")
            return origin is not None and urlparse(origin).netloc not in ok

        def _keyed(self):
            """The page got the key of the app from the window that the app opened."""
            return hmac.compare_digest(self.headers.get("X-Coreglass-Key", "").encode(), app.key.encode())

        def body(self):
            size = int(self.headers.get("Content-Length") or 0)
            if size > 1_000_000:
                raise ValueError("the request is too large")
            data = json.loads(self.rfile.read(size) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            return _Query(data)

        def run_tool(self):
            form = self.body()
            values, stdin = form.get("values") or {}, form.get("stdin") or ""
            if not isinstance(form["command"], str) or not isinstance(values, dict) or not isinstance(stdin, str):
                raise ValueError("expected a command and an input of text, and the values as a JSON object")
            values = app_tools.in_app(form["command"], values, self.server.server_address[1])
            self.json(app.tools.start(form["command"], values, stdin))

        def do_POST(self):
            if self._loopback_only():
                return self.send_error(403)
            url = urlparse(self.path)
            q = _Query({k: v[0] for k, v in parse_qs(url.query).items()})
            actions = {
                "/mark": lambda: self.post_mark(),
                "/api/live": lambda: (app.start_live(q["host"]), self.json(app.state())),
                "/api/run": lambda: (app.start_run(q["host"]), self.json(app.state())),
                "/api/replay": lambda: (app.start_replay(q["name"]), self.json(app.state())),
                "/api/stop": lambda: (app.stop(), self.json(app.state())),
                "/api/theme": lambda: (app.set_theme(q.get("name", "synthwave")), self.json(app.state())),
                "/api/build": lambda: self.json(app.build(q["name"], q.get("reference", "1") == "1",
                                                          q.get("anonymize") == "1")),
                "/api/compare": lambda: self.json(app.compare(q["names"].split(","), q.get("anonymize") == "1")),
                "/api/xray/ingest": lambda: self.json(app.xray_ingest(app_tools.home(q["path"]))),
                "/api/tools/run": self.run_tool,
                "/api/tools/stop": lambda: self.json(app.tools.stop(q["id"])),
                "/api/tools/save": lambda: self.json(app.tools.save(q["id"], q.get("name", ""), q.get("stream", "out"))),
                "/api/hawkeye/check": lambda: self.json(app.hawkeye_check(
                    q["chip"], q["strategy"], q["path"])),
            }
            if url.path not in actions:
                return self.send_error(404)
            if url.path.startswith("/api/tools/") and not self._keyed():
                return self.json({"error": NO_KEY}, 403)
            try:
                actions[url.path]()
            except _Missing as e:
                self.json({"error": f"missing value: {e}"}, 400)
            except (SystemExit, ValueError) as e:
                self.json({"error": str(e)}, 400)

    # set here, not at each `def`: every route has an answer, also one that is added later
    Handler.do_GET, Handler.do_POST = _answers(Handler.do_GET), _answers(Handler.do_POST)
    return Handler


def open_window(url):
    """Open the app the Omarchy way (a chromeless web-app window); fall back to any Chromium, then a browser."""
    if shutil.which("omarchy-launch-webapp"):
        return subprocess.Popen(["omarchy-launch-webapp", url], start_new_session=True)
    chrome = build.browser()
    if chrome:
        return subprocess.Popen([chrome, f"--app={url}", "--class=coreglass"], start_new_session=True,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import webbrowser
    webbrowser.open(url)


def already_running(port):
    try:
        with airgap.open(f"http://127.0.0.1:{port}/api/state", timeout=1) as r:
            return "mode" in json.loads(r.read())
    except (OSError, ValueError):
        return False


def run(port=8777, window=True):
    url = f"http://127.0.0.1:{port}/"
    if already_running(port):
        print(f"coreglass app already running: {url}")
        if window:
            open_window(f"{url}#key={app_tools.app_key(DATA / 'app.key')}")
        return
    app = App()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler(app))
    except OSError:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        url = f"http://127.0.0.1:{port}/"
        server = ThreadingHTTPServer(("127.0.0.1", port), handler(app))
    server.daemon_threads = True
    url = f"{url}#key={app.key}"  # the part after # stays in the browser
    print(f"coreglass app: {url}  (data in {DATA})", flush=True)
    if window:
        open_window(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        app.tools.stop_all()


DESKTOP = """[Desktop Entry]
Version=1.0
Type=Application
Name=Coreglass
GenericName=Apple Silicon inference studio
Comment=See where local inference loses speed on Apple Silicon under Linux
Exec={exec} app
Icon={icon}
Terminal=false
Categories=Development;System;Monitor;
Keywords=mlx;omlx;ane;gpu;apple;aurora;omarchy;inference;benchmark;
StartupWMClass=coreglass
"""


def install_desktop():
    """Add Coreglass to the app launcher (Omarchy: Super + Space)."""
    exe = shutil.which("coreglass") or f"{sys.executable} -m coreglass"
    icon_dir = Path.home() / ".local/share/icons/hicolor/scalable/apps"
    icon_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ICON, icon_dir / "coreglass.svg")
    apps = Path.home() / ".local/share/applications"
    apps.mkdir(parents=True, exist_ok=True)
    entry = apps / "coreglass.desktop"
    entry.write_text(DESKTOP.format(exec=exe, icon=icon_dir / "coreglass.svg"))
    print(f"{entry}\n{icon_dir / 'coreglass.svg'}\nLaunch it from the app launcher, or run: coreglass app")
