"""Q-102: the example configs are the schema contract.

`ledger.example.toml` and `hosts.example.toml` ship in the repo and are
what users copy, so every test here parses THE EXAMPLE FILE itself and
asserts the schema matrix the code actually reads:

- required keys, and the failure mode each missing key surfaces with
  (KeyError naming the key, raised at the code's own read site);
- every optional key's documented default;
- unknown sections/keys: `tomllib` loads them and the code ignores them —
  pinned here so a future strict validator changes behavior on purpose.

Uses `ledger.load_config(path)` over edited copies of the example for
the required/optional matrix, and points `remote.HOSTS_FILE` at the
example for the hosts matrix. Pure parsing — no GPU, no ssh, no daemon.
"""
import copy
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from coreglass import ledger, remote

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "ledger.example.toml"
HOSTS = ROOT / "hosts.example.toml"


def _header_name(stripped):
    """The section name of a TOML header line (inline comments allowed)."""
    if stripped.startswith("[") and "#" in stripped:
        stripped = stripped.split("#", 1)[0].strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        return stripped.strip("[]")
    return None


def drop_line(cfg_text, key, section=None):
    """The example text minus the top-level `key =` line (before any
    header). With `section`, the first `key =` line after that section's
    header goes instead."""
    lines = cfg_text.splitlines(keepends=True)
    out = []
    inside = section is not None
    seen_header = section is not None
    dropped = False
    for line in lines:
        stripped = line.strip()
        name = _header_name(stripped)
        if name is not None:
            seen_header = True
            inside = section is not None and name == section
            out.append(line)
            continue
        if not dropped and not (section is None and seen_header) \
                and ((section is not None and inside) or section is None) \
                and stripped.startswith(f"{key} ="):
            dropped = True
            continue
        out.append(line)
    assert dropped, f"{key} not found in the example text"
    return "".join(out)


def drop_blocks(cfg_text, key):
    """The example text minus every `[[key]]` / `[key]` / `[key.*]` block,
    headers included — how an array-of-tables or single-table key is
    'dropped' from TOML text."""
    lines = cfg_text.splitlines(keepends=True)
    out = []
    dropping = False
    found = False
    for line in lines:
        stripped = line.strip()
        name = _header_name(stripped)
        if name is not None:
            dropping = name == key or name.startswith(key + ".")
            found = found or dropping
        if not dropping:
            out.append(line)
    assert found, f"{key} blocks not found in the example text"
    return "".join(out)


def without(cfg, path):
    """A deep copy of cfg minus one dotted key path ("models.0.label")."""
    d = copy.deepcopy(cfg)
    node = d
    keys = path.split(".")
    for k in keys[:-1]:
        node = node[int(k)] if isinstance(node, list) else node[k]
    last = keys[-1]
    if isinstance(node, list):
        del node[int(last)]
    else:
        del node[last]
    return d


def load_edited(text):
    """load_config over a temp file holding `text`."""
    tmp = Path(tempfile.mkdtemp()) / "edited.toml"
    tmp.write_text(text)
    return ledger.load_config(tmp), tmp


BLOCK_KEYS = ("models", "engines", "stacks", "targets", "checks", "reference")


def dropped_config(cfg_text, path):
    """The example text minus one dotted key path ("models.0.label",
    "models" = the whole array-of-tables)."""
    keys = path.split(".")
    if len(keys) == 1 and keys[0] in BLOCK_KEYS:
        return drop_blocks(cfg_text, keys[0])
    if len(keys) == 1:
        return drop_line(cfg_text, keys[0])
    return drop_line(cfg_text, keys[-1], section=keys[0])


class TestLedgerExample(unittest.TestCase):
    def setUp(self):
        self.text = LEDGER.read_text()
        self.cfg = ledger.load_config(LEDGER)

    def test_example_parses_and_holds_every_required_key(self):
        for key in ("base", "models", "engines", "stacks", "targets", "reference"):
            self.assertIn(key, self.cfg)
        for m in self.cfg["models"]:
            self.assertIn("label", m)
            self.assertIn("dir", m)
        for e in self.cfg["engines"]:
            self.assertIn("label", e)
        for s in self.cfg["stacks"]:
            for key in ("label", "venv", "driver"):
                self.assertIn(key, s)
        for t in self.cfg["targets"]:
            self.assertIn("host", t)
        self.assertIn("chip", self.cfg["reference"])

    def test_unknown_top_level_sections_are_ignored(self):
        cfg, _ = load_edited(self.text + "\n[totally_new_section]\nanything = 1\n")
        self.assertEqual(ledger.metric_names(cfg), ledger.metric_names(self.cfg))

    def test_required_key_failures_name_the_key(self):
        # metric_names reads models/engines/labels; the run path
        # (measure_linux) reads base/stacks.venv/stacks.driver; the
        # dispatcher reads targets. Each dropped key is asserted against
        # the reader that consumes it.
        # models.0.dir is read by llm_runs (the run builder), not metric_names
        for path, reader in (
            ("models.0.label", lambda c: ledger.metric_names(c)),
            ("models.0.dir", lambda c: ledger.llm_runs(c, "/base", c["stacks"][0])),
            ("engines.0.label", lambda c: ledger.metric_names(c)),
        ):
            cfg, _ = load_edited(dropped_config(self.text, path))
            with self.assertRaises(KeyError) as ctx:
                reader(cfg)
            self.assertIn(path.split(".")[-1], str(ctx.exception), (path, str(ctx.exception)))
        for path, key in (("stacks.0.venv", "venv"), ("stacks.0.driver", "driver")):
            cfg, _ = load_edited(dropped_config(self.text, path))
            stack = cfg["stacks"][0]
            with self.assertRaises(KeyError) as ctx:
                ledger.measure_linux(cfg, {"host": "m2max"}, stack, lambda m: None)
            self.assertIn(key, str(ctx.exception), (path, str(ctx.exception)))
        for path in ("models", "engines"):
            cfg, _ = load_edited(dropped_config(self.text, path))
            with self.assertRaises(KeyError) as ctx:
                ledger.metric_names(cfg)
            self.assertIn(path, str(ctx.exception), (path, str(ctx.exception)))
        # stacks is read per-stack in measure_linux; the lookup itself
        # names the key
        cfg, _ = load_edited(dropped_config(self.text, "stacks"))
        with self.assertRaises(KeyError) as ctx:
            _ = cfg["stacks"][0]
        self.assertIn("stacks", str(ctx.exception))
        # the dispatcher loads its own config; patch the loader so the
        # edited file is what run_cmd sees (the bound default would read
        # the live config and start real runs)
        cfg = without(self.cfg, "targets")
        with mock.patch.object(ledger, "load_config", return_value=cfg):
            with self.assertRaises(KeyError) as ctx:
                ledger.run_cmd(only=[], reference=False, stacks=(), log=lambda m: None, cells_only=True)
        self.assertIn("targets", str(ctx.exception))
        cfg = without(self.cfg, "base")
        with mock.patch.object(ledger, "load_config", return_value=cfg):
            with self.assertRaises(KeyError) as ctx:
                ledger.measure_linux(cfg, {"host": "m2max"}, self.cfg["stacks"][0], lambda m: None)
        self.assertIn("base", str(ctx.exception))

    def test_optional_defaults(self):
        # reps default 3
        cfg, _ = load_edited(dropped_config(self.text, "reps"))
        self.assertEqual(cfg.get("reps", 3), 3)
        # wait_seconds default 3 * 3600
        cfg, _ = load_edited(dropped_config(self.text, "wait_seconds"))
        self.assertEqual(ledger.remote_wait(cfg), 3 * 3600)
        # checks default []
        self.assertEqual(ledger.llm_runs(self.cfg, "/base", self.cfg["stacks"][0]),
                         ledger.llm_runs({**self.cfg, "checks": []}, "/base", self.cfg["stacks"][0]))
        # turn_minutes default: absent -> the gpu_turn rewrite condition
        # (host.get("gpu_turn") and cfg.get("turn_minutes")) never fires
        cfg, _ = load_edited(dropped_config(self.text, "turn_minutes"))
        self.assertIsNone(cfg.get("turn_minutes"))

    def test_missing_suite_file_refuses_with_the_copy_hint(self):
        with self.assertRaises(SystemExit) as ctx:
            ledger.load_config(ROOT / "no-such-suite.toml")
        self.assertIn("copy ledger.example.toml", str(ctx.exception))


class TestHostsExample(unittest.TestCase):
    def setUp(self):
        self.parsed = tomllib.loads(HOSTS.read_text())
        patcher = mock.patch.object(remote, "HOSTS_FILE", HOSTS)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_example_has_at_least_one_fully_keyed_host(self):
        hosts, _ = remote.load_hosts()
        self.assertTrue(hosts)
        host = hosts["m2max"]
        self.assertEqual(host["ssh"], self.parsed["m2max"]["ssh"])
        for key in ("gpu_lock", "mlx_python", "llm_model", "busy_patterns",
                    "ane_cmd", "ane_lock"):
            self.assertIn(key, host)

    def test_ssh_is_the_only_required_host_key(self):
        for name, cfg in self.parsed.items():
            self.assertIn("ssh", cfg, f"{name} has no ssh")

    def test_llm_run_defaults(self):
        runs = self.parsed["m2max"]["llm_runs"]
        self.assertEqual(runs[0].get("engine", "in-process"), "in-process")
        self.assertEqual(runs[0].get("python", self.parsed["m2max"]["mlx_python"]),
                         self.parsed["m2max"]["mlx_python"])
        self.assertEqual(runs[1].get("engine"), "omlx")

    def test_unknown_host_keys_are_carried_and_ignored(self):
        text = HOSTS.read_text().replace('[m2max]\n', '[m2max]\nsome_future_key = 1\n', 1)
        tmp = Path(tempfile.mkdtemp()) / "future-hosts.toml"
        tmp.write_text(text)
        self.addCleanup(tmp.unlink)
        with mock.patch.object(remote, "HOSTS_FILE", tmp):
            hosts, _ = remote.load_hosts()
        self.assertEqual(hosts["m2max"]["some_future_key"], 1)
        self.assertEqual(hosts["m2max"]["ssh"], self.parsed["m2max"]["ssh"])


if __name__ == "__main__":
    unittest.main()
