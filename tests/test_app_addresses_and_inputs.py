"""What the parity tests cannot see: an option can reach its command, and the command still fails in the app or on a bad file.

- the forms of `live`, `run` and `export --view live` work with their default addresses while the app runs
- two receipts with one file name are both kept, so a before and an after can be compared
- a file that a command cannot read is an answer with the reason, and not a traceback
"""
import contextlib
import io
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import test_gui_parity as gui
import test_model_stats
from test_app_xray_cost import Forms, shader_log

from coreglass import app as appmod
from coreglass import app_tools, export
from coreglass.__main__ import build_parser

# These start other programs, reach other machines, or change this one. All other commands only read files.
STARTS_SOMETHING = {"app", "install", "live", "run", "hosts", "doctor", "probe", "abab", "jitter-race", "race-diverge", "stage-repeat",
                    "locate-error", "fused-pass run", "ane-energy", "cgroup", "export", "ingest-lab", "gate", "sharpness",
                    "ledger run", "ledger mark", "ledger add", "ledger render"}
WRITES = {"--emit", "--out", "--bundle", "--audit-emit-manifest"}
BAD = {"missing.json": None, "object.json": b"{}", "list.json": b"[]", "number.json": b"3", "binary.json": bytes(range(128, 256))}


def run(parser, *argv):
    """(exit code, stdout, stderr or the reason). Anything but a SystemExit is a traceback in a shell, and is raised."""
    out, err, code = io.StringIO(), io.StringIO(), 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            args = parser.parse_args([str(a) for a in argv])
            args.fn(args)
        except SystemExit as e:
            code = e.code or 0
    return (1, out.getvalue(), code) if isinstance(code, str) else (code, out.getvalue(), err.getvalue())


class Addresses(Forms):
    def test_a_dashboard_gets_a_port_that_the_app_does_not_hold(self):
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            held = taken.getsockname()[1]
            self.assertNotEqual(app_tools._free_port(held), held)
        with mock.patch.object(app_tools, "_free_port", return_value=8801):
            for command in ("live", "run"):
                self.assertEqual(app_tools.in_app(command, {"host": "m"}, 8777), {"host": "m", "--port": "8801"})
                for typed in ({"host": "m", "--port": "9000"}, {"host": "m", "--headless": True}):
                    self.assertEqual(app_tools.in_app(command, typed, 8777), typed)

    def test_the_live_export_of_the_form_asks_the_app_that_it_is_in(self):
        done = self.run_form("export", {"--view": "live", "--out": "live.svg"})
        self.assertEqual((done["code"], done["errors"]), (0, ""))
        self.assertRegex(done["line"], r"--app=http://127\.0\.0\.1:\d+")
        self.assertEqual(app_tools.in_app("export", {"--view": "xray"}, 1), {"--view": "xray"})

    def test_no_app_at_the_address_is_an_answer(self):
        with self.assertRaisesRegex(SystemExit, "no coreglass app answers at http://127.0.0.1:1 .*--app"):
            export.live_state("http://127.0.0.1:1")


class SameName(unittest.TestCase):
    def test_a_before_and_an_after_with_one_file_name_can_be_compared(self):
        with gui.served() as (app, _), tempfile.TemporaryDirectory() as tmp:
            names = []
            for run_dir, registers in (("before", 100), ("after", 140), ("before", 100), ("after", 140)):
                path = Path(tmp) / run_dir / "shader.log"
                path.parent.mkdir(exist_ok=True)
                path.write_text(shader_log(registers))
                names.append(app.xray_ingest(str(path))["name"])
            self.assertEqual(names, ["shader.log", "shader-2.log", "shader.log", "shader-2.log"])
            self.assertEqual(sorted(p.name for p in (appmod.DATA / "xray").iterdir()), ["shader-2.log", "shader.log"])
            gate = app.xray_diff("shader.log", "shader-2.log", counter_gate=5)["counter_gate"]
            self.assertIn("100 -> 140 registers", gate["why"])
            self.assertEqual(app.xray_ingest(str(appmod.DATA / "xray" / "shader-2.log"))["name"], "shader-2.log")


class BadFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        for name, content in BAD.items():
            if content is not None:
                Path(name).write_bytes(content)

    def forms(self, sub):
        """The values of each way to give this command a file: its needed files, and each optional one."""
        fields = [app_tools.field(name, action) for name, action in app_tools.options(sub).items()]
        needed = [f for f in fields if f["required"]]
        ways = [[]] if any(f["kind"] == "file" for f in needed) else []
        ways += [[f] for f in fields if f["kind"] == "file" and not f["required"] and f["name"] not in WRITES]
        return [needed + way for way in ways]

    def test_no_command_ends_with_a_traceback(self):
        parser, crashed, runs = build_parser(), [], 0
        for command, sub in gui.cli(parser):
            for form in [] if command in STARTS_SOMETHING else self.forms(sub):
                for name in BAD:
                    value = {f["name"]: name if f["kind"] == "file" else f["choices"][0] if f["choices"] else "1" for f in form}
                    argv = app_tools.argv(parser, command, {f["name"]: [value[f["name"]]] * (f["count"] or 1) if f["many"] else
                                                            value[f["name"]] for f in form})
                    runs += 1
                    try:
                        run(parser, *argv)
                    except Exception as e:  # noqa: BLE001 - any of them is a traceback in a shell
                        crashed.append(f"coreglass {' '.join(argv)}: {type(e).__name__}: {e}")
        self.assertEqual(crashed, [])
        self.assertGreater(runs, 300)

    def test_the_commands_that_are_left_out_exist(self):
        self.assertEqual(STARTS_SOMETHING - dict(gui.cli(build_parser())).keys(), set())

    def test_a_file_that_is_no_capture_gives_its_reason(self):
        parser = build_parser()
        for name, reason in (("missing.json", "No such file"), ("object.json", "no meta line"), ("number.json", "no meta line"),
                             ("binary.json", "no JSON")):
            for command in ("phases", "compare"):
                with self.subTest(command=command, name=name):
                    code, _, why = run(parser, command, name)
                    self.assertEqual(code, 1)
                    self.assertIn(f"{name}: ", why)
                    self.assertIn(reason, why)

    def test_json_of_the_wrong_shape_is_bad_input_and_no_finding(self):
        parser = build_parser()
        for argv in (("guard", "vulkan-ts", "list.json"), ("guard", "spec-cliff", "number.json"), ("eval", "--stream", "list.json"),
                     ("guard", "lora-fusion-break", "number.json"), ("guard", "anec-quant", "number.json")):  # these two said "clean"
            with self.subTest(argv=argv):
                code, out, why = run(parser, *argv)
                self.assertEqual((code, out), (2, ""))
                self.assertIn("expected a JSON object", why)

    def test_weights_without_a_norm_are_reported_as_not_measured(self):
        test_model_stats.SafetensorsStats().make_model(Path("."))
        code, out, _ = run(build_parser(), "xray", "--audit-weights", ".")
        self.assertEqual(code, 0)
        self.assertIn("sibling cosine: not measured", out)


if __name__ == "__main__":
    unittest.main()
