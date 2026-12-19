import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli, xray


class PreflightCli(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def invoke(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli.main(list(map(str, args)))
                code = 0
            except SystemExit as exc:
                code = exc.code
        self.assertEqual(code, status, err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_roofline_to_xray_headroom_and_ci(self):
        before, after = self.root / "before.json", self.root / "after.json"
        command = ["roofline", "--gpu", "gb10", "--flops", "1e9", "--bytes"]
        out, _ = self.invoke(*command, "246000000", "--measured-ms", 2, "--emit", before, "--json")
        self.assertEqual(json.loads(out)["floor_ms"], 1)
        bundle = xray.to_bundle(xray.ingest([before]))
        self.assertEqual(bundle["metrics"][0]["prov"], "modeled")
        self.assertEqual(bundle["metrics"][0]["ceiling"], 1000)
        self.assertEqual(bundle["metrics"][0]["value"], 500)
        self.invoke(*command, "492000000", "--emit", after)
        diff = ["xray", "--diff", before, after, "--fail-on-regression"]
        out, err = self.invoke(*diff, 99, status=3)
        self.assertEqual(json.loads(out)["gate_worst"]["pct_over_before"], 100)
        self.assertIn("floor", err)
        self.invoke(*diff, 100)
        self.invoke(*diff, "nan", status=2)
        self.invoke("xray", "--diff", after, before, "--fail-on-regression", 0)

    def test_invalid_roofline_inputs_do_not_write_a_receipt(self):
        path = self.root / "bad.json"
        for gpu, traffic in (("unknown", "5"), ("gb10", "nan"), ("gb10", "-1")):
            self.invoke("roofline", "--profile", gpu, "--flops", 1, "--bytes", traffic, "--emit", path, status=2)
            self.assertFalse(path.exists())

    def test_ptxas_findings_reach_xray_even_on_failure(self):
        kernel, receipt = self.root / "k.ptx", self.root / "gate.json"
        log = Path(__file__).parent / "fixtures" / "xray" / "cuda-ptxas.log"
        kernel.write_text(".visible .entry gemm_tiled_kernel() { ret; }")
        self.invoke("verify-ptx", kernel)
        out, _ = self.invoke("verify-ptx", kernel, "--ptxas-log", log, "--emit", receipt, "--json", status=1)
        self.assertFalse(json.loads(out)["ok"])
        self.assertIn("20 B", xray.ingest([receipt])["flags"][0])
        kernel.write_text(".entry other() { ret; }")
        self.invoke("verify-ptx", kernel, "--ptxas-log", log, status=2)

    def test_divergence_is_advisory_unless_gated(self):
        before, after, receipt = (self.root / name for name in ("a.json", "b.json", "diff.json"))
        before.write_text('[{"name":"attn","values":[1,2,3]}]')
        after.write_text('[{"name":"attn","values":[1,2.125,3]}]')
        cmd = ["locate-error", before, after, "--rtol", 0]
        out, _ = self.invoke(*cmd)
        self.assertIn("attn", out)
        self.assertIn("[1]", out)
        out, _ = self.invoke(*cmd, "--fail-on-regression", "--json", "--emit", receipt, status=3)
        self.assertEqual(json.loads(out)["abs_diff"], 0.125)
        self.assertIn("attn", xray.ingest([receipt])["flags"][0])
        out, _ = self.invoke(*cmd, "--fail-on-regression", "--atol", 0.125, "--json")
        self.assertTrue(json.loads(out)["ok"])
        self.invoke(*cmd, "--atol", "inf", status=2)
        after.write_text("not JSON")
        self.invoke(*cmd, "--fail-on-regression", status=2)
