"""Workbook #224: macOS silent-throttle guard — pmset/PMU/CLPC parse + analyze."""
import subprocess
import unittest
from unittest import mock

from coreglass import ledger, mac_thermal

PROBE_TEXT = """CGT_BEGIN
thermal_pressure=0
CPU_Scheduler_Limit=100
CPU_Available_CPUs=10
CPU_Speed_Limit=100
thermlog: 12/21/26 07:31:24 100 10 100 Normal CPU load
power_source=AC Power
ac_watts=140
gpu_util=87
clock:"gpu_clock_hz"=1398
CGT_END"""

PROBE_THROTTLED = """CGT_BEGIN
thermal_pressure=0
CPU_Scheduler_Limit=80
CPU_Available_CPUs=10
CPU_Speed_Limit=80
power_source=AC Power
ac_watts=96
gpu_util=87
clock:"gpu_clock_hz"=1100
CGT_END"""


class ParseProbe(unittest.TestCase):
    def test_full_block_fields(self):
        s = mac_thermal.parse_probe(PROBE_TEXT)
        self.assertEqual(s["thermal_pressure"], 0)
        self.assertEqual(s["cpu_speed_limit"], 100)
        self.assertEqual(s["cpu_scheduler_limit"], 100)
        self.assertEqual(s["power_source"], "AC Power")
        self.assertEqual(s["ac_watts"], 140)
        self.assertEqual(s["gpu_util"], 87)
        self.assertEqual(s["gpu_mhz"], 1398)

    def test_thermlog_row_parsed(self):
        s = mac_thermal.parse_probe(PROBE_TEXT)
        self.assertEqual(s["thermlog"], [{"stamp": "12/21/26 07:31:24",
                                          "cpu_scheduler_limit": 100,
                                          "cpu_available": 10,
                                          "cpu_speed_limit": 100}])

    def test_battery_watts_captured_under_own_key(self):
        s = mac_thermal.parse_probe(
            PROBE_TEXT.replace("ac_watts=140", "ac_watts=140\nbattery_watts=8"))
        self.assertEqual(s["ac_watts"], 140)
        self.assertEqual(s["battery_watts"], 8)

    def test_ioreg_watts_cannot_fabricate_adapter_wattage(self):
        block = "CGT_BEGIN\nthermal_pressure=0\nbattery_watts=12\nCGT_END"
        s = mac_thermal.parse_probe(block)
        self.assertNotIn("ac_watts", s)
        self.assertEqual(s["battery_watts"], 12)

    def test_probe_reads_adapter_wattage_from_pmset_adapter(self):
        self.assertIn("pmset -g adapter", mac_thermal.PROBE)
        self.assertNotIn("pmset -g ac ", mac_thermal.PROBE)

    def test_non_probe_text_is_unknown_not_clean(self):
        self.assertEqual(mac_thermal.parse_probe('{"coreglass_result": {}}'), {})
        self.assertEqual(mac_thermal.parse_probe(""), {})
        self.assertEqual(mac_thermal.parse_probe("ssh: connect: Connection refused"), {})


class Analyze(unittest.TestCase):
    def test_clean_samples_silent(self):
        s = mac_thermal.parse_probe(PROBE_TEXT)
        self.assertEqual(mac_thermal.analyze([s, s]), [])

    def test_speed_limit_drop_at_nominal_is_silent_throttle(self):
        s = mac_thermal.parse_probe(PROBE_THROTTLED)
        findings = mac_thermal.analyze([s])
        self.assertTrue(any("silent PMU throttle" in f for f in findings))
        self.assertTrue(any("cpu_speed_limit=80" in f for f in findings))

    def test_speed_limit_drop_under_pressure_is_declared_throttle(self):
        s = mac_thermal.parse_probe(PROBE_THROTTLED)
        s["thermal_pressure"] = 60
        findings = mac_thermal.analyze([s])
        self.assertTrue(any(f.startswith("PMU throttle") for f in findings))
        self.assertFalse(any("silent" in f for f in findings))

    def test_unknown_thermal_state_is_not_nominal(self):
        s = {"cpu_speed_limit": 50}
        findings = mac_thermal.analyze([s])
        self.assertTrue(any("not captured" in f for f in findings))
        self.assertFalse(any("silent" in f for f in findings))

    def test_thermlog_mid_run_drop_flagged(self):
        s = mac_thermal.parse_probe(PROBE_TEXT)
        s["thermlog"] = [{"stamp": "12/21/26 07:33:00", "cpu_speed_limit": 70}]
        findings = mac_thermal.analyze([s])
        self.assertTrue(any("thermlog" in f and "70" in f for f in findings))

    def test_thermlog_scheduler_limit_flagged_when_speed_limit_full(self):
        s = mac_thermal.parse_probe(PROBE_TEXT)
        s["thermlog"] = [{"stamp": "12/21/26 07:33:00",
                          "cpu_scheduler_limit": 60,
                          "cpu_speed_limit": 100}]
        findings = mac_thermal.analyze([s])
        self.assertTrue(any("thermlog" in f and "60" in f for f in findings))

    def test_battery_run_flagged(self):
        s = mac_thermal.parse_probe(PROBE_TEXT)
        s["power_source"] = "Battery Power"
        findings = mac_thermal.analyze([s])
        self.assertTrue(any("Battery" in f for f in findings))

    def test_ac_wattage_sag_flagged(self):
        before = mac_thermal.parse_probe(PROBE_TEXT)
        after = mac_thermal.parse_probe(PROBE_THROTTLED)
        findings = mac_thermal.analyze([before, after])
        self.assertTrue(any("AC wattage sag" in f and "140" in f and "96" in f
                            for f in findings))

    def test_gpu_clock_drop_at_nominal_is_silent_clpc(self):
        before = mac_thermal.parse_probe(PROBE_TEXT)
        after = mac_thermal.parse_probe(PROBE_THROTTLED)
        findings = mac_thermal.analyze([before, after])
        self.assertTrue(any("silent CLPC GPU clock throttle" in f for f in findings))

    def test_gpu_clock_absent_never_fabricated(self):
        s = {"thermal_pressure": 0, "cpu_speed_limit": 100}
        self.assertEqual(mac_thermal.analyze([s, s]), [])


class LedgerHook(unittest.TestCase):
    """measure_macos probes each rep; throttle evidence marks the row noisy."""

    OK = ('{"coreglass_result": {"decode_tok_s": 30.0, "prefill_tok_s": 900.0, '
          '"ttft_ms": 80.0}, "token_unix": []}')
    REF = {"base": "/Users/x/ref", "venv": "venv", "ssh": "mac-fixture",
           "chip": "M1 Max"}
    CFG = {"base": "/srv/models", "reps": 1,
           "models": [{"label": "Q8", "dir": "q8"}],
           "engines": [{"label": "mlx", "engine": "in-process"}],
           "checks": []}

    def measure(self, probe):
        def ssh(host, cmd, stdin="", timeout=120, text=True):
            payload = stdin if stdin else ""
            if "CGT_BEGIN" in payload or "CGT_BEGIN" in cmd:
                return subprocess.CompletedProcess(cmd, 0, probe, "")
            if "mx.random.normal" in payload:
                return subprocess.CompletedProcess(cmd, 0, "tflops=1.0\n", "")
            return subprocess.CompletedProcess(cmd, 0, self.OK, "")
        with mock.patch.object(ledger.remote, "ssh", ssh):
            return ledger.measure_macos({**self.CFG, "reps": 1}, self.REF, lambda m: None)

    def test_throttled_rep_marks_row_noisy(self):
        row = self.measure(PROBE_THROTTLED)
        self.assertIsNotNone(row)
        self.assertIn("throttle_findings", row)
        self.assertIn("noisy", row)
        self.assertTrue(any("silent PMU throttle" in f
                            for f in row["throttle_findings"]))

    def test_clean_probe_leaves_row_unflagged(self):
        row = self.measure(PROBE_TEXT)
        self.assertIsNotNone(row)
        self.assertNotIn("throttle_findings", row)
        self.assertNotIn("noisy", row)

    def test_unreadable_probe_is_not_a_clean_pass_but_not_a_flag(self):
        row = self.measure("ssh failure: Connection refused")
        self.assertIsNotNone(row)
        self.assertNotIn("throttle_findings", row)

    def test_thermal_guard_can_be_disabled(self):
        ref = {**self.REF, "thermal_guard": False}
        calls = []

        def ssh(host, cmd, stdin="", timeout=120, text=True):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, self.OK, "")
        with mock.patch.object(ledger.remote, "ssh", ssh):
            row = ledger.measure_macos({**self.CFG, "reps": 1}, ref, lambda m: None)
        self.assertIsNotNone(row)
        self.assertFalse(any("CGT_BEGIN" in c for c in calls))
        self.assertNotIn("throttle_findings", row)


if __name__ == "__main__":
    unittest.main()
