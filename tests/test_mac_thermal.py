"""Workbook #224: macOS silent-throttle guard — pmset/PMU/CLPC parse + analyze."""
import datetime
import subprocess
import unittest
from unittest import mock

from coreglass import ledger, mac_thermal


def stamp_ago(**ago):
    """A pmset-style stamp `ago` before wall-clock now (the ledger path calls
    the guard with the real clock, so its fixtures must be dated live)."""
    return (datetime.datetime.now() - datetime.timedelta(**ago)).strftime(
        "%m/%d/%y %H:%M:%S")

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

    def test_probe_prints_the_macs_date(self):
        self.assertIn("date '+%m/%d/%Y %H:%M:%S'", mac_thermal.PROBE)
        s = mac_thermal.parse_probe(
            "CGT_BEGIN\nprobe_time=12/25/2026 03:40:00\nthermal_pressure=0\nCGT_END")
        self.assertEqual(s["probe_time"], "12/25/2026 03:40:00")

    def test_non_probe_text_is_unknown_not_clean(self):
        self.assertEqual(mac_thermal.parse_probe('{"coreglass_result": {}}'), {})
        self.assertEqual(mac_thermal.parse_probe(""), {})
        self.assertEqual(mac_thermal.parse_probe("ssh: connect: Connection refused"), {})

    def test_malformed_clock_value_is_unknown_not_a_crash(self):
        # _CLOCK_KEY accepts [0-9.]+, which admits text float() refuses; the
        # same malformed number on the "field=" path is kept as text. A bad
        # clock line must not kill the whole probe — and its text must not sit
        # in an evidence field, or the guard counts the sample as evidence.
        for value in ("1.2.3", "..", "."):
            s = mac_thermal.parse_probe(f'CGT_BEGIN\nclock:"gpu_clock_hz"={value}\nCGT_END')
            self.assertNotIn("gpu_mhz", s)
            self.assertEqual(s["unreadable"], {"gpu_clock_hz": value})
        s = mac_thermal.parse_probe('CGT_BEGIN\nclock:"soc clock"=1.2.3\nclock:"gpu_clock_hz"=1398\nCGT_END')
        self.assertEqual(s["unreadable"], {"soc_clock": "1.2.3"})
        self.assertEqual(s["gpu_mhz"], 1398.0)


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

    def test_speed_limit_drop_at_int_zero_state_is_silent_throttle(self):
        # SAFETY: thermal_state also comes as the 0-3 integer state_index
        # accepts; int 0 nominal must keep the silent-throttle signature.
        s = {"thermal_state": 0, "cpu_speed_limit": 80}
        findings = mac_thermal.analyze([s])
        self.assertTrue(any("silent PMU throttle" in f for f in findings))

    def test_declared_state_names_itself_not_uncaptured(self):
        s = {"thermal_state": "serious", "cpu_speed_limit": 80}
        findings = mac_thermal.analyze([s])
        self.assertTrue(any("serious" in f for f in findings))
        self.assertFalse(any("not captured" in f for f in findings))

    def test_int_state_names_the_state(self):
        s = {"thermal_state": 2, "cpu_speed_limit": 80}
        findings = mac_thermal.analyze([s])
        self.assertTrue(any("serious" in f for f in findings))
        self.assertFalse(any("not captured" in f for f in findings))

    def test_a_boolean_limit_is_not_a_throttle(self):
        # JSON true/false are ints in Python, so `true` passed the numeric gate
        # and _g(True) printed "1%": a receipt carrying a boolean fabricated a
        # realistic 1%-throttle finding against a clean run. Every other gate
        # in this module refuses bools; these two comparisons do too now.
        for s in ({"cpu_speed_limit": True, "thermal_pressure": "nominal"},
                  {"thermal_pressure": "nominal",
                   "thermlog": [{"cpu_speed_limit": True}, {"cpu_scheduler_limit": False}]}):
            self.assertEqual(mac_thermal.analyze([s]), [])
        # a real drop at the same shape is still a finding
        findings = mac_thermal.analyze([{"cpu_speed_limit": 95, "thermal_pressure": "nominal"}])
        self.assertTrue(any("cpu_speed_limit=95" in f for f in findings))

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
    def test_whole_number_past_the_float_range_is_unmeasured_not_a_crash(self):
        # A JSON whole number one past the float range read fine but overflowed
        # at the sag ratio: the CLI then called the whole file unreadable
        # (exit 2). The sample is unmeasured instead; a real sag still flags.
        huge = 10 ** 400
        self.assertEqual(
            mac_thermal.analyze([{"ac_watts": huge, "thermal_state": "nominal"},
                                 {"ac_watts": 20, "thermal_state": "nominal"}]), [])
        self.assertEqual(
            mac_thermal.analyze([{"gpu_mhz": huge, "thermal_state": "nominal"},
                                 {"gpu_mhz": 900.0, "thermal_state": "nominal"}]), [])
        self.assertTrue(any("AC wattage sag" in f for f in mac_thermal.analyze(
            [{"ac_watts": 140, "thermal_state": "nominal"},
             {"ac_watts": 20, "thermal_state": "nominal"}])))

    def test_nan_watts_are_unmeasured_too(self):
        self.assertEqual(
            mac_thermal.analyze([{"ac_watts": float("nan")}, {"ac_watts": 1},
                                 {"ac_watts": 2}]), [])
        self.assertEqual(
            mac_thermal.analyze([{"gpu_mhz": float("inf")}, {"gpu_mhz": 1.0},
                                 {"gpu_mhz": 2.0}]), [])


PROBE_THERMLOG_SERIOUS = """CGT_BEGIN
thermal_pressure=0
CPU_Scheduler_Limit=100
CPU_Speed_Limit=100
thermlog: 12/21/26 09:58:12 70 10 70 Serious
power_source=AC Power
ac_watts=140
CGT_END"""

PROBE_ELEVATED_PRESSURE = """CGT_BEGIN
thermal_pressure=61
CPU_Scheduler_Limit=100
CPU_Speed_Limit=100
power_source=AC Power
ac_watts=140
CGT_END"""


class ThermalGuard(unittest.TestCase):
    """Workbook #359: the pre-rep abort guard — a rep that starts under a
    serious/critical state is throttled before it runs, so it is aborted,
    never recorded (quench `thermal >= 2`)."""

    def test_state_index_names_and_numbers(self):
        self.assertEqual(mac_thermal.state_index({"thermal_state": "nominal"}), 0)
        self.assertEqual(mac_thermal.state_index({"thermal_state": "Fair"}), 1)
        self.assertEqual(mac_thermal.state_index({"thermal_state": "serious"}), 2)
        self.assertEqual(mac_thermal.state_index({"thermal_state": "critical"}), 3)
        self.assertEqual(mac_thermal.state_index({"thermal_state": 3}), 3)
        self.assertEqual(mac_thermal.state_index({"thermal_state": "2.0"}), None)  # text that is not a state name stays unknown
        self.assertIsNone(mac_thermal.state_index({}))
        self.assertIsNone(mac_thermal.state_index("CGT"))

    def test_state_index_whole_number_past_the_float_range_is_unmeasured(self):
        # A JSON integer has no size limit: float(10**400) is an OverflowError,
        # and the conversion used to run before the 0-3 range check, so one
        # impossible thermal_state crashed the guard. Such a state is
        # unmeasured — the sample falls through to thermlog and pressure.
        huge = 10 ** 400
        self.assertIsNone(mac_thermal.state_index({"thermal_state": huge}))
        self.assertIsNone(mac_thermal.state_index({"thermal_state": huge,
                                                   "thermal_pressure": 40}))
        # a real 0-3 state still reads, and NaN/Infinity never did
        self.assertEqual(mac_thermal.state_index({"thermal_state": 3}), 3)
        self.assertIsNone(mac_thermal.state_index({"thermal_state": float("nan")}))
        self.assertIsNone(mac_thermal.state_index({"thermal_state": float("inf")}))

    def test_a_huge_thermal_state_does_not_crash_the_findings(self):
        # the same poisoned sample reached _nominal and _state_label through
        # analyze and thermal_guard before
        s = {"thermal_state": 10 ** 400, "thermal_pressure": 40}
        mac_thermal.analyze([s])
        guard = mac_thermal.thermal_guard([s])
        self.assertEqual("flagged", guard["verdict"])  # pressure 40: elevated, ungraded

    def test_a_pressure_past_the_float_range_still_reports_its_digits(self):
        # int.__format__('g') converts through float too — a pressure past
        # the float range crashed the line that was reporting it
        s = {"thermal_state": 10 ** 400, "thermal_pressure": 10 ** 400,
             "cpu_speed_limit": 50}
        findings = mac_thermal.analyze([s])  # _state_label reads the pressure
        self.assertTrue(any("pressure" in f for f in findings))
        guard = mac_thermal.thermal_guard([{"thermal_pressure": 10 ** 400}])
        self.assertEqual("flagged", guard["verdict"])
        self.assertIn(str(10 ** 400), guard["flags"][0])

    def test_a_limit_past_the_float_range_below_the_cap_still_reports(self):
        # a negative limit passes `v < speed_full` — before, formatting it
        # crashed the throttle finding itself
        s = {"thermal_state": 2, "cpu_speed_limit": -(10 ** 400)}
        findings = mac_thermal.analyze([s])
        self.assertTrue(any("PMU throttle" in f for f in findings))
        self.assertIn(str(-(10 ** 400)), findings[0])

    def test_state_index_pressure_maps_only_its_nominal_band(self):
        self.assertEqual(mac_thermal.state_index({"thermal_pressure": 0}), 0)
        self.assertEqual(mac_thermal.state_index({"thermal_pressure": 30}), 0)
        # above the nominal band the grade is genuinely unknown: elevated, not invented
        self.assertIsNone(mac_thermal.state_index({"thermal_pressure": 61}))

    def test_state_index_thermlog_history_carries_the_state(self):
        s = mac_thermal.parse_probe(PROBE_THERMLOG_SERIOUS)
        self.assertEqual(s["thermlog"][0].get("thermal_state"), "serious")
        # the fixture stamp is 12/21/26 09:58:12 — judge it against a `now`
        # two minutes later so it is inside the run window
        now = datetime.datetime(2026, 12, 21, 10, 0, 12)
        self.assertEqual(mac_thermal.state_index(s, now=now), 2)
        # two days later the row is stale history: the state falls back to
        # the live pressure reading (0 -> nominal), not the ancient event
        self.assertEqual(mac_thermal.state_index(
            s, now=now + datetime.timedelta(days=2)), 0)

    def test_serious_state_aborts(self):
        g = mac_thermal.thermal_guard([{"thermal_state": "serious"}])
        self.assertFalse(g["ok"])
        self.assertTrue(g["abort"])
        self.assertEqual(g["verdict"], "abort")
        self.assertTrue(any("serious" in r and "throttled" in r for r in g["reasons"]))
        self.assertEqual(g["max_state"], 2)

    def test_critical_aborts_and_fair_only_flags(self):
        g = mac_thermal.thermal_guard([{"thermal_state": "critical"}])
        self.assertTrue(g["abort"])
        g = mac_thermal.thermal_guard([{"thermal_state": "fair"}])
        self.assertFalse(g["abort"])
        self.assertEqual(g["verdict"], "flagged")
        self.assertTrue(any("fair" in f for f in g["flags"]))

    def test_elevated_ungraded_pressure_flags_without_aborting(self):
        g = mac_thermal.thermal_guard([mac_thermal.parse_probe(PROBE_ELEVATED_PRESSURE)])
        self.assertFalse(g["abort"])
        self.assertEqual(g["verdict"], "flagged")
        self.assertTrue(any("above the nominal band" in f for f in g["flags"]))

    def test_unknown_state_is_neither_clean_nor_abort(self):
        g = mac_thermal.thermal_guard([{}])
        self.assertTrue(g["ok"])
        self.assertFalse(g["abort"])
        self.assertEqual(g["verdict"], "clear")
        self.assertIsNone(g["max_state"])

    def test_clean_probe_stays_clear(self):
        g = mac_thermal.thermal_guard([mac_thermal.parse_probe(PROBE_TEXT)])
        self.assertEqual(g["verdict"], "clear")
        self.assertEqual(g["reasons"], [])
        self.assertEqual(g["max_state"], 0)

    def test_abort_at_moves_the_threshold(self):
        fair = [{"thermal_state": "fair"}]
        self.assertFalse(mac_thermal.thermal_guard(fair)["abort"])
        self.assertTrue(mac_thermal.thermal_guard(fair, abort_at=1)["abort"])
        serious = [{"thermal_state": "serious"}]
        self.assertFalse(mac_thermal.thermal_guard(serious, abort_at=3)["abort"])
        self.assertTrue(mac_thermal.thermal_guard(serious, abort_at=3)["verdict"] == "flagged")
        with self.assertRaises(ValueError):
            mac_thermal.thermal_guard([], abort_at=9)

    def test_a_window_past_the_clock_range_is_refused_not_an_overflow(self):
        # inf/nan/a whole number too large for timedelta all passed the
        # positive-number check, then raised out of timedelta() instead of
        # the guard's named ValueError
        for bad in (float("inf"), float("nan"), 10 ** 20, 1e30):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mac_thermal.thermal_guard([], thermlog_window_s=bad)

    def test_a_timestamp_the_clock_cannot_hold_is_refused(self):
        # fromtimestamp(1e300) raised OverflowError out of the guard; a
        # datetime is the documented shape, a real timestamp is the other one
        for bad in (1e300, float("inf"), float("nan"), "noon"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mac_thermal.thermal_guard([], now=bad)

    def test_state_index_refuses_the_same_bad_clock_inputs(self):
        # state_index reaches the same conversions through _thermlog_states
        with self.assertRaises(ValueError):
            mac_thermal.state_index({"thermal_pressure": 99}, now=1e300)
        with self.assertRaises(ValueError):
            mac_thermal.state_index({"thermal_pressure": 99}, thermlog_window_s=float("inf"))

    def test_thermlog_serious_aborts_the_next_rep(self):
        s = mac_thermal.parse_probe(PROBE_THERMLOG_SERIOUS)
        now = datetime.datetime(2026, 12, 21, 10, 0, 12)
        self.assertTrue(mac_thermal.thermal_guard([s], now=now)["abort"])

    # post-#257 w71 findings: the guard missed a fresh "Serious" (it read the
    # FIRST state row in the tail, not the worst) and stopped on a "Serious"
    # from two days ago (no freshness window on pmset history).

    def test_a_fresh_serious_later_in_the_tail_aborts(self):
        # w71 (a): an earlier state row must not mask a later serious one —
        # the first-row read returned the older "fair" and missed the abort
        rows = [
            {"stamp": "12/21/26 09:40:00", "thermal_state": "fair"},
            {"stamp": "12/21/26 09:58:12", "thermal_state": "serious"},
        ]
        now = datetime.datetime(2026, 12, 21, 10, 0, 12)
        self.assertEqual(mac_thermal.state_index({"thermlog": rows}, now=now), 2)
        g = mac_thermal.thermal_guard([{"thermlog": rows}], now=now)
        self.assertTrue(g["abort"])
        self.assertEqual(g["max_state"], 2)

    def test_a_stale_serious_from_days_ago_does_not_abort(self):
        # w71 (b): a "Serious" two days back in `pmset -g thermlog` history is
        # a recovered event, not the run's state — flag it, never abort on it
        s = mac_thermal.parse_probe(PROBE_THERMLOG_SERIOUS)
        now = datetime.datetime(2026, 12, 23, 9, 58, 12)
        g = mac_thermal.thermal_guard([s], now=now)
        self.assertFalse(g["abort"])
        self.assertTrue(g["ok"])
        self.assertEqual(g["verdict"], "flagged")
        self.assertEqual(g["max_state"], 0)  # pressure 0 still says nominal
        self.assertTrue(any("older than" in f and "history" in f for f in g["flags"]))

    def test_the_window_edge_counts_and_just_outside_does_not(self):
        row = lambda stamp: {"thermlog": [{"stamp": stamp, "thermal_state": "serious"}]}
        now = datetime.datetime(2026, 12, 21, 10, 0, 12)
        edge = now - datetime.timedelta(seconds=mac_thermal.THERMLOG_WINDOW_S)
        inside = mac_thermal.thermal_guard(
            [row(edge.strftime("%m/%d/%y %H:%M:%S"))], now=now)
        outside = mac_thermal.thermal_guard(
            [row((edge - datetime.timedelta(seconds=1)).strftime("%m/%d/%y %H:%M:%S"))],
            now=now)
        self.assertTrue(inside["abort"])
        self.assertFalse(outside["abort"])
        self.assertTrue(any("older than" in f for f in outside["flags"]))

    def test_an_undatable_state_row_is_flagged_never_an_abort(self):
        rows = [{"stamp": "not a date", "thermal_state": "critical"},
                {"stamp": "99/99/9999 99:99:99", "thermal_state": "serious"}]
        g = mac_thermal.thermal_guard([{"thermlog": rows}])
        self.assertFalse(g["abort"])
        self.assertTrue(any("undatable" in f for f in g["flags"]))
        self.assertIsNone(g["max_state"])

    def test_stale_nominal_and_fair_rows_are_quiet_history(self):
        # w71 #261: pmset keeps days of rows — flagging a benign stale one
        # would mark nearly every clean daily reference noisy.
        now = datetime.datetime(2026, 12, 25, 12, 0, 0)
        old = (now - datetime.timedelta(days=2)).strftime("%m/%d/%y %H:%M:%S")
        rows = [{"stamp": old, "thermal_state": "nominal"},
                {"stamp": old, "thermal_state": "fair"}]
        g = mac_thermal.thermal_guard([{"thermlog": rows, "thermal_pressure": 0}],
                                    now=now)
        self.assertEqual((g["verdict"], g["flags"]), ("clear", []))

    def test_an_undatable_benign_row_is_quiet_too(self):
        rows = [{"stamp": "not a date", "thermal_state": "nominal"},
                {"stamp": "not a date", "thermal_state": "fair"}]
        g = mac_thermal.thermal_guard([{"thermlog": rows, "thermal_pressure": 0}])
        self.assertEqual((g["verdict"], g["flags"]), ("clear", []))

    def test_stale_serious_and_critical_rows_still_flag(self):
        now = datetime.datetime(2026, 12, 25, 12, 0, 0)
        old = (now - datetime.timedelta(days=2)).strftime("%m/%d/%y %H:%M:%S")
        rows = [{"stamp": old, "thermal_state": "serious"},
                {"stamp": old, "thermal_state": "critical"}]
        g = mac_thermal.thermal_guard([{"thermlog": rows, "thermal_pressure": 0}],
                                    now=now)
        self.assertFalse(g["abort"])
        self.assertEqual(g["verdict"], "flagged")
        self.assertTrue(any("serious/critical" in f and "history" in f
                            for f in g["flags"]))

    def test_probe_time_anchors_the_window_to_the_macs_clock(self):
        # w71: the machine that runs the ledger is not the Mac — with the Mac's
        # clock 2 h behind, a "Serious" it logged 5 min before the probe must
        # still abort. The probe prints the Mac's date so the window anchors
        # there, which also repairs saved captures.
        mac_now = datetime.datetime.now() - datetime.timedelta(hours=2)
        s = {"probe_time": mac_now.strftime("%m/%d/%Y %H:%M:%S"),
             "thermlog": [{"stamp": (mac_now - datetime.timedelta(minutes=5))
                           .strftime("%m/%d/%y %H:%M:%S"),
                           "thermal_state": "serious"}]}
        self.assertTrue(mac_thermal.thermal_guard([s])["abort"])
        self.assertEqual(mac_thermal.state_index(s), 2)

    def test_an_explicit_now_beats_probe_time(self):
        mac_now = datetime.datetime.now() - datetime.timedelta(hours=2)
        s = {"probe_time": mac_now.strftime("%m/%d/%Y %H:%M:%S"),
             "thermlog": [{"stamp": (mac_now - datetime.timedelta(minutes=5))
                           .strftime("%m/%d/%y %H:%M:%S"),
                           "thermal_state": "serious"}]}
        # 3 h after the stamp the row is stale — probe_time alone would abort.
        g = mac_thermal.thermal_guard([s], now=mac_now + datetime.timedelta(hours=3))
        self.assertFalse(g["abort"])

    def test_a_bad_window_is_refused(self):
        with self.assertRaises(ValueError):
            mac_thermal.thermal_guard([], thermlog_window_s=0)
        with self.assertRaises(ValueError):
            mac_thermal.thermal_guard([], thermlog_window_s=-60.0)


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

    def test_an_old_nominal_row_leaves_the_clean_row_quiet(self):
        # w71 #261: pmset's history is days deep — a clean probe showing an old
        # "Nominal" row is still a clean baseline, never noisy.
        probe = ("CGT_BEGIN\nthermal_pressure=0\nCPU_Scheduler_Limit=100\n"
                 "CPU_Speed_Limit=100\n"
                 f"thermlog: {stamp_ago(days=2)} 100 10 100 Nominal\n"
                 "power_source=AC Power\nac_watts=140\nCGT_END")
        row = self.measure(probe)
        self.assertIsNotNone(row)
        self.assertEqual(row["reps"], 1)
        self.assertNotIn("throttle_findings", row)
        self.assertNotIn("noisy", row)

    def test_unreadable_probe_is_not_a_clean_pass_but_not_a_flag(self):
        row = self.measure("ssh failure: Connection refused")
        self.assertIsNotNone(row)
        self.assertNotIn("throttle_findings", row)

    # a live probe carries the state in the thermlog tail, not a key=value line:
    # pmset's history shows the "Serious" row even after the instant reading recovers.
    # The stamp must land inside the guard's run window, so it is dated live.
    @staticmethod
    def probe_serious(**ago):
        return ("CGT_BEGIN\nthermal_pressure=0\nCPU_Scheduler_Limit=100\n"
                "CPU_Speed_Limit=100\n"
                f"thermlog: {stamp_ago(**{'minutes': 2, **ago})} 70 10 70 Serious\n"
                "power_source=AC Power\nac_watts=140\nCGT_END")

    def test_serious_thermal_state_aborts_the_rep(self):
        calls = []

        def ssh(host, cmd, stdin="", timeout=120, text=True):
            calls.append((cmd, stdin))
            if "CGT_BEGIN" in stdin or "CGT_BEGIN" in cmd:
                return subprocess.CompletedProcess(cmd, 0, self.probe_serious(), "")
            return subprocess.CompletedProcess(cmd, 0, self.OK, "")
        with mock.patch.object(ledger.remote, "ssh", ssh):
            row = ledger.measure_macos({**self.CFG, "reps": 1}, self.REF, lambda m: None)
        # the rep never ran: no LLM step was sent to the throttled Mac
        self.assertFalse(any("mx.random" in (p or "") for _c, p in calls))
        self.assertIsNotNone(row)  # an all-abort run is contaminated evidence, not silence
        self.assertIn("skipped_thermal", row)
        self.assertIn("serious", row["skipped_thermal"][0])
        self.assertEqual(row["reps"], 0)
        self.assertIn("every rep aborted on thermal state", row["contaminated"])

    def test_a_stale_serious_in_history_does_not_abort_the_rep(self):
        # w71 (b) end to end: a two-day-old "Serious" row is recovered history,
        # so the rep runs — the guard only flags the stale tail, never stops on it
        def ssh(host, cmd, stdin="", timeout=120, text=True):
            if "CGT_BEGIN" in stdin or "CGT_BEGIN" in cmd:
                return subprocess.CompletedProcess(cmd, 0, self.probe_serious(days=2), "")
            return subprocess.CompletedProcess(cmd, 0, self.OK, "")
        with mock.patch.object(ledger.remote, "ssh", ssh):
            row = ledger.measure_macos({**self.CFG, "reps": 1}, self.REF, lambda m: None)
        self.assertIsNotNone(row)
        self.assertNotIn("skipped_thermal", row)
        self.assertEqual(row["reps"], 1)

    def test_mixed_thermal_abort_keeps_the_clean_rep(self):
        probes = [self.probe_serious(), PROBE_TEXT]

        def ssh(host, cmd, stdin="", timeout=120, text=True):
            if "CGT_BEGIN" in stdin or "CGT_BEGIN" in cmd:
                return subprocess.CompletedProcess(cmd, 0, probes.pop(0), "")
            return subprocess.CompletedProcess(cmd, 0, self.OK, "")
        with mock.patch.object(ledger.remote, "ssh", ssh):
            row = ledger.measure_macos({**self.CFG, "reps": 2}, self.REF, lambda m: None)
        self.assertIsNotNone(row)
        self.assertEqual(row["reps"], 1)
        self.assertEqual(len(row["skipped_thermal"]), 1)
        self.assertNotIn("contaminated", row)

    def test_thermal_abort_at_moves_the_ledger_threshold(self):
        ref = {**self.REF, "thermal_abort_at": 3}  # abort on critical only

        def ssh(host, cmd, stdin="", timeout=120, text=True):
            if "CGT_BEGIN" in stdin or "CGT_BEGIN" in cmd:
                return subprocess.CompletedProcess(cmd, 0, self.probe_serious(), "")
            return subprocess.CompletedProcess(cmd, 0, self.OK, "")
        with mock.patch.object(ledger.remote, "ssh", ssh):
            row = ledger.measure_macos({**self.CFG, "reps": 1}, ref, lambda m: None)
        self.assertIsNotNone(row)
        self.assertNotIn("skipped_thermal", row)
        self.assertEqual(row["reps"], 1)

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
