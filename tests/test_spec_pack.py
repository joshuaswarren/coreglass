"""check-specs: the spec pack in specs/ holds against itself, against the code and against evidence.

Offline: no GPU, no Neural Engine, no network. `python3 -m unittest tests.test_spec_pack`
"""
import contextlib
import copy
import hashlib
import io
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from coreglass import app_tools, reg_pressure, spec_check, vulkan_stats
from coreglass.__main__ import build_parser, main
from tools.ci import check_spec_evidence as ci

SPECS = ROOT / "specs"
ON = "0x1f0003ff"   # a pmgr word with ACTUAL 0xf
OFF = "0x1000030f"  # one with ACTUAL 0

# invariant -> (an observation that holds, one that does not, the kind of its violation, words of its detail)
CASES = {
    "NUM-BIT-DETERMINISM": ({"dtype": "f16", "candidate": [1.5, float("nan")], "reference": [1.5, float("nan")]},
                            {"dtype": "f16", "candidate": [0.0], "reference": [-0.0]}, "evidence", "1 ULP apart"),
    "NUM-ULP-ACCURACY": ({"dtype": "f16", "candidate": [1.0, 2.0], "reference": [1.0009765625, 2.0]},
                         {"dtype": "f16", "candidate": [1.0], "reference": [1.001953125]}, "evidence", "2 ULP apart"),
    "NUM-ULP-BATCH": ({"dtype": "bf16", "candidate": [1.0], "reference": [1.0078125]},
                      {"dtype": "f32", "candidate": [1.0], "reference": [float("nan")]}, "evidence", "not comparable"),
    "NUM-KL-TOP-K": ({"values": {"kl_nats": 0.01, "top_k": 20}},
                     {"values": {"kl_nats": 0.011, "top_k": 20}}, "evidence", "kl_nats is 0.011; max 0.01"),
    "RND-F16-NEAREST-EVEN": ({"input": "0x1.006p+0", "bits": "0x3c02"},
                             {"input": "0x1.006p+0", "bits": "0x3c01"}, "evidence", "nearest-even gives 0x3c02"),
    "RND-F32-NEAREST-EVEN": ({"input": "0x1.000001p+0", "bits": "0x3f800000"},
                             {"input": "0x1.000001p+0", "bits": "0x3f800001"}, "evidence", "nearest-even gives 0x3f800000"),
    "RND-BF16-LOW-BITS-CLEAR": ({"numbers": [1.0, 1.0078125, -0.0, float("inf")]},
                                {"numbers": [1.0, 1.00390625]}, "evidence", "numbers[1]: 1.00390625 is not a bf16"),
    "RND-ANE-ACCUMULATOR": ({"b": 16, "sum": 32767.5}, {"b": 16, "sum": 32768}, "evidence", "reaches 2^15"),
    "PROOF-LEAN4-KERNEL-PASS": ({"values": {"proofs_total": 3, "proofs_passed": 3, "proofs_failed": 0,
                                           "proof_shortcuts": 0, "pass_rate": 1.0}},
                                {"values": {"proofs_total": 3, "proofs_passed": 3, "proofs_failed": 0,
                                            "proof_shortcuts": 0, "pass_rate": 2 / 3}}, "evidence",
                                "pass_rate is 0.666667; min 1"),
    "GPU-SPILL-APPLE": ({"class": "apple9", "values": {"spills": 0, "fills": 0}},
                        {"class": "apple7", "values": {"spills": 0, "fills": 3}}, "evidence", "fills is 3; max 0"),
    "GPU-SPILL-NVIDIA": ({"values": {"spill_stores_bytes": 0, "spill_loads_bytes": 0}},
                         {"values": {"spill_stores_bytes": 8, "spill_loads_bytes": 0}}, "evidence", "spill_stores_bytes is 8"),
    "GPU-SPILL-AMD": ({"values": {"spilled_vgprs": 0, "spilled_sgprs": 0, "scratch_bytes": 0}},
                      {"values": {"spilled_vgprs": 0, "spilled_sgprs": 0, "scratch_bytes": 64}}, "evidence", "scratch_bytes is 64"),
    "GPU-SMEM-BUDGET": ({"values": {"smem_bytes": 49152}}, {"values": {"smem_bytes": 49153}}, "evidence", "max 49152"),
    "GPU-OCC-NVIDIA": ({"class": "sm_120", "registers": 40}, {"class": "sm_120", "registers": 48}, "evidence",
                       "48 registers leave 42 of 48 resident; up to 40 leave all"),
    "GPU-OCC-AMD": ({"class": "wave64", "registers": 48}, {"class": "wave64", "registers": 49}, "evidence",
                    "49 registers leave 13 of 16 resident; up to 48 leave all"),
    "GPU-OCC-APPLE": ({"class": "apple8", "registers": 120}, {"class": "apple8", "registers": 120, "occupancy": 50},
                      "evidence", "states occupancy: no public occupancy table for AGX"),
    "ANE-SPILL-CEILING": ({"values": {"spill_tiles": 2, "spill_ceiling_tiles": 2}},
                          {"values": {"spill_tiles": 3, "spill_ceiling_tiles": 2}}, "evidence",
                          "spill_tiles is 3, over its ceiling spill_ceiling_tiles (2)"),
    "ANE-OCCUPANCY-CEILING": ({"values": {"occupied_tiles": 4, "occupied_ceiling_tiles": 6}},
                              {"values": {"occupied_tiles": 7, "occupied_ceiling_tiles": 6}}, "evidence",
                              "occupied_tiles is 7, over its ceiling occupied_ceiling_tiles (6)"),
    "ANE-TM-TIMEOUT-RANGE": ({"values": {"tm_timeout_ms": 100}}, {"values": {"tm_timeout_ms": 10001}}, "evidence",
                             "tm_timeout_ms is 10001; max 10000"),
    "ANE-TM-HEADROOM": ({"values": {"elapsed_us": 750000, "tm_timeout_ms": 1000}},
                        {"values": {"elapsed_us": 750001, "tm_timeout_ms": 1000}}, "evidence", "more than 750 x tm_timeout_ms"),
    "ANE-TM-REGRESSION-WINDOW": ({"values": {"tm_timeout_ms": 5000, "call_ms": 2001}},
                                 {"values": {"tm_timeout_ms": 5000, "call_ms": 2000}}, "evidence", "call_ms is 2000; above 2000"),
    "ANE-TM-ABORT-LATENCY": ({"values": {"abort_ms": 1999, "wedged": 0}},
                             {"values": {"abort_ms": 2000, "wedged": 0}}, "evidence", "abort_ms is 2000; below 2000"),
    "ANE-TM-RECOVERY": ({"lines": ["ane: tm completion failed: -110", "ane: tm recovered: idle"]},
                        {"lines": ["ane: tm recovered: idle", "ane: tm completion failed: -110"]}, "evidence",
                        "no line with 'tm recovered: idle' after the lines before it"),
    "ANE-WDT-TIMEOUT-RANGE": ({"values": {"wdt_timeout_sec": 30}}, {"values": {"wdt_timeout_sec": 4}}, "evidence",
                              "wdt_timeout_sec is 4; min 5"),
    "ANE-WDT-PET-INTERVAL": ({"values": {"ping_interval_sec": 15, "wdt_timeout_sec": 30}},
                             {"values": {"ping_interval_sec": 16, "wdt_timeout_sec": 30}}, "evidence", "more than 0.5 x"),
    "ANE-ENGINE-READ-GATE": ({"words": [ON] * 8}, {"words": [ON] * 7 + [OFF]}, "evidence",
                             "words[7] (0x1000030f): the field is 0x0, not 0xf"),
    "ANE-FORBIDDEN-ACCESS": ({"accesses": [{"offset": "0x1050000", "op": "read"}, {"offset": "0x1400044", "op": "write"}]},
                             {"accesses": [{"offset": "0x1010000", "op": "read"}]}, "evidence",
                             "accesses[0]: a read of engine + 0x1010000"),
    "ANE-ADT-ANE-T6030": ({"values": {"ane_base": 13040091136}}, {"values": {"ane_base": 13040095232}}, "evidence", "ane_base is 1.30401e+10; max 1.30401e+10"),
    "ANE-ADT-ANE-T6031": ({"values": {"ane_base": 16261316608}}, {"values": {"ane_base": 16261320704}}, "evidence", "ane_base is 1.62613e+10; max 1.62613e+10"),
    "ANE-ADT-ANE-T8122": ({"values": {"ane_base": 13174308864}}, {"values": {"ane_base": 13174312960}}, "evidence", "ane_base is 1.31743e+10; max 1.31743e+10"),
    "ANE-ADT-ENGINE-T6030": ({"values": {"engine_base": 13019119616}}, {"values": {"engine_base": 13019123712}}, "evidence", "engine_base is 1.30191e+10; max 1.30191e+10"),
    "ANE-ADT-ENGINE-T6031": ({"values": {"engine_base": 16240345088}}, {"values": {"engine_base": 16240349184}}, "evidence", "engine_base is 1.62403e+10; max 1.62403e+10"),
    "ANE-ADT-ENGINE-T8122": ({"values": {"engine_base": 13153337344}}, {"values": {"engine_base": 13153341440}}, "evidence", "engine_base is 1.31533e+10; max 1.31533e+10"),
    "ANE-DATAONLY-ENGINE-T6030": ({"values": {"engine_base": 13019119616}}, {"values": {"engine_base": 13019123712}}, "evidence", "engine_base is 1.30191e+10; max 1.30191e+10"),
    "ANE-DATAONLY-ENGINE-T6031": ({"values": {"engine_base": 16240345088}}, {"values": {"engine_base": 16240349184}}, "evidence", "engine_base is 1.62403e+10; max 1.62403e+10"),
    "ANE-DATAONLY-ENGINE-T6040": ({"values": {"engine_base": 19394461696}}, {"values": {"engine_base": 19394465792}}, "evidence", "engine_base is 1.93945e+10; max 1.93945e+10"),
    "ANE-DATAONLY-ENGINE-T6041": ({"values": {"engine_base": 19394461696}}, {"values": {"engine_base": 19394465792}}, "evidence", "engine_base is 1.93945e+10; max 1.93945e+10"),
    "ANE-DATAONLY-ENGINE-T8122": ({"values": {"engine_base": 13153337344}}, {"values": {"engine_base": 13153341440}}, "evidence", "engine_base is 1.31533e+10; max 1.31533e+10"),
    "ANE-DATAONLY-ENGINE-T8132": ({"values": {"engine_base": 21474836480}}, {"values": {"engine_base": 21474840576}}, "evidence", "engine_base is 2.14748e+10; max 2.14748e+10"),
    "ANE-DT-ENGINE-DIE1-T6002": ({"values": {"engine_base": 10804527104}}, {"values": {"engine_base": 10804531200}}, "evidence", "engine_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-ENGINE-DIE1-T6022": ({"values": {"engine_base": 10804527104}}, {"values": {"engine_base": 10804531200}}, "evidence", "engine_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-ENGINE-T6000": ({"values": {"engine_base": 10804527104}}, {"values": {"engine_base": 10804531200}}, "evidence", "engine_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-ENGINE-T6001": ({"values": {"engine_base": 10804527104}}, {"values": {"engine_base": 10804531200}}, "evidence", "engine_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-ENGINE-T6002": ({"values": {"engine_base": 10804527104}}, {"values": {"engine_base": 10804531200}}, "evidence", "engine_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-ENGINE-T6020": ({"values": {"engine_base": 10804527104}}, {"values": {"engine_base": 10804531200}}, "evidence", "engine_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-ENGINE-T6021": ({"values": {"engine_base": 10804527104}}, {"values": {"engine_base": 10804531200}}, "evidence", "engine_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-ENGINE-T6022": ({"values": {"engine_base": 10804527104}}, {"values": {"engine_base": 10804531200}}, "evidence", "engine_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-ENGINE-T6031": ({"values": {"engine_base": 16240345088}}, {"values": {"engine_base": 16240349184}}, "evidence", "engine_base is 1.62403e+10; max 1.62403e+10"),
    "ANE-DT-ENGINE-T8103": ({"values": {"engine_base": 10397696000}}, {"values": {"engine_base": 10397700096}}, "evidence", "engine_base is 1.03977e+10; max 1.03977e+10"),
    "ANE-DT-ENGINE-T8112": ({"values": {"engine_base": 10368319488}}, {"values": {"engine_base": 10368323584}}, "evidence", "engine_base is 1.03683e+10; max 1.03683e+10"),
    "ANE-DT-ENGINE-T8122": ({"values": {"engine_base": 13153337344}}, {"values": {"engine_base": 13153341440}}, "evidence", "engine_base is 1.31533e+10; max 1.31533e+10"),
    "ANE-DT-ENGINE-T8140": ({"values": {"engine_base": 17179869184}}, {"values": {"engine_base": 17179873280}}, "evidence", "engine_base is 1.71799e+10; max 1.71799e+10"),
    "ANE-DT-ENGINE-T8152": ({"values": {"engine_base": 17605591040}}, {"values": {"engine_base": 17605595136}}, "evidence", "engine_base is 1.76056e+10; max 1.76056e+10"),
    "ANE-DT-REG-DIE1-T6002": ({"values": {"reg_base": 10833903616}}, {"values": {"reg_base": 10833907712}}, "evidence", "reg_base is 1.08339e+10; max 1.08339e+10"),
    "ANE-DT-REG-DIE1-T6022": ({"values": {"reg_base": 10804527104}}, {"values": {"reg_base": 10804531200}}, "evidence", "reg_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-REG-T6000": ({"values": {"reg_base": 10833903616}}, {"values": {"reg_base": 10833907712}}, "evidence", "reg_base is 1.08339e+10; max 1.08339e+10"),
    "ANE-DT-REG-T6001": ({"values": {"reg_base": 10833903616}}, {"values": {"reg_base": 10833907712}}, "evidence", "reg_base is 1.08339e+10; max 1.08339e+10"),
    "ANE-DT-REG-T6002": ({"values": {"reg_base": 10833903616}}, {"values": {"reg_base": 10833907712}}, "evidence", "reg_base is 1.08339e+10; max 1.08339e+10"),
    "ANE-DT-REG-T6020": ({"values": {"reg_base": 10804527104}}, {"values": {"reg_base": 10804531200}}, "evidence", "reg_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-REG-T6021": ({"values": {"reg_base": 10804527104}}, {"values": {"reg_base": 10804531200}}, "evidence", "reg_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-REG-T6022": ({"values": {"reg_base": 10804527104}}, {"values": {"reg_base": 10804531200}}, "evidence", "reg_base is 1.08045e+10; max 1.08045e+10"),
    "ANE-DT-REG-T6031": ({"values": {"reg_base": 16240345088}}, {"values": {"reg_base": 16240349184}}, "evidence", "reg_base is 1.62403e+10; max 1.62403e+10"),
    "ANE-DT-REG-T8103": ({"values": {"reg_base": 10397696000}}, {"values": {"reg_base": 10397700096}}, "evidence", "reg_base is 1.03977e+10; max 1.03977e+10"),
    "ANE-DT-REG-T8112": ({"values": {"reg_base": 10368319488}}, {"values": {"reg_base": 10368323584}}, "evidence", "reg_base is 1.03683e+10; max 1.03683e+10"),
    "ANE-DT-REG-T8122": ({"values": {"reg_base": 13153337344}}, {"values": {"reg_base": 13153341440}}, "evidence", "reg_base is 1.31533e+10; max 1.31533e+10"),
    "ANE-DT-REG-T8140": ({"values": {"reg_base": 17179869184}}, {"values": {"reg_base": 17179873280}}, "evidence", "reg_base is 1.71799e+10; max 1.71799e+10"),
    "ANE-DT-REG-T8152": ({"values": {"reg_base": 17605591040}}, {"values": {"reg_base": 17605595136}}, "evidence", "reg_base is 1.76056e+10; max 1.76056e+10"),
}


def evidence(tmp_path, *observations):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps({"schema": spec_check.EVIDENCE_SCHEMA, "observations": list(observations)}))
    return path


def judged(tmp_path, *observations, specs=SPECS):
    return spec_check.check(specs, evidence(tmp_path, *observations))


def changed(tmp_path, file, ident, change):
    """A copy of the pack in which one invariant is changed."""
    folder = tmp_path / "specs"
    shutil.copytree(SPECS, folder)
    doc = json.loads((folder / file).read_text())
    change(next(inv for inv in doc["invariants"] if inv["id"] == ident))
    (folder / file).write_text(json.dumps(doc))
    return folder


def run(*argv):
    """The exit code of `check-specs` and what it printed, as `.out` and `.err`."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            main(["check-specs", *map(str, argv)])
        except SystemExit as exit_:
            return exit_.code, types.SimpleNamespace(out=out.getvalue(), err=err.getvalue())
    raise AssertionError("check-specs returned and did not exit")


def _set(key, value):
    return lambda inv: inv.__setitem__(key, value)


class SpecPackTest(unittest.TestCase):
    def tmp(self):
        """A new empty folder that goes when the test is over. A test that runs through several cases takes one for each."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    # --- the pack that is shipped ----------------------------------------------------------------------------------------

    def test_the_shipped_pack_holds_against_itself_and_the_code(self):
        report = spec_check.check(SPECS)
        assert report["violations"] == []
        assert report["ok"] is True and report["schema"] == "coreglass/spec-check/v1"
        assert [(pack["pack"], pack["invariants"]) for pack in report["packs"]] == [
            ("ane-hardware", 40), ("ane-safety", 9), ("gpu-registers", 9), ("numerics", 8), ("proof-coding", 1)]
        assert report["invariants"] == len(CASES)


    def test_every_invariant_has_a_case_here(self):
        invariants, _, _ = spec_check.load_pack(SPECS)
        assert sorted(invariants) == sorted(CASES)
        assert {inv["spec"]["kind"] for inv in invariants.values()} == set(spec_check.KINDS)


    def test_the_folder_of_the_checkout_is_the_one_checked_without_a_folder(self):
        assert spec_check.check()["specs"] == str(SPECS)


    # --- evidence --------------------------------------------------------------------------------------------------------

    def test_an_observation_within_the_invariant_holds(self):
        for ident in sorted(CASES):
            with self.subTest(ident=ident):
                tmp_path = self.tmp()
                report = judged(tmp_path, {"invariant": ident, **CASES[ident][0]})
                assert report["violations"] == []
                assert report["observations"] == [{"observation": 0, "invariant": ident, "ok": True}]


    def test_an_observation_outside_the_invariant_is_a_violation(self):
        for ident in sorted(CASES):
            with self.subTest(ident=ident):
                tmp_path = self.tmp()
                _, bad, kind, words = CASES[ident]
                report = judged(tmp_path, {"invariant": ident, **bad})
                assert report["ok"] is False
                assert [(v["kind"], v["invariant"], v["where"]) for v in report["violations"]] == [(kind, ident, "observations[0]")]
                assert words in report["violations"][0]["detail"]
                assert report["observations"] == [{"observation": 0, "invariant": ident, "ok": False}]


    def test_one_bad_observation_among_good_ones_is_the_only_violation(self):
        tmp_path = self.tmp()
        observations = [{"invariant": ident, **CASES[ident][0]} for ident in sorted(CASES)]
        observations.insert(5, {"invariant": "GPU-OCC-NVIDIA", **CASES["GPU-OCC-NVIDIA"][1]})
        report = judged(tmp_path, *observations)
        assert [v["where"] for v in report["violations"]] == ["observations[5]"]
        assert [result["ok"] for result in report["observations"]].count(False) == 1


    def test_what_was_not_measured_or_is_malformed_is_a_violation_and_never_zero(self):
        for ident, observation, words in [
            ("GPU-SPILL-APPLE", {"class": "apple9", "values": {"spills": 0}}, "fills: not measured"),
            ("GPU-SPILL-APPLE", {"class": "apple9", "values": {"spills": 0, "fills": None}}, "fills: None is not a number"),
            ("GPU-SPILL-APPLE", {"class": "apple9", "values": {"spills": 0, "fills": False}}, "fills: False is not a number"),
            ("GPU-SPILL-NVIDIA", {}, "values: expected an object"),
            ("GPU-OCC-NVIDIA", {"class": "sm_120"}, "registers: not measured"),
            ("GPU-OCC-NVIDIA", {"class": "sm_120", "registers": True}, "registers: not measured"),
            ("ANE-TM-HEADROOM", {"values": {"elapsed_us": 1}}, "tm_timeout_ms: not measured"),
            ("ANE-TM-HEADROOM", {"values": {"elapsed_us": 0, "tm_timeout_ms": 0}}, "a ratio needs it above 0"),
            ("ANE-ENGINE-READ-GATE", {"words": [ON] * 7}, "7 words; 8 are needed"),
            ("ANE-ENGINE-READ-GATE", {"words": []}, "0 words; 8 are needed"),
            ("ANE-TM-RECOVERY", {"lines": []}, "no line with 'tm completion failed: -110'"),
            ("ANE-TM-RECOVERY", {"lines": ["tm completion failed: -110", "tm recovered: idle", "tm recovery deferred"]},
             "a line with 'recovery deferred'"),
            ("ANE-FORBIDDEN-ACCESS", {}, "accesses: expected the list"),
            ("ANE-FORBIDDEN-ACCESS", {"accesses": [], "paths": ["/dev/mem"]}, "/dev/mem was opened"),
            ("ANE-FORBIDDEN-ACCESS", {"accesses": [{"offset": 0x1050000, "op": "write"}]}, "a write of engine + 0x1050000"),
            ("NUM-ULP-ACCURACY", {"dtype": "f16", "candidate": [], "reference": []}, "neither empty"),
            ("NUM-ULP-ACCURACY", {"dtype": "f16", "candidate": [1.0, 2.0], "reference": [1.0]}, "candidate has 2 numbers"),
            ("NUM-ULP-ACCURACY", {"dtype": "f16", "candidate": [1e9], "reference": [1.0]}, "too large for f16"),
            ("NUM-ULP-ACCURACY", {"dtype": "f32", "candidate": [float("inf")], "reference": [3.4e38]}, "not comparable"),
            ("RND-F16-NEAREST-EVEN", {"input": 1.5, "bits": "0x3e00"}, "expected input as a hexadecimal float"),
            ("RND-ANE-ACCUMULATOR", {"b": 3, "sum": 0}, "b is 3; a whole number from 4 to 31"),
            ("RND-ANE-ACCUMULATOR", {"b": 31, "sum": -1}, "reaches 2^0"),
            ("RND-ANE-ACCUMULATOR", {"b": 8}, "sum: not measured"),
            # a whole number too large for a float is out of bound, and not a file that cannot be read
            ("RND-BF16-LOW-BITS-CLEAR", {"numbers": [1.0, 10 ** 400]}, "numbers[1]: 1" + "0" * 400 + " is not a bf16 number"),
            ("GPU-SMEM-BUDGET", {"values": {"smem_bytes": 10 ** 400}}, "smem_bytes is a whole number of 1329 bits; max 49152"),
            ("ANE-TM-HEADROOM", {"values": {"elapsed_us": 10 ** 400, "tm_timeout_ms": 1000}},
             "elapsed_us is a whole number of 1329 bits, more than 750 x tm_timeout_ms (1000)"),
            ("RND-ANE-ACCUMULATOR", {"b": 8, "sum": 10 ** 400}, "a sum of a whole number of 1329 bits reaches 2^23"),
            ("NUM-ULP-ACCURACY", {"dtype": "f32", "candidate": [10 ** 400], "reference": [1.0]}, "too large for f32"),
            ("GPU-OCC-NVIDIA", {"class": "sm_120", "registers": 10 ** 400}, "leave 0 of 48 resident"),
        ]:
            with self.subTest(ident=ident, observation=observation, words=words):
                tmp_path = self.tmp()
                report = judged(tmp_path, {"invariant": ident, **observation})
                assert report["ok"] is False
                assert any(words in v["detail"] and v["kind"] == "evidence" for v in report["violations"]), report["violations"]


    def test_what_the_pack_cannot_judge_fails_as_unjudged(self):
        for observation, words in [
            ({"invariant": "GPU-OCC-NVIDIA", "class": "sm_999", "registers": 8}, "class 'sm_999' has no resident cap"),
            ({"invariant": "GPU-OCC-NVIDIA", "class": "120", "registers": 8}, "class '120' has no resident cap"),
            ({"invariant": "GPU-OCC-NVIDIA", "registers": 8}, "class None has no resident cap"),
            ({"invariant": "GPU-OCC-AMD", "class": "wave16", "registers": 8}, "class 'wave16' has no resident cap"),
            ({"invariant": "GPU-SPILL-APPLE", "class": "apple6", "values": {"spills": 0, "fills": 0}}, "class 'apple6' is not one of"),
            ({"invariant": "GPU-SPILL-APPLE", "class": "apple10+", "values": {"spills": 0, "fills": 0}}, None),
            ({"invariant": "GPU-OCC-APPLE", "class": "sm_120"}, "class 'sm_120' is not one of"),
            ({"invariant": "NUM-ULP-ACCURACY", "dtype": "f64", "candidate": [1.0], "reference": [1.0]}, "dtype 'f64' is not one of"),
            ({"invariant": "GPU-OCC-INTEL", "class": "xe2", "registers": 8}, "the pack has no valid invariant GPU-OCC-INTEL"),
            ({"class": "sm_120", "registers": 8}, "it names no invariant of the pack"),
            ("sm_120", "it names no invariant of the pack"),
        ]:
            with self.subTest(observation=observation, words=words):
                tmp_path = self.tmp()
                report = judged(tmp_path, observation)
                if words is None:  # the open-ended member itself is a class of the invariant
                    assert report["ok"] is True
                    continue
                assert [v["kind"] for v in report["violations"]] == ["unjudged"]
                assert words in report["violations"][0]["detail"]


    def test_a_misspelt_field_of_an_observation_is_not_ignored(self):
        tmp_path = self.tmp()
        report = judged(tmp_path, {"invariant": "GPU-OCC-NVIDIA", "class": "sm_120", "registers": 8, "register": 255})
        assert "unknown fields: register; a occupancy observation has class, registers" in report["violations"][0]["detail"]


    def test_apple10_and_later_is_one_class(self):
        for family, covered in [("apple7", True), ("apple10", True), ("apple11", True), ("apple23", True),
                                ("apple6", False), ("apple", False), ("pear10", False), ("apple10x", False)]:
            with self.subTest(family=family, covered=covered):
                tmp_path = self.tmp()
                report = judged(tmp_path, {"invariant": "GPU-SPILL-APPLE", "class": family, "values": {"spills": 0, "fills": 0}})
                assert report["ok"] is covered


    # --- the occupancy tables, against the commands that already enforce them ------------------------------------------

    def test_the_nvidia_table_flags_what_reg_pressure_flags(self):
        inv = spec_check.load_pack(SPECS)[0]["GPU-OCC-NVIDIA"]["spec"]
        assert set(inv["caps"]) == set(reg_pressure._NV_MAX_WARPS)
        for capability in inv["caps"]:
            for registers in range(0, 256):
                theirs = reg_pressure._nv_occupancy(f"sm_{capability}", registers)
                ours = spec_check._occupancy_judge(inv, {"class": f"sm_{capability}", "registers": registers})
                assert bool(ours) == (theirs["warps"] < theirs["cap"]), (capability, registers)
            budget = inv["full_occupancy_registers"][capability]
            assert not spec_check._occupancy_judge(inv, {"class": f"sm_{capability}", "registers": budget})
            assert spec_check._occupancy_judge(inv, {"class": f"sm_{capability}", "registers": budget + 1})
        assert not spec_check._occupancy_judge(inv, {"class": "sm_107f", "registers": 64})  # a suffix, as in a ptxas log


    def test_the_amd_table_flags_what_vulkan_stats_flags(self):
        inv = spec_check.load_pack(SPECS)[0]["GPU-OCC-AMD"]["spec"]
        for name, wave in (("wave64", 64), ("wave32", 32)):
            for registers in range(1, 257):
                theirs = vulkan_stats.occupancy_amd({"vgprs": registers, "wave": wave})
                ours = spec_check._occupancy_judge(inv, {"class": name, "registers": registers})
                assert bool(ours) == (theirs["subgroups_per_simd"] < theirs["cap"]), (name, registers)


    # --- a pack that is wrong -------------------------------------------------------------------------------------------



    def test_a_pack_that_contradicts_itself_or_the_code_is_a_violation(self):
        for file, ident, change, kinds, words in [
            ("gpu-registers.json", "GPU-OCC-NVIDIA", lambda inv: inv["full_occupancy_registers"].__setitem__("120", 48), ["pack"],
             "full_occupancy_registers.120: 48, but the register file leaves 48 resident up to 40 registers"),
            ("gpu-registers.json", "GPU-OCC-NVIDIA", lambda inv: (inv["caps"].__setitem__("120", 64),
                                                                 inv["full_occupancy_registers"].__setitem__("120", 32)), ["drift"],
             "coreglass.reg_pressure:_NV_MAX_WARPS is"),
            ("gpu-registers.json", "GPU-OCC-NVIDIA", lambda inv: (inv["caps"].pop("75"), inv["full_occupancy_registers"].pop("75")),
             ["drift"], "coreglass.reg_pressure:_NV_MAX_WARPS is"),
            ("gpu-registers.json", "GPU-OCC-NVIDIA", _set("register_file", 32768), ["pack"] * 20, "resident up to"),
            ("gpu-registers.json", "GPU-OCC-NVIDIA", _set("class_pattern", "sm_\\d+"), ["pack"], "class_pattern: it needs one group"),
            ("gpu-registers.json", "GPU-OCC-AMD", lambda inv: inv["register_file"].__setitem__("wave64", 512), ["pack"],
             "full_occupancy_registers.wave64: 48, but the register file leaves 16 resident up to 32 registers"),
            ("gpu-registers.json", "GPU-OCC-AMD", lambda inv: inv["grain"].pop("wave32"), ["pack"], "grain: expected"),
            ("gpu-registers.json", "GPU-SMEM-BUDGET", lambda inv: inv["metrics"]["smem_bytes"].__setitem__("max", 65536), ["drift"],
             "coreglass.gate:DEFAULT_SMEM_BUDGET is 49152 in the code and 65536 in the spec"),
            ("gpu-registers.json", "GPU-SMEM-BUDGET", _set("code", {"coreglass.gate:NO_SUCH_BUDGET": "@metrics.smem_bytes.max"}),
             ["drift"], "coreglass.gate:NO_SUCH_BUDGET is in the spec and not in the code"),
            ("gpu-registers.json", "GPU-SMEM-BUDGET", _set("code", {"os:sep": "@metrics.smem_bytes.max"}), ["pack"],
             "code: 'os:sep' is not coreglass.<module>:<NAME>"),
            ("gpu-registers.json", "GPU-SMEM-BUDGET", _set("code", {"coreglass.gate:DEFAULT_SMEM_BUDGET": 49152}), ["pack"],
             "expected @ and a field of the invariant"),
            ("gpu-registers.json", "GPU-SMEM-BUDGET", _set("code", {"coreglass.gate:DEFAULT_SMEM_BUDGET": "@metrics.smem.max"}),
             ["pack"], "expected @ and a field of the invariant"),
            ("gpu-registers.json", "GPU-SMEM-BUDGET", _set("code", {"coreglass.gate:DEFAULT_SMEM_BUDGET": "@source"}), ["pack"],
             "expected @ and a field of the invariant"),
            ("gpu-registers.json", "GPU-SPILL-APPLE", lambda inv: inv["metrics"].__setitem__("spills", {"maxx": 0}), ["pack"],
             "metrics.spills: expected one or more of min, max, above, below"),
            ("gpu-registers.json", "GPU-SPILL-APPLE", lambda inv: inv["metrics"].__setitem__("spills", {"min": 1, "max": 0}), ["pack"],
             "metrics.spills: no number is within these bounds"),
            ("gpu-registers.json", "GPU-SPILL-APPLE", _set("member", ["apple7"]), ["pack"], "unknown fields: member"),
            ("gpu-registers.json", "GPU-OCC-APPLE", lambda inv: inv.pop("reason"), ["pack"], "reason: expected the reason"),
            ("gpu-registers.json", "ANE-SPILL-CEILING", _set("right", "spill_tiles"), ["pack"],
             "left and right: expected two different metrics"),
            ("numerics.json", "NUM-KL-TOP-K", lambda inv: inv["metrics"]["kl_nats"].__setitem__("max", 0.02), ["drift"],
             "coreglass.gate:DEFAULT_KL_MAX is 0.01 in the code and 0.02 in the spec"),
            ("numerics.json", "NUM-ULP-ACCURACY", _set("max_ulp", 2), ["drift"], "coreglass.gate:DEFAULT_TOLERANCE_ULP"),
            ("numerics.json", "NUM-ULP-BATCH", _set("max_ulp", 2), ["drift"], "coreglass.gate:DEFAULT_TOLERANCE_ULP"),
            ("numerics.json", "NUM-ULP-ACCURACY", _set("max_ulp", 1.0), ["pack"], "max_ulp: expected a whole number"),
            ("numerics.json", "NUM-ULP-ACCURACY", _set("max_upl", 9), ["pack"], "unknown fields: max_upl"),
            ("numerics.json", "NUM-ULP-ACCURACY", _set("dtypes", ["f64"]), ["pack"], "dtypes: expected a list from f32, f16, bf16"),
            ("numerics.json", "NUM-ULP-ACCURACY", _set("bitwise", True), ["pack"], "bitwise: expected true, with max_ulp 0"),
            ("numerics.json", "NUM-ULP-ACCURACY", _set("prov", "guessed"), ["pack"], "prov: expected one of"),
            ("numerics.json", "NUM-ULP-ACCURACY", _set("source", " "), ["pack"], "source: expected text"),
            ("numerics.json", "NUM-ULP-ACCURACY", lambda inv: inv.pop("statement"), ["pack"], "statement: expected text"),
            ("numerics.json", "NUM-ULP-ACCURACY", _set("kind", "ulps"), ["pack"], "kind: expected one of"),
            ("numerics.json", "NUM-ULP-ACCURACY", _set("id", "num-ulp"), ["pack"], "expected an object with an id"),
            ("numerics.json", "NUM-ULP-ACCURACY", _set("id", "NUM-ULP-BATCH"), ["pack"], "the id is also in numerics.json"),
            ("numerics.json", "RND-F16-NEAREST-EVEN", lambda inv: inv["vectors"][0].__setitem__("bits", "0x3c01"), ["pack"],
             "vectors[0]: 0x1.002p+0 is stored as 0x3c00, not 0x3c01"),
            ("numerics.json", "RND-F16-NEAREST-EVEN", lambda inv: inv["vectors"][0].__setitem__("input", "1.0005"), ["pack"],
             "vectors[0]: expected input as a hexadecimal float"),
            ("numerics.json", "RND-F16-NEAREST-EVEN", _set("mode", "toward-zero"), ["pack"], "mode: expected nearest-even"),
            ("numerics.json", "RND-ANE-ACCUMULATOR", _set("b_max", 30), ["drift"],
             "coreglass.ane_binary_point:B_MAX is 31 in the code and 30 in the spec"),
            ("numerics.json", "RND-ANE-ACCUMULATOR", _set("b_min", 32), ["pack"], "expected b_min <= b_max <= overflow_exponent"),
            ("ane-safety.json", "ANE-ENGINE-READ-GATE", _set("equals", 31), ["pack"], "equals: has bits outside mask"),
            ("ane-safety.json", "ANE-FORBIDDEN-ACCESS", lambda inv: inv["offsets"][0].__setitem__("ops", ["peek"]), ["pack"],
             "offsets[0]: expected offset as a number and ops from read, write"),
            ("ane-safety.json", "ANE-TM-RECOVERY", _set("in_order", []), ["pack"], "in_order: expected a list of texts"),
            ("ane-safety.json", "ANE-TM-HEADROOM", _set("max_ratio", 0), ["pack"], "max_ratio: expected a number above 0"),
        ]:
            with self.subTest(file=file, ident=ident, change=change, kinds=kinds, words=words):
                tmp_path = self.tmp()
                report = spec_check.check(changed(tmp_path, file, ident, change))
                assert report["ok"] is False
                assert [v["kind"] for v in report["violations"]] == kinds, report["violations"]
                assert all(words in v["detail"] for v in report["violations"]), report["violations"]
                assert report["invariants"] == len(CASES) - (kinds[0] != "drift")


    def test_representable_flags_nan_but_keeps_the_infinities(self):
        tmp_path = self.tmp()
        # bf16 encodes +-inf (bits 0x7f80/0xff80, low halves clear) so the shipped
        # case keeps it; nan is no bf16 number and was silently passed before
        held = judged(tmp_path, {"invariant": "RND-BF16-LOW-BITS-CLEAR",
                                 "numbers": [float("inf"), float("-inf"), 2.0 ** -133, -0.0]})
        assert held["violations"] == [] and held["observations"][0]["ok"] is True
        flagged = judged(tmp_path, {"invariant": "RND-BF16-LOW-BITS-CLEAR", "numbers": [1.0, float("nan")]})
        assert [(v["kind"], v["detail"]) for v in flagged["violations"]] == [
            ("evidence", "numbers[1]: nan is not a bf16 number")]


    def test_a_hex_float_past_a_double_stores_as_a_signed_infinity(self):
        tmp_path = self.tmp()
        # float.fromhex raises OverflowError past a double's range, but the
        # literal names a real number whose nearest-even store is a signed
        # infinity in every judged format - judged, not crashed on
        held = judged(tmp_path, {"invariant": "RND-F32-NEAREST-EVEN",
                                 "input": "0x1p9999", "bits": "0x7f800000"})
        assert held["violations"] == [] and held["observations"][0]["ok"] is True
        flagged = judged(tmp_path, {"invariant": "RND-F32-NEAREST-EVEN",
                                    "input": "-0x1p9999", "bits": "0x7f800000"})
        assert [(v["kind"], v["detail"]) for v in flagged["violations"]] == [
            ("evidence", "-0x1p9999 was stored as 0x7f800000; nearest-even gives 0xff800000")]


    def test_a_pack_vector_past_a_double_is_checked_not_crashed_on(self):
        tmp_path = self.tmp()
        # the same literal in a spec vector reached _exact through _rounding_spec
        report = spec_check.check(changed(
            tmp_path, "numerics.json", "RND-F32-NEAREST-EVEN",
            lambda inv: inv["vectors"].append({"input": "0x1p9999", "bits": "0x7f800001"})))
        assert [(v["kind"], v["detail"]) for v in report["violations"]] == [
            ("pack", "vectors[5]: 0x1p9999 is stored as 0x7f800000, not 0x7f800001")]


    def test_fixed_point_overflow_is_judged_at_any_exponent(self):
        # Fraction(2) ** e materializes the bound: an astronomical
        # overflow_exponent cannot be built at all. n >> e >= d decides it.
        inv = {"b_min": 0, "b_max": 10 ** 15, "overflow_exponent": 10 ** 15,
               "product_unit_exponent": 0}
        assert spec_check._fixed_point_judge(inv, {"b": 0, "sum": 5}) == []
        edge = {"b": 10 ** 15 - 4}  # the bound is 2**4
        assert spec_check._fixed_point_judge(inv, {**edge, "sum": 15}) == []
        assert spec_check._fixed_point_judge(inv, {**edge, "sum": 16}) == [
            f"a sum of 16 reaches 2^4, where B={10 ** 15 - 4} overflows"]
        assert spec_check._fixed_point_judge(inv, {**edge, "sum": 16.5}) == [
            f"a sum of 16.5 reaches 2^4, where B={10 ** 15 - 4} overflows"]


    def test_a_leading_zero_text_address_is_decimal_not_a_crash(self):
        tmp_path = self.tmp()
        # int("010", 0) raises; a decimal written with padding is still decimal 10
        report = judged(tmp_path, {"invariant": "RND-F32-NEAREST-EVEN",
                                   "input": "0x1.0p+0", "bits": "010"})
        assert [(v["kind"], v["detail"]) for v in report["violations"]] == [
            ("evidence", "0x1.0p+0 was stored as 0x0000000a; nearest-even gives 0x3f800000")]


    def test_a_hex_float_too_large_for_a_float_is_an_infinity_not_a_crash(self):
        tmp_path = self.tmp()
        # 0x1p1024 overflows float.fromhex; it is still a number — an infinity —
        # so the bits it stores as are judged, not the file errored out of the check
        held = judged(tmp_path, {"invariant": "RND-F16-NEAREST-EVEN", "input": "0x1p1024", "bits": "0x7c00"})
        assert held["violations"] == [] and held["observations"][0]["ok"] is True
        flagged = judged(tmp_path, {"invariant": "RND-F16-NEAREST-EVEN", "input": "-0x1p9999", "bits": "0x7c00"})
        assert [(v["kind"], v["detail"]) for v in flagged["violations"]] == [
            ("evidence", "-0x1p9999 was stored as 0x7c00; nearest-even gives 0xfc00")]


    def test_a_pack_vector_with_an_overflowing_input_is_judged_on_its_bits(self):
        tmp_path = self.tmp()
        # changed() copies the pack once per tmp root, so the second judgement gets its own
        def bits(bits_value):
            return lambda inv: inv["vectors"].__setitem__(0, {"input": "0x1p1024", "bits": bits_value})
        held = spec_check.check(changed(tmp_path / "held", "numerics.json", "RND-F16-NEAREST-EVEN", bits("0x7c00")))
        assert held["violations"] == [] and held["invariants"] == len(CASES)
        flagged = spec_check.check(changed(tmp_path / "flagged", "numerics.json", "RND-F16-NEAREST-EVEN", bits("0x3c00")))
        assert [(v["kind"], v["detail"]) for v in flagged["violations"]] == [
            ("pack", "vectors[0]: 0x1p1024 is stored as 0x7c00, not 0x3c00")]


    def test_an_offset_listed_twice_is_forbidden_for_the_ops_of_both_entries(self):
        tmp_path = self.tmp()
        def split(inv):
            inv["offsets"] = [{"offset": "0x1010000", "ops": ["read"]}, {"offset": "0x1010000", "ops": ["write"]}]

        folder = changed(tmp_path, "ane-safety.json", "ANE-FORBIDDEN-ACCESS", split)
        for op in ("read", "write"):
            report = judged(tmp_path, {"invariant": "ANE-FORBIDDEN-ACCESS", "accesses": [{"offset": "0x1010000", "op": op}]},
                            specs=folder)
            assert [v["detail"] for v in report["violations"]] == [f"accesses[0]: a {op} of engine + 0x1010000"]


    def test_a_decimal_text_number_with_a_leading_zero_is_read(self):
        tmp_path = self.tmp()
        # int("010", 0) raised: base 0 takes Python's literal syntax, where a decimal
        # may not start with 0 — though the number text the spec accepts allows it.
        assert spec_check._address("010") == 10
        assert spec_check._address("007") == 7
        assert spec_check._address("0x010") == 16
        report = judged(tmp_path, {"invariant": "ANE-ENGINE-READ-GATE", "words": ["010"] + [ON] * 7})
        assert [v["detail"] for v in report["violations"]] == ["words[0] (010): the field is 0x0, not 0xf"]


    def test_a_leading_zero_decimal_offset_is_in_the_pack_and_judged(self):
        tmp_path = self.tmp()
        def dec(inv):
            inv["offsets"][0]["offset"] = "010"

        folder = changed(tmp_path, "ane-safety.json", "ANE-FORBIDDEN-ACCESS", dec)
        assert spec_check.check(folder)["invariants"] == len(CASES)  # the offset reads as the decimal 10
        report = judged(tmp_path, {"invariant": "ANE-FORBIDDEN-ACCESS",
                                   "accesses": [{"offset": 10, "op": "read"}]}, specs=folder)
        assert [v["detail"] for v in report["violations"]] == ["accesses[0]: a read of engine + 0xa"]


    def test_the_count_of_a_pack_is_of_the_invariants_that_were_accepted(self):
        tmp_path = self.tmp()
        report = spec_check.check(changed(tmp_path, "gpu-registers.json", "GPU-OCC-APPLE", lambda inv: inv.pop("reason")))
        assert [(pack["pack"], pack["invariants"]) for pack in report["packs"]] == [
            ("ane-hardware", 40), ("ane-safety", 9), ("gpu-registers", 8), ("numerics", 8), ("proof-coding", 1)]
        assert report["invariants"] == len(CASES) - 1
        assert f"{len(CASES) - 1} valid invariants" in spec_check.describe(report)
        assert "gpu-registers (8)" in spec_check.describe(report)


    def test_evidence_for_an_invariant_that_is_wrong_is_not_judged(self):
        tmp_path = self.tmp()
        folder = changed(tmp_path, "numerics.json", "NUM-ULP-ACCURACY", _set("max_upl", 9))
        report = judged(tmp_path, {"invariant": "NUM-ULP-ACCURACY", **CASES["NUM-ULP-ACCURACY"][0]}, specs=folder)
        assert [v["kind"] for v in report["violations"]] == ["pack", "unjudged"]


    def test_a_file_that_is_no_spec_file_is_a_violation(self):
        for text, words in [
            ("[]", "expected an object with schema coreglass/spec-pack/v1"),
            ('{"schema": "coreglass/spec-pack/v2", "pack": "x", "invariants": []}', "expected an object with schema"),
            ('{"schema": "coreglass/spec-pack/v1", "pack": "x", "invariants": []}', "a list of invariants, not empty"),
            ('{"schema": "coreglass/spec-pack/v1", "invariants": [{}]}', "expected a pack name"),
        ]:
            with self.subTest(text=text, words=words):
                tmp_path = self.tmp()
                folder = tmp_path / "specs"
                shutil.copytree(SPECS, folder)
                (folder / "extra.json").write_text(text)
                report = spec_check.check(folder)
                assert [(v["kind"], v["where"]) for v in report["violations"]] == [("pack", "extra.json")]
                assert words in report["violations"][0]["detail"]
                assert report["invariants"] == len(CASES)


    def test_a_folder_that_cannot_be_read_is_an_error_and_no_report(self):
        for make, words in [
            (lambda folder: None, "no such folder of spec files"),
            (lambda folder: folder.mkdir(), "no spec files"),
            (lambda folder: (folder.mkdir(), (folder / "a.json").write_text("{"))[0], "is not JSON"),
            (lambda folder: (folder.mkdir(), (folder / "a.json").write_bytes(b"\xff\xfe"))[0], "cannot read this spec file"),
        ]:
            with self.subTest(make=make, words=words):
                tmp_path = self.tmp()
                make(tmp_path / "specs")
                with self.assertRaisesRegex(ValueError, words):
                    spec_check.check(tmp_path / "specs")


    def test_evidence_that_judges_nothing_is_an_error_and_no_pass(self):
        for text, words in [
            ("{", "is not JSON"),
            ("[]", "expected an object with schema coreglass/spec-evidence/v1"),
            ('{"schema": "coreglass/spec-evidence/v1"}', "a list of observations"),
            ('{"schema": "coreglass/spec-evidence/v1", "observations": []}', "no observations, so nothing was judged"),
            ('{"schema": "coreglass/spec-pack/v1", "observations": [1]}', "expected an object with schema"),
        ]:
            with self.subTest(text=text, words=words):
                tmp_path = self.tmp()
                path = tmp_path / "evidence.json"
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, words):
                    spec_check.check(SPECS, path)
                with self.assertRaisesRegex(ValueError, "cannot read this evidence file"):
                    spec_check.check(SPECS, tmp_path / "absent.json")


    def test_the_pack_is_not_changed_by_a_check(self):
        tmp_path = self.tmp()
        before = {path: path.read_bytes() for path in SPECS.rglob("*") if path.is_file()}
        invariants, _, _ = spec_check.load_pack(SPECS)
        snapshot = copy.deepcopy(invariants)
        judged(tmp_path, *({"invariant": ident, **case[1]} for ident, case in CASES.items()))
        assert spec_check.load_pack(SPECS)[0] == snapshot
        assert {path: path.read_bytes() for path in SPECS.rglob("*") if path.is_file()} == before


    # --- the command ------------------------------------------------------------------------------------------------------

    def test_the_command_passes_on_the_shipped_pack(self):
        code, out = run()
        assert code == 0
        assert out.out.splitlines()[0].startswith(f"check-specs: {len(CASES)} valid invariants in ")
        assert out.out.splitlines()[-1] == "  ok"
        code, out = run("--json")
        assert code == 0
        assert json.loads(out.out) == spec_check.check(SPECS)


    def test_the_command_exits_1_with_the_violations_as_json(self):
        tmp_path = self.tmp()
        path = evidence(tmp_path, {"invariant": "GPU-OCC-NVIDIA", **CASES["GPU-OCC-NVIDIA"][1]},
                        {"invariant": "ANE-ENGINE-READ-GATE", **CASES["ANE-ENGINE-READ-GATE"][0]})
        code, out = run(path, "--specs", SPECS, "--json")
        report = json.loads(out.out)
        assert code == 1 and report["ok"] is False and report["evidence"] == str(path)
        assert report["violations"] == [{"kind": "evidence", "invariant": "GPU-OCC-NVIDIA", "where": "observations[0]",
                                         "detail": "48 registers leave 42 of 48 resident; up to 40 leave all"}]
        code, out = run(path)
        assert code == 1
        assert out.out.splitlines()[1:] == [
            f"  {path}: 1 of 2 observations hold",
            "  [evidence] GPU-OCC-NVIDIA (observations[0]): 48 registers leave 42 of 48 resident; up to 40 leave all",
            "  1 violation"]


    def test_the_command_exits_1_on_a_pack_that_drifts_from_the_code(self):
        tmp_path = self.tmp()
        folder = changed(tmp_path, "numerics.json", "NUM-KL-TOP-K", lambda inv: inv["metrics"]["top_k"].update(min=10, max=10))
        code, out = run("--specs", folder, "--json")
        assert code == 1
        assert [v["kind"] for v in json.loads(out.out)["violations"]] == ["drift"]


    def test_the_command_exits_2_on_what_it_cannot_read(self):
        tmp_path = self.tmp()
        code, out = run("--specs", tmp_path / "absent")
        assert code == 2 and "no such folder of spec files" in out.err and out.out == ""
        code, out = run(tmp_path / "absent.json", "--json")
        assert code == 2 and "cannot read this evidence file" in out.err and out.out == ""


    def test_the_command_has_its_place_in_the_app_and_the_reference(self):
        placed = [c["command"] for group in app_tools.catalog(build_parser()) for c in group["commands"]]
        assert placed.count("check-specs") == 1
        assert "### `check-specs`" in (ROOT / "docs" / "CLI.md").read_text(encoding="utf-8")


    def test_ci_controls_cover_numerics_ane_ceilings_and_every_safety_bound(self):
        path = SPECS / "evidence" / "ci.json"
        code, out = run(path, "--json")
        assert code == 0
        checked = {obs["invariant"] for obs in json.loads(out.out)["observations"]}
        expected = {key for key, inv in spec_check.load_pack(SPECS)[0].items()
                    if key.startswith("NUM-") or inv["file"] == "ane-safety.json"}
        expected |= {"ANE-SPILL-CEILING", "ANE-OCCUPANCY-CEILING"}
        assert checked == expected


    def test_ci_requires_measured_numerics_for_this_kernel_revision(self):
        source = self.tmp() / "add.cu"
        source.write_text("kernel v1")
        receipt = Path(str(source) + ci.SIDECAR)
        with self.assertRaisesRegex(ValueError, "unverified kernel numerics"):
            ci.check([source], set())
        rows = [{"invariant": key, **CASES[key][0]} for key in sorted(ci.NUMERICS)]
        doc = {"schema": spec_check.EVIDENCE_SCHEMA, "prov": "measured", "observations": rows,
               "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        files = [source, receipt]
        receipt.write_text(json.dumps(doc))
        ci.check(files, set())
        for changes, error in [
            ({"prov": "demo"}, "need measured"),
            ({"observations": rows[:1]}, "missing NUM-ULP-ACCURACY"),
            ({"observations": [rows[0], dict(rows[1], **CASES["NUM-ULP-ACCURACY"][1])]}, "2 ULP apart"),
        ]:
            receipt.write_text(json.dumps(doc | changes))
            with self.assertRaisesRegex(ValueError, error):
                ci.check(files, set())
        receipt.write_text(json.dumps(doc))
        source.write_text("kernel v2")
        with self.assertRaisesRegex(ValueError, "source_sha256"):
            ci.check(files, set())


    def test_ci_only_exempts_unchanged_unverified_hawkeye_examples(self):
        with contextlib.chdir(self.tmp()):
            source = ci.MATRIX / "chip/strategy/naive.cpp"
            source.parent.mkdir(parents=True)
            source.write_text("example")
            ci.check([source], set())
            with self.assertRaisesRegex(ValueError, "unverified kernel numerics"):
                ci.check([source], {source})
            receipt = Path(str(source) + ci.SIDECAR)
            receipt.write_bytes((SPECS / "evidence" / "ci.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "need measured evidence"):
                ci.check([source, receipt], set())
            config = source.with_name("config.json")
            cell = {"verification": "run-verified", "naive": {"file": source.name},
                    "optimized": {"file": "optimized.cpp"}}
            config.write_text(json.dumps(cell))
            assert set(ci.verified_sources(config, cell)) == {source, source.with_name("optimized.cpp")}
            with self.assertRaisesRegex(ValueError, "unverified kernel numerics"):
                ci.check([source, config], set())
            for bad, error in [([], "Hawkeye cell"), (cell | {"naive": {}}, "naive.file"),
                               (cell | {"optimized": None}, "optimized.file")]:
                config.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, error):
                    ci.check([source, config], set())


    def test_ci_rejects_unsafe_evidence_even_outside_the_controls(self):
        with contextlib.chdir(self.tmp()):
            folder = Path("specs/evidence")
            folder.mkdir(parents=True)
            path = folder / "bad.json"
            path.write_text("{")
            with self.assertRaisesRegex(ValueError, "bad.json"):
                ci.check([path], set())
            for key, inv in spec_check.load_pack(SPECS)[0].items():
                if inv["file"] == "ane-safety.json" or key in {"ANE-SPILL-CEILING", "ANE-OCCUPANCY-CEILING"}:
                    with self.subTest(invariant=key), self.assertRaisesRegex(ValueError, rf"\[evidence\] {key}"):
                        ci.check([evidence(Path("."), {"invariant": key, **CASES[key][1]})], set())


    def test_ci_checks_the_spec_v1_bundle_before_the_test_suite(self):
        """The required Python-tests job fails on a spec violation before it reaches pytest."""
        workflow = (ROOT / ".github" / "workflows" / "python-tests.yml").read_text(encoding="utf-8")
        bundle = "run: python3 -m coreglass check-specs --specs specs specs/evidence/ci.json"
        evidence = "run: python3 -m tools.ci.check_spec_evidence"
        assert workflow.index(bundle) < workflow.index(evidence) < workflow.index("- name: whole tests/ suite")


if __name__ == "__main__":
    unittest.main()
