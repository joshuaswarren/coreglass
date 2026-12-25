"""WB #350: negative-control CI gate - prove the checkers can still fail.

A checker that can no longer fail is decoration. Every gate here ships as a
CONTROL PAIR: a clean witness that must pass, and the same witness with one
injected fault that must be refused, with the refusal naming the fault. The
spec_check pair drives the real CLI (exit codes through main()), so a
refactor that quietly makes a checker vacuous fails this file before it can
merge. Broken witnesses are deliberately artificial - that is the point of a
negative control.

Offline: no GPU, no network. `python3 -m unittest tests.test_negative_controls`
"""
import contextlib
import copy
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from coreglass import bench_gates, spec_check
from coreglass.__main__ import main

SPECS = ROOT / "specs"
PROSE = (
    "The cache line sits on the boundary between the kernel launch and the memcpy. "
    "Each pass streams a different weight buffer, so the residency question is real."
)

VALID_BITS = {"invariant": "RND-F16-NEAREST-EVEN", "input": "0x1.006p+0", "bits": "0x3c02"}
BROKEN_BITS = {"invariant": "RND-F16-NEAREST-EVEN", "input": "0x1.006p+0", "bits": "0x3c01"}


def evidence(tmp_path, *observations):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps({"schema": spec_check.EVIDENCE_SCHEMA, "observations": list(observations)}))
    return path


def run(*argv):
    """The exit code of `check-specs` and what it printed, as `.out` and `.err`."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            main(["check-specs", *map(str, argv)])
        except SystemExit as exit_:
            return exit_.code, types.SimpleNamespace(out=out.getvalue(), err=err.getvalue())
    raise AssertionError("check-specs returned and did not exit")


# (gate, clean witness, broken witness, a substring the refusal must name).
# Witness shapes follow each gate's contract; the broken witness injects
# exactly one fault into the clean one.
GATE_CONTROLS = [
    (bench_gates.degeneration_gate,
     [PROSE],
     ["hold the line " * 12],
     "unique token ratio"),
    (bench_gates.cuobjdump_local_zero_gate,
     "LOCAL : 0\nLOCAL : 0\n",
     "LOCAL : 0\nLOCAL : 8\n",
     "LOCAL != 0"),
    (bench_gates.slc_rotation_gate,
     {"weight_buffer_rotation": {"buffers": 8, "weight_bytes": 256 * 1024 * 1024,
                                 "slc_bytes": 64 * 1024 * 1024}},
     {"weight_buffer_rotation": {"buffers": 2, "weight_bytes": 256 * 1024 * 1024,
                                 "slc_bytes": 64 * 1024 * 1024}},
     "too shallow"),
]


class NegativeControlsTest(unittest.TestCase):
    def tmp(self):
        """A new empty folder that goes when the test is over."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    # --- spec_check, through the real CLI (exit codes are the contract) -------

    def test_spec_check_passes_its_clean_witness(self):
        tmp_path = self.tmp()
        path = evidence(tmp_path, VALID_BITS)
        code, out = run(path, "--specs", SPECS, "--json")
        assert code == 0 and json.loads(out.out)["ok"] is True


    def test_spec_check_refuses_the_broken_witness_and_names_the_fault(self):
        tmp_path = self.tmp()
        path = evidence(tmp_path, BROKEN_BITS)
        code, out = run(path, "--specs", SPECS, "--json")
        report = json.loads(out.out)
        assert code == 1 and report["ok"] is False
        assert report["violations"][0]["detail"] == \
            "0x1.006p+0 was stored as 0x3c01; nearest-even gives 0x3c02"


    def test_the_pair_differs_only_by_the_injected_fault(self):
        """The negative-control property: clean and broken are the same witness
        with exactly one field flipped, so the exit-code flip is caused by the
        injected fault and not by a different fixture."""
        assert VALID_BITS["invariant"] == BROKEN_BITS["invariant"]
        assert VALID_BITS["input"] == BROKEN_BITS["input"]
        assert copy.deepcopy(VALID_BITS) | {"bits": BROKEN_BITS["bits"]} == BROKEN_BITS


    # --- bench_gates: one control pair per gate --------------------------------



    def test_gate_controls(self):
        for gate, clean, broken, fault in GATE_CONTROLS:
            with self.subTest(gate.__name__):
                ok, reasons = gate(clean)
                assert ok is True and reasons == [], f"the CLEAN control failed: {reasons}"
                ok, reasons = gate(broken)
                assert ok is False, f"the BROKEN control passed - {gate.__name__} went vacuous"
                assert any(fault in r for r in reasons), reasons


    def test_context_integrity_gate_controls(self):
        """A three-tuple gate (ok, reasons, normalized); unknown stays unknown,
        so the clean control is the empty fields map and the fault is a real
        injected-headroom measurement."""
        ok, reasons, normalized = bench_gates.context_integrity_gate({})
        assert ok is True and reasons == [] and normalized["remaining_tokens_injected"] is None
        ok, reasons, normalized = bench_gates.context_integrity_gate(
            {"remaining_tokens_injected": 512})
        assert ok is False
        assert any("remaining_tokens_injected=512" in r for r in reasons)
        assert normalized["remaining_tokens_injected"] == 512


    def test_cuda_static_checks_controls(self):
        """The Workbook #248 static checks: the clean kernel raises no flags; the
        broken one injects a spill and an SM120 tcgen05 mismatch and both name it."""
        clean = {"spill_stores": 0, "spill_loads": 0, "local_mem_bytes": 0, "sass_instrs": 1000}
        assert bench_gates.cuda_static_checks("fa", clean, arch="sm_120", tcgen05_ops=0) == []
        broken = dict(clean, spill_stores=8, tcgen05_ops=4)
        flags = bench_gates.cuda_static_checks("fa", broken, arch="sm_120", tcgen05_ops=4)
        assert any("spill" in f for f in flags) and any("tcgen05" in f for f in flags)
        over = bench_gates.cuda_static_checks(
            "fa", dict(clean, sass_instrs=1000 * 1024 * 1024 // 16), arch="sm_120")
        assert any("past the 128 KiB L1 I-cache" in f for f in over)


if __name__ == "__main__":
    unittest.main()
