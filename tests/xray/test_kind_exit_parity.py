"""G12: each receipt kind that `coreglass xray` reads ends with the same exit code in the app as in a shell.

One case for each kind: a valid receipt, which ends with 0, and the same receipt with one thing broken, which both sides
refuse with 1 or 2. Each receipt runs from the form of the app (POST /api/tools/run) and as its own process, and the text and
the error must be the same too. tests/test_xray_kind_parity_gate.py reads the kinds from the dispatch code and fails for one
that has no case here. The other suites of this folder go deeper into single kinds.
"""
import functools
import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import NamedTuple

import test_app_cli_runs as app_runs
import test_gui_parity as gui

from coreglass import xray, xray_parse
from coreglass.__main__ import build_parser

VALID, MALFORMED = "valid", "malformed"
# how a refused receipt ends: (exit code, part of the error)
FAILED = (2, "parser failed: ")
UNREAD = (2, "unrecognized receipt format")
NO_ROWS = (1, "not a parseable xray receipt: ")


def fields(**wrong):
    """The JSON receipt with a value of the wrong type in these fields. The dispatch still gives it to the same reader."""
    return lambda body: json.dumps({**json.loads(body), **wrong}).encode()


def torn(body):
    """The first half of the file. For a reader that takes a wrong field as one that was not captured."""
    return body[:len(body) // 2]


def no_numbers(body):
    """Each digit is an x, so the words of the format are there and no number is."""
    return re.sub(rb"\d", b"x", body)


def until(mark):
    """The file up to `mark`: its head without what it counts."""
    return lambda body: body[:body.index(mark)]


class Case(NamedTuple):
    file: str  # in tests/fixtures/xray or tests/fixtures/receipts
    broken: object  # the bytes of the valid receipt -> those of the malformed one
    end: tuple


CASES = (
    # JSON that _detect_json names
    Case("anep-package.json", fields(programs=3, iovaLayout=3), NO_ROWS),
    Case("ane-package-v2.json", fields(intermediates=3), FAILED),
    Case("apple-layers.json", fields(device=3), FAILED),
    Case("attunekv.json", fields(message_positions=3), FAILED),
    Case("bw.json", fields(dma_probe=None, gemv_probe=None, overlap=None), NO_ROWS),
    Case("check.json", torn, UNREAD),
    Case("coda-dma.json", torn, UNREAD),
    Case("coda-smcopy.json", torn, UNREAD),
    Case("cp-kv.json", fields(windows=3), FAILED),
    Case("cpu-xray.json", fields(memory_probe=None, static_discovery=None), NO_ROWS),
    Case("cuda-analyze.json", fields(kernels=3), FAILED),
    Case("cuda-dev-check.json", fields(resources=3), FAILED),
    Case("cuda-dossier.json", fields(gate=3), FAILED),
    Case("cuda-profile.json", fields(timeline=3), FAILED),
    Case("cuda-safe-kernel.json", fields(gates=3), FAILED),
    Case("cuda-tile-ir.json", fields(target_archs=3), FAILED),
    Case("cuda-trace.json", fields(host_gap_pct="broken", hotspots="broken"), NO_ROWS),
    Case("cuda-verify-sync.json", fields(matched_templates=3), FAILED),
    Case("cuda-wall.json", fields(external_wall_ms=None, child_internal_wall_ms=None), NO_ROWS),
    Case("cuda-world.json", fields(attempts=3), NO_ROWS),
    Case("cuverflo-scan.json", fields(targets=3), FAILED),
    Case("dally-tax.json", fields(dally=3), NO_ROWS),
    Case("diff-receipt.json", torn, UNREAD),
    Case("encoder-islands.json", fields(model=3), FAILED),
    Case("exl3-kslab-bench.json", fields(rows=3), FAILED),
    Case("gate-report.json", fields(checks=3), FAILED),
    Case("hwxc-benchmark.json", fields(host=3), FAILED),
    Case("hwxc-plan.json", fields(deviceCalls=3, programs=3), NO_ROWS),
    Case("iso-claim.json", torn, UNREAD),
    Case("kernel-roofline.json", fields(backend=3), FAILED),
    Case("litertlm.json", fields(version=3), FAILED),
    Case("llmprobe.json", fields(per_block_metrics=3), FAILED),
    Case("locate-error.json", fields(tensor_index=3), FAILED),
    Case("looped-moe.json", fields(model=3), FAILED),
    Case("m5-nax-profiles.json", torn, UNREAD),
    Case("mem-trace.json", fields(peak_bytes_per_s=None), FAILED),
    Case("metal-analyze.json", fields(cost_estimate=3), FAILED),
    Case("metal-counters-gpudebug.json", torn, UNREAD),
    Case("metal-dispatch-profile.json", torn, UNREAD),
    Case("metal-nax.json", fields(ok=3), UNREAD),
    Case("model-roofline.json", fields(profile=3), FAILED),
    Case("odr-elfmap.json", fields(objects=3), FAILED),
    Case("omarchy-census.json", fields(steady=3), FAILED),
    Case("optimizer-facts.json", torn, UNREAD),
    Case("physical-bounds.json", fields(collectives=3), FAILED),
    Case("pick-cache.json", fields(by_sm={}), NO_ROWS),
    Case("pick.json", fields(comparisons=3), FAILED),
    Case("ptx-gate-report.json", fields(findings=3), FAILED),
    Case("quant-manifest.json", torn, UNREAD),
    Case("rank-trace.json", fields(cluster=3), FAILED),
    Case("roofline.json", fields(profile=3), FAILED),
    Case("sandwich-norm-bench.json", torn, UNREAD),
    Case("shader-profile-ab.json", fields(baseline=3), FAILED),
    Case("shader-profile.json", fields(limitations=3), FAILED),
    Case("spill-cliff.json", fields(kernels=3), FAILED),
    Case("split-crossover.json", fields(ane=3), FAILED),
    Case("splitk-trace.json", torn, UNREAD),
    Case("stream-xray.json", fields(critical_path=3), FAILED),
    Case("torch-compile-report.json", fields(code_objects=3), FAILED),
    Case("twincore-parity.json", fields(pairs=3), FAILED),
    Case("vk-bottleneck.json", fields(axes=3, bottlenecks=3, findings=3), NO_ROWS),
    Case("vk-decode-xray.json", fields(arms=3), FAILED),
    Case("vulkan-compile.json", torn, UNREAD),
    Case("vulkan-decode-compare.json", torn, UNREAD),
    Case("vulkan-trace.json", torn, UNREAD),
    # text, JSON lines and the JSON that is known by its shape
    Case("agx-counters.txt", no_numbers, UNREAD),
    Case("ane-raw.txt", no_numbers, UNREAD),
    Case("ane-run.log", no_numbers, UNREAD),
    Case("ane-timeline-clock.txt", no_numbers, UNREAD),
    Case("ane_stats-clock.txt", no_numbers, UNREAD),
    Case("attune-handoff.jsonl", no_numbers, UNREAD),
    Case("call-timeline.tsv", no_numbers, UNREAD),
    Case("chrome-trace.json", torn, UNREAD),
    Case("compile.log", no_numbers, UNREAD),
    Case("coopmat.spvasm", until(b"OpFunctionEnd"), FAILED),
    Case("cpuxray-pprof.md", no_numbers, UNREAD),
    Case("cuda-ptxas.log", until(b"ptxas info    : Compiling"), UNREAD),
    Case("cuobjdump-resource.txt", until(b"  LOCAL"), UNREAD),
    Case("decode-ab.log", no_numbers, UNREAD),
    Case("engine-counters.txt", no_numbers, UNREAD),
    Case("gpu-profile.ndjson", no_numbers, UNREAD),
    Case("hk-anatomy.log", no_numbers, UNREAD),
    Case("metal-air.ll", torn, UNREAD),
    Case("ncu-rtx5070-naive.csv", no_numbers, UNREAD),
    Case("ncu-source-hgt.csv", no_numbers, UNREAD),
    Case("onedisp-trace.log", until(b"DISP refuse="), UNREAD),  # a whole SDPA-ONEDISP line that is wrong is only named
    Case("optbench-apple-eval.jsonl", no_numbers, UNREAD),
    Case("perf-stat.jsonl", no_numbers, UNREAD),
    Case("pipeline-stats-fossilize.csv", until(b"\n"), NO_ROWS),
    Case("reduce.spvasm", until(b"OpFunctionEnd"), UNREAD),
    Case("serving-waves.jsonl", no_numbers, UNREAD),
    Case("shaderdb-agx.log", no_numbers, UNREAD),
    Case("sme2-cme.csv", until(b"\nmem,"), UNREAD),
    Case("vulkan-timings.log", no_numbers, UNREAD),
)


def dispatched(body):
    """The name that the JSON dispatch gives a receipt, or None: other text, and JSON that it does not name."""
    try:
        doc = json.loads(body)
    except ValueError:
        return None
    return xray_parse._detect_json(doc) if isinstance(doc, dict) else None


def path_of(case):
    path, = (path for path in gui.receipt_files() if path.name == case.file)
    return path


@functools.cache
def names(case):
    """The kinds that the valid receipt of a case is one of: that of its record, and its name in the JSON dispatch."""
    path = path_of(case)
    return frozenset({xray.parse(path)["kind"], dispatched(path.read_bytes())} - {None})


@functools.cache
def ends():
    """{(file, shape): (how it ended in the app, how it ended in the shell)}. The gate reads the same runs."""
    found, parser = {}, build_parser()
    with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
        for case in CASES:
            valid = path_of(case).read_bytes()
            for shape, body in ((VALID, valid), (MALFORMED, case.broken(valid))):
                found[case.file, shape] = app_runs.both(app, port, parser, Path(tmp), {case.file: body}, "xray",
                                                        {"paths": [case.file]})
    return found


class KindExitParity(unittest.TestCase):
    proved = None  # the gate sets a list here: (kind, shape) of each check that ran to its end

    def test_a_valid_receipt_of_each_kind_ends_with_0_on_both_sides(self):
        for case in CASES:
            with self.subTest(receipt=case.file):
                self.check(case, VALID, 0, "")

    def test_a_malformed_receipt_of_each_kind_is_refused_alike_on_both_sides(self):
        for case in CASES:
            with self.subTest(receipt=case.file):
                self.check(case, MALFORMED, *case.end)

    def check(self, case, shape, code, reason):
        in_app, in_shell = ends()[case.file, shape]
        self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
        self.assertEqual(in_app, in_shell)
        self.assertIn(reason, in_shell[2])
        if self.proved is not None:
            self.proved += [(kind, shape) for kind in names(case)]

    def test_each_malformed_receipt_is_still_one_of_its_kind(self):
        for case in CASES:
            with self.subTest(receipt=case.file):
                valid = path_of(case).read_bytes()
                broken = case.broken(valid)
                self.assertNotIn(broken, (valid, b""))
                if dispatched(valid) and case.broken is not torn:  # a torn file is no JSON, and no reader gets it
                    self.assertEqual(dispatched(broken), dispatched(valid))


if __name__ == "__main__":
    unittest.main()
