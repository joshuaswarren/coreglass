import unittest

from coreglass import bench_gates


class BenchGates(unittest.TestCase):
    def test_dally_tax_per_layer(self):
        self.assertEqual(
            bench_gates.dally_tax_bytes_per_layer(hidden_size=4096, batch=1, seq_len=128, bytes_per_activation=2),
            2 * 1 * 128 * 4096 * 2,
        )
        self.assertEqual(
            bench_gates.dally_tax_total_bytes(n_layers=32, hidden_size=4096, seq_len=1),
            32 * bench_gates.dally_tax_bytes_per_layer(hidden_size=4096, seq_len=1),
        )

    def test_degeneration_catches_whitespace_spam(self):
        text = " " * 80 + "ok"
        ok, reasons = bench_gates.degeneration_gate([text])
        self.assertFalse(ok)
        self.assertTrue(any("whitespace" in r for r in reasons))

    def test_degeneration_catches_repetition(self):
        text = "foo " * 40
        ok, reasons = bench_gates.degeneration_gate([text])
        self.assertFalse(ok)

    def test_degeneration_allows_normal_prose(self):
        text = (
            "The cache line sits on the boundary between the kernel launch and the memcpy. "
            "We keep the batch at one for decode-shaped measurements."
        )
        ok, _ = bench_gates.degeneration_gate([text])
        self.assertTrue(ok)

    def test_degeneration_fails_closed_with_no_samples(self):
        ok, reasons = bench_gates.degeneration_gate([])
        self.assertFalse(ok)
        self.assertTrue(any("no output long enough" in r for r in reasons))

    def test_degeneration_fails_closed_when_nothing_reaches_min_chars(self):
        for texts in ([" " * 20], ["", "tiny"], ["short sample"]):
            ok, reasons = bench_gates.degeneration_gate(texts)
            self.assertFalse(ok)
            self.assertTrue(any("no output long enough" in r for r in reasons))

    def test_degeneration_min_chars_boundary(self):
        just_long_enough = "the quick brown fox jumps over l"  # exactly 32 chars
        self.assertEqual(len(just_long_enough), 32)
        ok, _ = bench_gates.degeneration_gate([just_long_enough])
        self.assertTrue(ok)
        ok, reasons = bench_gates.degeneration_gate([just_long_enough[:-1]])
        self.assertFalse(ok)
        self.assertTrue(any("no output long enough" in r for r in reasons))

    def test_degeneration_skips_short_sample_when_another_is_checkable(self):
        good = (
            "The cache line sits on the boundary between the kernel launch and the memcpy. "
            "We keep the batch at one for decode-shaped measurements."
        )
        ok, _ = bench_gates.degeneration_gate(["short", good])
        self.assertTrue(ok)

    def test_degeneration_respects_custom_min_chars(self):
        ok, _ = bench_gates.degeneration_gate(["one two three"], min_chars=8)
        self.assertTrue(ok)
        ok, reasons = bench_gates.degeneration_gate(["hi"], min_chars=8)
        self.assertFalse(ok)
        self.assertTrue(any("no output long enough" in r for r in reasons))

    def test_cuobjdump_local_zero_gate(self):
        clean = "Function properties for kernel\n    LOCAL:0\n    SHARED:0\n"
        dirty = clean + "Function properties for other\n    LOCAL:8\n"
        self.assertTrue(bench_gates.cuobjdump_local_zero_gate(clean)[0])
        self.assertFalse(bench_gates.cuobjdump_local_zero_gate(dirty)[0])
    def test_context_integrity_clean_receipt(self):
        fields = {"context_limit": 131072, "compaction_enabled": False,
                  "remaining_tokens_injected": 0, "ooc_before_submit_rate": 0.0}
        ok, reasons, norm = bench_gates.context_integrity_gate(fields)
        self.assertTrue(ok)
        self.assertEqual(reasons, [])
        self.assertEqual(norm["context_limit"], 131072)

    def test_context_integrity_flags_compaction(self):
        ok, reasons, _ = bench_gates.context_integrity_gate(
            {"context_limit": 131072, "compaction_enabled": True,
             "remaining_tokens_injected": 0, "ooc_before_submit_rate": 0.0})
        self.assertFalse(ok)
        self.assertTrue(any("compaction" in r for r in reasons))

    def test_context_integrity_flags_injected_tokens(self):
        ok, reasons, _ = bench_gates.context_integrity_gate(
            {"context_limit": 131072, "compaction_enabled": False,
             "remaining_tokens_injected": 512, "ooc_before_submit_rate": 0.0})
        self.assertFalse(ok)
        self.assertTrue(any("remaining_tokens_injected" in r for r in reasons))

    def test_context_integrity_flags_ooc_before_submit(self):
        ok, reasons, _ = bench_gates.context_integrity_gate(
            {"context_limit": 131072, "compaction_enabled": False,
             "remaining_tokens_injected": 0, "ooc_before_submit_rate": 0.25})
        self.assertFalse(ok)
        self.assertTrue(any("out-of-context" in r for r in reasons))

    def test_context_integrity_rejects_impossible_rate_and_limit(self):
        ok, reasons, _ = bench_gates.context_integrity_gate(
            {"context_limit": 1000, "compaction_enabled": False,
             "remaining_tokens_injected": 0, "ooc_before_submit_rate": 1.5})
        self.assertFalse(ok)
        self.assertTrue(any("rate" in r for r in reasons))
        ok, reasons, _ = bench_gates.context_integrity_gate(
            {"context_limit": 0, "compaction_enabled": False,
             "remaining_tokens_injected": 0, "ooc_before_submit_rate": 0.0})
        self.assertFalse(ok)
        self.assertTrue(any("context_limit" in r for r in reasons))

    def test_context_integrity_unknown_stays_unknown(self):
        ok, reasons, norm = bench_gates.context_integrity_gate({})
        self.assertTrue(ok)
        self.assertEqual(reasons, [])
        self.assertIsNone(norm["context_limit"])
        self.assertIsNone(norm["compaction_enabled"])


class SlcRotation(unittest.TestCase):
    """Workbook #359 (DeeStiz/quench): an 8-weight-buffer rotation keeps a
    repeated-pass weight benchmark off the SLC — hot passes otherwise measure
    cache bandwidth and report a tok/s the cold path never delivers."""

    MIB = 1024 * 1024

    def test_plan_math_and_slc_comparison(self):
        plan = bench_gates.slc_rotation_plan(12 * self.MIB, slc_bytes=32 * self.MIB)
        self.assertEqual(plan["buffers"], 8)
        self.assertEqual(plan["total_bytes"], 96 * self.MIB)
        self.assertTrue(plan["exceeds_slc"])
        self.assertTrue(plan["defeats_slc"])
        self.assertEqual(plan["prov"], "modeled")

    def test_plan_with_unknown_slc_stays_honest(self):
        plan = bench_gates.slc_rotation_plan(4 * self.MIB)
        self.assertIsNone(plan["exceeds_slc"])
        # deep rotation, unknown SLC: still a rotation, just not proven to exceed it
        self.assertTrue(plan["defeats_slc"])

    def test_plan_too_shallow_to_defeat(self):
        plan = bench_gates.slc_rotation_plan(1 * self.MIB, buffers=4)
        self.assertFalse(plan["defeats_slc"])
        plan = bench_gates.slc_rotation_plan(1 * self.MIB, buffers=8, slc_bytes=16 * self.MIB)
        self.assertFalse(plan["exceeds_slc"])
        self.assertFalse(plan["defeats_slc"])

    def test_plan_rejects_garbage(self):
        for kwargs in ({"weight_bytes": 0}, {"weight_bytes": -1}, {"weight_bytes": True},
                       {"weight_bytes": float("nan")}, {"weight_bytes": float("inf")},
                       {"weight_bytes": float("-inf")},
                       {"weight_bytes": 1024, "buffers": 1}, {"weight_bytes": 1024, "buffers": True},
                       {"weight_bytes": 1024, "slc_bytes": 0},
                       {"weight_bytes": 1024, "slc_bytes": float("nan")},
                       {"weight_bytes": 1024, "slc_bytes": float("inf")},
                       {"weight_bytes": 10 ** 400},
                       {"weight_bytes": 1024, "slc_bytes": 10 ** 400}):
            with self.assertRaises(ValueError):
                bench_gates.slc_rotation_plan(**kwargs)

    def test_a_huge_json_integer_refuses_by_name_not_overflowerror(self):
        # json.loads admits arbitrary-precision integers, and math.isfinite
        # raises OverflowError (not False) on one too large for a float: a
        # 10**400 weight_bytes crashed the plan and the gate with a traceback
        # instead of the named refusal the module contracts to give.
        with self.assertRaises(ValueError):
            bench_gates.slc_rotation_plan(10 ** 400)
        ok, reasons = bench_gates.slc_rotation_gate({"weight_buffer_rotation": {
            "buffers": 8, "weight_bytes": 10 ** 400, "slc_bytes": 32 * self.MIB}})
        self.assertFalse(ok)
        self.assertTrue(any("positive finite number" in r for r in reasons),
                        f"huge weight_bytes: no finite-size reason in {reasons}")
        ok, reasons = bench_gates.slc_rotation_gate({"weight_buffer_rotation": {
            "buffers": 8, "weight_bytes": 12 * self.MIB, "slc_bytes": 10 ** 400}})
        self.assertFalse(ok)
        self.assertTrue(any("positive finite number" in r for r in reasons),
                        f"huge slc_bytes: no finite-size reason in {reasons}")
        # the same refusal by name covers `buffers`: 10**400 buffers passed
        # isinstance(int) and the >= 8 depth check, then overflowed at
        # `buffers * weight` in both the plan and the gate
        with self.assertRaises(ValueError):
            bench_gates.slc_rotation_plan(1024.5, buffers=10 ** 400, slc_bytes=1024)
        ok, reasons = bench_gates.slc_rotation_gate({"weight_buffer_rotation": {
            "buffers": 10 ** 400, "weight_bytes": 1024.5, "slc_bytes": 1024}})
        self.assertFalse(ok)
        self.assertTrue(any("buffers" in r for r in reasons),
                        f"huge buffers: no named reason in {reasons}")

    def test_rotation_index_wraps_and_rejects_negatives(self):
        self.assertEqual([bench_gates.rotation_index(i) for i in range(10)],
                         [0, 1, 2, 3, 4, 5, 6, 7, 0, 1])
        self.assertEqual(bench_gates.rotation_index(9, buffers=3), 0)
        with self.assertRaises(ValueError):
            bench_gates.rotation_index(-1)
        with self.assertRaises(ValueError):
            bench_gates.rotation_index(0, buffers=1)

    def test_gate_fails_closed_without_a_declaration(self):
        ok, reasons = bench_gates.slc_rotation_gate({"decode_tok_s": 120.0})
        self.assertFalse(ok)
        self.assertTrue(any("no weight_buffer_rotation" in r for r in reasons))
        ok, reasons = bench_gates.slc_rotation_gate({})
        self.assertFalse(ok)

    def test_gate_accepts_a_clean_declaration(self):
        ok, reasons = bench_gates.slc_rotation_gate({"weight_buffer_rotation": {
            "buffers": 8, "weight_bytes": 12 * self.MIB, "slc_bytes": 32 * self.MIB}})
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

    def test_gate_rejects_a_shallow_rotation(self):
        ok, reasons = bench_gates.slc_rotation_gate({"weight_buffer_rotation": {
            "buffers": 2, "weight_bytes": 12 * self.MIB}})
        self.assertFalse(ok)
        self.assertTrue(any("too shallow" in r for r in reasons))

    def test_gate_rejects_a_rotation_that_fits_the_slc(self):
        ok, reasons = bench_gates.slc_rotation_gate({"weight_buffer_rotation": {
            "buffers": 8, "weight_bytes": 1 * self.MIB, "slc_bytes": 32 * self.MIB}})
        self.assertFalse(ok)
        self.assertTrue(any("still fits the declared SLC" in r for r in reasons))

    def test_gate_fails_closed_when_the_slc_size_is_unknown(self):
        # post-#257 w71: 8 x 1 KiB buffers passed with the SLC size missing —
        # an unknown cache can never be shown defeated
        ok, reasons = bench_gates.slc_rotation_gate({"weight_buffer_rotation": {
            "buffers": 8, "weight_bytes": 1024}})
        self.assertFalse(ok)
        self.assertTrue(any("slc_bytes is required" in r for r in reasons))

    def test_gate_rejects_non_finite_sizes(self):
        for field, bad in (("weight_bytes", float("nan")), ("weight_bytes", float("inf")),
                           ("weight_bytes", float("-inf")), ("slc_bytes", float("nan")),
                           ("slc_bytes", float("inf")), ("slc_bytes", float("-inf"))):
            block = {"buffers": 8, "weight_bytes": 12 * self.MIB, "slc_bytes": 32 * self.MIB,
                     field: bad}
            ok, reasons = bench_gates.slc_rotation_gate({"weight_buffer_rotation": block})
            self.assertFalse(ok, f"{field}={bad} passed the gate")
            self.assertTrue(any("finite" in r for r in reasons),
                            f"{field}={bad}: no finite-size reason in {reasons}")

    def test_gate_accepts_a_per_kernel_sweep_list(self):
        doc = {"weight_buffer_rotation": [
            {"buffers": 8, "weight_bytes": 3 * self.MIB, "slc_bytes": 8 * self.MIB},
            {"buffers": 8, "weight_bytes": 5 * self.MIB, "slc_bytes": 8 * self.MIB}]}
        ok, reasons = bench_gates.slc_rotation_gate(doc)
        self.assertTrue(ok)
        ok, reasons = bench_gates.slc_rotation_gate({"weight_buffer_rotation": [
            {"buffers": 8, "weight_bytes": 3 * self.MIB, "slc_bytes": 8 * self.MIB}, {}]})
        self.assertFalse(ok)
        self.assertTrue(any("[1]" in r for r in reasons))

    def test_gate_checks_every_run_of_a_multi_run_receipt(self):
        good = {"weight_buffer_rotation": {
            "buffers": 8, "weight_bytes": 12 * self.MIB, "slc_bytes": 32 * self.MIB}}
        ok, _ = bench_gates.slc_rotation_gate({"runs": [good, good]})
        self.assertTrue(ok)
        ok, reasons = bench_gates.slc_rotation_gate({"runs": [good, {"label": "hot"}]})
        self.assertFalse(ok)
        self.assertTrue(any("receipts[1]" in r for r in reasons))

    def test_reasons_name_the_original_sample_index(self):
        # samples filtered for length shift enumerate(checked): the spammer in
        # texts[1] was blamed on "sample 0"
        spam = ("y " * 30).strip()
        ok, reasons = bench_gates.degeneration_gate(["too short", spam])
        self.assertFalse(ok)
        self.assertTrue(reasons)
        self.assertTrue(all(r.startswith("sample 1:") for r in reasons), reasons)
        # no filtering: indices unchanged
        ok, reasons = bench_gates.degeneration_gate([spam, spam])
        self.assertTrue(any(r.startswith("sample 0:") for r in reasons))
        self.assertTrue(any(r.startswith("sample 1:") for r in reasons))
