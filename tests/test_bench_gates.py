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
