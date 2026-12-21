import json
import math
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import guards


def _cli(args):
    """Run the CLI, return the SystemExit code."""
    try:
        cli.main(args)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 0
    return 0


def _write(tmp, name, obj):
    p = Path(tmp) / name
    p.write_text(json.dumps(obj))
    return str(p)


CARD = {
    "name": "qwen3.5-gdn-9b",
    "decode": {"cold_fresh": {"tok_s": 41.2}, "reused_edit": {"tok_s": 96.5}},
    "lookup_corpus": "none",
}


class PrefixCacheHitRate(unittest.TestCase):
    def card(self, **extra):
        return dict(CARD, **extra)

    def test_absent_prefix_cache_fields_pass(self):
        ok, reasons = guards.bench_card_guard(self.card())
        self.assertTrue(ok, reasons)

    def test_bare_hit_rate_keys_fail(self):
        for key in guards._BARE_PREFIX_CACHE_KEYS:
            ok, reasons = guards.bench_card_guard(self.card(**{key: 0.93}))
            self.assertFalse(ok, key)
            self.assertTrue(any("group_id" in r for r in reasons), key)

    def test_prefix_cache_scalar_hit_rate_without_groups_fails(self):
        ok, reasons = guards.bench_card_guard(
            self.card(prefix_cache={"hit_rate": 0.95}))
        self.assertFalse(ok)
        self.assertTrue(any("group" in r for r in reasons))

    def test_prefix_cache_empty_groups_fails(self):
        ok, reasons = guards.bench_card_guard(
            self.card(prefix_cache={"groups": {}}))
        self.assertFalse(ok)

    def test_per_group_hit_rates_pass(self):
        ok, reasons = guards.bench_card_guard(self.card(prefix_cache={"groups": {
            "lora-alpha@v12": {"hit_rate": 0.96},
            "lora-alpha@v13": {"hit_rate": 0.92},
            "lora-beta@v3": {"hit_rate": 0.97},
        }}))
        self.assertTrue(ok, reasons)

    def test_single_group_shorthand_passes(self):
        ok, reasons = guards.bench_card_guard(self.card(prefix_cache={
            "group_id": "lora-alpha@v12", "hits": 92, "lookups": 100}))
        self.assertTrue(ok, reasons)

    def test_single_group_hit_rate_shorthand_passes(self):
        # {group_id, hit_rate} alone is a clean per-group report, not a
        # flat aggregate: it must not trip the "without groups" guard.
        ok, reasons = guards.bench_card_guard(self.card(prefix_cache={
            "group_id": "lora-alpha@v12", "hit_rate": 0.92}))
        self.assertTrue(ok, reasons)

    def test_single_group_hit_rate_shorthand_must_be_valid(self):
        ok, reasons = guards.bench_card_guard(self.card(prefix_cache={
            "group_id": "lora-alpha@v12", "hit_rate": 1.5}))
        self.assertFalse(ok)
        self.assertTrue(any("hit_rate" in r for r in reasons))

    def test_single_group_shorthand_group_id_must_be_a_name(self):
        for bad in ("", 42, None):
            ok, reasons = guards.bench_card_guard(self.card(prefix_cache={
                "group_id": bad, "hit_rate": 0.92}))
            self.assertFalse(ok, bad)
            self.assertTrue(any("group_id" in r for r in reasons), bad)

    def test_nan_and_inf_hit_rates_fail(self):
        for bad in (math.nan, math.inf, -math.inf):
            ok, reasons = guards.bench_card_guard(self.card(prefix_cache={"groups": {
                "g1": {"hit_rate": bad}}}))
            self.assertFalse(ok, bad)
            self.assertTrue(any("hit_rate" in r for r in reasons), bad)
            ok, reasons = guards.bench_card_guard(self.card(prefix_cache={"groups": {
                "g1": {"hits": bad, "lookups": 100}}}))
            self.assertFalse(ok, bad)
            self.assertTrue(any("hits" in r for r in reasons), bad)

    def test_nan_and_inf_bare_and_aggregate_fail(self):
        for bad in (math.nan, math.inf):
            ok, _ = guards.bench_card_guard(
                self.card(prefix_cache_hit_rate=bad))
            self.assertFalse(ok, bad)
            ok, _ = guards.bench_card_guard(self.card(prefix_cache={
                "groups": {"g1": {"hits": 90, "lookups": 100}},
                "hit_rate": bad}))
            self.assertFalse(ok, bad)

    def test_group_needs_counters(self):
        ok, reasons = guards.bench_card_guard(self.card(prefix_cache={"groups": {
            "g1": {}}}))
        self.assertFalse(ok)
        self.assertTrue(any("g1" in r for r in reasons))

    def test_group_hit_rate_bounds(self):
        for bad in (-0.1, 1.5, "high"):
            ok, reasons = guards.bench_card_guard(self.card(prefix_cache={"groups": {
                "g1": {"hit_rate": bad}}}))
            self.assertFalse(ok, bad)

    def test_group_hits_cannot_exceed_lookups(self):
        ok, reasons = guards.bench_card_guard(self.card(prefix_cache={"groups": {
            "g1": {"hits": 120, "lookups": 100}}}))
        self.assertFalse(ok)

    def test_group_rate_must_match_counters(self):
        ok, reasons = guards.bench_card_guard(self.card(prefix_cache={"groups": {
            "g1": {"hits": 90, "lookups": 100, "hit_rate": 0.5}}}))
        self.assertFalse(ok)
        self.assertTrue(any("hits/lookups" in r for r in reasons))

    def test_aggregate_must_match_group_rollup(self):
        base = {"groups": {
            "g1": {"hits": 90, "lookups": 100},
            "g2": {"hits": 180, "lookups": 200},
        }}
        ok, reasons = guards.bench_card_guard(
            self.card(prefix_cache=dict(base, hit_rate=0.90)))
        self.assertTrue(ok, reasons)  # 270/300 = 0.90
        ok, reasons = guards.bench_card_guard(
            self.card(prefix_cache=dict(base, hit_rate=0.50)))
        self.assertFalse(ok)
        self.assertTrue(any("rollup" in r for r in reasons))

    def test_cli_bench_card_rejects_flat_hit_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "card.json", self.card(prefix_cache_hit_rate=0.94))
            self.assertEqual(_cli(["guard", "bench-card", path]), 1)
            path = _write(tmp, "card2.json", self.card(prefix_cache={"groups": {
                "g1": {"hit_rate": 0.94}}}))
            self.assertEqual(_cli(["guard", "bench-card", path]), 0)


def _tensor(vals):
    return {"dtype": "f32", "shape": [len(vals)], "data": list(vals)}


class GdnParityPreset(unittest.TestCase):
    def case(self, *, block_size=528, outputs=None):
        outs = outputs or [
            {"split": 1, "tensor": _tensor([1.0, 2.5, -3.0])},
            {"split": 2, "tensor": _tensor([1.0, 2.5, -3.0])},
            {"split": 4, "tensor": _tensor([1.0, 2.5, -3.0])},
        ]
        return {"kernel": "qwen_gdn", "block_size": block_size, "outputs": outs}

    def test_clean_qwen_528_case_passes(self):
        ok, reasons = guards.gdn_parity_preset(self.case())
        self.assertTrue(ok, reasons)

    def test_wrong_block_size_fails(self):
        ok, reasons = guards.gdn_parity_preset(self.case(block_size=256))
        self.assertFalse(ok)
        self.assertTrue(any("block_size" in r for r in reasons))

    def test_per_output_block_size_accepted(self):
        case = self.case()
        del case["block_size"]
        for o in case["outputs"]:
            o["block_size"] = 528
        ok, _ = guards.gdn_parity_preset(case)
        self.assertTrue(ok)
        case["outputs"][1]["block_size"] = 256
        ok, reasons = guards.gdn_parity_preset(case)
        self.assertFalse(ok)

    def test_top_level_block_size_does_not_shadow_per_output(self):
        # A correct top-level block_size must not mask a wrong
        # per-output block_size on one arm.
        case = self.case()
        case["outputs"][1]["block_size"] = 256
        ok, reasons = guards.gdn_parity_preset(case)
        self.assertFalse(ok)
        self.assertTrue(any("outputs[1]" in r and "block_size" in r
                            for r in reasons), reasons)

    def test_missing_reference_arm_fails(self):
        ok, reasons = guards.gdn_parity_preset(self.case(outputs=[
            {"split": 2, "tensor": _tensor([1.0])},
            {"split": 4, "tensor": _tensor([1.0])},
        ]))
        self.assertFalse(ok)
        self.assertTrue(any("reference" in r for r in reasons))

    def test_reference_arm_need_not_be_first(self):
        ok, reasons = guards.gdn_parity_preset(self.case(outputs=[
            {"split": 4, "tensor": _tensor([1.0, 2.5])},
            {"split": 1, "tensor": _tensor([1.0, 2.5])},
            {"split": 2, "tensor": _tensor([1.0, 2.5])},
        ]))
        self.assertTrue(ok, reasons)

    def test_drift_against_reference_flagged(self):
        ok, reasons = guards.gdn_parity_preset(self.case(outputs=[
            {"split": 1, "tensor": _tensor([1.0, 2.5])},
            {"split": 2, "tensor": _tensor([1.0, 2.6])},
        ]))
        self.assertFalse(ok)
        self.assertTrue(any("split 2" in r for r in reasons))

    def test_cli_preset_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "case.json", self.case())
            self.assertEqual(
                _cli(["guard", "gdn-split", path, "--preset", "qwen-528"]), 0)
            bad = _write(tmp, "bad.json", self.case(block_size=512))
            self.assertEqual(
                _cli(["guard", "gdn-split", bad, "--preset", "qwen-528"]), 1)
            # without the preset, block_size is not part of the contract
            self.assertEqual(_cli(["guard", "gdn-split", bad]), 0)


if __name__ == "__main__":
    unittest.main()
