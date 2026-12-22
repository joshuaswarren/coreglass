import unittest

from coreglass import lightning_indexer, roofline


class Sweep(unittest.TestCase):
    def test_sweep_covers_the_four_devices_and_contexts(self):
        report = lightning_indexer.profile_sweep()
        self.assertEqual(report["schema"], lightning_indexer.SCHEMA)
        self.assertEqual(report["prov"], "modeled")
        self.assertEqual(report["score"], "relu_qk")
        self.assertEqual(report["shape"], {"heads": 4, "head_dim": 128})
        profiles = {row["profile"] for row in report["rows"]}
        contexts = {row["context"] for row in report["rows"]}
        self.assertEqual(profiles, {"gb10", "m5-max", "b60", "rx9070"})
        self.assertEqual(contexts, {32768, 65536, 131072, 262144})
        self.assertEqual(len(report["rows"]), 16)

    def test_share_rises_with_context_on_every_device(self):
        report = lightning_indexer.profile_sweep()
        by_device = {}
        for row in report["rows"]:
            by_device.setdefault(row["profile"], []).append(row)
        for key, rows in by_device.items():
            ordered = sorted(rows, key=lambda row: row["context"])
            shares = [row["relu_qk_prefill_share"] for row in ordered]
            self.assertTrue(all(0.0 < share < 1.0 for share in shares), key)
            self.assertGreater(shares[-1], shares[0], key)

    def test_floor_matches_the_roofline_helper(self):
        profile = roofline.load_profile("gb10")
        row = lightning_indexer.prefill_share(profile, 32768)
        cost = lightning_indexer.indexer_cost(32768)
        width = 2
        bound = roofline.calculate(profile, cost["indexer_flops"], width * (cost["elements_q"] + cost["elements_k"]))
        self.assertEqual(row["indexer_floor_ms"], bound["floor_ms"])
        self.assertEqual(row["indexer_bound"], bound["bound"])

    def test_bad_context_and_unknown_device_fail(self):
        with self.assertRaises(ValueError):
            lightning_indexer.indexer_cost(0)
        with self.assertRaises(ValueError):
            lightning_indexer.indexer_cost(1024, top_k=2048)
        with self.assertRaises(ValueError):
            lightning_indexer.profile_sweep(("not-a-gpu",))


if __name__ == "__main__":
    unittest.main()
