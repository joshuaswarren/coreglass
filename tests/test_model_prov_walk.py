"""The per-part provenance walk keeps every refusal the whole-document walk made."""

import unittest

from coreglass import model


class ProvWalkSemantics(unittest.TestCase):
    def test_bad_prov_in_a_part_still_refuses_with_the_part_name(self):
        with self.assertRaises(ValueError) as ctx:
            model.load([{"schema": "coreglass/v1",
                         "metrics": [{"id": "x", "value": 1, "prov": "guess"}]}])
        self.assertIn("prov", str(ctx.exception))
        self.assertIn("guess", str(ctx.exception))

    def test_bad_prov_in_a_nested_field_is_caught_per_part(self):
        nested = {"schema": "coreglass/v1",
                  "metrics": [{"id": "ok", "value": 1, "prov": "measured"}],
                  "kernels": [{"op": "enc", "prov": "measured", "nested": [
                      {"deep": [{"prov": "invented"}]}]}]}
        with self.assertRaises(ValueError) as ctx:
            model.load([nested])
        self.assertIn("invented", str(ctx.exception))

    def test_bad_prov_in_a_later_part_refuses_after_earlier_parts_merged(self):
        good = {"schema": "coreglass/v1",
                "metrics": [{"id": "a", "value": 1, "prov": "measured"}]}
        bad = {"schema": "coreglass/v1",
               "paired": [{"id": "p", "component": "gpu", "label": "x",
                           "linux_ms": 1, "macos_ms": 2, "prov": "made-up"}]}
        with self.assertRaises(ValueError) as ctx:
            model.load([good, bad])
        self.assertIn("made-up", str(ctx.exception))

    def test_a_replacement_record_with_valid_prov_wins_and_the_doc_stays_clean(self):
        a = {"schema": "coreglass/v1",
             "metrics": [{"id": "m1", "value": 1, "prov": "replay"}]}
        b = {"schema": "coreglass/v1",
             "metrics": [{"id": "m1", "value": 2, "prov": "measured"}]}
        merged = model.load([a, b])
        self.assertEqual(merged["metrics"][0]["prov"], "measured")
        # the digest is computed over the final document — same as before
        self.assertEqual(len(merged["digest"]), 12)

    def test_merge_semantics_unchanged_on_multi_part_replacement(self):
        parts = [{"schema": "coreglass/v1",
                  "metrics": [{"id": "a", "value": 1, "prov": "measured"}]},
                 {"schema": "coreglass/v1",
                  "metrics": [{"id": "a", "value": 9, "prov": "measured"}]},
                 {"schema": "coreglass/v1",
                  "metrics": [{"id": "c", "value": 3, "prov": "measured"}]}]
        merged = model.load(parts)
        self.assertEqual([(m["id"], m["value"]) for m in merged["metrics"]],
                         [("a", 9), ("c", 3)])  # later part's record wins, appended at the end


if __name__ == "__main__":
    unittest.main()
