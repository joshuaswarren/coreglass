"""The degeneration gate of a cuda-xray llmprobe receipt judges each arm on its own text.

The probe pairs two endpoints and says which decodes faster. An arm that writes nothing decodes fast,
and good text from the other arm must not vouch for it."""

import json
import tempfile
import unittest
from pathlib import Path

from coreglass import xray

RECEIPT = Path(__file__).parent / "fixtures" / "receipts" / "llmprobe.json"
GOOD = "The kernel launches on the default stream and the copy overlaps compute."
UNTRUSTED = "degeneration gate: decode tok/s claim is not trustworthy until outputs pass"


def probe(**fields):
    """(degeneration_ok, the gate's flags) of the receipt with its samples replaced by `fields`."""
    receipt = json.loads(RECEIPT.read_text())
    del receipt["generation_samples"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "llmprobe.json"
        path.write_text(json.dumps({**receipt, **fields}))
        rec = xray.parse(path)
    return rec["meta"]["degeneration_ok"], [f for f in rec["flags"] if f.startswith("degeneration gate")]


def arms(baseline, candidate):
    return probe(generation_samples={"baseline": baseline, "candidate": candidate})


class LlmprobeArms(unittest.TestCase):
    def test_a_silent_candidate_fails_beside_a_good_baseline(self):
        silent = {"empty": ["", "", "", ""], "short": ["ok"], "none": []}
        runs = {name: arms([GOOD] * 4, texts) for name, texts in silent.items()}
        self.assertEqual({name: ok for name, (ok, _flags) in runs.items()}, dict.fromkeys(silent, False))
        self.assertEqual(runs["empty"][1], [
            "degeneration gate: candidate: no output long enough to check (0 of 4 sample(s) >= 32 chars)",
            UNTRUSTED])

    def test_a_silent_baseline_fails_beside_a_good_candidate(self):
        ok, flags = arms([""], [GOOD])
        self.assertFalse(ok)
        self.assertIn("baseline: no output long enough", flags[0])

    def test_an_arm_that_was_not_captured_fails(self):
        ok, flags = probe(generation_samples={"baseline": [GOOD]})
        self.assertFalse(ok)
        self.assertIn("candidate: no output long enough", flags[0])

    def test_a_flag_names_the_arm_that_repeats_itself(self):
        ok, flags = arms([GOOD], ["foo " * 40])
        self.assertFalse(ok)
        self.assertTrue(all(f.startswith("degeneration gate: candidate: sample 0: ") for f in flags[:-1]), flags)
        self.assertEqual(flags[-1], UNTRUSTED)

    def test_two_good_arms_pass(self):
        self.assertEqual(arms([GOOD], [GOOD]), (True, []))
        self.assertEqual(probe(baseline_completions=[GOOD], candidate_completions=[GOOD]), (True, []))
        self.assertEqual(probe(generation_samples={"baseline": [GOOD]}, candidate_completions=[GOOD]), (True, []))

    def test_a_list_that_names_no_arm_is_judged_as_one_group(self):
        self.assertEqual(probe(generation_samples=[GOOD, "ok"]), (True, []))
        self.assertFalse(probe(generation_samples=["ok", ""])[0])

    def test_a_field_that_is_no_arm_is_not_judged_as_one(self):
        samples = {"baseline": [GOOD], "candidate": [GOOD], "prompts": ["Hi"]}
        self.assertEqual(probe(generation_samples=samples), (True, []))

    def test_junk_in_a_plain_list_is_not_excused_by_good_arms(self):
        ok, flags = probe(generation_samples=["foo " * 40], baseline_completions=[GOOD],
                          candidate_completions=[GOOD])
        self.assertFalse(ok)
        self.assertIn("samples: sample 0", flags[0])


if __name__ == "__main__":
    unittest.main()
