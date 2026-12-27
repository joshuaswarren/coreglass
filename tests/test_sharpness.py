"""sharpness.probe boundary refusals; no model weights or runtime needed."""

import unittest

from coreglass import sharpness


def fake_kl(i, scale):
    return abs(scale) * (i + 1)


class ProbeTests(unittest.TestCase):
    def test_directions_below_two_refuses_not_statistics_error(self):
        # stderr is statistics.stdev(means); one direction used to die
        # there with StatisticsError, zero produced the wrong refusal.
        for bad in (0, 1, -3):
            with self.subTest(directions=bad):
                with self.assertRaisesRegex(ValueError, "directions"):
                    sharpness.probe(fake_kl, directions=bad)

    def test_non_integer_directions_refuses_by_name(self):
        # range(1.5) would be a bare TypeError.
        for bad in (1.5, "10", True):
            with self.subTest(directions=bad):
                with self.assertRaisesRegex(ValueError, "directions"):
                    sharpness.probe(fake_kl, directions=bad)

    def test_two_directions_still_produce_a_report(self):
        report = sharpness.probe(fake_kl, directions=2)
        self.assertEqual(report["directions"], 2)
        self.assertGreater(report["sharpness"], 0)


if __name__ == "__main__":
    unittest.main()
