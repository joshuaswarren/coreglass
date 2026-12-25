"""Temporary, removed by the next commit: does the pull request gate notice a failure inside a subTest?"""
import unittest


class SubtestProbe(unittest.TestCase):
    def test_probe_fails_only_inside_a_subtest(self):
        with self.subTest(probe=True):
            self.assertEqual(1, 2)


if __name__ == "__main__":
    unittest.main()
