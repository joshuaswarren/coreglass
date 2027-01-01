import unittest


class Canary(unittest.TestCase):
    def test_silent_skip(self):
        self.skipTest("G12 canary")
