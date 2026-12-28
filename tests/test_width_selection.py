"""The archived curves start at 5, but only 20 through 100 are eligible."""
import unittest

from experiments.select_width import select_width


class WidthSelectionTest(unittest.TestCase):
    def test_lower_bound_and_ties(self):
        curve = [100.0] * 15 + [0.0] * 81
        curve[20-5] = curve[70-5] = 75.0
        self.assertEqual(select_width(curve), 20)

    def test_every_eligible_width(self):
        for k in range(20, 101):
            curve = [0.0] * 96
            curve[k-5] = 1.0
            self.assertEqual(select_width(curve), k)

    def test_incomplete_or_invalid_curve(self):
        for curve in ([0.0] * 81, [0.0] * 95 + [float('nan')]):
            with self.assertRaises(ValueError):
                select_width(curve)
