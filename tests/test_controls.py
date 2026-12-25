import unittest
import numpy as np
from sca.metrics import ba, proper_rotation, retention, deletion_rows
from pathlib import Path
import csv

class ControlsTest(unittest.TestCase):
    def test_widths(self):
        with (Path(__file__).resolve().parents[1] / "src/sca/config/selected_widths.csv").open() as f:
            rows = list(csv.DictReader(f))
        w = {(r["model"], r["attribute"]): (int(r["k_selected"]),) for r in rows}
        self.assertEqual(len(w), 21)
        self.assertEqual(w['llama-8b', 'city'][0], 91)
        self.assertEqual(w['qwen3-8b', 'industry'][0], 100)
        self.assertEqual(w['glm4-9b', 'gender'][0], 20)
    def test_balanced_accuracy(self):
        self.assertAlmostEqual(ba(['a','a','b',None], ['a','b','b','b']), 75)
    def test_rotation(self):
        r = proper_rotation(np.random.default_rng(7), 21)
        np.testing.assert_allclose(r.T @ r, np.eye(21), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(r), 1)
    def test_retention(self):
        x = np.array([[1., 2., 4.], [0., 2., 1.], [4., 3., 1.]], dtype=np.float64)
        self.assertAlmostEqual(retention(x, x), 1)
        self.assertAlmostEqual(retention(x, x * .3 + np.array([7., 2., 1.])), .3)
        self.assertAlmostEqual(retention(x, np.ones_like(x)), 0)
    def test_matched_deletion_rows(self):
        self.assertEqual(deletion_rows('country', 55, 8), [('none', None, 0), ('country', 8, 55), ('random', 8, 55)])

if __name__ == '__main__': unittest.main()
