import unittest
import numpy as np
from common.metrics import ba, proper_rotation
from pathlib import Path
import csv

class ControlsTest(unittest.TestCase):
    def test_widths(self):
        with (Path(__file__).resolve().parents[1] / "configs/selected_widths.csv").open() as f:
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

if __name__ == '__main__': unittest.main()
