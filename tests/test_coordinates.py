import unittest
import numpy as np
from method.coordinates import centered_projection, match_scale, replace, contribution

class CoordinateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(15)
        self.basis = np.linalg.qr(rng.normal(size=(7, 3)))[0]
        self.state = rng.normal(size=(8, 7))
        self.mean = rng.normal(size=7)
        self.target = rng.normal(size=(8, 3))

    def test_replace_preserves_complement_and_sets_coordinates(self):
        edited = replace(self.state, self.mean, self.basis, self.target)
        np.testing.assert_allclose((edited - self.mean) @ self.basis, self.target, atol=1e-12)
        complement = np.eye(7) - self.basis @ self.basis.T
        np.testing.assert_allclose((edited-self.state) @ complement, 0, atol=1e-12)

    def test_center_and_scale(self):
        coordinates = centered_projection(self.state, self.basis)
        np.testing.assert_allclose(coordinates.mean(0), 0, atol=1e-12)
        scale = match_scale(self.target, coordinates)
        self.assertAlmostEqual(((scale*coordinates)**2).sum(1).mean(), (self.target**2).sum(1).mean())

    def test_role_contribution(self):
        np.testing.assert_allclose(contribution(self.target, self.basis) @ self.basis, self.target, atol=1e-12)
