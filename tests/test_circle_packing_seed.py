import unittest

import numpy as np

from examples.circle_packing.evaluator import validate_packing
from examples.circle_packing.initial_program import construct_packing


class TestCirclePackingSeed(unittest.TestCase):
    def test_seed_places_26_positive_radius_circles(self):
        centers, radii, _ = construct_packing()

        self.assertEqual(centers.shape, (26, 2))
        self.assertEqual(radii.shape, (26,))
        self.assertEqual(np.count_nonzero(radii > 0), 26)
        self.assertTrue(validate_packing(centers, radii))
