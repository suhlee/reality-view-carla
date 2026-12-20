import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_depth_acc import VARIANTS, VIEWS5


class TestVariants(unittest.TestCase):
    def test_variant_names(self):
        self.assertEqual(
            list(VARIANTS),
            ["base336", "res420", "res504", "views5_336",
             "views5_res420", "fused_full", "views4_down",
              "views5_fused_full"])

    def test_views5(self):
        self.assertEqual(
            VIEWS5,
            ["center", "left", "right", "down", "up"])
        self.assertEqual(VARIANTS["views5_res420"]["process_res"],
                         420)
        self.assertIs(VARIANTS["fused_full"]["fused_fast"], False)


if __name__ == "__main__":
    unittest.main()
