import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_da3_fused_opt import VARIANTS, OptDa3


class TestVariants(unittest.TestCase):
    def test_variant_names(self):
        self.assertEqual(
            VARIANTS,
            ("base", "compile", "fused_fast", "combo",
             "compile_small"))

    def test_fast_overrides_exist(self):
        for name in ("_anchor_mask_gpu", "_align_gpu",
                     "_joint_gpu", "_fused_gpu"):
            self.assertIn(name, OptDa3.__dict__)


if __name__ == "__main__":
    unittest.main()
