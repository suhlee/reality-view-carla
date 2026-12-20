import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_render_expr import BASE, VARIANTS


class TestVariants(unittest.TestCase):
    def test_base_matches_defaults(self):
        # views4_down SSIM 0.5119 기준선 렌더 파라미터
        self.assertEqual(BASE, {
            "radius_scale": 2.0, "cap": 4, "preagg": "mean",
            "depth_tol": 0.75, "sigma_div": 1.5,
            "hole_fill": "harmonic_fast"})
        self.assertEqual(VARIANTS["base"], BASE)

    def test_variant_axes(self):
        self.assertEqual(VARIANTS["tol03"]["depth_tol"], 0.3)
        self.assertEqual(VARIANTS["sigma25"]["sigma_div"], 2.5)
        self.assertEqual(VARIANTS["bin"]["preagg"], "bin")
        self.assertIsNone(VARIANTS["preagg_none"]["preagg"])
        self.assertEqual(VARIANTS["hole_telea3"]["hole_fill"],
                         "telea3")
        for name, params in VARIANTS.items():
            self.assertEqual(set(params), set(BASE), name)


if __name__ == "__main__":
    unittest.main()
