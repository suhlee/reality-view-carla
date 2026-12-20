import inspect
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_da3_fused_opt import VARIANTS, OptDa3
from geo_nosem import (DEFAULT_DA3_COMPILE, DEFAULT_DA3_FUSED_FAST,
                       DEFAULT_DA3_OPT, Da3DepthMode)


class TestVariants(unittest.TestCase):
    def test_variant_names(self):
        self.assertEqual(
            VARIANTS,
            ("base", "compile", "fused_fast", "combo",
             "compile_small"))

    def test_combo_is_default_path(self):
        # combo 본체는 geo_nosem 기본 경로로 이동했다
        # (2026-12-20 Lee 결정: combo 기본 확정).
        self.assertEqual(DEFAULT_DA3_OPT, "combo")
        self.assertIs(DEFAULT_DA3_COMPILE, True)
        self.assertIs(DEFAULT_DA3_FUSED_FAST, True)
        params = inspect.signature(
            Da3DepthMode.__init__).parameters
        self.assertIs(params["compile_model"].default, True)
        self.assertIs(params["fused_fast"].default, True)
        # 실험 변형은 명시로 당시 조건을 재현한다
        opt = inspect.signature(OptDa3.__init__).parameters
        self.assertIs(opt["compile_model"].default, False)
        self.assertIs(opt["fused_fast"].default, False)


if __name__ == "__main__":
    unittest.main()
