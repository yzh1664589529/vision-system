"""Regression tests for actionable parameter validation messages."""

from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avision_replica"))

from recipe_editor import RecipeEditor


class ParameterValidationMessageTests(unittest.TestCase):
    def test_reversed_sift_angle_limits_name_both_values(self):
        fields = ["0"] * 55
        fields[13] = "CONTRAST_SIFT"
        fields[15] = "10"
        fields[16] = "-10"

        with self.assertRaises(ValueError) as context:
            RecipeEditor._validate_parameters(fields)

        message = str(context.exception)
        for expected in ("检测框角度", "下限 p0=10", "上限 p1=-10", "下限不大于上限"):
            self.assertIn(expected, message)

    def test_reversed_template_score_limits_use_chinese_name(self):
        fields = ["0"] * 55
        fields[13] = "TEMPLATEMATCH"
        fields[16] = "90"
        fields[15] = "80"
        fields[17] = "0"
        fields[18] = "0"
        fields[19] = "0"

        with self.assertRaises(ValueError) as context:
            RecipeEditor._validate_parameters(fields)

        message = str(context.exception)
        for expected in ("模板匹配分数", "下限 p1=90", "上限 p0=80", "下限不大于上限"):
            self.assertIn(expected, message)


if __name__ == "__main__":
    unittest.main()
