"""Tests for the HSV ColorAnalysisHSV inspection operator."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avision_replica"))

from algorithm_registry import default_extensions
from extended_algorithms import evaluate
from ui_algorithm_labels import ALGORITHMS


class RangeAlgorithmTests(unittest.TestCase):
    def config(self, lower_area=1, upper_area=1):
        config = default_extensions("ColorAnalysisHSV")
        config["parameters"].update({
            "h_lower": 60, "h_upper": 60, "s_lower": 100, "s_upper": 255,
            "v_lower": 100, "v_upper": 255,
        })
        config["limits"]["area"] = [lower_area, upper_area]
        return config

    def test_factory_hsv_defaults(self):
        parameters = default_extensions("ColorAnalysisHSV")["parameters"]

        self.assertEqual((parameters["h_lower"], parameters["h_upper"]), (100, 140))
        self.assertEqual((parameters["s_lower"], parameters["s_upper"]), (90, 255))
        self.assertEqual((parameters["v_lower"], parameters["v_upper"]), (90, 255))

    def test_range_uses_closed_hsv_bounds_and_area_decision(self):
        image = np.array([
            [[0, 0, 255], [0, 255, 0]],
            [[255, 0, 0], [0, 0, 0]],
        ], dtype=np.uint8)

        result = evaluate("ColorAnalysisHSV", image, self.config())

        self.assertEqual(result["result"], "OK")
        self.assertEqual(result["metric"], 1.0)
        self.assertEqual(result["measurements"]["area"], 1.0)
        self.assertEqual(result["output"].shape, (2, 2, 3))
        self.assertTrue(np.array_equal(result["output"][0, 1], [0, 255, 0]))
        self.assertTrue(np.array_equal(result["output"][0, 0], [0, 0, 0]))
        self.assertEqual(result["checks"][0]["passed"], True)

    def test_range_rejects_an_image_outside_the_selected_area(self):
        image = np.full((2, 2, 3), 255, dtype=np.uint8)

        result = evaluate("ColorAnalysisHSV", image, self.config())

        self.assertEqual(result["result"], "NG")
        self.assertEqual(result["metric"], 0.0)

    def test_range_normalizes_bgra_and_has_a_chinese_name(self):
        image = np.zeros((1, 1, 4), dtype=np.uint8)
        image[0, 0] = [0, 255, 0, 128]

        result = evaluate("ColorAnalysisHSV", image, self.config())

        self.assertEqual(result["result"], "OK")
        self.assertEqual(ALGORITHMS["COLORANALYSISHSV"], "HSV 颜色范围检测")

    def test_good_part_sampling_suggests_robust_hsv_and_area_ranges(self):
        from types import SimpleNamespace
        from color_reference import sample_hsv_parameters

        image = np.tile(np.array([[[255, 0, 0]]], dtype=np.uint8), (10, 10, 1))
        image[9, 6:] = 255
        spec = SimpleNamespace(
            rect=(0, 0, 10, 10), x1=0, y1=0, x2=10, y2=10, extensions={})

        sample = sample_hsv_parameters(image, spec)

        self.assertEqual(sample["parameters"], {
            "h_lower": 115, "h_upper": 125,
            "s_lower": 235, "s_upper": 255,
            "v_lower": 235, "v_upper": 255,
        })
        self.assertEqual(sample["pixels"], 100)
        self.assertEqual(sample["area"], 96)
        self.assertEqual(sample["area_percent"], 96.0)
        self.assertEqual(sample["area_limits"], [76, 100])


if __name__ == "__main__":
    unittest.main()
