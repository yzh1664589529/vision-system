"""Tests for the grid-based dual-circle area inspection operator."""

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avision_replica"))

from algorithm_registry import default_extensions
from extended_algorithms import evaluate
from ui_algorithm_labels import ALGORITHMS


class GridCircleAreaTests(unittest.TestCase):
    def image(self, omit_last=False):
        image = np.zeros((40, 40), dtype=np.uint8)
        for row in range(2):
            for column in range(2):
                if omit_last and row == column == 1:
                    continue
                cv2.circle(image, (column * 20 + 10, row * 20 + 10), 3, 255, -1)
        return image

    def config(self):
        config = default_extensions("GridCircleArea")
        config["parameters"].update({
            "grid_x": 2, "grid_y": 2, "radius_a": 8, "radius_b": 5,
            "area_min": 0, "area_max": None,
        })
        config["limits"]["area_a"] = [20, 35]
        config["limits"]["area_b"] = [20, 35]
        return config

    def test_each_grid_cell_passes_and_reports_dual_circle_areas(self):
        result = evaluate("GridCircleArea", self.image(), self.config())

        self.assertEqual(result["result"], "OK")
        self.assertEqual(result["measurements"]["cell_count"], 4.0)
        self.assertEqual(result["measurements"]["failed_cells"], 0.0)
        self.assertEqual(len(result["cells"]), 4)
        self.assertGreaterEqual(result["metric"], 20)
        self.assertLess(result["metric"], 35)
        self.assertEqual(result["output"].shape, (40, 40, 3))
        self.assertEqual(ALGORITHMS["GRIDCIRCLEAREA"], "网格双圆面积检测")

    def test_one_failed_cell_marks_the_whole_result_ng(self):
        result = evaluate("GridCircleArea", self.image(omit_last=True), self.config())

        self.assertEqual(result["result"], "NG")
        self.assertEqual(result["measurements"]["failed_cells"], 1.0)
        self.assertEqual(result["cells"][-1]["passed"], False)
        self.assertEqual(result["cells"][-1]["area_a"], 0.0)
        self.assertEqual(result["cells"][-1]["area_b"], 0.0)


if __name__ == "__main__":
    unittest.main()
