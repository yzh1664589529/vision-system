"""Read a good-part reference from raw, geometry-aligned inspection pixels."""

import math

import cv2
import numpy as np

from extended_algorithms import _color_difference
from recipe_geometry import region_mask, sample_roi


def sample_reference_color(image, spec, root=None):
    if (not isinstance(image, np.ndarray) or not image.size or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3):
        raise ValueError("读取参考色需要8位彩色原图；请先启动对应相机直播或打开良品彩色图片。")
    try:
        roi, _, _ = sample_roi(image, spec)
        mask = region_mask(spec, roi.shape, root)
        valid = mask > 0 if mask is not None else np.ones(roi.shape[:2], dtype=bool)
        rgb = tuple(float(v) for v in np.median(roi[valid], axis=0)[::-1])
        config = {"parameters": dict(zip(
            ("reference_r", "reference_g", "reference_b"), rgb)), "limits": {}}
        baseline = _color_difference(roi, valid, config, None)["measurements"]
    except (ValueError, TypeError, cv2.error) as exc:
        raise ValueError(f"无法读取参考色，请检查检测框、角度及区域掩码：{exc}") from exc
    return {"rgb": rgb, "pixels": int(np.count_nonzero(valid)), **baseline}


def sample_hsv_parameters(image, spec, root=None):
    if (not isinstance(image, np.ndarray) or not image.size or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3):
        raise ValueError("读取 HSV 参数需要8位彩色原图；请先启动对应相机直播或打开良品彩色图片。")
    try:
        roi, _, _ = sample_roi(image, spec)
        mask = region_mask(spec, roi.shape, root)
        valid = mask > 0 if mask is not None else np.ones(roi.shape[:2], dtype=bool)
        pixels = int(np.count_nonzero(valid))
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        selected = hsv[valid]
        parameters = {}
        for index, (name, maximum, margin) in enumerate(
                (("h", 179, 5), ("s", 255, 20), ("v", 255, 20))):
            low, high = np.percentile(selected[:, index], (5, 95))
            parameters[f"{name}_lower"] = max(0, math.floor(low) - margin)
            parameters[f"{name}_upper"] = min(maximum, math.ceil(high) + margin)
        lower = tuple(parameters[f"{name}_lower"] for name in "hsv")
        upper = tuple(parameters[f"{name}_upper"] for name in "hsv")
        matched = cv2.inRange(hsv, lower, upper)
        matched[~valid] = 0
        area = int(cv2.countNonZero(matched))
        area_limits = [max(1, math.floor(area * .8)),
                       min(pixels, max(1, math.ceil(area * 1.2)))]
    except (ValueError, TypeError, cv2.error) as exc:
        raise ValueError(f"无法读取 HSV 参数，请检查检测框、角度及区域掩码：{exc}") from exc
    return {"parameters": parameters, "pixels": pixels, "area": area,
            "area_percent": area * 100 / pixels, "area_limits": area_limits}
