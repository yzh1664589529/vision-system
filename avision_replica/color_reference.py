"""Read a good-part reference from raw, geometry-aligned inspection pixels."""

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
