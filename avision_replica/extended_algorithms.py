"""Classical inspection engines, independent of recipe/GUI/native field layouts.

The supplied algorithm specification sections 8/9 define the reference.
CENTER_LINE and CALIPER are independent designs, not recovered native code.
See measurement/API.md for units, required limits and intentional differences.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


REQUIRED_METRICS = {
    "TEMPLATEMATCHCIRCLE": ("score",),
    "EDGETEMPLATEMATCH": ("score",),
    "COUNTMATCH": ("count",),
    "CIRCLE_DISTANCE": ("distance",),
    "MAX_CIRCLE": ("diameter",),
    "AREA": ("area",),
    "TEMPLATE_DIFF": ("defect_area", "score"),
    "BRIGHTNESS_RING": ("inner_percent", "ring_percent", "width"),
    "INK": ("coverage_percent", "projection_min"),
    "CONTOUR_ANGLE": ("angle_degrees",),
    "CENTROID": ("area", "offset_x", "offset_y"),
    "STRIP": ("width_min", "width_max", "gap_min", "gap_max"),
    "LINE": ("line_count",),
    "MASK_AVERAGE": ("mean",),
    "RING_AVERAGE": ("mean",),
    "RECT_SIZE": ("width", "height"),
    "AREA_PERCENT": ("area_percent",),
    "CENTER_LINE": ("distance",),
    "CALIPER": ("width",),
    "COLOR_DIFF": ("delta_e",),
    "COLOR_DIFFERENCE": ("delta_e",),
    "COLORANALYSISHSV": ("area",),
    "GRIDCIRCLEAREA": ("area_a", "area_b"),
}
MAX_PIXELS = 16_777_216
MAX_CONTOURS = 20_000
MAX_MATCH_WORK = 128_000_000
TEMPLATE_VALIDATION_OPERATORS = frozenset({
    "TEMPLATEMATCH", "TEMPLATEMATCHSHIFT", "TEMPLATEMATCHCIRCLE", "EDGETEMPLATEMATCH",
})
TEMPLATE_VALIDATION_DEFAULTS = {
    "enabled": True,
    "difference_threshold": 30.,
    "max_bad_fraction": .02,
    "max_edge_loss_fraction": .05,
    "local_window_size": 16,
    "max_local_bad_fraction": .30,
    "max_local_edge_loss_fraction": .45,
    "edge_threshold": 40.,
    "edge_tolerance": 1,
}


def _checkpoint(event):
    if event is not None and event.is_set():
        raise InterruptedError("measurement cancelled")


def _number(parameters, name, default=None, lower=None, upper=None, integer=False):
    value = parameters.get(name, default)
    if isinstance(value, (bool, str)) or value is None:
        raise ValueError(f"{name} requires an explicit finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if lower is not None and value < lower or upper is not None and value > upper:
        raise ValueError(f"{name} outside supported bounds [{lower}, {upper}]")
    if integer and value != int(value):
        raise ValueError(f"{name} must be an integer")
    return int(value) if integer else value


def _choice(parameters, name, default, choices):
    value = parameters.get(name, default)
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}")
    return value


def template_validation_settings(settings=None):
    """Explicit, version-1 content limits, independent of native pN fields.

    Missing settings use these same conservative defaults in old recipes.
    Fractions are in 0..1; difference/edge thresholds are grayscale units.
    No illumination normalization, score adjustment or adaptive limit is used.
    """
    if settings is None:
        settings = {}
    if not isinstance(settings, dict) or set(settings) - TEMPLATE_VALIDATION_DEFAULTS.keys():
        raise ValueError("template_validation contains unsupported settings")
    values = {**TEMPLATE_VALIDATION_DEFAULTS, **settings}
    if type(values["enabled"]) is not bool:
        raise ValueError("template_validation.enabled must be true or false")
    for name, maximum in (("difference_threshold", 255), ("max_bad_fraction", 1),
                          ("max_edge_loss_fraction", 1), ("edge_threshold", 255),
                          ("max_local_bad_fraction", 1),
                          ("max_local_edge_loss_fraction", 1), ("edge_tolerance", 3)):
        values[name] = _number(values, name, lower=0, upper=maximum,
                               integer=name == "edge_tolerance")
    values["local_window_size"] = _number(values, "local_window_size", lower=8, upper=128,
                                           integer=True)
    return values


def _image(image):
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or not image.size:
        raise ValueError("image must be a nonempty ndarray")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError("image must be gray, BGR or BGRA")
    if image.shape[0] * image.shape[1] > MAX_PIXELS or max(image.shape[:2]) > 8192:
        raise ValueError("image exceeds deterministic pixel bound")
    if image.dtype.kind not in "uifb" or not np.isfinite(image).all():
        raise ValueError("image must contain finite real intensities")
    if np.min(image) < 0 or np.max(image) > 255:
        raise ValueError("image intensities must be in [0,255]")
    return image


def _gray(image):
    image = _image(image)
    if image.ndim == 2:
        return np.ascontiguousarray(image, dtype=np.float32)
    if image.shape[2] == 1:
        return np.ascontiguousarray(image[:, :, 0], dtype=np.float32)
    source = np.ascontiguousarray(image, dtype=np.uint8 if image.dtype == np.uint8 else np.float32)
    return cv2.cvtColor(source, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY).astype(np.float32)


def _luma(image):
    if image.ndim == 2:
        return image.astype(np.float64)
    if image.shape[2] == 1:
        return image[:, :, 0].astype(np.float64)
    return image[:, :, :3].astype(np.float64) @ np.array([0.114, 0.587, 0.299])


def _u8(gray):
    return np.ascontiguousarray(np.rint(gray), dtype=np.uint8)


def _valid_mask(mask, shape, *, template=False):
    if mask is None:
        return np.ones(shape, dtype=bool)
    if not isinstance(mask, np.ndarray) or mask.shape != shape:
        raise ValueError("mask dimensions must match its image")
    if mask.dtype.kind not in "uifb" or not np.isfinite(mask).all() or np.min(mask) < 0:
        raise ValueError("mask must contain finite nonnegative real values")
    valid = mask > (127 if template else 0)
    if not valid.any():
        raise ValueError("mask has no selected pixels")
    return valid


def _display(gray):
    return cv2.cvtColor(_u8(gray), cv2.COLOR_GRAY2BGR)


def _color_difference(image, valid, config, cancel_event):
    """Mean per-pixel CIE76 distance from an explicitly configured sRGB color."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("COLOR_DIFF requires an 8-bit BGR color image, not gray or a mask.")
    parameters = config.get("parameters", {})
    allowed = {"reference_r", "reference_g", "reference_b"}
    if set(parameters) != allowed:
        raise ValueError("COLOR_DIFF requires reference_r, reference_g and reference_b only.")
    rgb = [_number(parameters, f"reference_{channel}", lower=0, upper=255)
           for channel in ("r", "g", "b")]
    limits = config.get("limits", {})
    if not isinstance(limits, dict):
        raise ValueError("COLOR_DIFF limits must be an object.")
    for name, bounds in limits.items():
        if name not in {"delta_e", "delta_e_max"} or not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError("COLOR_DIFF supports delta_e and optional delta_e_max limits.")
        for bound in bounds:
            _number({"bound": bound}, "bound", lower=0, upper=400)
    # OpenCV's float Lab preserves L*=0..100 and signed a*/b*. The uint8
    # encoding rescales/offsets those axes and must not be used for Delta E.
    reference = cv2.cvtColor(np.array([[rgb[::-1]]], np.float32) / 255,
                             cv2.COLOR_BGR2Lab)[0, 0]
    total, count, maximum = 0., 0, 0.
    for start in range(0, image.shape[0], 128):
        _checkpoint(cancel_event)
        selection = valid[start:start + 128]
        if not selection.any():
            continue
        lab = cv2.cvtColor(image[start:start + 128].astype(np.float32) / 255,
                           cv2.COLOR_BGR2Lab)
        difference = lab[selection] - reference
        distances = np.sqrt(np.sum(difference * difference, axis=1))
        total += float(distances.sum(dtype=np.float64))
        count += distances.size
        maximum = max(maximum, float(distances.max()))
    return {
        "measurements": {"delta_e": total / count, "delta_e_max": maximum},
        "output": image.copy(), "reference_rgb": rgb, "reference_lab": reference.tolist(),
        "color_space": "sRGB / CIE Lab D65", "difference_method": "CIE76",
        "aggregation": "mean of per-pixel Delta E over selected ROI pixels",
        "message": "COLOR_DIFF CIE76; uncalibrated camera RGB is not spectrophotometry",
    }


def _finish(operator, payload, config):
    measurements = {name: float(value) for name, value in payload["measurements"].items()}
    if not all(math.isfinite(value) for value in measurements.values()):
        raise ValueError("undefined nonfinite measurement")
    limits = config.get("limits", {})
    if not isinstance(limits, dict):
        raise ValueError("limits must be a metric-to-bounds dict")
    required = REQUIRED_METRICS[operator]
    checks = [dict(check) for check in payload.get("checks", ())]
    errors = []
    for name in dict.fromkeys((*required, *limits)):
        value = measurements.get(name)
        bounds = limits.get(name)
        lower = upper = None
        passed = None
        if value is None:
            errors.append(f"undefined or unknown metric: {name}")
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            errors.append(f"configure limits.{name}=[lower,upper]")
        else:
            try:
                lower = _number({"lower": bounds[0]}, "lower")
                upper = _number({"upper": bounds[1]}, "upper")
                if lower > upper:
                    raise ValueError("reversed limits")
                if value is not None:
                    passed = lower <= value <= upper
            except (ValueError, TypeError, OverflowError):
                errors.append(f"invalid limits.{name}")
                lower = upper = None
        checks.append({"name": name, "value": value, "lower": lower, "upper": upper, "passed": passed})
    message = payload.get("message", f"{operator} measured")
    result = "PREVIEW" if errors else "OK" if all(c["passed"] for c in checks) else "NG"
    return {
        **payload, "result": result, "metric": measurements.get(required[0]),
        "message": message + ("; " + "; ".join(errors) if errors else ""),
        "measurements": measurements, "checks": checks,
    }


def _hsv_range(image, valid, parameters, cancel_event):
    if image.dtype != np.uint8:
        raise ValueError("ColorAnalysisHSV 要求 8 位灰度、BGR 或 BGRA 输入图像。")
    if image.ndim == 2 or image.shape[2] == 1:
        gray = image if image.ndim == 2 else image[:, :, 0]
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        bgr = (image if image.shape[2] == 3
               else cv2.cvtColor(image, cv2.COLOR_BGRA2BGR))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lower, upper = [], []
    defaults = {"h": (100, 140), "s": (90, 255), "v": (90, 255)}
    for name, maximum in (("h", 179), ("s", 255), ("v", 255)):
        low = _number(parameters, f"{name}_lower", defaults[name][0], 0, maximum, True)
        high = _number(parameters, f"{name}_upper", defaults[name][1], 0, maximum, True)
        if low > high:
            raise ValueError(f"ColorAnalysisHSV 的 {name.upper()} 下限不能大于上限。")
        lower.append(low)
        upper.append(high)
    _checkpoint(cancel_event)
    mask = cv2.inRange(hsv, tuple(lower), tuple(upper))
    mask[~valid] = 0
    area = int(cv2.countNonZero(mask))
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    output = cv2.bitwise_and(bgr, mask_bgr)
    return {
        "measurements": {"area": area, "area_percent": area * 100 / valid.sum()},
        "output": output, "mask": mask,
        "message": "HSV 三通道闭区间筛选；面积按命中像素数统计",
    }


def _grid_circle_area(image, valid, config, cancel_event):
    if image.dtype != np.uint8:
        raise ValueError("GridCircleArea 要求 8 位灰度、BGR 或 BGRA 输入图像。")
    if image.ndim == 2 or image.shape[2] == 1:
        gray = image if image.ndim == 2 else image[:, :, 0]
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    parameters = config["parameters"]
    grid_x = _number(parameters, "grid_x", 2, 1, 64, True)
    grid_y = _number(parameters, "grid_y", 2, 1, 64, True)
    radius_a = _number(parameters, "radius_a", 8, 1, 4096, True)
    radius_b = _number(parameters, "radius_b", 5, 1, 4096, True)
    area_min = _number(parameters, "area_min", 0, 0)
    area_max_value = parameters.get("area_max")
    area_max = math.inf if area_max_value is None else _number(parameters, "area_max", area_min)
    limits = config.get("limits", {})

    def bounds(name):
        value = limits.get(name)
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"GridCircleArea 需要设置 {name} 的面积上下限。")
        lower = _number({"lower": value[0]}, "lower", 0)
        upper = _number({"upper": value[1]}, "upper", 0)
        if lower > upper:
            raise ValueError(f"GridCircleArea 的 {name} 下限不能大于上限。")
        return lower, upper

    area_a_limits, area_b_limits = bounds("area_a"), bounds("area_b")
    height, width = gray.shape
    step_x, step_y = width / grid_x, height / grid_y
    cells = []
    last_a = last_b = 0.0
    for row in range(grid_y):
        for column in range(grid_x):
            _checkpoint(cancel_event)
            x1, x2 = round(column * step_x), round((column + 1) * step_x)
            y1, y2 = round(row * step_y), round((row + 1) * step_y)
            cell = gray[y1:y2, x1:x2]
            cell_valid = valid[y1:y2, x1:x2]
            center = ((x2 - x1) // 2, (y2 - y1) // 2)
            areas = []
            for radius in (radius_a, radius_b):
                mask = np.zeros_like(cell)
                cv2.circle(mask, center, radius, 255, -1)
                cut = cv2.bitwise_and(cell, cell, mask=mask)
                cut[~cell_valid] = 0
                contours, _ = cv2.findContours(cut, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                accepted = [contour for contour in contours
                            if area_min <= cv2.contourArea(contour) <= area_max]
                areas.append(float(sum(cv2.contourArea(contour) for contour in accepted)))
                if accepted:
                    cv2.drawContours(display, accepted, -1, (255, 255, 255), 1, offset=(x1, y1))
                cv2.circle(display, (x1 + center[0], y1 + center[1]), radius, (255, 255, 255), 1)
            last_a, last_b = areas
            passed = (area_a_limits[0] <= last_a <= area_a_limits[1]
                      and area_b_limits[0] <= last_b <= area_b_limits[1])
            cells.append({"row": row + 1, "column": column + 1,
                          "area_a": last_a, "area_b": last_b, "passed": passed})
            if not passed:
                cv2.line(display, (x1, y1), (x2 - 1, y2 - 1), (0, 0, 255), 2)
                cv2.line(display, (x1, y2 - 1), (x2 - 1, y1), (0, 0, 255), 2)
            cv2.putText(display, f"{last_a:.1f}/{last_b:.1f}", (x1 + 2, max(12, y1 + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    failed = sum(cell["passed"] is False for cell in cells)
    return {
        "measurements": {"area_a": last_a, "area_b": last_b,
                         "cell_count": len(cells), "failed_cells": failed},
        "checks": [{"name": "all_cells", "label": "全部网格", "passed": failed == 0}],
        "cells": cells, "output": display,
        "message": f"网格双圆面积检测：共 {len(cells)} 格，失败 {failed} 格",
    }


def _binary(gray, valid, p):
    threshold = _number(p, "threshold", 0, 0, 255)
    return np.asarray((gray > threshold) & valid, dtype=np.uint8) * 255


def _contours(binary, p, retrieval=cv2.RETR_EXTERNAL):
    contours, _ = cv2.findContours(binary, retrieval, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > MAX_CONTOURS:
        raise ValueError("contour count exceeds deterministic bound")
    lower = _number(p, "area_min", 0, 0)
    upper = p.get("area_max")
    upper = math.inf if upper is None else _number(p, "area_max", lower=lower)
    return [c for c in contours if lower <= cv2.contourArea(c) <= upper]


def _rect_geometry(contours, shape):
    if not contours:
        raise ValueError("no selected contour: geometry undefined")
    points = np.concatenate(contours)
    rect = cv2.minAreaRect(points)
    (cx, cy), (a, b), angle = rect
    if min(a, b) <= 0:
        raise ValueError("degenerate contour: rectangle undefined")
    width, height = max(a, b), min(a, b)
    if a < b:
        angle += 90
    angle = (angle + 90) % 180 - 90
    # OpenCV versions differ in minAreaRect's angle interval and corner origin.
    # Normalize to [0,90) before the original corner-order/midpoint algorithm.
    native_angle = rect[2]
    native_a, native_b = a, b
    while native_angle < 0:
        native_angle += 90
        native_a, native_b = native_b, native_a
    while native_angle >= 90:
        native_angle -= 90
        native_a, native_b = native_b, native_a
    box = cv2.boxPoints(((cx, cy), (native_a, native_b), native_angle))
    return {"width": width, "height": height, "center_x": cx, "center_y": cy,
            "offset_x": cx - shape[1] // 2, "offset_y": cy - shape[0] // 2,
            "angle_degrees": angle}, box


def _native_contour_angle(box, shape):
    # FUN_14008b2e0 rotates the corner ordering, then truncates midpoints.
    points = box.copy()
    if points[0, 1] < points[3, 1] and points[0, 1] < points[2, 1]:
        points = points[[3, 0, 1, 2]]
    left = np.trunc((points[1] + points[0]) * 0.5)
    right = np.trunc((points[3] + points[2]) * 0.5)
    top = np.trunc((points[2] + points[1]) * 0.5)
    bottom = np.trunc((points[3] + points[0]) * 0.5)
    dx, dy = map(float, bottom - top)
    if dx == 0 and dy == 0:
        raise ValueError("coincident native rectangle midpoints: angle undefined")
    angle = math.degrees(math.atan(dy / dx)) if dx else math.copysign(90, dy)
    angle = angle + 90 if angle < 0 else angle - 90
    center = points.mean(axis=0)
    return {"width": float(abs(left[0] - right[0])), "height": float(abs(top[1] - bottom[1])),
            "angle_degrees": angle, "offset_x": float(center[0]) - shape[1] * 0.5,
            "offset_y": float(center[1]) - shape[0] * 0.5}


def _rings(shape, p, center=None):
    inner = _number(p, "inner_radius", lower=0)
    outer = _number(p, "outer_radius", lower=0.001)
    if outer <= inner:
        raise ValueError("outer_radius must exceed inner_radius")
    cx = _number(p, "center_x", shape[1] // 2) if center is None else center[0]
    cy = _number(p, "center_y", shape[0] // 2) if center is None else center[1]
    if cx - outer < 0 or cy - outer < 0 or cx + outer > shape[1] - 1 or cy + outer > shape[0] - 1:
        raise ValueError("ring extends outside image; reading undefined")
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    radius2 = (xx - cx) ** 2 + (yy - cy) ** 2
    inside = radius2 <= inner ** 2
    ring = (radius2 <= outer ** 2) & ~inside
    return inside, ring, (cx, cy, inner, outer)


def _sections(shape, p, *, ink=False):
    axis = _choice(p, "axis", "auto", ("auto", "x", "y"))
    if axis == "auto":
        axis = "y" if shape[0] > shape[1] else "x"
    length = shape[1] if axis == "x" else shape[0]
    count = _number(p, "segments", 4, 1, 1024, True)
    margin = _number(p, "margin", 0, 0, integer=True)
    if length <= 2 * margin + count:
        if ink:
            count, margin = 1, 0
        else:
            raise ValueError("segments and margin leave empty strips")
    bounds = np.linspace(margin, length - margin, count + 1).astype(int)
    return axis, [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]


def _measure(operator, image, gray, valid, p, cancel_event):
    binary = _binary(gray, valid, p)
    output = _display(gray)
    measurements = {}
    details = {}
    h, w = gray.shape
    if operator == "MASK_AVERAGE":
        measurements["mean"] = float(np.mean(_luma(image)[valid]))
    elif operator == "AREA_PERCENT":
        measurements["area_percent"] = math.floor(np.count_nonzero(binary) * 100 / valid.sum() + 0.5)
    elif operator in ("AREA", "CENTROID", "RECT_SIZE", "CONTOUR_ANGLE"):
        retrieval = cv2.RETR_EXTERNAL
        if operator == "AREA":
            retrieval = {"tree": cv2.RETR_TREE, "external": cv2.RETR_EXTERNAL}[
                _choice(p, "retrieval", "tree", ("tree", "external"))]
        contours = _contours(binary, p, retrieval)
        cv2.drawContours(output, contours, -1, (0, 0, 255), 1)
        measurements.update(area=sum(cv2.contourArea(c) for c in contours), contour_count=len(contours))
        if operator == "CENTROID":
            filled = np.zeros_like(binary)
            cv2.drawContours(filled, contours, -1, 255, -1)
            filled[~valid] = 0
            moments = cv2.moments(filled, True)
            if not moments["m00"] or measurements["area"] <= 0:
                raise ValueError("no selected area: centroid undefined")
            cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
            measurements.update(center_x=cx, center_y=cy, offset_x=int(cx) - w // 2, offset_y=int(cy) - h // 2)
            cv2.circle(output, (round(cx), round(cy)), 4, (0, 0, 255), 1)
        elif operator in ("RECT_SIZE", "CONTOUR_ANGLE"):
            geometry, box = _rect_geometry(contours, gray.shape)
            if operator == "CONTOUR_ANGLE":
                geometry.update(_native_contour_angle(box, gray.shape))
            measurements.update(geometry)
            cv2.polylines(output, [np.rint(box).astype(np.int32)], True, (0, 255, 0), 1)
    elif operator in ("MAX_CIRCLE", "CIRCLE_DISTANCE"):
        min_radius = _number(p, "min_radius", 0, 0, 8192, True)
        max_radius = _number(p, "max_radius", 0, 0, 8192, True)
        if max_radius and max_radius < min_radius:
            raise ValueError("max_radius must be >= min_radius")
        circles = cv2.HoughCircles(
            _u8(gray), cv2.HOUGH_GRADIENT, dp=1,
            minDist=_number(p, "circle_min_distance", 100, 1),
            param1=_number(p, "circle_param1", 200, 0.001),
            param2=_number(p, "circle_param2", 10, 0.001),
            minRadius=min_radius, maxRadius=max_radius)
        circles = [] if circles is None else [tuple(map(float, np.rint(c))) for c in circles[0]]
        if len(circles) > 4096:
            raise ValueError("circle count exceeds deterministic bound")
        # The complete circle must lie inside the selected region.
        selected = []
        for cx, cy, radius in circles:
            _checkpoint(cancel_event)
            if cx - radius < 0 or cy - radius < 0 or cx + radius >= w or cy + radius >= h:
                continue
            if not valid.all():
                x0, y0, x1, y1 = map(int, (cx - radius, cy - radius, cx + radius + 1, cy + radius + 1))
                yy, xx = np.ogrid[y0:y1, x0:x1]
                disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
                if not valid[y0:y1, x0:x1][disk].all():
                    continue
            selected.append((cx, cy, radius))
        measurements["circle_count"] = len(selected)
        if operator == "CIRCLE_DISTANCE":
            if len(selected) != 2:
                raise ValueError(f"circle distance needs exactly two circles; found {len(selected)}")
            a, b = selected
            distance = math.hypot(a[0] - b[0], a[1] - b[1])
            if distance <= max(a[2], b[2]):
                raise ValueError("circle centers are not separated")
            measurements["distance"] = int(distance)
        else:
            if not selected:
                raise ValueError("no circle: diameter undefined")
            cx, cy, radius = max(selected, key=lambda c: c[2])
            measurements.update(diameter=2 * radius, radius=radius, center_x=cx, center_y=cy,
                                offset_x=cx - w * 0.5, offset_y=cy - h * 0.5)
        for cx, cy, radius in selected:
            cv2.circle(output, (round(cx), round(cy)), round(radius), (0, 0, 255), 1)
        details["detections"] = [{"center_x": x, "center_y": y, "radius": r} for x, y, r in selected]
    elif operator in ("RING_AVERAGE", "BRIGHTNESS_RING"):
        center = None
        if operator == "BRIGHTNESS_RING":
            detect_radius = _number(p, "detect_radius", lower=0.001, upper=min(h, w) / 2)
            yy, xx = np.ogrid[:h, :w]
            detect = (xx - w // 2) ** 2 + (yy - h // 2) ** 2 <= detect_radius ** 2
            contours = _contours(np.where(detect, binary, 0).astype(np.uint8), {})
            center = (w // 2, h // 2)
            if contours:
                moments = cv2.moments(max(contours, key=cv2.contourArea))
                if moments["m00"]:
                    center = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        inside, ring, (cx, cy, inner, outer) = _rings(gray.shape, p, center)
        region = ring & valid
        if not region.any():
            raise ValueError("ring has no selected pixels")
        if operator == "RING_AVERAGE":
            measurements["mean"] = float(np.mean(_luma(image)[region]))
        else:
            if inner <= 0 or not (inside & valid).any():
                raise ValueError("inner circle has no selected area")
            material = np.asarray((binary > 0) & region, np.uint8) * 255
            # Native width is the geometry of the ring mask, not lit material.
            contours = _contours(region.astype(np.uint8) * 255, {})
            geometry, _ = _rect_geometry(contours, gray.shape)
            measurements.update(
                inner_percent=min(100., np.count_nonzero(binary[inside]) * 100 / (math.pi * inner ** 2)),
                ring_percent=min(100., np.count_nonzero(material) * 100 / (math.pi * (outer ** 2 - inner ** 2))),
                width=geometry["height"])
        measurements.update(center_x=cx, center_y=cy)
        for radius in (inner, outer):
            cv2.circle(output, (round(cx), round(cy)), round(radius), (0, 255, 0), 1)
    elif operator in ("INK", "STRIP"):
        axis, bounds = _sections(gray.shape, p, ink=operator == "INK")
        widths, gaps, coverage, segment_data = [], [], [], []
        for a, b in bounds:
            _checkpoint(cancel_event)
            selection = (slice(None), slice(a, b)) if axis == "x" else (slice(a, b), slice(None))
            segment = binary[selection]
            selected = valid[selection]
            if not selected.any():
                raise ValueError("empty strip mask denominator")
            entry = {"start": a, "end": b}
            if operator == "INK":
                value = np.count_nonzero(segment) * 100.0 / np.count_nonzero(selected)
                coverage.append(value)
                entry["coverage_percent"] = value
            else:
                contours = _contours(segment, p, cv2.RETR_TREE)
                spans = []
                for contour in contours:
                    if cv2.contourArea(contour) <= 0:
                        continue
                    box = cv2.boxPoints(cv2.minAreaRect(contour))
                    transverse = box[:, 1 if axis == "x" else 0]
                    spans.append((float(transverse.min()), float(transverse.max())))
                spans.sort()
                if len(spans) < 2:
                    raise ValueError("strip needs at least two contours for width and gap")
                local_widths = [hi - lo for lo, hi in spans]
                local_gaps = [right[0] - left[1] for left, right in zip(spans, spans[1:])]
                if min(local_gaps) < 0:
                    raise ValueError("overlapping strip contours: gap undefined")
                widths.extend(local_widths)
                gaps.extend(local_gaps)
                entry.update(widths=local_widths, gaps=local_gaps)
            segment_data.append(entry)
            start, end = ((a, 0), (b - 1, h - 1)) if axis == "x" else ((0, a), (w - 1, b - 1))
            cv2.rectangle(output, start, end, (0, 255, 0), 1)
        if operator == "INK":
            a, b = bounds[0][0], bounds[-1][1]
            exact = (gray == 255) & valid
            projection = exact[:, a:b].sum(axis=0) if axis == "x" else exact[a:b].sum(axis=1)
            measurements.update(coverage_percent=min(coverage), projection_min=float(projection.min()))
        else:
            measurements.update(width_min=min(widths), width_max=max(widths), gap_min=min(gaps), gap_max=max(gaps))
        measurements["segment_count"] = len(bounds)
        details["segments"] = segment_data
    elif operator == "LINE":
        low = _number(p, "canny_low", 80, 0, 255)
        high = _number(p, "canny_high", 255, low, 255)
        edges = cv2.Canny(_u8(gray), low, high)
        edges[~valid] = 0
        lines = cv2.HoughLines(edges, _number(p, "rho_resolution", 1, 0.1, 100),
                               math.radians(_number(p, "theta_degrees", 1, 0.1, 90)),
                               _number(p, "hough_threshold", 255, 1, 100000, True))
        lines = [] if lines is None else lines[:, 0]
        if len(lines) > _number(p, "max_lines", 1000, 1, 10000, True):
            raise ValueError("line count exceeds configured bound")
        measurements["line_count"] = len(lines)
        detections = []
        for rho, theta in lines:
            rho, theta = float(rho), float(theta)
            angle = (math.degrees(theta) % 180) - 90
            detections.append({"rho": rho, "angle_degrees": angle})
            cx, cy = math.cos(theta) * rho, math.sin(theta) * rho
            span = max(h, w) * 2
            dx, dy = -math.sin(theta) * span, math.cos(theta) * span
            cv2.line(output, (round(cx + dx), round(cy + dy)), (round(cx - dx), round(cy - dy)),
                     (0, 0, 255), 1)
        if detections:
            measurements.update(detections[0])
        details["detections"] = detections
    elif operator == "CENTER_LINE":
        ys, xs = np.nonzero(binary)
        minimum = _number(p, "min_points", 2, 2, 200000, True)
        if len(xs) < minimum or len(xs) > 200000:
            raise ValueError("line fit point count is undefined or exceeds 200000 bound")
        points = np.column_stack((xs, ys)).astype(np.float32)
        eigenvalues = np.linalg.eigvalsh(np.cov(points.T))
        if eigenvalues[-1] <= 1e-10 or eigenvalues[-1] - eigenvalues[0] <= eigenvalues[-1] * 1e-8:
            raise ValueError("isotropic point distribution: line direction undefined")
        method = _choice(p, "fit_distance", "l2", ("l2", "l1", "huber"))
        vx, vy, cx, cy = map(float, cv2.fitLine(points,
                                              {"l2": cv2.DIST_L2, "l1": cv2.DIST_L1,
                                               "huber": cv2.DIST_HUBER}[method], 0, 0.01, 0.01).ravel())
        rx, ry = _number(p, "reference_x", w // 2), _number(p, "reference_y", h // 2)
        distance = abs(vy * (rx - cx) - vx * (ry - cy)) / math.hypot(vx, vy)
        measurements.update(distance=distance, center_x=cx, center_y=cy,
                            angle_degrees=(math.degrees(math.atan2(vy, vx)) + 90) % 180 - 90)
        cv2.line(output, (round(cx - vx * w), round(cy - vy * w)),
                 (round(cx + vx * w), round(cy + vy * w)), (0, 0, 255), 1)
        details["message"] = "CENTER_LINE independent fitLine and point-line distance design"
    elif operator == "CALIPER":
        axis = _choice(p, "axis", "x", ("x", "y"))
        polarity = _choice(p, "polarity", "bright", ("bright", "dark", "either"))
        threshold = _number(p, "edge_threshold", 10, 0.001, 255)
        sigma = _number(p, "smoothing_sigma", 0, 0, 20)
        dim = 0 if axis == "x" else 1
        denominator = valid.sum(axis=dim)
        if np.any(denominator == 0):
            raise ValueError("caliper contains empty masked scan bins")
        profile = (gray * valid).sum(axis=dim) / denominator
        if len(profile) < 3:
            raise ValueError("caliper scan is too short")
        if sigma:
            profile = cv2.GaussianBlur(profile.reshape(1, -1), (0, 0), sigma).ravel()
        gradient = np.diff(profile)
        edges = []
        # Consecutive derivatives with one sign are one edge, at their centroid.
        for sign in (1, -1):
            active = np.flatnonzero(gradient * sign >= threshold)
            for group in np.split(active, np.flatnonzero(np.diff(active) != 1) + 1):
                if not len(group):
                    continue
                weights = abs(gradient[group])
                edges.append((float(np.average(group + 0.5, weights=weights)), sign, float(weights.sum())))
        edges.sort()
        candidates = []
        for first, second in zip(edges, edges[1:]):
            if first[1] == second[1]:
                continue
            if polarity == "bright" and first[1] != 1 or polarity == "dark" and first[1] != -1:
                continue
            candidates.append((min(first[2], second[2]), first[0], second[0]))
        if not candidates:
            raise ValueError("no paired caliper edges: width undefined")
        _, a, b = max(candidates, key=lambda item: (item[0], -item[1]))
        measurements.update(width=b - a, edge_1=a, edge_2=b)
        for position in (a, b):
            start, end = ((round(position), 0), (round(position), h - 1)) if axis == "x" else (
                (0, round(position)), (w - 1, round(position)))
            cv2.line(output, start, end, (0, 0, 255), 1)
        details["profile"] = profile.tolist()
        details["message"] = "CALIPER independent projected-profile paired-edge design"
    _checkpoint(cancel_event)
    return {"measurements": measurements, "output": output, **details}


def _read_image(value):
    if isinstance(value, np.ndarray):
        return _image(value)
    if isinstance(value, (str, Path)):
        data = np.fromfile(Path(value), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        return _image(image)
    raise ValueError("template image or path is required")


def _templates(templates, config):
    if not isinstance(templates, (tuple, list)) or not 1 <= len(templates) <= 32:
        raise ValueError("provide between 1 and 32 templates")
    masks = config.get("template_masks", {})
    if not isinstance(masks, dict):
        raise ValueError("template_masks must be a dict")
    result = []
    for entry in templates:
        source, mask = entry, None
        if isinstance(entry, dict):
            source, mask = entry.get("image", entry.get("path")), entry.get("mask")
        if isinstance(source, (str, Path)):
            mask = masks.get(str(source), masks.get(Path(source).name, mask))
        template = _gray(_read_image(source))
        if mask is not None:
            mask = _u8(_gray(_read_image(mask)))
            mask = _valid_mask(mask, template.shape, template=True).astype(np.uint8) * 255
        result.append((template, mask))
    return result


def _pyramid(image, template, mask, levels, cancel_event):
    if any(a > b for a, b in zip(template.shape, image.shape)):
        raise ValueError("original template is larger than search image")
    result = [(image, template, mask, 0)]
    for level in range(1, levels + 1):
        _checkpoint(cancel_event)
        if (min(template.shape) + 1) // 2 < 8:
            break
        image, template = cv2.pyrDown(image), cv2.pyrDown(template)
        if mask is not None:
            mask = np.asarray(cv2.pyrDown(mask) > 127, dtype=np.uint8) * 255
            if not mask.any():
                raise ValueError("template mask vanished at pyramid level")
        result.append((image, template, mask, level))
    return result


def _score_map(image, template, mask, method):
    image = np.ascontiguousarray(image, dtype=np.float32)
    template = np.ascontiguousarray(template, dtype=np.float32)
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        raise ValueError("template is larger than search image")
    selected = _valid_mask(mask, template.shape, template=True)
    values = template[selected]
    if method in (4, 5) and np.var(values.astype(np.float64)) <= 1e-10:
        raise ValueError("constant template: coefficient correlation undefined")
    if method in (1, 3) and not np.any(values):
        raise ValueError("zero-energy template: normalized correlation undefined")
    scores = cv2.matchTemplate(image, template, method, mask=mask)
    finite = np.isfinite(scores)
    if method in (1, 3, 5):
        support = selected.astype(np.float32)
        squares = cv2.matchTemplate(image * image, support, cv2.TM_CCORR)
        if method == 5:
            sums = cv2.matchTemplate(image, support, cv2.TM_CCORR)
            energy = squares - sums * sums / support.sum()
            finite &= energy > np.maximum(1e-5, abs(squares) * 1e-6)
        else:
            finite &= squares > 1e-8
    if method in (3, 5):
        scores = np.clip(scores, -1. if method == 5 else 0., 1.)
    elif method in (0, 1):
        scores = np.maximum(scores, 0)
    scores = scores.astype(np.float32)
    scores[~finite] = np.nan
    return scores


def _restrict_search(scores, valid, support, level=0):
    if valid is None:
        return scores
    factor = 1 << level
    # Coarse locations must still contain the original full-size footprint.
    legal_h = (valid.shape[0] - support.shape[0]) // factor + 1
    legal_w = (valid.shape[1] - support.shape[1]) // factor + 1
    scores[max(0, legal_h):] = np.nan
    scores[:, max(0, legal_w):] = np.nan
    if valid.all():
        return scores
    kernel = np.asarray(support > 0, dtype=np.float32)
    coverage = cv2.matchTemplate(valid.astype(np.float32), kernel, cv2.TM_CCORR)
    projected = coverage[::factor, ::factor][:scores.shape[0], :scores.shape[1]]
    allowed = np.zeros(scores.shape, bool)
    allowed[:projected.shape[0], :projected.shape[1]] = projected >= kernel.sum() - 0.01
    scores[~allowed] = np.nan
    return scores


def _best(scores, method):
    finite = np.isfinite(scores)
    if not finite.any():
        raise ValueError("no defined match within the selected search region")
    index = np.argmin(np.where(finite, scores, np.inf)) if method < 2 else np.argmax(
        np.where(finite, scores, -np.inf))
    y, x = np.unravel_index(index, scores.shape)
    return int(x), int(y), float(scores[y, x])


def _match_values(x, y, raw, shape, template_shape, method, level):
    factor = 1 << level
    x, y = x * factor, y * factor
    th, tw = template_shape
    return {"score": raw * 100 if method in (1, 3, 5) else raw, "raw_score": raw,
            "x": x, "y": y, "width": tw, "height": th,
            "offset_x": x + tw // 2 - shape[1] // 2,
            "offset_y": y + th // 2 - shape[0] // 2, "pyramid_level": level}


def _max_window_fraction(numerator, denominator, window_size, min_support):
    height, width = denominator.shape
    size = min(int(window_size), height, width)
    if size < 1:
        return 0., 0, 0
    step = max(1, size // 4)
    ys = np.arange(0, height - size + 1, step, dtype=np.int32)
    xs = np.arange(0, width - size + 1, step, dtype=np.int32)
    if ys[-1] != height - size:
        ys = np.append(ys, height - size)
    if xs[-1] != width - size:
        xs = np.append(xs, width - size)
    numerator_integral = cv2.integral(np.asarray(numerator, np.uint8))
    denominator_integral = cv2.integral(np.asarray(denominator, np.uint8))
    top, left = ys[:, None], xs[None, :]
    bottom, right = top + size, left + size
    numerator_sums = (numerator_integral[bottom, right] - numerator_integral[top, right]
                      - numerator_integral[bottom, left] + numerator_integral[top, left])
    denominator_sums = (denominator_integral[bottom, right] - denominator_integral[top, right]
                        - denominator_integral[bottom, left] + denominator_integral[top, left])
    valid = denominator_sums >= min_support
    if not valid.any():
        return 0., 0, 0
    fractions = np.divide(numerator_sums, denominator_sums,
                          out=np.zeros(denominator_sums.shape, np.float32), where=valid)
    index = int(np.argmax(fractions))
    y, x = np.unravel_index(index, fractions.shape)
    return float(fractions[y, x]), int(xs[x]), int(ys[y])


def match_template(image, template, *, method=5, pyramid_levels=0, mask=None,
                   search_mask=None, cancel_event=None):
    """Native coarsest-legal-level matcher with template and search support.

    Normalized methods return percentages. SQDIFF always minimizes. Raises
    ValueError for invalid/undefined data and InterruptedError on cancellation.
    """
    _checkpoint(cancel_event)
    source_u8 = isinstance(image, np.ndarray) and image.dtype == np.uint8
    template_u8 = isinstance(template, np.ndarray) and template.dtype == np.uint8
    image, template = _gray(image), _gray(template)
    # buildPyramid preserves the native input depth, including uint8 rounding.
    if source_u8:
        image = _u8(image)
    if template_u8:
        template = _u8(template)
    method = _number({"method": method}, "method", 5, 0, 5, True)
    levels = _number({"pyramid_levels": pyramid_levels}, "pyramid_levels", 0, 0, 8, True)
    valid = _valid_mask(search_mask, image.shape)
    if mask is not None:
        mask = _valid_mask(mask, template.shape, template=True).astype(np.uint8) * 255
    search, reduced, reduced_mask, level = _pyramid(image, template, mask, levels, cancel_event)[-1]
    scores = _score_map(search, reduced, reduced_mask, method)
    support = np.ones(template.shape, np.uint8) if mask is None else mask
    scores = _restrict_search(scores, valid, support, level)
    x, y, raw = _best(scores, method)
    _checkpoint(cancel_event)
    return _match_values(x, y, raw, image.shape, template.shape, method, level)


def validate_template_content(image, template, match, settings=None, *, mask=None,
                              search_mask=None, cancel_event=None, source="raw_grayscale",
                              absence=False, photometric=True):
    """Inspect full-resolution content after localization, keeping its score.

    Pixel differences use absolute grayscale residuals without fitting away
    brightness changes. Global ratios are paired with overlapping local
    windows so a small occlusion cannot be diluted by blank template area.
    Edge loss counts reference Canny pixels lacking a current edge within the
    explicitly configured pixel distance. A template mask defines inspected
    support; no reference edges means no edge score.
    Pyramid quantization is resolved only within one coarse pixel of the
    reported position; that position, its score and its limits stay unchanged.
    """
    options = template_validation_settings(settings)
    evidence = {"settings": options, "source": source,
                "settings_source": "default_on_missing_key" if settings is None else "explicit_extension",
                "status": "absence_mode" if absence else "complete" if options["enabled"] else "disabled"}
    if absence or not options["enabled"]:
        return {"measurements": {}, "checks": [], "template_validation": evidence,
                "message": "content validation: " + evidence["status"]}
    _checkpoint(cancel_event)
    gray, reference = _gray(image), _gray(template)
    selected = _valid_mask(mask, reference.shape, template=True)
    valid = _valid_mask(search_mask, gray.shape)
    height, width = reference.shape
    x, y = int(match["x"]), int(match["y"])
    level = _number(match, "pyramid_level", 0, 0, 8, True)
    radius = (1 << level) - 1
    if radius:
        left, top = max(0, x - radius), max(0, y - radius)
        right = min(gray.shape[1], x + width + radius)
        bottom = min(gray.shape[0], y + height + radius)
        local = gray[top:bottom, left:right]
        local_valid = valid[top:bottom, left:right]
        support = selected.astype(np.uint8) * 255
        scores = _restrict_search(_score_map(local, reference, support, 0), local_valid, support)
        dx, dy, _ = _best(scores, 0)
        x, y = left + dx, top + dy
    if (x < 0 or y < 0 or x + width > gray.shape[1] or y + height > gray.shape[0]
            or not valid[y:y + height, x:x + width][selected].all()):
        raise ValueError("content validation footprint exceeds selected search support")
    patch = gray[y:y + height, x:x + width]
    total = int(selected.sum())
    values = {"validation_x": x, "validation_y": y, "validation_search_radius": radius,
              "validation_pixels": total}
    checks = []
    if photometric:
        difference = np.abs(patch - reference)
        bad = selected & (difference > options["difference_threshold"])
        bad_count = int(bad.sum())
        values.update(bad_pixels=bad_count, bad_fraction=bad_count / total,
                      mean_abs_difference=float(difference[selected].mean(dtype=np.float64)))
        checks.append({"name": "bad_fraction", "label": "\u7070\u5ea6\u5dee\u5f02\u50cf\u7d20\u5360\u6bd4\uff080..1\uff09",
                       "value": values["bad_fraction"], "lower": 0., "upper": options["max_bad_fraction"],
                       "passed": values["bad_fraction"] <= options["max_bad_fraction"]})
        local_bad, local_bad_x, local_bad_y = _max_window_fraction(
            bad, selected, options["local_window_size"], max(8, options["local_window_size"]))
        values.update(local_bad_fraction_max=local_bad, local_bad_x=local_bad_x,
                      local_bad_y=local_bad_y)
        checks.append({"name": "local_bad_fraction_max",
                       "label": f"\u5c40\u90e8\u7070\u5dee\u6700\u5927\u5360\u6bd4\uff08{local_bad_x},{local_bad_y}\uff09",
                       "value": local_bad, "lower": 0.,
                       "upper": options["max_local_bad_fraction"],
                       "passed": local_bad <= options["max_local_bad_fraction"]})
    else:
        evidence["photometric_status"] = "not_applicable_edge_matching"
    _checkpoint(cancel_event)
    threshold = options["edge_threshold"]
    reference_edges = cv2.Canny(_u8(reference), threshold, 2 * threshold)
    patch_edges = cv2.Canny(_u8(patch), threshold, 2 * threshold)
    edge_support = cv2.erode(selected.astype(np.uint8), np.ones((3, 3), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    reference_edges = (reference_edges > 0) & edge_support
    edge_count = int(reference_edges.sum())
    values["reference_edge_pixels"] = edge_count
    if edge_count:
        tolerance = options["edge_tolerance"]
        if tolerance:
            patch_edges = cv2.dilate(patch_edges, np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8))
        lost_edges = reference_edges & (patch_edges == 0)
        lost_count = int(np.count_nonzero(lost_edges))
        values.update(lost_edge_pixels=lost_count, edge_loss_fraction=lost_count / edge_count)
        checks.append({"name": "edge_loss_fraction", "label": "\u53c2\u8003\u8fb9\u7f18\u7f3a\u5931\u5360\u6bd4\uff080..1\uff09",
                       "value": values["edge_loss_fraction"], "lower": 0.,
                       "upper": options["max_edge_loss_fraction"],
                       "passed": values["edge_loss_fraction"] <= options["max_edge_loss_fraction"]})
        local_edge_loss, local_edge_x, local_edge_y = _max_window_fraction(
            lost_edges, reference_edges, options["local_window_size"], 8)
        values.update(local_edge_loss_fraction_max=local_edge_loss,
                      local_edge_loss_x=local_edge_x, local_edge_loss_y=local_edge_y)
        checks.append({"name": "local_edge_loss_fraction_max",
                       "label": f"\u5c40\u90e8\u8fb9\u7f18\u6700\u5927\u7f3a\u5931\u5360\u6bd4\uff08{local_edge_x},{local_edge_y}\uff09",
                       "value": local_edge_loss, "lower": 0.,
                       "upper": options["max_local_edge_loss_fraction"],
                       "passed": local_edge_loss <= options["max_local_edge_loss_fraction"]})
    else:
        evidence["edge_status"] = "no_reference_edges"
    _checkpoint(cancel_event)
    summary = "; ".join(f"{check['name']}={check['value']:.6g} <= {check['upper']:g}" for check in checks)
    return {"measurements": values, "checks": checks, "template_validation": evidence,
            "message": "content validation: " + summary}


def _rotate(template, mask, angle):
    if angle % 90 == 0:
        turns = round(angle / 90) % 4
        rotated = np.ascontiguousarray(np.rot90(template, turns))
        rotated_mask = None if mask is None else np.ascontiguousarray(np.rot90(mask, turns))
        return rotated, rotated_mask
    h, w = template.shape
    cosine, sine = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
    nw, nh = math.ceil(w * cosine + h * sine), math.ceil(h * cosine + w * sine)
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
    matrix[:, 2] += ((nw - w) / 2, (nh - h) / 2)
    rotated = cv2.warpAffine(template, matrix, (nw, nh), flags=cv2.INTER_LINEAR)
    rotated_mask = None if mask is None else cv2.warpAffine(mask, matrix, (nw, nh), flags=cv2.INTER_NEAREST)
    return rotated, rotated_mask


def _edge_scores(image, template, mask, p):
    low = _number(p, "canny_low", 80, 0, 255)
    high = _number(p, "canny_high", 160, low, 255)
    edges = cv2.Canny(_u8(template), low, high)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("template has no edge contour")
    support = np.zeros_like(edges)
    cv2.drawContours(support, contours, -1, 255, 1)
    if mask is not None:
        support[mask <= 127] = 0
    points = cv2.findNonZero(support)
    if points is None:
        raise ValueError("template mask removes every edge")
    _, _, bw, bh = cv2.boundingRect(points)
    if bw < template.shape[1] / 4 or bh < template.shape[0] / 4:
        raise ValueError("template edge bounding box is smaller than one quarter")
    limit = _number(p, "max_edge_points", 20000, 2, 100000, True)
    if len(points) > limit:
        raise ValueError("template edge points exceed configured bound")

    def directions(gray):
        gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        magnitude = cv2.magnitude(gx, gy)
        magnitude[magnitude < 1e-8] = 1
        return np.dstack((gx / magnitude, gy / magnitude))

    source_grad, template_grad = directions(image), directions(template)
    source_energy = np.sum(source_grad * source_grad, axis=2)
    if not np.any(source_energy > 0.5):
        raise ValueError("search image has no defined gradient directions")
    actual = (support > 0) & (np.linalg.norm(template_grad, axis=2) > 0.5)
    if not actual.any():
        raise ValueError("template gradients are undefined")
    template_grad *= actual[:, :, None]
    scores = cv2.matchTemplate(source_grad, template_grad, cv2.TM_CCORR) / actual.sum()
    evidence = cv2.matchTemplate(source_energy, actual.astype(np.float32), cv2.TM_CCORR)
    scores[evidence < 0.5] = np.nan
    return np.clip(scores, -1, 1).astype(np.float32), actual.astype(np.uint8)


def _count_matches(gray, template_list, valid, p, cancel_event):
    minimum = _number(p, "score_min", 80, -100, 100)
    maximum = _number(p, "score_max", 100, minimum, 100.01)
    overlap = _number(p, "overlap_ratio", 0.3, 0, 1)
    max_matches = _number(p, "max_matches", 1000, 1, 10000, True)
    levels = _number(p, "pyramid_levels", 0, 0, 8, True)
    detections, best_score = [], None
    iterations = 0
    for index, (template, mask) in enumerate(template_list):
        th, tw = template.shape
        support = np.ones(template.shape, np.uint8) if mask is None else mask
        for search, reduced, reduced_mask, level in reversed(_pyramid(gray, template, mask, levels, cancel_event)):
            _checkpoint(cancel_event)
            scores = _restrict_search(_score_map(search, reduced, reduced_mask, 5), valid, support, level)
            finite = np.isfinite(scores)
            if finite.any():
                score = float(np.max(scores[finite]) * 100)
                best_score = score if best_score is None else max(best_score, score)
            indices = np.flatnonzero(np.isfinite(scores) & (scores >= minimum / 100))
            if len(indices) > 200000:
                raise ValueError("count candidate work exceeds deterministic bound")
            order = np.argsort(-scores.ravel()[indices], kind="stable")
            for candidate_index in indices[order]:
                _checkpoint(cancel_event)
                y, x = map(int, np.unravel_index(candidate_index, scores.shape))
                raw = float(scores[y, x])
                if not math.isfinite(raw):
                    continue
                score = raw * 100
                iterations += 1
                if iterations > 20000:
                    raise ValueError("candidate search exceeds deterministic bound")
                # Always remove the peak, including peaks above score_max.
                rh, rw = reduced.shape
                scores[max(0, y - rh // 2):min(scores.shape[0], y + rh // 2 + 1),
                       max(0, x - rw // 2):min(scores.shape[1], x + rw // 2 + 1)] = np.nan
                if score > maximum:
                    continue
                xx, yy = x * (1 << level), y * (1 << level)
                candidate = {"x": xx, "y": yy, "width": tw, "height": th,
                             "score": score, "template_index": index, "pyramid_level": level}
                suppressed = False
                for old in detections:
                    intersection = max(0, min(xx + tw, old["x"] + old["width"]) - max(xx, old["x"])) * max(
                        0, min(yy + th, old["y"] + old["height"]) - max(yy, old["y"]))
                    if intersection / min(tw * th, old["width"] * old["height"]) > overlap:
                        suppressed = True
                        break
                if not suppressed:
                    if len(detections) >= max_matches:
                        raise ValueError("count exceeds max_matches; result would be truncated")
                    detections.append(candidate)
    output = _display(gray)
    for item in detections:
        cv2.rectangle(output, (item["x"], item["y"]),
                      (item["x"] + item["width"] - 1, item["y"] + item["height"] - 1), (0, 0, 255), 1)
    measurements = {"count": len(detections)}
    if best_score is not None:
        measurements["score"] = best_score
    return {"measurements": measurements, "output": output, "detections": detections}


def _aligned_diff(gray, template, template_mask, valid, p, cancel_event):
    alignment = _choice(p, "alignment", "translation", ("none", "translation", "sift"))
    method = _number(p, "method", 5, 0, 5, True)
    h, w = template.shape
    selected = _valid_mask(template_mask, template.shape, template=True)
    measurements = {}
    if alignment == "none":
        if gray.shape != template.shape:
            raise ValueError("alignment=none requires equal template/image dimensions")
        aligned = gray.copy()
        selected &= valid
    elif alignment == "translation":
        levels = _number(p, "pyramid_levels", 0, 0, 8, True)
        search, reduced, reduced_mask, level = _pyramid(gray, template, template_mask, levels, cancel_event)[-1]
        support = np.ones(template.shape, np.uint8) if template_mask is None else template_mask
        scores = _restrict_search(_score_map(search, reduced, reduced_mask, method), valid, support, level)
        x, y, raw = _best(scores, method)
        measurements.update(_match_values(x, y, raw, gray.shape, template.shape, method, level))
        x, y = measurements["x"], measurements["y"]
        aligned = gray[y:y + h, x:x + w].copy()
        selected &= valid[y:y + h, x:x + w]
    else:
        sift = cv2.SIFT_create(nfeatures=4000)
        key_t, desc_t = sift.detectAndCompute(_u8(template), selected.astype(np.uint8) * 255)
        key_s, desc_s = sift.detectAndCompute(_u8(gray), valid.astype(np.uint8) * 255)
        _checkpoint(cancel_event)
        if desc_t is None or desc_s is None or min(len(desc_t), len(desc_s)) < 4:
            raise ValueError("insufficient SIFT features for a defined alignment")
        ratio = _number(p, "sift_ratio", 0.75, 0.01, 0.99)
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_t, desc_s, k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
        if len(good) < 4:
            raise ValueError("insufficient SIFT correspondences")
        source = np.float32([key_t[m.queryIdx].pt for m in good])
        target = np.float32([key_s[m.trainIdx].pt for m in good])
        homography, inliers = cv2.findHomography(source, target, cv2.RANSAC,
                                                _number(p, "ransac_threshold", 3, 0.1, 100),
                                                maxIters=2000, confidence=0.995)
        if (homography is None or not np.isfinite(homography).all() or inliers is None
                or int(inliers.sum()) < 4 or abs(np.linalg.det(homography)) < 1e-10):
            raise ValueError("SIFT homography is undefined")
        inverse = np.linalg.inv(homography)
        aligned = cv2.warpPerspective(gray, inverse, (w, h))
        coverage = cv2.warpPerspective(valid.astype(np.float32), inverse, (w, h))
        if np.any(coverage[selected] < 0.999):
            raise ValueError("SIFT alignment includes pixels outside the selected image")
        measurements["inlier_count"] = int(inliers.sum())
        measurements["angle_degrees"] = math.degrees(math.atan2(homography[1, 0], homography[0, 0]))
    if not selected.any():
        raise ValueError("no valid pixels in aligned difference")
    _checkpoint(cancel_event)
    score = _best(_score_map(aligned, template, selected.astype(np.uint8) * 255, method), method)[2]
    measurements.update(score=score * 100 if method in (1, 3, 5) else score, raw_score=score)
    difference = cv2.absdiff(aligned, template)
    threshold = _number(p, "diff_threshold", 30, 0, 255)
    binary = np.asarray((difference > threshold) & selected, np.uint8) * 255
    kernel = _number(p, "median_kernel", 1, 1, 31, True)
    if kernel % 2 != 1:
        raise ValueError("median_kernel must be odd")
    if kernel > 1:
        binary = cv2.medianBlur(binary, kernel)
        binary[~selected] = 0
    contours = _contours(binary, {})
    measurements["defect_area"] = sum(cv2.contourArea(c) for c in contours)
    output = _display(aligned)
    cv2.drawContours(output, contours, -1, (0, 0, 255), -1)
    return {"measurements": measurements, "output": output, "defect_mask": binary,
            "message": f"TEMPLATE_DIFF {alignment} alignment; contour defect area"}


def _template_engine(operator, gray, valid, config, templates, cancel_event, inspection_image=None):
    p = config.get("parameters", {})
    template_list = _templates(templates, config)
    if operator == "COUNTMATCH":
        return _count_matches(gray, template_list, valid, p, cancel_event)
    if operator == "TEMPLATE_DIFF":
        candidates, errors = [], []
        for index, (template, mask) in enumerate(template_list):
            _checkpoint(cancel_event)
            try:
                result = _aligned_diff(gray, template, mask, valid, p, cancel_event)
                result["measurements"]["template_index"] = index
                candidates.append(result)
                if _finish(operator, result, config)["result"] == "OK":
                    return result
            except (ValueError, cv2.error) as error:
                errors.append(str(error))
        if candidates:
            return min(candidates, key=lambda item: item["measurements"]["defect_area"])
        raise ValueError("no defined template difference: " + "; ".join(errors))
    method = _number(p, "method", 5, 0, 5, True)
    levels = _number(p, "pyramid_levels", 0, 0, 8, True)
    if "template_validation" in config and not isinstance(config["template_validation"], dict):
        raise ValueError("template_validation must be an object")
    validation_enabled = template_validation_settings(config.get("template_validation"))["enabled"]
    angles = [0.]
    if operator == "TEMPLATEMATCHCIRCLE":
        angle_range = _number(p, "angle_range", 10, 0, 360)
        step = _number(p, "angle_step", 1, 0, 360) or 1.
        maximum = _number(p, "max_angles", 181, 1, 721, True)
        count = max(1, math.ceil(2 * angle_range / step))
        if count > maximum or count * len(template_list) > 1442:
            raise ValueError("rotation search exceeds deterministic angle bound")
        angles = [0.] if not angle_range else [-angle_range + step * n for n in range(count)]
    work = gray.size * len(template_list) * len(angles)
    if work > MAX_MATCH_WORK:
        raise ValueError("template search work exceeds deterministic bound; reduce ROI or angle count")
    candidates = []
    passing = []
    errors = []
    for index, (template, mask) in enumerate(template_list):
        template_best = None
        if operator == "TEMPLATEMATCHCIRCLE" and method in (4, 5):
            selected = _valid_mask(mask, template.shape, template=True)
            if np.var(template[selected].astype(np.float64)) <= 1e-10:
                errors.append("constant original template: coefficient correlation undefined")
                continue
        for angle in angles:
            _checkpoint(cancel_event)
            rotated, rotated_mask = _rotate(template, mask, angle)
            if any(a > b for a, b in zip(rotated.shape, gray.shape)):
                continue
            try:
                if operator == "EDGETEMPLATEMATCH":
                    scores, support = _edge_scores(gray, rotated, rotated_mask, p)
                    level, chosen_method = 0, 5
                else:
                    search, reduced, reduced_mask, level = _pyramid(
                        gray, rotated, rotated_mask, levels, cancel_event)[-1]
                    scores = _score_map(search, reduced, reduced_mask, method)
                    support = np.ones(rotated.shape, np.uint8) if rotated_mask is None else rotated_mask
                    chosen_method = method
                scores = _restrict_search(scores, valid, support, level)
                x, y, raw = _best(scores, chosen_method)
                values = _match_values(x, y, raw, gray.shape, rotated.shape, chosen_method, level)
                values.update(angle_degrees=angle, template_index=index)
                if template_best is None or (raw < template_best["raw_score"] if chosen_method < 2
                                             else raw > template_best["raw_score"]):
                    template_best = values
            except ValueError as error:
                errors.append(str(error))
        if template_best is None:
            continue
        inspection, raw_template, validation_mask = gray, template, mask
        if validation_enabled:
            entry = templates[index]
            raw_template = entry.get("raw_image", entry.get("image", entry.get("path"))) if isinstance(entry, dict) else entry
            raw_template = _gray(_read_image(raw_template))
            inspection = gray if inspection_image is None else _gray(inspection_image)
            if raw_template.shape != template.shape or inspection.shape != gray.shape:
                raise ValueError("content validation requires size-preserving preprocessing")
            raw_template, validation_mask = _rotate(
                raw_template, mask if mask is not None else np.full(template.shape, 255, np.uint8),
                template_best["angle_degrees"])
        validation = validate_template_content(
            inspection, raw_template, template_best, config.get("template_validation"),
            mask=validation_mask, search_mask=valid, cancel_event=cancel_event,
            source="raw_grayscale" if inspection_image is not None else "matched_grayscale_input",
            photometric=operator != "EDGETEMPLATEMATCH")
        payload = {"measurements": {**template_best, **validation["measurements"]},
                   "checks": validation["checks"], "template_validation": validation["template_validation"],
                   "message": f"{operator} measured; " + validation["message"]}
        candidates.append(payload)
        if _finish(operator, payload, config)["result"] == "OK":
            passing.append(payload)
    if not candidates:
        raise ValueError("no defined template match: " + "; ".join(dict.fromkeys(errors)))
    # Disabled validation preserves legacy best-score selection before limits.
    eligible = passing if validation_enabled and passing else candidates
    best = (min if method < 2 and operator != "EDGETEMPLATEMATCH" else max)(
        eligible, key=lambda item: item["measurements"]["raw_score"])
    _checkpoint(cancel_event)
    output = _display(gray)
    x, y, w, h = (int(best["measurements"][name]) for name in ("x", "y", "width", "height"))
    cv2.rectangle(output, (x, y), (x + w - 1, y + h - 1), (0, 0, 255), 1)
    return {**best, "output": output}


def evaluate(operator: str, image: np.ndarray, config: dict, templates: tuple = (),
             mask=None, cancel_event=None, inspection_image=None) -> dict | None:
    """Evaluate one operator using explicit parameters and inclusive limits."""
    name = operator.upper() if isinstance(operator, str) else ""
    if name not in REQUIRED_METRICS:
        return None
    try:
        _checkpoint(cancel_event)
        if not isinstance(config, dict) or not isinstance(config.get("parameters", {}), dict):
            raise ValueError("config and parameters must be dicts")
        _image(image)
        valid = _valid_mask(mask, image.shape[:2])
        if name in ("COLOR_DIFF", "COLOR_DIFFERENCE"):
            payload = _color_difference(image, valid, config, cancel_event)
        elif name == "COLORANALYSISHSV":
            payload = _hsv_range(image, valid, config.get("parameters", {}), cancel_event)
        elif name == "GRIDCIRCLEAREA":
            payload = _grid_circle_area(image, valid, config, cancel_event)
        elif name in ("TEMPLATEMATCHCIRCLE", "EDGETEMPLATEMATCH", "COUNTMATCH", "TEMPLATE_DIFF"):
            gray = _gray(image)
            payload = _template_engine(name, gray, valid, config, templates, cancel_event,
                                       inspection_image=inspection_image)
        else:
            gray = _gray(image)
            payload = _measure(name, image, gray, valid, config.get("parameters", {}), cancel_event)
        _checkpoint(cancel_event)
        return _finish(name, payload, config)
    except (ValueError, TypeError, OverflowError, OSError, cv2.error, InterruptedError, np.linalg.LinAlgError) as error:
        return {"result": "PREVIEW", "metric": None, "message": str(error),
                "measurements": {}, "checks": []}
