"""Versioned recipe extensions, region masks and component-local dependencies."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np


def roi_angle(extensions):
    """Manual clockwise screen angle; absent is the unchanged native path."""
    value = extensions.get("roi_angle", 0)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not -180 <= value <= 180):
        raise ValueError("roi_angle must be a finite number in [-180, 180] degrees.")
    return float(value)


def roi_affine(rect, angle, center=None):
    """Map local ROI edge coordinates to image edges, clockwise around center."""
    values = np.asarray(rect, dtype=np.float64)
    if (values.shape != (4,) or not np.isfinite(values).all()
            or values[2] <= values[0] or values[3] <= values[1]):
        raise ValueError("Invalid rotated ROI rectangle.")
    width, height = values[2:] - values[:2]
    center = np.asarray(center if center is not None else
                        (values[:2] + values[2:]) / 2, dtype=np.float64)
    if center.shape != (2,) or not np.isfinite(center).all() or not math.isfinite(angle):
        raise ValueError("Invalid rotated ROI center or angle.")
    matrix = cv2.getRotationMatrix2D((0, 0), -float(angle), 1)
    matrix[np.abs(matrix) < 1e-14] = 0
    matrix[:, 2] = center - matrix[:, :2] @ np.array([width / 2, height / 2])
    return matrix


def validate_rotated_roi(rect, angle, image_size=None, center=None):
    """Reject partial rotated footprints, never clip them into a different ROI."""
    matrix = roi_affine(rect, angle, center)
    width, height = rect[2] - rect[0], rect[3] - rect[1]
    if width * height > 16_777_216 or max(width, height) > 8192:
        raise ValueError("Rotated ROI exceeds the 8192-side / 16777216-pixel bound.")
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64)
    corners = corners @ matrix[:, :2].T + matrix[:, 2]
    if image_size is not None:
        size = np.asarray(image_size, dtype=np.float64)
        if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("Invalid image dimensions for rotated ROI.")
        if np.any(corners < -1e-7) or np.any(corners > size + 1e-7):
            raise ValueError("The complete rotated ROI must lie inside the image.")
    elif np.any(corners < -1e-7):
        raise ValueError("The rotated ROI extends beyond the image origin.")
    return matrix


def sample_roi(image, spec, correction=None):
    """Return upright pixels, edge affine and pixel-center sampling affine.

    Mark theta is counterclockwise in screen coordinates, so the composed
    clockwise angle is roi_angle - theta. Mark scale moves the center only.
    Native zero-angle handling remains the caller's responsibility.
    """
    angle = roi_angle(spec.extensions)
    if correction is not None:
        angle -= correction["angle_degrees"]
    width, height = spec.x2 - spec.x1, spec.y2 - spec.y1
    if (width * height > 16_777_216 or max(width, height) > 8192
            or min(width, height) <= 0):
        raise ValueError("Rotated ROI exceeds the 8192-side / 16777216-pixel bound.")
    center = None
    if correction is not None:
        nominal = np.array([(spec.x1 + spec.x2) / 2, (spec.y1 + spec.y2) / 2])
        # Engine corrections map the native center, which may differ from ROI edges.
        # Move that reference to the edge center before applying the manual angle.
        native = np.asarray(spec.center if spec.center is not None else nominal)
        transform = cv2.getRotationMatrix2D(
            (0, 0), correction["angle_degrees"], correction["scale"])[:, :2]
        center = np.asarray(correction["center"]) + transform @ (nominal - native)
    mapping = validate_rotated_roi(spec.rect, angle, image.shape[1::-1], center)
    sampling = mapping.copy()
    # Recipe endpoints describe pixel edges; OpenCV samples integer pixel centers.
    sampling[:, 2] += mapping[:, :2] @ np.array([.5, .5]) - .5
    roi = cv2.warpAffine(
        image, sampling, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE)
    if image.ndim == 3 and roi.ndim == 2:
        roi = roi[:, :, None]
    return roi, mapping, sampling


def parse_extensions(text):
    if text is None:
        return {}
    if not isinstance(text, str) or len(text) > 262144:
        raise ValueError("Invalid recipe extension size")

    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError(f"Duplicate extension field: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"Nonfinite extension value: {value}")

    data = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Recipe extension version must be 1")

    def check(value, depth=0):
        if depth > 16:
            raise ValueError("Recipe extensions are too deeply nested")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Nonfinite recipe value")
        if isinstance(value, dict):
            for child in value.values():
                check(child, depth + 1)
        elif isinstance(value, list):
            for child in value:
                check(child, depth + 1)
    check(data)
    roi_angle(data)
    for key in ("geometry", "parameters", "limits", "sam", "depth", "template_masks"):
        if key in data and not isinstance(data[key], dict):
            raise ValueError(f"{key} must be an object")
    return data


def asset_path(root, relative):
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("Asset filename is missing")
    root = Path(root).resolve()
    candidate = Path(relative)
    if candidate.is_absolute():
        raise ValueError("Recipe assets must use a relative path")
    candidate = (root / candidate).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise ValueError("Recipe asset is missing or outside the recipe directory")
    return candidate


def native_geometry(spec):
    if spec.shape == 2:
        return {"kind": "ellipse", "native": True}
    if spec.shape not in {3, 4}:
        return None
    fields = spec.raw_app_data.split(",")
    if len(fields) < 39:
        raise ValueError("Native polygon coordinate fields are missing")
    flags, coordinates = fields[37].split(":"), fields[38].split(":")
    points = []
    for flag, coordinate in zip(flags[:1024], coordinates[:1024]):
        if flag in {"", "0"}:
            break
        if flag not in {"1", "true"} or not coordinate:
            raise ValueError("Native polygon flags or coordinates are invalid")
        pair = coordinate.split("*")
        if len(pair) != 2:
            raise ValueError("Native polygon coordinates require x*y pairs")
        point = [float(np.float32(float(value))) for value in pair]
        if not all(math.isfinite(value) for value in point):
            raise ValueError("Native polygon coordinates must be finite")
        points.append(point)
    if len(points) < 3:
        raise ValueError("Native polygon has fewer than three enabled vertices")
    return {"kind": "polygon", "points": points, "native": True}


def region_mask(spec, shape, root=None):
    height, width = shape[:2]
    geometry = spec.extensions.get("geometry", {})
    kind = geometry.get("kind", "rectangle")
    if kind not in {"rectangle", "ellipse", "circle", "polygon", "mask"}:
        raise ValueError("Unknown region shape")
    if kind == "rectangle" and not geometry.get("mask"):
        return None
    mask = np.zeros((height, width), np.uint8)
    if kind == "ellipse" and geometry.get("native") is True:
        cv2.ellipse(mask, (width // 2, height // 2), (width // 2, height // 2),
                    0, 0, 360, 255, -1, cv2.LINE_8)
    elif kind in {"ellipse", "circle"}:
        # Pixel-center coordinates keep opposite edges symmetric.
        yy, xx = np.ogrid[:height, :width]
        rx, ry = width / 2.0, height / 2.0
        if kind == "circle":
            rx = ry = min(rx, ry)
        inside = ((xx - (width - 1) / 2) / rx) ** 2 + ((yy - (height - 1) / 2) / ry) ** 2 <= 1
        mask[inside] = 255
    elif kind == "polygon":
        points = np.asarray(geometry.get("points"), dtype=np.float64)
        if points.ndim != 2 or points.shape[1:] != (2,) or not 3 <= len(points) <= 4096:
            raise ValueError("Polygon needs 3..4096 points")
        if not np.isfinite(points).all():
            raise ValueError("Polygon points must be finite")
        origin = [spec.rect[0], spec.rect[1]]
        if geometry.get("native") is True:
            origin = [spec.center[0] - width / 2, spec.center[1] - height / 2]
        points = (points - np.array(origin)).astype(np.float32)
        if np.any(points < 0) or np.any(points[:, 0] > width) or np.any(points[:, 1] > height):
            raise ValueError("Polygon points lie outside the window")
        # Polygon validity prevents self-crossing shapes from changing area semantics.
        from shapely.geometry import Polygon
        polygon = Polygon(points)
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError("Polygon is empty or self-intersecting")
        cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 255)
    else:
        mask[:] = 255
    filename = geometry.get("mask")
    if kind == "mask" and not filename:
        raise ValueError("Region mask file is missing")
    if filename:
        path = asset_path(root, filename)
        imported = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
        if imported is None or imported.shape != mask.shape:
            raise ValueError("Region mask dimensions must match the window")
        mask[imported == 0] = 0
    if cv2.countNonZero(mask) == 0:
        raise ValueError("Region has no selected pixels")
    return mask


def position_slots(spec):
    fields = spec.raw_app_data.split(",")
    result = []
    for index in (47, 48):
        raw = fields[index] if len(fields) > index else "0"
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError("Invalid position slot") from None
        if not math.isfinite(value) or not value.is_integer() or not 0 <= value <= 8:
            raise ValueError("Position slot must be an integer from 0 to 8")
        result.append(int(value))
    return tuple(result)


def slot_key(spec, slot):
    return spec.component_id, spec.camera, spec.inspection, slot


def dependency_order(specs):
    """Stable topological ordering; no offsets carry across components or runs."""
    producers, slots, errors = {}, {}, {}
    for spec in specs:
        try:
            slots[spec.index] = position_slots(spec)
            output = slots[spec.index][1]
            if output:
                key = slot_key(spec, output)
                if key in producers:
                    errors[spec.index] = errors[producers[key].index] = "位置槽位存在多个输出窗口"
                else:
                    producers[key] = spec
        except ValueError as exc:
            errors[spec.index] = str(exc)
    dependencies = {}
    for spec in specs:
        input_slot = slots.get(spec.index, (0, 0))[0]
        producer = producers.get(slot_key(spec, input_slot)) if input_slot else None
        if input_slot and producer is None:
            errors[spec.index] = "输入位置槽位没有同元件的输出窗口"
        dependencies[spec.index] = {producer.index} if producer is not None else set()
    ordered, pending = [], list(specs)
    while pending:
        ready = [spec for spec in pending if not dependencies[spec.index]]
        if not ready:
            for spec in pending:
                errors[spec.index] = "位置槽位依赖形成循环"
            ordered.extend(pending)
            break
        for spec in ready:
            ordered.append(spec)
            pending.remove(spec)
            for deps in dependencies.values():
                deps.discard(spec.index)
    return ordered, errors
