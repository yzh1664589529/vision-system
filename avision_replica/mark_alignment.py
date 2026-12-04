"""Pure Mark geometry and per-window crop helpers.

The formulas follow FUN_140021810, FUN_1400cf940, and FUN_1400a1f20.
All rectangles are (left, top, right, bottom), with exclusive right/bottom.
Component grouping, recipe parsing, and inspection decisions belong to callers.
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np


Point = tuple[float, float]
Rect = tuple[int, int, int, int]
Correction = dict[str, float | Point]


def _point(value: Sequence[float], name: str) -> Point:
    try:
        x, y = value
        point = (float(x), float(y))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain two finite numbers") from exc
    if not all(math.isfinite(v) for v in point):
        raise ValueError(f"{name} must contain two finite numbers")
    return point


def _size(size: Sequence[int]) -> tuple[int, int]:
    width, height = _point(size, "size")
    if any(v <= 0 or not v.is_integer() or v > 2147483647 for v in (width, height)):
        raise ValueError("size must contain positive native integer dimensions")
    return int(width), int(height)


def _angle(theta: float) -> float:
    try:
        theta = float(theta)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("angle must be finite") from exc
    if not math.isfinite(theta):
        raise ValueError("angle must be finite")
    return theta


def _runtime_rect(center: Point, size: tuple[int, int]) -> Rect:
    width, height = size
    left = math.trunc(center[0] - width / 2)
    top = math.trunc(center[1] - height / 2)
    rect = (left, top, left + width, top + height)
    if any(v < -2147483648 or v > 2147483647 for v in rect):
        raise ValueError("rectangle exceeds native integer coordinates")
    return rect


def native_rect(center: Sequence[float], size: Sequence[int]) -> Rect:
    """Quantize a nominal recipe center to float32, then truncate its origin.

    No image bounds are available here. Negative coordinates are returned;
    crop_aligned validates the complete bounding rectangle against its image.
    """
    center = _point(center, "center")
    if any(abs(v) > float(np.finfo(np.float32).max) for v in center):
        raise ValueError("center is not finite in float32")
    nominal = (float(np.float32(center[0])), float(np.float32(center[1])))
    return _runtime_rect(nominal, _size(size))


def _correction(center: Point, corrected: Point, angle: float, scale: float) -> Correction:
    shift_x = corrected[0] - center[0]
    shift_y = corrected[1] - center[1]
    if not all(math.isfinite(v) for v in (*corrected, shift_x, shift_y, angle, scale)):
        raise ValueError("Mark correction is not finite")
    return {
        "shift_x": shift_x,
        "shift_y": shift_y,
        "angle_degrees": angle,
        "scale": scale,
        "center": corrected,
    }


def single_mark_correction(
    P: Sequence[float],
    Q: Sequence[float],
    center: Sequence[float],
    theta_degrees: float = 0.0,
) -> Correction:
    """Map a nominal center using Q + R(-theta) * (center - P).

    P and center are already parsed nominal coordinates; Q is a measured point.
    TemplateMatch uses theta=0, giving pure translation and scale=1.
    """
    p, q, center = _point(P, "P"), _point(Q, "Q"), _point(center, "center")
    theta = _angle(theta_degrees)
    radians = math.radians(-theta)
    cosine, sine = math.cos(radians), math.sin(radians)
    x, y = center[0] - p[0], center[1] - p[1]
    corrected = (q[0] + cosine * x - sine * y, q[1] + sine * x + cosine * y)
    return _correction(center, corrected, theta, 1.0)


def two_mark_correction(
    P1: Sequence[float],
    Q1: Sequence[float],
    P2: Sequence[float],
    Q2: Sequence[float],
    center: Sequence[float],
) -> Correction:
    """Map a center from two ordered nominal/measured Mark pairs.

    Nominal recipe points must already have their float32 parsing applied.
    Scale changes center placement only; callers must keep window size intact.
    The angle is alphaP-alphaQ in degrees, without wrapping to [-180, 180].
    """
    p1, q1 = _point(P1, "P1"), _point(Q1, "Q1")
    p2, q2 = _point(P2, "P2"), _point(Q2, "Q2")
    center = _point(center, "center")
    if p1[0] == p2[0] or q1[0] == q2[0]:
        raise ValueError("vertical or coincident Mark pairs are unsupported by the native guard")
    px, py = p2[0] - p1[0], p2[1] - p1[1]
    qx, qy = q2[0] - q1[0], q2[1] - q1[1]
    nominal_length, measured_length = math.hypot(px, py), math.hypot(qx, qy)
    if not all(math.isfinite(v) and v > 0 for v in (nominal_length, measured_length)):
        raise ValueError("Mark pair distance is degenerate or nonfinite")
    scale = measured_length / nominal_length
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Mark scale is degenerate or nonfinite")
    alpha_p, alpha_q = math.atan2(py, px), math.atan2(qy, qx)
    delta = alpha_q - alpha_p
    cosine, sine = math.cos(delta), math.sin(delta)
    x, y = center[0] - p1[0], center[1] - p1[1]
    corrected = (
        q1[0] + scale * (cosine * x - sine * y),
        q1[1] + scale * (sine * x + cosine * y),
    )
    return _correction(center, corrected, math.degrees(alpha_p - alpha_q), scale)


def crop_aligned(
    image: np.ndarray,
    center: Sequence[float],
    size: Sequence[int],
    theta: float,
) -> tuple[np.ndarray, Rect, np.ndarray]:
    """Return (aligned_roi, bounding_rect, output_to_global_affine).

    center is the runtime double center AFTER Mark/slot translation; it is not
    quantized again. Pass float32-parsed recipe coordinates for an unshifted ROI.
    The 2x3 matrix maps output (x,y,1) to source-image pixel coordinates.

    This reproduces the rectangular crop helpers, including their integer
    patch center. It does not apply the caller's separate polygon bounds gate:
    a zero-angle rectangle may exactly fill the image. No clipping or dimension
    scaling is performed. Rotation uses linear interpolation and zero border.
    """
    center, size, theta = _point(center, "center"), _size(size), _angle(theta)
    if (
        not isinstance(image, np.ndarray)
        or image.ndim not in (2, 3)
        or image.size == 0
        or image.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64)
    ):
        raise ValueError("image must be a nonempty supported numeric image")
    if np.issubdtype(image.dtype, np.floating) and not np.isfinite(image).all():
        raise ValueError("image contains nonfinite pixels")
    width, height = size
    left, top, right, bottom = _runtime_rect(center, size)

    if theta == 0:
        bounds = (left, top, right, bottom)
    else:
        # The native bounding transform uses the integer rect's floating center.
        bounding_rotation = cv2.getRotationMatrix2D(
            (left + width * 0.5, top + height * 0.5), theta, 1.0
        )
        corners = np.array(
            [(left, top), (right, top), (right, bottom), (left, bottom)],
            dtype=np.float32,
        ).astype(np.float64)
        rotated = corners @ bounding_rotation[:, :2].T + bounding_rotation[:, 2]
        if not np.isfinite(rotated).all():
            raise ValueError("rotated rectangle is nonfinite")
        integer_corners = np.trunc(rotated)
        bounds = (
            int(integer_corners[:, 0].min()), int(integer_corners[:, 1].min()),
            int(integer_corners[:, 0].max()), int(integer_corners[:, 1].max()),
        )

    x1, y1, x2, y2 = bounds
    if x2 <= x1 or y2 <= y1:
        raise ValueError("rotated bounding rectangle is degenerate")
    if x1 < 0 or y1 < 0 or x2 > image.shape[1] or y2 > image.shape[0]:
        raise ValueError("complete bounding rectangle must lie within the image")
    patch = image[y1:y2, x1:x2]
    if theta == 0:
        mapping = np.array([[1.0, 0.0, x1], [0.0, 1.0, y1]], dtype=np.float64)
        return patch.copy(), bounds, mapping

    patch_height, patch_width = patch.shape[:2]
    rotation = cv2.getRotationMatrix2D(
        (patch_width // 2, patch_height // 2), -theta, 1.0
    )
    rotation[0, 2] += (width - patch_width) / 2.0
    rotation[1, 2] += (height - patch_height) / 2.0
    mapping = cv2.invertAffineTransform(rotation)
    mapping[:, 2] += (x1, y1)
    try:
        roi = cv2.warpAffine(
            patch, rotation, (width, height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
    except cv2.error as exc:
        raise ValueError(f"aligned crop cannot be represented: {exc}") from exc
    if image.ndim == 3 and roi.ndim == 2:
        roi = roi[:, :, None]
    return roi, bounds, mapping
