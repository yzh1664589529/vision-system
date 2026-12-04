"""Explicit replica extension schemas; never infer undocumented native fields."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import math
from pathlib import PurePosixPath
import re

from extended_algorithms import (
    REQUIRED_METRICS, TEMPLATE_VALIDATION_DEFAULTS, TEMPLATE_VALIDATION_OPERATORS,
    template_validation_settings,
)
from recipe_geometry import roi_angle, validate_rotated_roi

@dataclass(frozen=True)
class ParameterSpec:
    name: str
    label: str
    default: object
    kind: str = "number"
    minimum: float = -1e9
    maximum: float = 1e9
    choices: tuple = ()


@dataclass(frozen=True)
class AlgorithmSpec:
    identifier: str
    label: str
    metrics: tuple[str, ...]
    parameters: tuple[ParameterSpec, ...] = ()
    optional_metrics: tuple[str, ...] = ()


TEMPLATE_VALIDATION_PARAMETERS = (
    ParameterSpec("enabled", "Inspect template content", TEMPLATE_VALIDATION_DEFAULTS["enabled"], "boolean"),
    ParameterSpec("difference_threshold", "Absolute gray difference (0..255)",
                  TEMPLATE_VALIDATION_DEFAULTS["difference_threshold"], "number", 0, 255),
    ParameterSpec("max_bad_fraction", "Maximum different pixel fraction (0..1)",
                  TEMPLATE_VALIDATION_DEFAULTS["max_bad_fraction"], "number", 0, 1),
    ParameterSpec("max_edge_loss_fraction", "Maximum missing edge fraction (0..1)",
                  TEMPLATE_VALIDATION_DEFAULTS["max_edge_loss_fraction"], "number", 0, 1),
    ParameterSpec("local_window_size", "Local validation window (px)",
                  TEMPLATE_VALIDATION_DEFAULTS["local_window_size"], "integer", 8, 128),
    ParameterSpec("max_local_bad_fraction", "Maximum local difference fraction (0..1)",
                  TEMPLATE_VALIDATION_DEFAULTS["max_local_bad_fraction"], "number", 0, 1),
    ParameterSpec("max_local_edge_loss_fraction", "Maximum local edge loss (0..1)",
                  TEMPLATE_VALIDATION_DEFAULTS["max_local_edge_loss_fraction"], "number", 0, 1),
    ParameterSpec("edge_threshold", "Canny lower threshold (gray levels)",
                  TEMPLATE_VALIDATION_DEFAULTS["edge_threshold"], "number", 0, 255),
    ParameterSpec("edge_tolerance", "Edge distance tolerance (px)",
                  TEMPLATE_VALIDATION_DEFAULTS["edge_tolerance"], "integer", 0, 3),
)

# Inclusive native bounds: (lower pN, upper pN). Shape does not alter these.
NATIVE_METRIC_PARAMETERS = {
    "AVERAGE": {"mean": (1, 0)},
    "TEMPLATEMATCH": {"score": (1, 0)},
    "TEMPLATEMATCHSHIFT": {"score": (5, 4), "offset_x": (0, 1), "offset_y": (2, 3)},
    "CONTRAST_SIFT": {"score": (3, 2), "angle_degrees": (0, 1)},
    "CONTRAST_ANGLE": {"score": (9, 8), "angle_degrees": (6, 7),
                       "offset_x": (2, 3), "offset_y": (4, 5)},
}


THRESHOLD = ParameterSpec("threshold", "Foreground threshold", 0, "number", 0, 255)
MIN_AREA = ParameterSpec("area_min", "Minimum contour area (px2)", 0, "number", 0, 1e9)
MAX_AREA = ParameterSpec("area_max", "Maximum contour area (px2)", None, "optional", 0, 1e9)
AXIS = ParameterSpec("axis", "Measurement axis", "x", "choice", choices=("x", "y"))
CONTOUR = (THRESHOLD, MIN_AREA, MAX_AREA)
PYRAMID = ParameterSpec("pyramid_levels", "Pyramid levels", 0, "integer", 0, 8)
METHOD = ParameterSpec("method", "Matching method", 5, "choice", choices=(0, 1, 2, 3, 4, 5))
CANNY = (ParameterSpec("canny_low", "Canny lower", 80, "number", 0, 255),
         ParameterSpec("canny_high", "Canny upper", 160, "number", 0, 255))
CIRCLES = (
    ParameterSpec("circle_min_distance", "Minimum circle spacing (px)", 100, "number", 1, 1e6),
    ParameterSpec("circle_param1", "Circle edge threshold", 200, "number", 1, 1e6),
    ParameterSpec("circle_param2", "Circle vote threshold", 10, "number", 1, 1e6),
    ParameterSpec("min_radius", "Minimum radius (px)", 0, "integer", 0, 1e6),
    ParameterSpec("max_radius", "Maximum radius (px)", 0, "integer", 0, 1e6),
)
RING = (ParameterSpec("inner_radius", "Inner radius (px)", None, "optional", 0, 1e6),
        ParameterSpec("outer_radius", "Outer radius (px)", None, "optional", 0, 1e6))
SEGMENTS = (ParameterSpec("segments", "Segments", 4, "integer", 1, 1000),
            ParameterSpec("margin", "Margin (px)", 0, "integer", 0, 100000))
REFERENCE_RGB = tuple(ParameterSpec(f"reference_{channel}", f"Reference {channel.upper()}",
                                   None, "number", 0, 255) for channel in ("r", "g", "b"))

_ALGORITHMS = (
    AlgorithmSpec("TemplateMatchCircle", "Rotated template match", ("score",), (
        METHOD, PYRAMID, ParameterSpec("angle_range", "Angle range (deg)", 10, "number", 0, 360),
        ParameterSpec("angle_step", "Angle step (deg)", 1, "number", 0.001, 360),
        ParameterSpec("max_angles", "Maximum search angles", 181, "integer", 1, 721))),
    AlgorithmSpec("EdgeTemplateMatch", "Edge template match", ("score",), CANNY + (
        ParameterSpec("max_edge_points", "Maximum edge points", 20000, "integer", 1, 20000),)),
    AlgorithmSpec("COUNTMATCH", "Template count", ("count",), (
        ParameterSpec("score_min", "Match score lower (%)", 80, "number", 0, 100),
        ParameterSpec("score_max", "Match score upper (%)", 100, "number", 0, 100),
        ParameterSpec("overlap_ratio", "Overlap ratio", 0.3, "number", 0, 1),
        ParameterSpec("max_matches", "Maximum matches", 1000, "integer", 1, 1000), PYRAMID)),
    AlgorithmSpec("CIRCLE_DISTANCE", "Circle distance", ("distance",), CIRCLES),
    AlgorithmSpec("MAX_CIRCLE", "Maximum circle", ("diameter",), CIRCLES),
    AlgorithmSpec("AREA", "Foreground area", ("area",), CONTOUR + (
        ParameterSpec("retrieval", "Contour retrieval", "tree", "choice", choices=("tree", "external")),)),
    AlgorithmSpec("TEMPLATE_DIFF", "Template difference", ("defect_area", "score"), (
        ParameterSpec("alignment", "Alignment", "translation", "choice", choices=("translation", "none", "sift")),
        METHOD, PYRAMID, ParameterSpec("diff_threshold", "Difference threshold", 30, "number", 0, 255),
        ParameterSpec("median_kernel", "Median kernel", 1, "integer", 1, 255),
        ParameterSpec("sift_ratio", "SIFT ratio", 0.75, "number", 0.001, 0.999),
        ParameterSpec("ransac_threshold", "RANSAC threshold", 3, "number", 0.001, 1000))),
    AlgorithmSpec("BRIGHTNESS_RING", "Ring brightness", ("inner_percent", "ring_percent", "width"),
                  RING + (ParameterSpec("detect_radius", "Detection radius (px)", None, "optional", 0, 1e6), THRESHOLD)),
    AlgorithmSpec("INK", "Ink continuity", ("coverage_percent", "projection_min"), SEGMENTS + (THRESHOLD,
        ParameterSpec("axis", "Axis", "auto", "choice", choices=("auto", "x", "y")))),
    AlgorithmSpec("CONTOUR_ANGLE", "Contour angle", ("angle_degrees",), CONTOUR),
    AlgorithmSpec("CENTROID", "Centroid", ("area", "offset_x", "offset_y"), CONTOUR),
    AlgorithmSpec("STRIP", "Strip width", ("width_min", "width_max", "gap_min", "gap_max"), CONTOUR + SEGMENTS + (
        ParameterSpec("axis", "Axis", "auto", "choice", choices=("auto", "x", "y")),)),
    AlgorithmSpec("LINE", "Line count", ("line_count",), (CANNY[0], replace(CANNY[1], default=255),
        ParameterSpec("rho_resolution", "Rho resolution", 1, "number", 0.1, 100),
        ParameterSpec("theta_degrees", "Theta resolution (deg)", 1, "number", 0.1, 90),
        ParameterSpec("hough_threshold", "Hough votes", 255, "integer", 1, 100000),
        ParameterSpec("max_lines", "Maximum lines", 1000, "integer", 1, 1000))),
    AlgorithmSpec("MASK_AVERAGE", "Masked average", ("mean",)),
    AlgorithmSpec("RING_AVERAGE", "Ring average", ("mean",), RING + (
        ParameterSpec("center_x", "Center X (local px)", None, "optional", 0, 1e6),
        ParameterSpec("center_y", "Center Y (local px)", None, "optional", 0, 1e6))),
    AlgorithmSpec("RECT_SIZE", "Rectangle size", ("width", "height"), CONTOUR),
    AlgorithmSpec("AREA_PERCENT", "Foreground percent", ("area_percent",), (THRESHOLD,)),
    AlgorithmSpec("ColorAnalysisHSV", "HSV color analysis", ("area",), tuple(
        ParameterSpec(f"{channel}_{bound}", f"{channel.upper()} {bound}", default,
                      "integer", 0, maximum)
        for channel, maximum, lower_default, upper_default in (
                ("h", 179, 100, 140), ("s", 255, 90, 255), ("v", 255, 90, 255))
        for bound, default in (("lower", lower_default), ("upper", upper_default))
    )),
    AlgorithmSpec("GridCircleArea", "Grid dual-circle area", ("area_a", "area_b"), (
        ParameterSpec("grid_x", "Grid columns", 2, "integer", 1, 64),
        ParameterSpec("grid_y", "Grid rows", 2, "integer", 1, 64),
        ParameterSpec("radius_a", "Circle A radius", 8, "integer", 1, 4096),
        ParameterSpec("radius_b", "Circle B radius", 5, "integer", 1, 4096),
        MIN_AREA, MAX_AREA,
    )),
    AlgorithmSpec("CENTER_LINE", "Center line", ("distance",), (THRESHOLD,
        ParameterSpec("reference_x", "Reference X (local px)", None, "optional", 0, 1e6),
        ParameterSpec("reference_y", "Reference Y (local px)", None, "optional", 0, 1e6),
        ParameterSpec("fit_distance", "Line fit", "l2", "choice", choices=("l2", "l1", "huber")),
        ParameterSpec("min_points", "Minimum points", 2, "integer", 2, 100000))),
    AlgorithmSpec("CALIPER", "Caliper", ("width",), (AXIS,
        ParameterSpec("polarity", "Edge polarity", "bright", "choice", choices=("bright", "dark", "either")),
        ParameterSpec("edge_threshold", "Edge threshold", 10, "number", 0, 255),
        ParameterSpec("smoothing_sigma", "Smoothing sigma", 0, "number", 0, 100))),
    AlgorithmSpec("BARCODE", "Barcode", ()),
    AlgorithmSpec("QR_CODE", "QR code", ()),
    AlgorithmSpec("DATAMATRIX", "Data Matrix", ()),
    AlgorithmSpec("AIOCR_EX", "OCR", ()),
    AlgorithmSpec("COLOR_DIFF", "Reference color difference (CIE76)", ("delta_e",), REFERENCE_RGB),
    AlgorithmSpec("COLOR_DIFFERENCE", "Reference color difference (CIE76 alias)",
                  ("delta_e",), REFERENCE_RGB),
)
_MATCH_METRICS = ("raw_score", "x", "y", "width", "height", "offset_x", "offset_y",
                  "angle_degrees", "pyramid_level", "template_index")
_VALIDATION_METRICS = ("bad_fraction", "edge_loss_fraction", "bad_pixels", "validation_pixels",
                       "mean_abs_difference", "reference_edge_pixels", "lost_edge_pixels",
                       "local_bad_fraction_max", "local_bad_x", "local_bad_y",
                       "local_edge_loss_fraction_max", "local_edge_loss_x", "local_edge_loss_y",
                       "validation_x", "validation_y", "validation_search_radius")
_SECONDARY_METRICS = {
    "TEMPLATEMATCHCIRCLE": _MATCH_METRICS + _VALIDATION_METRICS,
    "EDGETEMPLATEMATCH": _MATCH_METRICS + tuple(name for name in _VALIDATION_METRICS
        if name not in {"bad_fraction", "bad_pixels", "mean_abs_difference",
                        "local_bad_fraction_max", "local_bad_x", "local_bad_y"}),
    "COUNTMATCH": ("score",), "CIRCLE_DISTANCE": ("circle_count",),
    "MAX_CIRCLE": ("circle_count", "center_x", "center_y", "radius", "offset_x", "offset_y"),
    "AREA": ("contour_count",), "TEMPLATE_DIFF": _MATCH_METRICS + ("inlier_count",),
    "BRIGHTNESS_RING": ("center_x", "center_y"), "RING_AVERAGE": ("center_x", "center_y"),
    "INK": ("segment_count",), "STRIP": ("segment_count",),
    "CONTOUR_ANGLE": ("area", "contour_count", "width", "height", "center_x", "center_y",
                      "offset_x", "offset_y"),
    "CENTROID": ("contour_count", "center_x", "center_y"),
    "RECT_SIZE": ("area", "contour_count", "angle_degrees", "center_x", "center_y", "offset_x", "offset_y"),
    "LINE": ("rho", "angle_degrees"), "CENTER_LINE": ("angle_degrees", "center_x", "center_y"),
    "CALIPER": ("edge_1", "edge_2"),
    "COLOR_DIFF": ("delta_e_max",), "COLOR_DIFFERENCE": ("delta_e_max",),
    "COLORANALYSISHSV": ("area_percent",),
    "GRIDCIRCLEAREA": ("cell_count", "failed_cells"),
}
ALGORITHM_REGISTRY = {
    item.identifier.upper(): replace(
        item, metrics=REQUIRED_METRICS.get(item.identifier.upper(), item.metrics),
        optional_metrics=_SECONDARY_METRICS.get(item.identifier.upper(), ()))
    for item in _ALGORITHMS
}


def default_extensions(operator):
    # Localization limits stay explicit; content inspection has visible conservative defaults.
    spec = ALGORITHM_REGISTRY.get(str(operator).upper())
    config = {"version": 1, "parameters": {
        field.name: copy.deepcopy(field.default) for field in spec.parameters if field.default is not None
    } if spec else {}, "limits": {}}
    if str(operator).upper() in TEMPLATE_VALIDATION_OPERATORS:
        config["template_validation"] = template_validation_settings()
    return config


def relative_asset(value, *, basename=False):
    if not isinstance(value, str) or not value or any(c in value for c in "\\:\0"):
        raise ValueError("Asset must use a relative path inside the recipe.")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError("Asset path cannot escape its folder.")
    if basename and len(path.parts) != 1:
        raise ValueError("Model/template must be a filename.")
    return value


def _number(value, name, low=-1e12, high=1e12, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not low <= value <= high
            or (integer and int(value) != value)):
        raise ValueError(f"{name} must be a finite {'integer' if integer else 'number'} in {low}..{high}.")
    return value


def validate_geometry(geometry, rect=None, image_size=None):
    if isinstance(geometry, dict) and geometry.get("kind") == "mask":
        relative_asset(geometry.get("mask"))
        return geometry
    if not isinstance(geometry, dict) or set(geometry) != {"kind", "points"}:
        raise ValueError("Geometry requires kind and points.")
    kind, points = geometry["kind"], geometry["points"]
    if kind not in ("rectangle", "ellipse", "circle", "polygon") or not isinstance(points, list):
        raise ValueError("Unsupported geometry kind or points.")
    if len(points) > 1024 or (len(points) < 3 if kind == "polygon" else len(points) != 2):
        raise ValueError("Polygon needs 3..1024 vertices; rectangle/ellipse need two corners.")
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("Each geometry vertex requires X and Y.")
        x, y = (_number(v, "Geometry coordinate", 0, 2147483647, True) for v in point)
        if rect is not None and not (rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]):
            raise ValueError("Geometry exceeds the ROI bounds.")
        if image_size is not None and (x > image_size[0] or y > image_size[1]):
            raise ValueError("Geometry exceeds the image bounds.")
    if kind != "polygon":
        if points[0][0] >= points[1][0] or points[0][1] >= points[1][1]:
            raise ValueError("Geometry corners must be ordered and have positive size.")
        if kind == "circle" and points[1][0] - points[0][0] != points[1][1] - points[0][1]:
            raise ValueError("Circle requires equal width and height.")
    else:
        if len({tuple(p) for p in points}) != len(points):
            raise ValueError("Polygon contains repeated vertices.")
        def cross(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))
        if not area:
            raise ValueError("Polygon must have positive area.")
        edges = list(zip(points, points[1:] + points[:1]))
        for i, (a, b) in enumerate(edges):
            for j in range(i + 1, len(edges)):
                if j == i + 1 or (i == 0 and j == len(edges) - 1):
                    continue
                c, d = edges[j]
                if (max(min(a[0], b[0]), min(c[0], d[0])) <= min(max(a[0], b[0]), max(c[0], d[0]))
                        and max(min(a[1], b[1]), min(c[1], d[1])) <= min(max(a[1], b[1]), max(c[1], d[1]))
                        and cross(a, b, c) * cross(a, b, d) <= 0
                        and cross(c, d, a) * cross(c, d, b) <= 0):
                    raise ValueError("Polygon edges cannot intersect.")
    return geometry


def validate_color_preprocess(operator, preprocess, values):
    if str(operator).upper() in {"COLOR_DIFF", "COLOR_DIFFERENCE"}:
        if (preprocess not in {"", "PRIMAL"} or len(values) != 3
                or any(isinstance(value, bool) for value in values)
                or tuple(values) != (255, 0, 0)):
            raise ValueError("COLOR_DIFF requires unchanged PRIMAL input: p10=255, p11=0, p12=0.")


def validate_extensions(operator, config, rect=None, image_size=None):
    if not isinstance(config, dict) or type(config.get("version")) is not int or config["version"] != 1:
        raise ValueError("replicaConfig requires version 1.")
    angle = roi_angle(config)
    if angle and rect is not None:
        validate_rotated_roi(rect, angle, image_size)
    spec = ALGORITHM_REGISTRY.get(str(operator).upper())
    if "template_validation" in config:
        if str(operator).upper() not in TEMPLATE_VALIDATION_OPERATORS:
            raise ValueError("template_validation requires a template matching algorithm.")
        if not isinstance(config["template_validation"], dict):
            raise ValueError("template_validation must be an object.")
        template_validation_settings(config["template_validation"])
    if "model_source" in config and config["model_source"] != "recipe":
        raise ValueError("model_source must be 'recipe' when present.")
    if "recognition" in config:
        from recognition import _config
        _config(str(operator).upper(), config["recognition"])
    if "yolo" in config:
        from yolo_inference import _extensions
        _extensions(config["yolo"])
        for shape in config["yolo"].get("output_shapes", []):
            if not isinstance(shape, list) or not 2 <= len(shape) <= 5:
                raise ValueError("YOLO output shape requires 2..5 dimensions.")
            for value in shape:
                _number(value, "YOLO output dimension", 1, 1048576, True)
    parameters, limits = config.get("parameters", {}), config.get("limits", {})
    if not isinstance(parameters, dict) or not isinstance(limits, dict):
        raise ValueError("Extension parameters and limits must be objects.")
    if str(operator).upper() in {"COLOR_DIFF", "COLOR_DIFFERENCE"}:
        if set(parameters) != {"reference_r", "reference_g", "reference_b"}:
            raise ValueError("COLOR_DIFF requires explicit reference_r, reference_g and reference_b.")
        for bounds in limits.values():
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError("COLOR_DIFF limits require lower and upper.")
            for value in bounds:
                _number(value, "Delta E", 0, 400)
    definitions = {field.name: field for field in spec.parameters} if spec else {}
    for name, value in parameters.items():
        field = definitions.get(name)
        if field is None:
            raise ValueError(f"Unsupported extension parameter: {name}")
        if field.kind == "boolean":
            if type(value) is not bool:
                raise ValueError(f"{name} must be true or false.")
        elif field.kind == "choice":
            if value not in field.choices:
                raise ValueError(f"Unsupported {name} option.")
        elif field.kind == "optional" and value is None:
            continue
        else:
            _number(value, name, field.minimum, field.maximum, field.kind == "integer")
    for lower, upper in (("canny_low", "canny_high"), ("area_min", "area_max"),
                         ("score_min", "score_max"), ("min_radius", "max_radius"),
                         ("h_lower", "h_upper"), ("s_lower", "s_upper"), ("v_lower", "v_upper")):
        lo, hi = parameters.get(lower), parameters.get(upper)
        if hi == 0 and upper == "max_radius":
            continue
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"Reversed parameter range: {lower} > {upper}.")
    if "median_kernel" in parameters and parameters["median_kernel"] % 2 != 1:
        raise ValueError("Median kernel must be an odd integer.")
    if ("inner_radius" in parameters and "outer_radius" in parameters
            and parameters["inner_radius"] is not None and parameters["outer_radius"] is not None
            and parameters["inner_radius"] >= parameters["outer_radius"]):
        raise ValueError("Inner radius must be smaller than outer radius.")
    for metric, bounds in limits.items():
        if spec is not None and metric not in spec.metrics + spec.optional_metrics:
            raise ValueError(f"Unsupported {operator} metric: {metric}")
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"{metric} limits require lower and upper.")
        lower, upper = (_number(value, metric) for value in bounds)
        if lower > upper:
            raise ValueError(f"Reversed limits: {metric}")
    if "geometry" in config:
        validate_geometry(config["geometry"], rect, image_size)
    pairs = config.get("template_masks", {})
    if not isinstance(pairs, dict):
        raise ValueError("Template masks must map filenames to relative mask paths.")
    for template, mask in pairs.items():
        relative_asset(template, basename=True)
        relative_asset(mask)
        if not mask.startswith("masks/"):
            raise ValueError("Template masks must be in the masks subfolder.")
    if "depth" in config:
        depth = config["depth"]
        if not isinstance(depth, dict):
            raise ValueError("Depth configuration must be an object.")
        if set(depth) == {"input"} and depth["input"] == "depth":
            pass
        elif set(depth) == {"path"}:
            relative_asset(depth.get("path"))
        else:
            raise ValueError("Select a depth image path or the realtime depth input.")
    if "text" in config:
        text = config["text"]
        if not isinstance(text, dict) or not isinstance(text.get("expected", ""), str):
            raise ValueError("Expected text must be a string.")
        if text.get("match_mode", "exact") not in ("exact", "contains", "regex"):
            raise ValueError("Unsupported text comparison.")
        if text.get("match_mode") == "regex":
            try:
                re.compile(text.get("expected", ""))
            except re.error as exc:
                raise ValueError(f"Invalid text expression: {exc}") from exc
    if "sam" in config:
        sam = config["sam"]
        if not isinstance(sam, dict):
            raise ValueError("SAM configuration must be an object.")
        for name in ("encoder", "decoder"):
            relative_asset(sam.get(name), basename=True)
        _number(sam.get("threshold", 0), "SAM threshold")
        points = sam.get("points", [])
        if not isinstance(points, list) or len(points) > 1024:
            raise ValueError("SAM points must be a list of at most 1024 prompts.")
        size = (rect[2] - rect[0], rect[3] - rect[1]) if rect is not None else None
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 3:
                raise ValueError("SAM points require local X, Y and label.")
            _number(point[0], "SAM X", 0)
            _number(point[1], "SAM Y", 0)
            _number(point[2], "SAM label", 0, 1, True)
            if size and (point[0] >= size[0] or point[1] >= size[1]):
                raise ValueError("SAM point exceeds local ROI.")
        box = sam.get("box")
        if box is not None:
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError("SAM box requires local X1, Y1, X2, Y2.")
            validate_geometry({"kind": "rectangle", "points": [box[:2], box[2:]]},
                              image_size=size)
        if not points and box is None:
            raise ValueError("SAM requires a point or box prompt.")
    for name in ("ocr", "yolo"):
        if name in config and not isinstance(config[name], dict):
            raise ValueError(f"{name} configuration must be an object.")
    return copy.deepcopy(config)
