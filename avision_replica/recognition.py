"""Image barcode/OCR recognition with explicit, serializable rules.

The caller passes spec.extensions["recognition"] as config. No native numbered
recipe field is inferred here. Inputs are cropped uint8 gray/BGR/BGRA arrays
(PIL images are also accepted); all polygons and [x,y,width,height] bounds are
relative to that input ROI. No model downloads, production I/O or file writes
occur. Missing prerequisites/configuration/errors/cancellation are PREVIEW;
completed decoding with no matching content is NG.

Barcode: ZXing-C++ with bounded contrast/threshold/rotation fallback attempts.
OCR: bundled RapidOCR ONNX CPU models, explicitly different from the supplied
native Paddle models. Results carry real confidence, never fabricated scores.
"""

from __future__ import annotations

import copy
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import islice
import importlib
import math
from pathlib import Path
import re
import threading
import time

import cv2
import numpy as np


_FORMATS = {
    "QR_CODE": "QRCode", "DATA_MATRIX": "DataMatrix", "CODE_128": "Code128",
    "EAN_13": "EAN13", "EAN_8": "EAN8", "CODE_39": "Code39", "CODE_93": "Code93",
    "CODABAR": "Codabar", "ITF": "ITF", "UPC_A": "UPCA", "UPC_E": "UPCE",
    "PDF_417": "PDF417", "AZTEC": "Aztec",
}
_BARCODE_OPERATORS = {"BARCODE", "QRCODE", "QR_CODE", "QR", "DATAMATRIX", "DATA_MATRIX"}
_OCR_OPERATORS = {"AIOCR", "AIOCR_EX", "OCR"}
_LINEAR_FORMATS = {"CODE_128", "EAN_13", "EAN_8", "CODE_39", "CODE_93", "CODABAR", "ITF", "UPC_A", "UPC_E"}
_MAX_PIXELS = 16_000_000
_MAX_TEXT = 65536
_OCR_LOCK = threading.Lock()


class RecognitionError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _number(default, low, high, integer=False):
    return {"type": "integer" if integer else "number", "default": default,
            "minimum": low, "maximum": high}


def recognition_config_schema(operator: str = "BARCODE") -> dict:
    """JSON schema for the editor; named fields are the only public contract."""
    operator = _operator(operator)
    properties = {
        "expected_text": {"type": "string", "maxLength": _MAX_TEXT},
        "contains": {"type": "string", "maxLength": _MAX_TEXT},
        "starts_with": {"type": "string", "maxLength": _MAX_TEXT},
        "ends_with": {"type": "string", "maxLength": _MAX_TEXT},
        "min_length": _number(0, 0, _MAX_TEXT, True),
        "max_length": _number(_MAX_TEXT, 0, _MAX_TEXT, True),
        "min_raw_length": _number(0, 0, _MAX_TEXT, True),
        "max_raw_length": _number(_MAX_TEXT, 0, _MAX_TEXT, True),
        "case": {"type": "string", "enum": ["preserve", "upper", "lower"], "default": "preserve"},
        "case_sensitive": {"type": "boolean", "default": True},
        "remove_spaces": {"type": "boolean", "default": False},
        "strip": {"type": "boolean", "default": False},
        "reverse_text": {"type": "boolean", "default": False},
        "reverse_match": {"type": "boolean", "default": False},
        "substring_start": _number(1, 1, _MAX_TEXT, True),
        "substring_length": _number(_MAX_TEXT, 0, _MAX_TEXT, True),
        "min_count": _number(1, 1, 512, True),
        "max_count": _number(512 if operator in _OCR_OPERATORS else 1, 1, 512, True),
        "similarity_text": {"type": "string", "maxLength": 2048},
        "min_similarity": _number(0, 0, 1),
        "max_similarity": _number(1, 0, 1),
        "timeout_ms": _number(10000, 50, 60000, True),
        "max_attempts": _number(13 if operator in _BARCODE_OPERATORS else 5, 1, 13, True),
        "annotate": {"type": "boolean", "default": False},
        "lua_filter_source": {"type": "string", "minLength": 1, "maxLength": 65536},
        "lua_filter_enabled": {"type": "boolean", "default": False},
        "lua_timeout_ms": _number(3000, 50, 10000, True),
    }
    if operator in _OCR_OPERATORS:
        properties.update({
            "min_confidence": _number(0, 0, 1),
            "max_confidence": _number(1, 0, 1),
            "ocr_backend": {"type": "string", "enum": ["rapidocr_onnxruntime"],
                            "default": "rapidocr_onnxruntime"},
            "ocr_language": {"type": "string", "enum": ["ch_en", "latin"], "default": "ch_en"},
            "ocr_separator": {"type": "string", "maxLength": 8, "default": " "},
            "ocr_use_angle_classifier": {"type": "boolean", "default": True},
            "ocr_rotation": {**_number(0, 0, 270, True), "enum": [0, 90, 180, 270]},
            "ocr_single_line": {
                "type": "boolean", "default": False,
                "description": "Read a tightly cropped single text line without text detection; not a whole label.",
            },
            "ocr_scale": {
                **_number(0, 0, 4, True),
                "description": "0 preserves automatic sizing; 1..4 sets the input enlargement factor.",
            },
            "ocr_model_dir": {"type": "string", "minLength": 1, "maxLength": 4096},
        })
    else:
        if operator in {"QR", "QRCODE", "QR_CODE"}:
            formats = ["QR_CODE"]
        elif operator in {"DATAMATRIX", "DATA_MATRIX"}:
            formats = ["DATA_MATRIX"]
        else:
            formats = list(_FORMATS)
        default = formats if len(formats) == 1 else ["QR_CODE", "DATA_MATRIX", "CODE_128", "EAN_13"]
        properties["formats"] = {
            "type": "array", "items": {"type": "string", "enum": formats},
            "minItems": 1, "uniqueItems": True, "default": default,
        }
        if operator == "BARCODE":
            properties["linear_enhance"] = {"type": "boolean", "default": False}
    return {"type": "object", "additionalProperties": False, "properties": properties}


def _operator(operator):
    if not isinstance(operator, str) or operator.upper() not in _BARCODE_OPERATORS | _OCR_OPERATORS:
        raise RecognitionError("unsupported_operator", f"Unsupported recognition operator: {operator}")
    return operator.upper()


def _config(operator, config):
    if not isinstance(config, dict):
        raise RecognitionError("invalid_configuration", "Recognition config must be an object")
    properties = recognition_config_schema(operator)["properties"]
    unknown = set(config) - set(properties)
    if unknown:
        raise RecognitionError("invalid_configuration", f"Unknown recognition fields: {sorted(unknown, key=str)}")
    values = {key: copy.deepcopy(rule["default"]) for key, rule in properties.items() if "default" in rule}
    for key, value in config.items():
        rule = properties[key]
        kind = rule["type"]
        valid = ((kind == "boolean" and type(value) is bool) or
                 (kind == "integer" and type(value) is int) or
                 (kind == "number" and type(value) in (int, float) and math.isfinite(value)) or
                 (kind == "string" and isinstance(value, str)) or
                 (kind == "array" and isinstance(value, list)))
        if not valid:
            raise RecognitionError("invalid_configuration", f"Invalid type for {key}")
        if kind in ("number", "integer") and not rule["minimum"] <= value <= rule["maximum"]:
            raise RecognitionError("invalid_configuration", f"Out-of-range {key}")
        if kind == "string" and "maxLength" in rule:
            if not rule.get("minLength", 0) <= len(value) <= rule["maxLength"]:
                raise RecognitionError("invalid_configuration", f"Invalid length for {key}")
        if "enum" in rule and value not in rule["enum"]:
            raise RecognitionError("invalid_configuration", f"Invalid {key}")
        if kind == "array":
            if not value or any(not isinstance(v, str) or v not in rule["items"]["enum"] for v in value):
                raise RecognitionError("invalid_configuration", f"Unsupported {key}")
            if len(value) != len(set(value)):
                raise RecognitionError("invalid_configuration", f"Duplicate {key}")
        values[key] = value
    for lower, upper in (("min_length", "max_length"), ("min_raw_length", "max_raw_length"),
                         ("min_count", "max_count"), ("min_confidence", "max_confidence"),
                         ("min_similarity", "max_similarity")):
        if lower in values and values[lower] > values[upper]:
            raise RecognitionError("invalid_configuration", f"{lower} exceeds {upper}")
    content_keys = ("expected_text", "contains", "starts_with", "ends_with", "similarity_text")
    if values.get("linear_enhance") and not set(values["formats"]) <= _LINEAR_FORMATS:
        raise RecognitionError("invalid_configuration", "Small 1D mode requires only one-dimensional formats (e.g. CODE_128/EAN_13)")
    if values["reverse_match"] and not any(key in values for key in content_keys):
        raise RecognitionError("invalid_configuration", "reverse_match requires an explicit content rule")
    if ("min_similarity" in config or "max_similarity" in config) and "similarity_text" not in values:
        raise RecognitionError("invalid_configuration", "Similarity bounds require similarity_text")
    return values


def _checkpoint(cancel_event, deadline):
    if cancel_event is not None and cancel_event.is_set():
        raise RecognitionError("cancelled", "Recognition cancelled")
    if time.monotonic() >= deadline:
        raise RecognitionError("timeout", "Recognition time budget exceeded")


def _image(image):
    if not isinstance(image, np.ndarray):
        try:
            from PIL import Image
            if not isinstance(image, Image.Image):
                raise ValueError()
            image = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        except (ImportError, ValueError, TypeError):
            raise RecognitionError("invalid_image", "Expected a uint8 image") from None
    if image.dtype != np.uint8 or image.ndim not in (2, 3) or not image.size:
        raise RecognitionError("invalid_image", "Expected a nonempty uint8 gray/BGR/BGRA image")
    if image.shape[0] * image.shape[1] > _MAX_PIXELS:
        raise RecognitionError("invalid_image", "Image exceeds 16 megapixels; crop the inspection ROI")
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.shape[2] != 3:
            raise RecognitionError("invalid_image", "Unsupported channel count")
    return np.ascontiguousarray(image)


def _rotate(image, degrees):
    height, width = image.shape[:2]
    if degrees in (0, 90, 180, 270):
        inverses = {
            0: [[1, 0, 0], [0, 1, 0]],
            90: [[0, -1, width - 1], [1, 0, 0]],
            180: [[-1, 0, width - 1], [0, -1, height - 1]],
            270: [[0, 1, 0], [-1, 0, height - 1]],
        }
        return np.ascontiguousarray(np.rot90(image, degrees // 90)), np.array(inverses[degrees], dtype=float)
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), degrees, 1)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = int(math.ceil(height * sine + width * cosine))
    new_height = int(math.ceil(height * cosine + width * sine))
    matrix[0, 2] += (new_width - width) / 2
    matrix[1, 2] += (new_height - height) / 2
    rotated = cv2.warpAffine(image, matrix, (new_width, new_height), flags=cv2.INTER_NEAREST,
                             borderValue=255)
    return rotated, cv2.invertAffineTransform(matrix)


def _variants(gray, ocr=False):
    """At most 13 attempts; each transform maps decoder pixels back to the ROI."""
    identity = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
    yield "original", gray, identity
    normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    yield "contrast", normalized, identity
    if ocr:
        for angle in (90, 180, 270):
            image, inverse = _rotate(normalized, angle)
            yield f"rotate_{angle}", image, inverse
        return
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(normalized)
    yield "clahe", equalized, identity
    yield "otsu", cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1], identity
    yield "inverted", 255 - normalized, identity
    yield "adaptive", cv2.adaptiveThreshold(normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, 31, 5), identity
    yield "sharpen", cv2.addWeighted(normalized, 1.5, cv2.GaussianBlur(normalized, (0, 0), 1), -0.5, 0), identity
    if gray.size * 4 <= _MAX_PIXELS:
        yield "scale_2", cv2.resize(normalized, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), identity * 0.5
    for angle in (90, 180, 270, 15, -15):
        image, inverse = _rotate(normalized, angle)
        yield f"rotate_{angle}", image, inverse


def _geometry(points, inverse, shape):
    polygon = np.asarray(points, dtype=float)
    if polygon.shape != (4, 2) or not np.isfinite(polygon).all():
        raise RecognitionError("invalid_backend_output", "Recognition returned invalid bounds")
    polygon = np.column_stack((polygon, np.ones(4))) @ inverse.T
    polygon[:, 0] = np.clip(polygon[:, 0], 0, shape[1])
    polygon[:, 1] = np.clip(polygon[:, 1], 0, shape[0])
    x, y = np.floor(polygon.min(axis=0)).astype(int)
    right, bottom = np.ceil(polygon.max(axis=0)).astype(int)
    return polygon.tolist(), [int(x), int(y), int(right - x), int(bottom - y)]


def _linear_variants(gray):
    """Mild, bounded sampling for thin bars; never reconstruct a barcode payload."""
    identity = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
    yield "original", gray, identity
    oriented, original_inverse = _rotate(gray, 270 if gray.shape[0] > gray.shape[1] else 0)
    height, width = oriented.shape[:2]
    for angle in (0, 1.5, -1.5, 3.5, -3.5):
        radians = math.radians(angle)
        cosine, sine = abs(math.cos(radians)), abs(math.sin(radians))
        new_width = int(math.ceil(3 * (width * cosine + height * sine))) + 32
        new_height = int(math.ceil(3 * (height * cosine + width * sine))) + 32
        if new_width * new_height > _MAX_PIXELS:
            raise RecognitionError("invalid_configuration", "Small 1D enlargement exceeds 16 megapixels; crop the barcode ROI")
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 3)
        matrix[:, 2] += ((new_width - width) / 2, (new_height - height) / 2)
        image = cv2.warpAffine(oriented, matrix, (new_width, new_height),
                               flags=cv2.INTER_CUBIC, borderValue=255)
        inverse = (np.vstack((original_inverse, [0, 0, 1])) @
                   np.vstack((cv2.invertAffineTransform(matrix), [0, 0, 1])))[:2]
        sharp = cv2.addWeighted(image, 1.5, cv2.GaussianBlur(image, (0, 0), 1.5), -0.5, 0)
        for threshold in (75, 90):
            binary = cv2.threshold(sharp, threshold, 255, cv2.THRESH_BINARY)[1]
            yield f"linear_{angle:g}_{threshold}", binary, inverse


def _same_linear_region(first, second, *, match_format=True):
    if match_format and first["format"] != second["format"]:
        return False
    a, b = first["bounds"], second["bounds"]
    along = 0 if max(a[2], b[2]) >= max(a[3], b[3]) else 1
    across = 1 - along
    overlap = min(a[along] + a[along + 2], b[along] + b[along + 2]) - max(a[along], b[along])
    centers = abs(a[across] + a[across + 2] / 2 - b[across] - b[across + 2] / 2)
    return (overlap >= 0.75 * max(a[along + 2], b[along + 2]) and
            centers <= max(4, (a[across + 2] + b[across + 2]) / 2))


def _dependency(name):
    try:
        return importlib.import_module(name)
    except (ImportError, OSError) as exc:
        raise RecognitionError("backend_unavailable", f"Unavailable {name}: {exc}") from exc


def _decode(gray, config, cancel_event, deadline):
    zxing = _dependency("zxingcpp")
    selected = [getattr(zxing.BarcodeFormat, _FORMATS[label]) for label in config["formats"]]
    formats = selected
    names = {getattr(zxing.BarcodeFormat, value): key for key, value in _FORMATS.items()}
    attempts = 0
    enhanced = config.get("linear_enhance", False)
    groups = []
    variants = _linear_variants(gray) if enhanced else _variants(gray)
    for name, candidate, inverse in islice(variants, config["max_attempts"]):
        _checkpoint(cancel_event, deadline)
        attempts += 1
        decoded = zxing.read_barcodes(
            candidate, formats=formats, try_rotate=True, try_downscale=not enhanced, try_invert=True,
            text_mode=zxing.TextMode.Plain, return_errors=False,
        )
        _checkpoint(cancel_event, deadline)
        detections = []
        for item in decoded:
            if not item.valid:
                continue
            if not isinstance(item.text, str) or len(item.text) > _MAX_TEXT:
                raise RecognitionError("invalid_backend_output", "Invalid decoded text")
            position = item.position
            points = [[point.x, point.y] for point in
                      (position.top_left, position.top_right, position.bottom_right, position.bottom_left)]
            polygon, bounds = _geometry(points, inverse, gray.shape)
            detections.append({"text": item.text, "raw_text": item.text,
                               "format": names.get(item.format, str(item.format)),
                               "bounds": bounds, "polygon": polygon, "confidence": None,
                               "attempt": name})
        if detections:
            detections.sort(key=lambda d: (d["bounds"][1], d["bounds"][0]))
            if not enhanced:
                return detections, attempts
            used_groups = set()
            for detection in detections:
                matches = [group for group in groups
                           if id(group) not in used_groups and _same_linear_region(group, detection)]
                if any(set(a["observation_attempts"]) & set(b["observation_attempts"])
                       for i, a in enumerate(matches) for b in matches[i + 1:]):
                    for group in matches:
                        group["region_conflict"] = True
                    matches = matches[:1]
                if not matches:
                    group = {**detection, "candidate_texts": [], "observation_attempts": []}
                    groups.append(group)
                else:
                    group = matches[0]
                    # A taller decode can join scanlines previously seen at opposite edges.
                    for other in matches[1:]:
                        group["region_conflict"] = group.get("region_conflict", False) or other.get("region_conflict", False)
                        for key in ("candidate_texts", "observation_attempts"):
                            group[key].extend(v for v in other[key] if v not in group[key])
                        groups.remove(other)
                    boxes = [entry["bounds"] for entry in (*matches, detection)]
                    left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
                    right = max(b[0] + b[2] for b in boxes)
                    bottom = max(b[1] + b[3] for b in boxes)
                    group["bounds"] = [left, top, right - left, bottom - top]
                    group["polygon"] = [[left, top], [right, top], [right, bottom], [left, bottom]]
                used_groups.add(id(group))
                if name not in group["observation_attempts"]:
                    group["observation_attempts"].append(name)
                group["observations"] = len(group["observation_attempts"])
                if detection["raw_text"] not in group["candidate_texts"]:
                    group["candidate_texts"].append(detection["raw_text"])
                group["ambiguous"] = len(group["candidate_texts"]) > 1
    if enhanced:
        for i, first in enumerate(groups):
            for second in groups[i + 1:]:
                different_formats = (first["format"] != second["format"] and
                                     _same_linear_region(first, second, match_format=False))
                unproven_copies = (first["format"] == second["format"] and
                                  set(first["candidate_texts"]) & set(second["candidate_texts"]) and
                                  not set(first["observation_attempts"]) & set(second["observation_attempts"]))
                if different_formats or unproven_copies:
                    first["region_conflict"] = second["region_conflict"] = True
        for group in groups:
            group["ambiguous"] = group["ambiguous"] or group.get("region_conflict", False)
        return sorted(groups, key=lambda d: (d["bounds"][1], d["bounds"][0])), attempts
    return [], attempts


@lru_cache(maxsize=2)
def _ocr_engine(model_dir, language="ch_en"):
    rapid = _dependency("rapidocr_onnxruntime")
    options = {"intra_op_num_threads": 1, "inter_op_num_threads": 1,
               "det_use_cuda": False, "cls_use_cuda": False, "rec_use_cuda": False,
               "det_use_dml": False, "cls_use_dml": False, "rec_use_dml": False}
    if model_dir is not None:
        for kind, name in (
            ("det", "ch_PP-OCRv4_det_infer.onnx"),
            ("cls", "ch_ppocr_mobile_v2.0_cls_infer.onnx"),
            ("rec", "ch_PP-OCRv4_rec_infer.onnx"),
        ):
            if kind == "rec" and language == "latin":
                name = "latin_PP-OCRv5_rec_mobile.onnx"
            path = Path(model_dir) / name
            if not path.is_file():
                raise RecognitionError("model_unavailable", f"Missing RapidOCR model: {path.name}")
            options[f"{kind}_model_path"] = str(path)
    elif language == "latin":
        path = Path(__file__).resolve().parent / "assets" / "models" / "ocr" / "latin_PP-OCRv5_rec_mobile.onnx"
        if not path.is_file():
            raise RecognitionError("model_unavailable", f"Missing Latin OCR model: {path.name}")
        options["rec_model_path"] = str(path)
    try:
        return rapid.RapidOCR(**options)
    except (OSError, ValueError, RuntimeError) as exc:
        raise RecognitionError("model_unavailable", f"RapidOCR model initialization failed: {exc}") from exc


def _ocr(gray, config, runtime_root, cancel_event, deadline):
    model_dir = config.get("ocr_model_dir")
    if model_dir:
        path = Path(model_dir)
        if not path.is_absolute():
            if runtime_root is None:
                raise RecognitionError("invalid_configuration", "Relative ocr_model_dir requires runtime_root")
            path = Path(runtime_root) / path
        model_dir = str(path.resolve())
    while not _OCR_LOCK.acquire(timeout=0.02):
        _checkpoint(cancel_event, deadline)
    try:
        _checkpoint(cancel_event, deadline)
        source_shape = gray.shape
        resize_inverse = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
        scale = config["ocr_scale"] or (
            2 if min(gray.shape[:2]) < 96 and gray.size * 4 <= _MAX_PIXELS else 1)
        if gray.size * scale * scale > _MAX_PIXELS:
            raise RecognitionError("invalid_configuration", "OCR enlargement exceeds 16 megapixels; crop the text ROI")
        if scale > 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            resize_inverse = np.array([[1 / scale, 0, 0], [0, 1 / scale, 0]], dtype=float)
        engine = (_ocr_engine(model_dir) if config["ocr_language"] == "ch_en"
                  else _ocr_engine(model_dir, config["ocr_language"]))
        oriented, original_inverse = _rotate(gray, config["ocr_rotation"])
        attempts = 0
        best = None
        content_rule_names = {
            "expected_text", "contains", "starts_with", "ends_with", "similarity",
        }
        compare_candidates = any(
            key in config for key in (
                "expected_text", "contains", "starts_with", "ends_with",
                "similarity_text",
            )
        )
        # Select the reading direction before applying the final inverse judgment.
        candidate_config = {**config, "reverse_match": False}
        for name, candidate, inverse in _variants(oriented, ocr=True):
            if attempts >= config["max_attempts"]:
                break
            _checkpoint(cancel_event, deadline)
            attempts += 1
            single_line = config["ocr_single_line"]
            padding = 0 if single_line else min(48, max(12, int(round(min(candidate.shape[:2]) * 0.45))))
            border = 255 if float(np.median(candidate)) >= 127.5 else 0
            padded = cv2.copyMakeBorder(
                candidate, padding, padding, padding, padding,
                cv2.BORDER_CONSTANT, value=border,
            )
            rows, _timing = engine(
                padded, use_det=not single_line, use_cls=config["ocr_use_angle_classifier"], use_rec=True,
                text_score=0.0,
            )
            _checkpoint(cancel_event, deadline)
            if single_line:
                height, width = candidate.shape[:2]
                box = [[0, 0], [width, 0], [width, height], [0, height]]
                rows = [(box, text, confidence) for text, confidence in rows or []]
            detections = []
            padding_inverse = np.array(
                [[1, 0, -padding], [0, 1, -padding], [0, 0, 1]], dtype=float)
            inverse = (
                np.vstack((resize_inverse, [0, 0, 1])) @
                np.vstack((original_inverse, [0, 0, 1])) @
                np.vstack((inverse, [0, 0, 1])) @
                padding_inverse
            )[:2]
            for points, text, confidence in rows or []:
                if not isinstance(text, str) or not text or len(text) > _MAX_TEXT:
                    continue
                confidence = float(confidence)
                if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    raise RecognitionError("invalid_backend_output", "OCR returned invalid confidence")
                polygon, bounds = _geometry(points, inverse, source_shape)
                if single_line:
                    # The recognizer has no localized box in this mode; show the inspected ROI.
                    height, width = source_shape[:2]
                    polygon = [[0, 0], [width, 0], [width, height], [0, height]]
                    bounds = [0, 0, width, height]
                detections.append({"text": text, "raw_text": text, "confidence": confidence,
                                   "format": "TEXT", "polygon": polygon, "bounds": bounds, "attempt": name,
                                   "bounds_kind": "input_roi" if single_line else "detected_text"})
            if detections:
                if not compare_candidates:
                    return detections, attempts
                raw_text = config["ocr_separator"].join(item["raw_text"] for item in detections)
                _text, checks, _similarity = _text_rules(
                    raw_text, candidate_config, runtime_root, cancel_event)
                content_checks = [check for check in checks if check["name"] in content_rule_names]
                content_passed = bool(content_checks) and all(
                    check["passed"] for check in content_checks)
                confidence_passed = all(
                    config["min_confidence"] <= item["confidence"] <= config["max_confidence"]
                    for item in detections)
                score = (
                    int(content_passed),
                    sum(check["passed"] for check in content_checks),
                    int(confidence_passed),
                    sum(item["confidence"] for item in detections) / len(detections),
                )
                if best is None or score > best[0]:
                    best = (score, detections)
                if content_passed and confidence_passed:
                    return detections, attempts
        return (best[1] if best is not None else []), attempts
    finally:
        _OCR_LOCK.release()


def _check(name, value, passed, **details):
    return {"name": name, "label": name, "value": value, "passed": bool(passed), **details}


def _text_rules(raw, config, runtime_root, cancel_event):
    checks = [_check("raw_length", len(raw), config["min_raw_length"] <= len(raw) <= config["max_raw_length"],
                     lower=config["min_raw_length"], upper=config["max_raw_length"])]
    text = raw
    if config["lua_filter_enabled"] or "lua_filter_source" in config:
        try:
            from .script_rules import filter_barcode_evidence
        except ImportError:
            from script_rules import filter_barcode_evidence
        filtered = filter_barcode_evidence(
            text, config.get("lua_filter_source"), runtime_root=runtime_root,
            timeout_ms=config["lua_timeout_ms"], cancel_event=cancel_event,
        )
        if filtered["result"] == "PREVIEW":
            raise RecognitionError(filtered.get("error_code", "script_error"), filtered["message"])
        text = filtered["text"]
        checks.extend(filtered["checks"])
    if config["strip"]:
        text = text.strip()
    if config["remove_spaces"]:
        text = text.replace(" ", "")
    start = config["substring_start"] - 1
    text = text[start:start + config["substring_length"]]
    if config["case"] == "upper":
        text = text.upper()
    elif config["case"] == "lower":
        text = text.lower()
    if config["reverse_text"]:
        text = text[::-1]
    checks.append(_check("text_present", bool(text), bool(text)))
    checks.append(_check("length", len(text), config["min_length"] <= len(text) <= config["max_length"],
                         lower=config["min_length"], upper=config["max_length"]))
    compare = (lambda value: value if config["case_sensitive"] else value.casefold())
    value = compare(text)
    content = []
    for key, predicate in (
        ("expected_text", lambda target: value == target),
        ("contains", lambda target: target in value),
        ("starts_with", lambda target: value.startswith(target)),
        ("ends_with", lambda target: value.endswith(target)),
    ):
        if key in config:
            content.append(_check(key, text, predicate(compare(config[key])), expected=config[key]))
    similarity = None
    if "similarity_text" in config:
        if len(value) > 2048:
            raise RecognitionError("invalid_configuration", "Similarity comparison is limited to 2048 characters")
        similarity = SequenceMatcher(None, value, compare(config["similarity_text"]), autojunk=False).ratio()
        content.append(_check("similarity", similarity, config["min_similarity"] <= similarity <= config["max_similarity"],
                              lower=config["min_similarity"], upper=config["max_similarity"]))
    if config["reverse_match"]:
        checks.append(_check("reverse_match", text, not all(check["passed"] for check in content),
                             content_checks=content))
    else:
        checks.extend(content)
    return text, checks, similarity


def recognize(image, operator: str, config: dict, runtime_root: Path | None = None, cancel_event=None) -> dict:
    """Decode and evaluate an ROI. See recognition_config_schema for all fields.

    A detection alone passes with the default count constraints; configured
    content rules additionally apply to every barcode, or joined OCR lines.
    reverse_match inverts only content rules, never decode/count/length/confidence
    failures. Timeout checks surround native calls; they cannot interrupt a
    native OCR/ZXing call already in progress. Lua has a hard process deadline.
    """
    started = time.monotonic()
    evidence = {"result": "PREVIEW", "message": "", "measurements": {}, "checks": [],
                "detections": [], "text": ""}
    try:
        operator = _operator(operator)
        values = _config(operator, config)
        deadline = started + values["timeout_ms"] / 1000
        _checkpoint(cancel_event, deadline)
        source = _image(image)
        gray = source if source.ndim == 2 else cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        is_ocr = operator in _OCR_OPERATORS
        evidence["backend"] = "rapidocr_onnxruntime" if is_ocr else "zxingcpp"
        if is_ocr:
            evidence["ocr_language"] = values["ocr_language"]
            evidence["ocr_single_line"] = values["ocr_single_line"]
            detections, attempts = _ocr(gray, values, runtime_root, cancel_event, deadline)
        else:
            detections, attempts = _decode(gray, values, cancel_event, deadline)
        evidence["detections"] = detections
        checks = [_check("decoded", len(detections), bool(detections)),
                  _check("count", len(detections), values["min_count"] <= len(detections) <= values["max_count"],
                         lower=values["min_count"], upper=values["max_count"])]
        measurements = {"count": len(detections), "attempts": attempts}
        evidence["checks"] = checks
        evidence["measurements"] = measurements
        if values.get("linear_enhance"):
            checks.append(_check("decode_agreement", [d["candidate_texts"] for d in detections],
                                 bool(detections) and all(d["observations"] >= 2 and not d["ambiguous"]
                                                          for d in detections)))
        texts = []
        raw_texts = [d["raw_text"] for d in detections]
        if is_ocr and raw_texts:
            raw_texts = [values["ocr_separator"].join(raw_texts)]
            confidences = [d["confidence"] for d in detections]
            measurements.update(confidence_min=min(confidences), confidence_max=max(confidences),
                                confidence_mean=sum(confidences) / len(confidences))
            checks.append(_check("confidence", confidences,
                                 all(values["min_confidence"] <= v <= values["max_confidence"] for v in confidences),
                                 lower=values["min_confidence"], upper=values["max_confidence"]))
        for index, raw in enumerate(raw_texts):
            _checkpoint(cancel_event, deadline)
            text, text_checks, similarity = _text_rules(raw, values, runtime_root, cancel_event)
            checks.extend({**check, "detection_index": index} for check in text_checks)
            texts.append(text)
            if not is_ocr:
                detections[index]["text"] = text
            if similarity is not None:
                measurements[f"similarity_{index}"] = similarity
        evidence["text"] = (values["ocr_separator"] if is_ocr else "\n").join(texts)
        measurements["length"] = len(evidence["text"])
        evidence["raw_text"] = (values["ocr_separator"] if is_ocr else "\n").join(raw_texts)
        evidence["result"] = "OK" if all(check["passed"] for check in checks) else "NG"
        failed = [check["name"] for check in checks if not check["passed"]]
        evidence["message"] = ("Recognition and configured rules passed" if not failed else
                               "Recognition checks failed: " + ", ".join(dict.fromkeys(failed)))
        if values["annotate"]:
            output = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if source.ndim == 2 else source.copy()
            for detection in detections:
                cv2.polylines(output, [np.rint(detection["polygon"]).astype(np.int32)], True,
                              (0, 180, 0) if evidence["result"] == "OK" else (0, 0, 220), 2)
            evidence["output"] = output
        _checkpoint(cancel_event, deadline)
    except RecognitionError as exc:
        evidence.update(result="PREVIEW", message=str(exc), error_code=exc.code)
    except Exception as exc:
        evidence.update(result="PREVIEW", message=f"Recognition backend failed: {exc}", error_code="backend_error")
    evidence["measurements"]["elapsed_ms"] = round((time.monotonic() - started) * 1000, 3)
    return evidence


def generate_datamatrix(text: str, *, scale: int = 6) -> np.ndarray:
    """Encode a real ECC200 DataMatrix with ZXing auto sizing and quiet zone.

    Returns a uint8 gray image; does not save files. Encoding/size/backend errors
    raise RecognitionError. This does not emulate the native UI's approximate
    weighted version-capacity selection.
    """
    if not isinstance(text, str) or not text or len(text.encode("utf-8")) > 3000:
        raise RecognitionError("invalid_input", "DataMatrix needs 1..3000 UTF-8 bytes")
    if type(scale) is not int or not 1 <= scale <= 32:
        raise RecognitionError("invalid_configuration", "DataMatrix scale must be an integer in 1..32")
    zxing = _dependency("zxingcpp")
    try:
        code = zxing.create_barcode(text, zxing.BarcodeFormat.DataMatrix)
        image = np.asarray(zxing.write_barcode_to_image(code, scale=scale, add_quiet_zones=True)).copy()
        if image.size > _MAX_PIXELS:
            raise RecognitionError("invalid_configuration", "Generated DataMatrix exceeds image size limit")
        return image
    except RecognitionError:
        raise
    except Exception as exc:
        raise RecognitionError("encoding_failed", f"DataMatrix generation failed: {exc}") from exc


def mitsubishi_hex_checksum(hex_text: str) -> str:
    """Native FUN_140022670: strip ASCII spaces, sum hex bytes mod 256.

    Returns two uppercase hex characters or the native sentinel INVALID.
    This helper neither constructs PLC commands nor communicates with hardware.
    """
    if not isinstance(hex_text, str):
        return "INVALID"
    value = hex_text.upper().replace(" ", "")
    if not value or len(value) % 2 or not re.fullmatch(r"[0-9A-F]+", value):
        return "INVALID"
    return f"{sum(bytes.fromhex(value)) & 0xFF:02X}"
