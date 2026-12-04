"""Offline inference for the supplied YOLO_EX recipes, without production I/O.

detect_yolo accepts an already cropped/preprocessed ROI (uint8 gray/BGR/BGRA).
Boxes are [x, y, width, height] in that ROI, never full-board coordinates.
metric is the number of detections, not a pass score. Completed inference returns
OK/NG from the recovered count/area limits; unavailable inference stays PREVIEW.
Imported ONNX exports require a validated task/output contract; nothing is downloaded.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import threading
import time

import cv2
import numpy as np


class YoloError(ValueError):
    """An expected limitation, represented as PREVIEW by detect_yolo."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class YoloConfig:
    backend: int
    task: int
    version: int
    device: int
    precision: int
    classes_file: str
    model_file: str
    required_labels: tuple[str, ...]
    score_threshold: float
    nms_threshold: float
    objectness_threshold: float
    total_count_bounds: tuple[int, int]
    class_count_bounds: tuple[int, int]
    class_area_bounds: tuple[float, float]
    included_area_bounds: tuple[float, float]
    font_scale: float


def parse_yolo_config(raw_app_data: str) -> YoloConfig:
    """Read zero-based raw XML positions; text gaps must not be compacted.

    Sources: FUN_1401cd010 (XML), FUN_140289810 (property labels),
    FUN_1400ccbd0 (structure), FUN_140097590 (threshold arguments).
    """
    if not isinstance(raw_app_data, str):
        raise YoloError("invalid_configuration", "YOLO_EX appData must be a string")
    fields = raw_app_data.split(",")
    if len(fields) != 59 or fields[13] != "YOLO_EX":
        raise YoloError("invalid_configuration", "Expected the evidenced 59-field YOLO_EX appData")

    def number(index: int, low: float, high: float, integer: bool = False):
        try:
            value = float(fields[index])
        except ValueError as exc:
            raise YoloError("invalid_configuration", f"Invalid numeric appData[{index}]") from exc
        if not math.isfinite(value) or not low <= value <= high or (integer and not value.is_integer()):
            raise YoloError("invalid_configuration", f"Out-of-range numeric appData[{index}]")
        return int(value) if integer else value

    def bounds(lower: int, upper: int, high: float, integer: bool = False):
        values = (number(lower, 0, high, integer), number(upper, 0, high, integer))
        if values[0] > values[1]:
            raise YoloError("invalid_configuration", f"Reversed bounds at appData[{lower},{upper}]")
        return values

    return YoloConfig(
        backend=number(15, 0, 4, True),
        task=number(16, 0, 4, True),
        version=number(17, 0, 11, True),
        device=number(18, 0, 1, True),
        precision=number(19, 0, 2, True),
        classes_file=fields[43],
        model_file=fields[44],
        required_labels=tuple(label for label in fields[45].split(";") if label),
        score_threshold=number(23, 0, 1),
        nms_threshold=number(24, 0, 1),
        objectness_threshold=number(49, 0, 1),
        total_count_bounds=bounds(51, 50, 2000, True),
        class_count_bounds=bounds(53, 52, 2000, True),
        class_area_bounds=bounds(55, 54, float("inf")),
        included_area_bounds=bounds(57, 56, 2147483647),
        font_scale=number(58, 0, 10),
    )


@dataclass(frozen=True)
class ModelProfile:
    class_count: int
    output_shape: tuple[int, ...]
    objectness: bool = False
    input_size: tuple[int, int] = (640, 640)
    output_shapes: tuple[tuple[int, ...], ...] = ()


# Export shapes verified with the supplied files, not inferred from "YOLO" alone.
_ONE_CLASS_ROWS = ModelProfile(1, (1, 8400, 5))
_ONE_CLASS_CHANNELS = ModelProfile(1, (1, 5, 8400))
_PROFILES = {
    "6W_onnxruntime_1_8400_5.onnx": _ONE_CLASS_ROWS,
    "6W_V1.1_transposed.onnx": _ONE_CLASS_ROWS,
    "6W_V1.1.onnx": _ONE_CLASS_CHANNELS,
    "6W_V1.2_transposed.onnx": _ONE_CLASS_ROWS,
    "6W_V1.2.onnx": _ONE_CLASS_CHANNELS,
    "MARK_V1.0_transposed.onnx": _ONE_CLASS_ROWS,
    "MARK_V1.0.onnx": _ONE_CLASS_CHANNELS,
    "solder_onnxruntime_1_8400_5.onnx": _ONE_CLASS_ROWS,
    "network_cable_Telephone_line_onnxruntime_1_8400_6.onnx": ModelProfile(2, (1, 8400, 6)),
    "yolov5n.onnx": ModelProfile(80, (1, 25200, 85), True),
    "yolov5s.onnx": ModelProfile(80, (1, 25200, 85), True),
}
_IR_TO_ONNX = {
    "6W_openvino_1_8400_5.xml": "6W_onnxruntime_1_8400_5.onnx",
    "6W_V1.1_transposed.xml": "6W_V1.1_transposed.onnx",
    "6W_V1.2_transposed.xml": "6W_V1.2_transposed.onnx",
    "MARK_V1.0_transposed.xml": "MARK_V1.0_transposed.onnx",
    "solder_openvino_1_8400_5.xml": "solder_onnxruntime_1_8400_5.onnx",
    "network_cable_Telephone_line_openvino_1_8400_6.xml":
        "network_cable_Telephone_line_onnxruntime_1_8400_6.onnx",
}


def available_model_files(runtime: Path | None) -> tuple[str, ...]:
    if runtime is None:
        return ()
    base = Path(runtime) / "models" / "yolo"
    if not base.is_dir():
        return ()
    supported = set(_PROFILES) | set(_IR_TO_ONNX)
    return tuple(sorted(
        path.name for path in base.iterdir()
        if (path.name in supported or path.suffix.lower() == ".onnx")
        and path.is_file() and not path.is_symlink()
        and path.resolve().parent == base.resolve()
    ))


def model_class_count(filename: str, runtime: Path | None = None) -> int:
    profile_name = _IR_TO_ONNX.get(filename, filename)
    profile = _PROFILES.get(profile_name)
    if profile is None:
        if runtime is not None:
            metadata = _inspect_onnx(_asset_path(runtime, filename))
            names = metadata["metadata"].get("names")
            if names:
                return len(_metadata_names(names))
        raise YoloError("unsupported_model", f"No verified ONNX export profile for {filename}")
    return profile.class_count


def yolo_app_data_defaults(model_file: str, classes_file: str, *,
                           runtime: Path | None = None, task: int = 1,
                           version: int | None = None, extensions: dict | None = None) -> list[str]:
    for filename in (model_file, classes_file):
        if (not filename or filename in {".", ".."}
                or any(char in filename for char in ("/", "\\", ":", "\0", ",", "\n", "\r"))):
            raise YoloError("invalid_asset_path", "AI assets must be filenames inside runtime/models/yolo")
    profile_name = _IR_TO_ONNX.get(model_file, model_file)
    profile = _PROFILES.get(profile_name)
    if type(task) is not int or task not in range(5):
        raise YoloError("invalid_configuration", "Unknown YOLO task")
    if profile is None and (runtime is None or version is None):
        raise YoloError("unsupported_model", f"No verified ONNX export profile for {model_file}")
    if version is None:
        version = 2 if profile.objectness else 10
    if type(version) is not int or version not in range(12):
        raise YoloError("invalid_configuration", "Unknown YOLO version")

    fields = [
        "3.00", f"{task:.2f}", f"{version:.2f}", "0.00", "1.00",
        "0.00", "0.00", "0.00", "0.50", "0.20", "255.00",
        "0.00", "0.00", "0.00", "0.00", "0.00", "0.00", "0.00", "0.00", "0.00",
        "Missing", "", "", "", "0", "0", "0", "0",
        classes_file, model_file, "", "", "0", "0", "0.50", "2000.00", "1.00",
        "2000.00", "1.00", "100000.00", "0.00", "100000000.00", "0.00", "0.00",
    ]
    if len(fields) != 44:
        raise RuntimeError("YOLO appData defaults no longer match the evidenced 59-field schema.")
    if profile is None:
        prefix = ["0"]*15
        prefix[13] = "YOLO_EX"
        resolve_model(runtime, parse_yolo_config(",".join(prefix+fields)), _extensions(extensions))
    return fields


@dataclass(frozen=True)
class ResolvedModel:
    path: Path
    profile: ModelProfile
    substituted: bool


def _asset_path(runtime: Path, filename: str) -> Path:
    # Recipes contain filenames, not paths. Also reject Windows paths on POSIX.
    if not filename or any(char in filename for char in ("/", "\\", ":", "\0")) or filename in {".", ".."}:
        raise YoloError("invalid_asset_path", "Expected a filename inside runtime/models/yolo")
    base = (Path(runtime) / "models" / "yolo").resolve()
    path = (base / filename).resolve()
    if path.parent != base:
        raise YoloError("invalid_asset_path", "Model/class asset escapes runtime/models/yolo")
    return path


def resolve_model(runtime: Path, config: YoloConfig, extensions: dict | None = None) -> ResolvedModel:
    """Select only a named, supplied ONNX counterpart; never load .pt files."""
    if not config.model_file:
        raise YoloError("model_missing", "YOLO model filename is missing from appData[44]")
    _asset_path(runtime, config.model_file)
    name = _IR_TO_ONNX.get(config.model_file, config.model_file)
    if name not in _PROFILES and Path(name).suffix.lower() != ".onnx":
        raise YoloError("unsupported_model", f"No verified ONNX export profile for {config.model_file}")
    path = _asset_path(runtime, name)
    if not path.is_file():
        raise YoloError("model_missing", f"ONNX model missing: {path}")
    if name not in _PROFILES:
        return ResolvedModel(path, _imported_profile(path, runtime, config, extensions or {}), False)
    profile = _PROFILES[name]
    if config.task != 1 or config.version not in (2, 4, 5, 8, 9, 10):
        raise YoloError("unsupported_configuration", "Supplied model is a decoded Detect export")
    if profile.objectness != (config.version in (2, 4)):
        raise YoloError("unsupported_configuration", "Recipe version and supplied model head disagree")
    return ResolvedModel(path, profile, name != config.model_file)


@lru_cache(maxsize=4)
def _inspect_onnx_cached(path: str, mtime_ns: int, size: int) -> dict:
    try:
        import onnx
    except ImportError as exc:
        raise YoloError("dependency_missing", "Imported model inspection requires onnx") from exc
    try:
        model = onnx.load(path, load_external_data=False)
        if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
            raise YoloError("unsupported_model", "External ONNX tensor files are not supported")
        initializers = {value.name for value in model.graph.initializer}

        def tensor(value):
            item = value.type.tensor_type
            return {"name": value.name, "dtype": item.elem_type,
                    "shape": [int(d.dim_value) if d.HasField("dim_value") else None
                              for d in item.shape.dim]}

        return {"inputs": [tensor(v) for v in model.graph.input if v.name not in initializers],
                "outputs": [tensor(v) for v in model.graph.output],
                "metadata": {p.key: p.value for p in model.metadata_props}}
    except YoloError:
        raise
    except Exception as exc:
        raise YoloError("unsupported_model", f"Cannot inspect ONNX graph: {exc}") from exc


def _inspect_onnx(path: Path) -> dict:
    stat = path.stat()
    return _inspect_onnx_cached(str(path), stat.st_mtime_ns, stat.st_size)


def _metadata_names(raw: str) -> tuple[str, ...]:
    import ast
    try:
        names = ast.literal_eval(raw)
        if isinstance(names, dict):
            if set(names) != set(range(len(names))):
                raise ValueError("Class IDs must be contiguous integers")
            names = [names[index] for index in range(len(names))]
        if (not isinstance(names, (list, tuple)) or not names
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)):
            raise ValueError("Class names must be nonempty and unique")
        return tuple(names)
    except (ValueError, SyntaxError, TypeError) as exc:
        raise YoloError("invalid_classes", f"Invalid ONNX class names metadata: {exc}") from exc


def _positive_ints(value, length: int, maximum: int, name: str) -> tuple[int, ...]:
    if (not isinstance(value, (list, tuple)) or len(value) != length
            or any(type(v) is not int or not 1 <= v <= maximum for v in value)):
        raise YoloError("invalid_configuration", f"Invalid {name}")
    return tuple(value)


def _extensions(value) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise YoloError("invalid_configuration", "YOLO extensions must be an object")
    if "class_count" in value:
        _positive_ints([value["class_count"]], 1, 10000, "class_count")
    if "input_size" in value:
        _positive_ints(value["input_size"], 2, 4096, "input_size")
    if "keypoint_shape" in value:
        count, dimensions = _positive_ints(value["keypoint_shape"], 2, 256, "keypoint_shape")
        if dimensions not in (2, 3):
            raise YoloError("invalid_configuration", "Keypoints need two or three coordinates")
    if value.get("classification_activation", "native") not in ("native", "softmax", "probabilities"):
        raise YoloError("invalid_configuration", "Unknown classification_activation")
    return value


def _imported_profile(path: Path, runtime: Path, config: YoloConfig, extensions: dict) -> ModelProfile:
    metadata = _inspect_onnx(path)
    inputs, outputs = metadata["inputs"], metadata["outputs"]
    if len(outputs) != (2 if config.task == 2 else 1):
        raise YoloError("unsupported_output", "ONNX output count does not match recipe task")
    if len(inputs) != 1 or inputs[0]["dtype"] != 1:
        raise YoloError("unsupported_input", "Expected one float32 NCHW ONNX image input")
    shape = inputs[0]["shape"]
    if len(shape) != 4 or shape[:2] not in ([1, 3], [None, 3]):
        raise YoloError("unsupported_input", "Expected batch-one three-channel ONNX input")
    size = extensions.get("input_size", [shape[3], shape[2]])
    width, height = _positive_ints(size, 2, 4096, "input_size")
    if any(actual is not None and actual != expected
           for actual, expected in zip(shape[2:], (height, width))):
        raise YoloError("unsupported_input", "Configured input size contradicts ONNX graph")
    # Class names are the authority. Output channel arithmetic never invents nc.
    classes_path = _asset_path(runtime, config.classes_file)
    if classes_path.suffix.lower() != ".txt" or not classes_path.is_file():
        raise YoloError("classes_missing", "Imported model needs its UTF-8 class file")
    labels = tuple(classes_path.read_text(encoding="utf-8-sig").splitlines())
    if not labels or any(not name for name in labels) or len(set(labels)) != len(labels):
        raise YoloError("invalid_classes", "Class labels must be nonempty and unique")
    nc = len(labels)
    if extensions.get("class_count", nc) != nc:
        raise YoloError("class_count_mismatch", "Explicit class_count differs from class file")
    names = metadata["metadata"].get("names")
    if names and _metadata_names(names) != labels:
        raise YoloError("class_count_mismatch", "Class file names/order differ from ONNX metadata")
    task_name = ("classify", "detect", "segment", "pose", "obb")[config.task]
    if metadata["metadata"].get("task", task_name) != task_name:
        raise YoloError("unsupported_configuration", "ONNX task metadata contradicts recipe")
    specified = extensions.get("output_shapes")
    if specified is None and "output_shape" in extensions:
        specified = [extensions["output_shape"]]
    if specified is None:
        specified = [value["shape"] for value in outputs]
    if not isinstance(specified, (tuple, list)) or len(specified) != len(outputs):
        raise YoloError("unsupported_output", "Output count contradicts ONNX graph")
    shapes = []
    for actual, expected in zip(outputs, specified):
        dims = _positive_ints(expected, len(actual["shape"]), 1048576, "output_shapes")
        if actual["dtype"] not in (1, 10) or any(
                a is not None and a != b for a, b in zip(actual["shape"], dims)):
            raise YoloError("unsupported_output", "Output profile contradicts ONNX graph")
        if math.prod(dims) > 32_000_000:
            raise YoloError("unsupported_output", "Output tensor exceeds supported memory bound")
        shapes.append(dims)
    return ModelProfile(nc, shapes[0], config.version in (2, 4),
                        (width, height), tuple(shapes))


def _read_classes(runtime: Path, config: YoloConfig, profile: ModelProfile) -> tuple[str, ...]:
    if not config.classes_file:
        raise YoloError("classes_missing", "Class filename is missing from appData[43]")
    path = _asset_path(runtime, config.classes_file)
    if path.suffix.lower() != ".txt":
        raise YoloError("invalid_asset_path", "The class asset must be a UTF-8 .txt file")
    if not path.is_file():
        raise YoloError("classes_missing", f"Class file missing: {path}")
    labels = tuple(path.read_text(encoding="utf-8-sig").splitlines())
    if not labels or any(not label for label in labels) or len(set(labels)) != len(labels):
        raise YoloError("invalid_classes", "Empty or duplicate class labels would make counts ambiguous")
    if len(labels) != profile.class_count:
        raise YoloError("class_count_mismatch",
                        f"Model requires {profile.class_count} classes; file contains {len(labels)}")
    return labels


def _bgr(image: np.ndarray) -> np.ndarray:
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
            image.ndim not in (2, 3) or image.shape[0] == 0 or image.shape[1] == 0):
        raise YoloError("invalid_image", "Expected a nonempty uint8 gray, BGR or BGRA ROI")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.shape[2] != 3:
        raise YoloError("invalid_image", "Unsupported image channel count")
    return np.ascontiguousarray(image)


@dataclass(frozen=True)
class Letterbox:
    scale: float
    left: int
    top: int
    width: int
    height: int
    resized_width: int
    resized_height: int
    net_width: int = 0
    net_height: int = 0


def prepare_input(image: np.ndarray, size: tuple[int, int] = (640, 640)):
    """FUN_1400ee740 / FUN_140103ad0: 114 border, RGB, 1/255, float32 NCHW."""
    image = _bgr(image)
    height, width = image.shape[:2]
    net_width, net_height = size
    if min(size) < 1:
        raise YoloError("unsupported_input", "Invalid network input dimensions")
    scale = min(net_width / width, net_height / height)
    resized_width = int(math.floor(width * scale + 0.5))
    resized_height = int(math.floor(height * scale + 0.5))
    if min(resized_width, resized_height) < 1:
        raise YoloError("unsupported_input", "ROI aspect ratio collapses a letterbox dimension")
    left = int(math.floor((net_width - resized_width) / 2 - 0.1 + 0.5))
    top = int(math.floor((net_height - resized_height) / 2 - 0.1 + 0.5))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, net_height - resized_height - top,
                                left, net_width - resized_width - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    blob = cv2.dnn.blobFromImage(padded, 1 / 255, size, swapRB=True, crop=False)
    return blob, Letterbox(scale, left, top, width, height, resized_width, resized_height,
                          net_width, net_height)


def _rows(output, channels: int, probability_end: int | None = None) -> np.ndarray:
    if isinstance(output, (list, tuple)):
        if len(output) != 1:
            raise YoloError("unsupported_output", "Only a single decoded detection output is supported")
        output = output[0]
    if not isinstance(output, np.ndarray) or output.ndim != 3 or output.shape[0] != 1:
        raise YoloError("unsupported_output", "Expected batch-one [1,N,C] or [1,C,N] detection output")
    if (output.shape[1] == channels) == (output.shape[2] == channels):
        raise YoloError("unsupported_output", "Output class width is incompatible or axes are ambiguous")
    rows = output[0] if output.shape[2] == channels else output[0].T
    if rows.dtype.kind != "f" or not np.isfinite(rows).all():
        raise YoloError("unsupported_output", "Detection output must contain finite floating point values")
    probabilities = rows[:, 4:probability_end] if probability_end is not None else rows[:, 4:]
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise YoloError("unsupported_output", "Expected decoded probabilities in [0,1], not logits")
    with np.errstate(over="ignore", invalid="ignore"):
        rows = rows.astype(np.float32, copy=False)
    if not np.isfinite(rows).all():
        raise YoloError("unsupported_output", "Tensor exceeds float32 range")
    return rows


def encode_mask_rle(mask: np.ndarray) -> dict:
    """JSON-safe row-major binary RLE, starting with the zero run."""
    flat = np.asarray(mask != 0, dtype=np.uint8).ravel()
    edges = np.flatnonzero(np.diff(flat)) + 1
    counts = np.diff(np.r_[0, edges, flat.size]).astype(int).tolist()
    if flat.size and flat[0]:
        counts.insert(0, 0)
    return {"size": list(mask.shape), "counts": counts, "order": "C"}


def decode_mask_rle(encoded: dict) -> np.ndarray:
    height, width = _positive_ints(encoded.get("size"), 2, 32768, "mask size")
    counts = encoded.get("counts")
    if (height * width > 64_000_000 or encoded.get("order") != "C"
            or not isinstance(counts, list)
            or any(type(c) is not int or c < 0 for c in counts)
            or sum(counts) != height * width):
        raise YoloError("unsupported_output", "Malformed binary mask RLE")
    return np.repeat(np.arange(len(counts), dtype=np.uint8) % 2, counts).reshape(height, width) * 255


def _classify(output, config, classes, transform, extensions):
    outputs = output if isinstance(output, (list, tuple)) else [output]
    if len(outputs) != 1:
        raise YoloError("unsupported_output", "Classification needs a single score tensor")
    values = outputs[0]
    if (not isinstance(values, np.ndarray) or values.shape not in (
            (1, len(classes)), (len(classes),), (1, len(classes), 1, 1))
            or values.dtype.kind != "f" or not np.isfinite(values).all()):
        raise YoloError("unsupported_output", "Invalid batch-one classification scores")
    values = values.reshape(-1).astype(np.float64)
    mode = extensions.get("classification_activation", "native")
    probabilities = np.exp(values - values.max())
    probabilities /= probabilities.sum()
    scores = probabilities if mode == "softmax" or (mode == "native" and config.version == 2) else values
    if mode == "probabilities" and (np.any(scores < 0) or np.any(scores > 1)
                                  or not np.isclose(scores.sum(), 1, atol=1e-3)):
        raise YoloError("unsupported_output", "Classification probabilities must sum to one")
    index = int(np.argmax(scores))
    return [{"class_id": index, "class_name": classes[index], "confidence": float(scores[index]),
             "box": [0, 0, transform.width, transform.height],
             "area": transform.width * transform.height, "geometry": "classification_roi",
             "class_scores": values.tolist(), "softmax_probabilities": probabilities.tolist()}]


def _probabilistic_overlap(box, others):
    # Gaussian covariance for an oriented rectangle, then Bhattacharyya distance.
    # Native FUN_1400f7fe0 uses the same covariance/Hellinger formulation.
    def covariance(rects):
        radians = rects[:, 4]
        c, s = np.cos(radians), np.sin(radians)
        xvar, yvar = rects[:, 2] ** 2 / 12, rects[:, 3] ** 2 / 12
        return xvar*c*c + yvar*s*s, xvar*s*s + yvar*c*c, (xvar-yvar)*s*c

    a, b, c = covariance(box[None])
    aa, bb, cc = covariance(others)
    epsilon = 1e-7
    denom = (a+aa)*(b+bb) - (c+cc)**2 + epsilon
    dx, dy = box[0] - others[:, 0], box[1] - others[:, 1]
    position = ((a+aa)*dy*dy + (b+bb)*dx*dx - 2*(c+cc)*dx*dy) / (4*denom)
    shape = .5 * np.log(denom / (4*np.sqrt(
        np.maximum(a*b-c*c, 0)*np.maximum(aa*bb-cc*cc, 0)) + epsilon) + epsilon)
    distance = np.clip(position + shape, epsilon, 100)
    return 1 - np.sqrt(1 - np.exp(-distance) + epsilon)


def _rotated_nms(boxes, scores, threshold):
    # Fast NMS compares against every earlier score, including suppressed rows.
    order = np.argsort(-scores, kind="stable")
    kept = []
    for position, index in enumerate(order):
        if not position or np.max(_probabilistic_overlap(boxes[index], boxes[order[:position]])) < threshold:
            kept.append(int(index))
    return kept


def postprocess(output, config: YoloConfig, classes: tuple[str, ...],
                transform: Letterbox, extensions: dict | None = None) -> list[dict]:
    """Decode native task/version layouts; all geometry remains ROI-relative."""
    extensions = _extensions(extensions)
    if config.task not in range(5) or config.version not in range(12) or not classes:
        raise YoloError("unsupported_configuration", "Unknown task/version or empty class list")
    if config.task == 0:
        return _classify(output, config, classes, transform, extensions)
    outputs = list(output) if isinstance(output, (list, tuple)) else [output]
    if len(outputs) != (2 if config.task == 2 else 1):
        raise YoloError("unsupported_output", "Output tensor count does not match task")
    proto = None
    if config.task == 2:
        candidates = [o for o in outputs if isinstance(o, np.ndarray) and o.ndim == 4]
        if len(candidates) != 1:
            raise YoloError("unsupported_output", "Segment needs one [1,32,H,W] prototype tensor")
        proto = candidates[0]
        if (proto.shape[:2] != (1, 32) or min(proto.shape[2:]) <= 0
                or proto.dtype.kind != "f" or not np.isfinite(proto).all()):
            raise YoloError("unsupported_output", "Invalid mask prototypes")
        prediction = next(o for o in outputs if o is not proto)
    else:
        prediction = outputs[0]
    end_to_end = config.version == 11
    objectness = config.version in (2, 4) and config.task in (1, 2)
    if config.task == 3 and len(classes) != 1:
        raise YoloError("class_count_mismatch", "Native Pose has one object class")
    keypoint_shape = tuple(extensions.get("keypoint_shape", (17, 3)))
    offset = 6 if end_to_end else 5 if config.task == 3 else (5 if objectness else 4) + len(classes)
    extra = 32 if config.task == 2 else math.prod(keypoint_shape) if config.task == 3 else 1 if config.task == 4 else 0
    probability_end = 5 if end_to_end or config.task == 3 else offset
    rows = _rows(prediction, offset + extra, probability_end)
    if config.task == 3 and keypoint_shape[1] == 3 and (
            np.any(rows[:, offset+2::3] < 0) or np.any(rows[:, offset+2::3] > 1)):
        raise YoloError("unsupported_output", "Invalid keypoint confidence")
    if not len(rows):
        return []
    if end_to_end:
        ids = rows[:, 5]
        if np.any(ids != np.floor(ids)) or np.any(ids < 0) or np.any(ids >= len(classes)):
            raise YoloError("unsupported_output", "Invalid decoded class IDs")
        class_ids = ids.astype(np.int64)
        scores = rows[:, 4]
    elif config.task == 3:
        class_ids, scores = np.zeros(len(rows), np.int64), rows[:, 4]
    else:
        start = 5 if objectness else 4
        class_ids = np.argmax(rows[:, start:offset], axis=1)
        scores = rows[np.arange(len(rows)), start + class_ids]
    valid = scores >= config.score_threshold
    if objectness:
        scores = scores * rows[:, 4]
        valid &= rows[:, 4] >= config.objectness_threshold
        valid &= scores >= config.score_threshold
    # Keep coefficient, keypoint and angle channels out of probability checks.
    raw_boxes = rows[:, :4].astype(np.float64)
    if config.task != 4 and config.version in (1, 7, 11):
        if config.version == 1:
            size = extensions.get("input_size", (
                transform.net_width or transform.resized_width + 2 * transform.left,
                transform.net_height or transform.resized_height + 2 * transform.top))
            raw_boxes *= np.array([size[0], size[1], size[0], size[1]])
            raw_boxes = np.round(raw_boxes, decimals=5)
        raw_boxes[:, 2:] -= raw_boxes[:, :2]
    else:
        raw_boxes[:, :2] -= raw_boxes[:, 2:] / 2
    valid &= (raw_boxes[:, 2] > 0) & (raw_boxes[:, 3] > 0)
    rows, scores, class_ids, boxes = rows[valid], scores[valid], class_ids[valid], raw_boxes[valid]
    if not len(rows):
        return []
    boxes[:, 0] -= transform.left
    boxes[:, 1] -= transform.top
    boxes /= transform.scale
    rotated = None
    if config.task == 4:
        rotated = np.c_[boxes[:, :2] + boxes[:, 2:]/2, boxes[:, 2:], rows[:, -1]].astype(np.float64)
        swap = rotated[:, 3] > rotated[:, 2]
        rotated[swap, 2:4] = rotated[swap, 2:4][:, ::-1]
        rotated[swap, 4] += math.pi / 2
        rotated[:, 4] %= math.pi
        kept = _rotated_nms(rotated, scores, config.nms_threshold)
    elif end_to_end:
        kept = range(len(rows))
    else:
        kept = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(),
                          config.score_threshold, config.nms_threshold), dtype=np.int64).reshape(-1)
    detections = []
    for index in kept:
        x, y, width, height = boxes[index]
        polygon = None
        if rotated is not None:
            cx, cy, rw, rh, angle = rotated[index]
            degrees = float(math.degrees(angle))
            polygon = cv2.boxPoints(((float(cx), float(cy)), (float(rw), float(rh)), degrees))
            x, y = polygon.min(axis=0)
            width, height = polygon.max(axis=0) - (x, y)
        x1, y1 = int(np.clip(x, 0, transform.width)), int(np.clip(y, 0, transform.height))
        x2, y2 = int(np.clip(x+width, 0, transform.width)), int(np.clip(y+height, 0, transform.height))
        if x2 <= x1 or y2 <= y1:
            continue
        class_id = int(class_ids[index])
        detection = {
            "class_id": class_id, "class_name": classes[class_id],
            "confidence": float(scores[index]), "box": [x1, y1, x2-x1, y2-y1],
            "area": (x2-x1)*(y2-y1),
        }
        if proto is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                logits = (rows[index, offset:].astype(np.float32) @
                          proto[0].astype(np.float32).reshape(32, -1)).reshape(proto.shape[2:])
            if not np.isfinite(logits).all():
                raise YoloError("unsupported_output", "Mask coefficient multiplication overflowed")
            net_size = extensions.get("input_size", (
                transform.net_width or transform.resized_width + 2*transform.left,
                transform.net_height or transform.resized_height + 2*transform.top))
            expanded = cv2.resize(logits, tuple(net_size), interpolation=cv2.INTER_LINEAR)
            unpadded = expanded[transform.top:transform.top+transform.resized_height,
                                transform.left:transform.left+transform.resized_width]
            restored = cv2.resize(unpadded, (transform.width, transform.height), interpolation=cv2.INTER_LINEAR)
            mask = np.zeros((transform.height, transform.width), np.uint8)
            mask[y1:y2, x1:x2] = (restored[y1:y2, x1:x2] > 0).astype(np.uint8)*255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            detection.update(mask=encode_mask_rle(mask), mask_area=int(np.count_nonzero(mask)),
                             polygons=[contour.reshape(-1, 2).tolist() for contour in contours])
        if config.task == 3:
            points = rows[index, offset:].reshape(keypoint_shape).astype(np.float64)
            points[:, 0] = (points[:, 0] - transform.left) / transform.scale
            points[:, 1] = (points[:, 1] - transform.top) / transform.scale
            if keypoint_shape[1] == 3 and (np.any(points[:, 2] < 0) or np.any(points[:, 2] > 1)):
                raise YoloError("unsupported_output", "Invalid keypoint confidence")
            detection["keypoints"] = points.tolist()
        if polygon is not None:
            detection.update(rotated_box=[float(cx),float(cy),float(rw),float(rh),degrees],
                             angle=degrees, polygon=polygon.tolist(), area=int(rw)*int(rh))
        detections.append(detection)
    return detections


_NET_LOCK = threading.RLock()


@lru_cache(maxsize=2)
def _load_net(path: str, mtime_ns: int, size: int):
    # Reading bytes keeps Unicode Windows paths out of OpenCV's filename APIs.
    payload = Path(path).read_bytes()
    net = cv2.dnn.readNetFromONNX(np.frombuffer(payload, dtype=np.uint8))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net, hashlib.sha256(payload).hexdigest()


def _forward(net, blob: np.ndarray):
    net.setInput(blob)
    return net.forward(net.getUnconnectedOutLayersNames())


@lru_cache(maxsize=2)
def _load_ort(path: str, mtime_ns: int, size: int):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise YoloError("dependency_missing", "Imported ONNX execution requires onnxruntime") from exc
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 3
        session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        with Path(path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return session, digest
    except OSError:
        raise
    except Exception as exc:
        raise YoloError("inference_failed", f"ONNX Runtime model loading failed: {exc}") from exc


def _forward_ort(session, blob, cancel_event):
    import onnxruntime as ort
    finished = threading.Event()
    options = ort.RunOptions()
    watcher = None
    if cancel_event is not None:
        def watch():
            while not finished.wait(.05):
                if cancel_event.is_set():
                    options.terminate = True
                    return
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
    try:
        return tuple(session.run(None, {session.get_inputs()[0].name: blob}, options))
    except Exception as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise YoloError("cancelled", "YOLO inference cancelled") from exc
        raise YoloError("inference_failed", f"ONNX Runtime inference failed: {exc}") from exc
    finally:
        finished.set()
        if watcher is not None:
            watcher.join(timeout=1)


def _observations(detections: list[dict], classes: tuple[str, ...], config: YoloConfig):
    """FUN_1400ef160: label filter, integer area bounds, then three statistics.

    Absent classes are NOT inserted into the minimum-count map in the original.
    Native callers 0x1400b336c / 0x1400c781c apply three inclusive intervals.
    Our ROI-clipped boxes differ from the original truncation/clipping order.
    """
    counts = {name: sum(d["class_name"] == name for d in detections) for name in classes}
    included_counts = {name: 0 for name in classes}
    included_areas = []
    lower_area, upper_area = (int(value) for value in config.included_area_bounds)
    for detection in detections:
        label_matches = not config.required_labels or detection["class_name"] in config.required_labels
        area_matches = 0 < detection["area"] and lower_area <= detection["area"] <= upper_area
        detection["included"] = bool(label_matches and area_matches)
        detection["exclusion_reason"] = (
            "label_filter" if not label_matches else "area_filter" if not area_matches else None
        )
        if detection["included"]:
            included_counts[detection["class_name"]] += 1
            included_areas.append(detection["area"])
    counted_total = sum(included_counts.values())
    minimum_count = min((count for count in included_counts.values() if count > 0), default=0)
    minimum_area = min(included_areas, default=0)
    measurements = {
        "detection_count": float(len(detections)),
        "counted_total": float(counted_total),
        "minimum_present_class_count": float(minimum_count),
        "minimum_included_box_area": float(minimum_area),
        "max_confidence": max((d["confidence"] for d in detections), default=0.0),
        "detected_box_area_sum": float(sum(d["area"] for d in detections)),
    }
    for name, count in counts.items():
        measurements[f"class_count:{name}"] = float(count)
        measurements[f"included_class_count:{name}"] = float(included_counts[name])
    checks = []
    for name, value, limits in (
        ("total_count", counted_total, config.total_count_bounds),
        ("minimum_present_class_count", minimum_count, config.class_count_bounds),
        ("minimum_included_box_area", minimum_area, config.class_area_bounds),
    ):
        checks.append({
            "name": name, "value": value, "lower": limits[0], "upper": limits[1],
            "passed": bool(limits[0] <= value <= limits[1]),
            "reason": "Native inclusive lower/upper limits; all three checks must pass",
        })
    return measurements, checks


def detect_yolo(image: np.ndarray, raw_app_data: str, runtime: Path,
                extensions: dict | None = None, cancel_event=None) -> dict:
    """Run supplied local ONNX weights and return an engine-compatible dictionary.

    No files are written. No original executable, device, .pt or pickle is used.
    runtime is the directory containing models/yolo (also valid beside a frozen
    onedir executable). Caller owns ROI cropping, rotation and board offsets.
    """
    started = time.perf_counter()
    result = {
        "output": image.copy() if isinstance(image, np.ndarray) else np.empty((0, 0, 3), np.uint8),
        "result": "PREVIEW", "metric": None, "message": "",
        "measurements": {}, "checks": [], "detections": [],
        "inference_status": "unavailable", "reason_code": "",
        "backend_used": "OpenCV DNN CPU FP32",
    }
    try:
        def check_cancelled():
            if cancel_event is not None and cancel_event.is_set():
                raise YoloError("cancelled", "YOLO inference cancelled")

        check_cancelled()
        bgr = _bgr(image)
        config = parse_yolo_config(raw_app_data)
        extensions = _extensions(extensions)
        result["configuration"] = asdict(config)
        if config.backend not in (1, 2, 3):
            raise YoloError("unsupported_configuration", "This offline adapter requires ONNX weights")
        if (_IR_TO_ONNX.get(config.model_file, config.model_file) in _PROFILES
                and (config.task != 1 or config.version not in (2, 4, 5, 8, 9, 10))):
            raise YoloError("unsupported_configuration", "Supplied model task/version disagrees with recipe")
        model = resolve_model(Path(runtime), config, extensions)
        if extensions.get("class_count", model.profile.class_count) != model.profile.class_count:
            raise YoloError("class_count_mismatch", "Explicit class_count contradicts model profile")
        if tuple(extensions.get("input_size", model.profile.input_size)) != model.profile.input_size:
            raise YoloError("unsupported_input", "Explicit input_size contradicts model profile")
        expected_shapes = model.profile.output_shapes or (model.profile.output_shape,)
        explicit_shapes = extensions.get("output_shapes")
        if explicit_shapes is None and "output_shape" in extensions:
            explicit_shapes = [extensions["output_shape"]]
        if explicit_shapes is not None:
            if (not isinstance(explicit_shapes, (list, tuple))
                    or any(not isinstance(s, (list, tuple)) for s in explicit_shapes)
                    or tuple(tuple(s) for s in explicit_shapes) != expected_shapes):
                raise YoloError("unsupported_output", "Explicit output_shapes contradict model profile")
        result["model_path"] = str(model.path)
        result["model_substituted"] = model.substituted
        classes = _read_classes(Path(runtime), config, model.profile)
        blob, transform = prepare_input(bgr, model.profile.input_size)
        stat = model.path.stat()
        # Net.setInput/forward mutate shared buffers. Keep loading and inference
        # together; copy outputs before releasing a cached net to another call.
        with _NET_LOCK:
            check_cancelled()
            if model.profile.output_shapes:
                session, digest = _load_ort(str(model.path), stat.st_mtime_ns, stat.st_size)
                outputs = _forward_ort(session, blob, cancel_event)
                result["backend_used"] = "ONNX Runtime CPU FP32"
            else:
                net, digest = _load_net(str(model.path), stat.st_mtime_ns, stat.st_size)
                outputs = tuple(value.copy() for value in _forward(net, blob))
        check_cancelled()
        result["model_sha256"] = digest
        result["input_shape"] = list(blob.shape)
        result["output_shapes"] = [list(value.shape) for value in outputs]
        shapes = model.profile.output_shapes or (model.profile.output_shape,)
        if tuple(value.shape for value in outputs) != shapes:
            raise YoloError("unsupported_output", f"Expected export outputs {shapes}; "
                            f"received {result['output_shapes']}")
        task_extensions = dict(extensions, input_size=list(model.profile.input_size))
        detections = postprocess(outputs, config, classes, transform, task_extensions)
        measurements, checks = _observations(detections, classes, config)
        output = bgr.copy()
        for detection in detections:
            if not detection["included"]:
                continue
            x, y, width, height = detection["box"]
            if "mask" in detection:
                mask = decode_mask_rle(detection["mask"]) != 0
                output[mask] = (output[mask].astype(np.float32)*.6 + np.array([0,200,255])*.4).astype(np.uint8)
            if "polygon" in detection:
                cv2.polylines(output, [np.round(detection["polygon"]).astype(np.int32)], True, (0,200,255), 2)
            else:
                cv2.rectangle(output, (x, y), (x + width - 1, y + height - 1), (0, 200, 255), 2)
            for point in detection.get("keypoints", ()):
                if len(point) == 2 or point[2] >= config.score_threshold:
                    px, py = point[:2]
                    if 0 <= px < output.shape[1] and 0 <= py < output.shape[0]:
                        cv2.circle(output, (int(px),int(py)), 3, (0,255,0), -1)
            if config.font_scale:
                label = f"{detection['class_name']} {detection['confidence']:.2f}"
                cv2.putText(output, label, (x, max(12, y - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                            config.font_scale, (0, 200, 255), 1, cv2.LINE_AA)
        decision = "OK" if all(check["passed"] for check in checks) else "NG"
        check_cancelled()
        messages = [
            f"Offline inference: {len(detections)} detections; "
            f"{int(measurements['counted_total'])} included after label/area filters.",
            f"Final count/area decision: {decision}; all three inclusive limits are required.",
            f"{result['backend_used'].replace(' DNN', '')} and ROI box rounding may differ from the original backend.",
        ]
        if model.substituted:
            messages.append(f"Using supplied ONNX counterpart {model.path.name} for {config.model_file}; "
                            "OpenVINO numerical equivalence is not confirmed.")
        result.update(
            output=output, result=decision, metric=float(len(detections)), message=" ".join(messages),
            measurements=measurements, checks=checks, detections=detections,
            inference_status="complete", reason_code="decision_complete",
        )
    except YoloError as exc:
        result.update(reason_code=exc.code, message=f"PREVIEW: {exc}")
    except UnicodeError as exc:
        result.update(reason_code="invalid_classes", message=f"PREVIEW: Class file is not UTF-8: {exc}")
    except OSError as exc:
        result.update(reason_code="asset_read_failed", message=f"PREVIEW: Cannot read local YOLO assets: {exc}")
    except cv2.error as exc:
        result.update(reason_code="inference_failed", message=f"PREVIEW: OpenCV DNN failed: {exc}")
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result
