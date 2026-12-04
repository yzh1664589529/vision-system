"""Local point/box SAM inference using the supplied EdgeSAM/MobileSAM ONNX pair.

No production I/O or model downloads. Input/output coordinates belong to the
caller's ROI. The caller must map SamError to PREVIEW, never to a passing result.
Native preprocessing sources: FUN_1400360e0, FUN_1401db0c0, FUN_1401d9f10.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from pathlib import Path
import threading
import time

import cv2
import numpy as np


class SamError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


_PAIRS = {
    ("edge_sam_3x_encoder.onnx", "edge_sam_3x_decoder.onnx"): "edge",
    ("mobile_sam_preprocess.onnx", "mobile_sam.onnx"): "mobile",
}
_INPUT_SIZES = {"edge": (1024, 1024), "mobile": (1024, 720)}
_SESSION_LOCK = threading.RLock()


def _cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise SamError("cancelled", "SAM inference cancelled")


def _image_bgr(image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim not in (2, 3) or min(image.shape[:2]) == 0):
        raise SamError("invalid_image", "Expected nonempty uint8 gray/BGR/BGRA image")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.shape[2] != 3:
        raise SamError("invalid_image", "Unsupported image channel count")
    return np.ascontiguousarray(image)


def _prepare_image(image, family):
    # The recovered caller stretches to getInputSize(), not YOLO letterbox.
    resized = cv2.resize(_image_bgr(image), _INPUT_SIZES[family], interpolation=cv2.INTER_LINEAR)
    blob = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1)[None])
    # Mobile's supplied uint8 graph already contains mean/std normalization.
    return blob.astype(np.float32) / 255 if family == "edge" else blob


def _numbers(value, count, name):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise SamError("invalid_configuration", f"Expected {name} with {count} numbers")
    if any(isinstance(v, bool) or not isinstance(v, (float, int))
           or not math.isfinite(v) for v in value):
        raise SamError("invalid_configuration", f"Non-finite or non-numeric {name}")
    return [float(v) for v in value]


def _prepare_prompts(config, original_size, input_size):
    points = config.get("points", [])
    if not isinstance(points, (tuple, list)) or len(points) > 256:
        raise SamError("invalid_configuration", "points must contain at most 256 [x,y,label] entries")
    width, height = original_size
    coords, labels = [], []
    for value in points:
        x, y, label = _numbers(value, 3, "point")
        if not (0 <= x < width and 0 <= y < height) or label not in (0, 1):
            raise SamError("invalid_configuration", "Point outside ROI or label not 0/1")
        coords.append([x, y])
        labels.append(label)
    box = config.get("box")
    if box is not None:
        x1, y1, x2, y2 = _numbers(box, 4, "box")
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise SamError("invalid_configuration", "Box must be ordered and inside the ROI")
        coords.extend([[x1, y1], [x2, y2]])
        labels.extend([2, 3])
    if not coords:
        raise SamError("prompt_missing", "At least one point or a box is required")
    coords = np.asarray(coords, np.float32)[None]
    coords *= np.array([input_size[0] / width, input_size[1] / height], np.float32)
    return coords, np.asarray(labels, np.float32)[None]


def _asset(runtime, filename):
    if (not isinstance(filename, str) or not filename or filename in (".", "..")
            or any(c in filename for c in ("/", "\\", ":", "\0"))):
        raise SamError("invalid_asset_path", "Expected SAM filename inside runtime/models/sam")
    runtime = Path(runtime).resolve()
    base = (runtime / "models" / "sam").resolve()
    path = base / filename
    if (not base.is_relative_to(runtime) or path.is_symlink()
            or path.resolve().parent != base):
        raise SamError("invalid_asset_path", "SAM model path escapes its runtime directory")
    if not path.is_file():
        raise SamError("model_missing", f"SAM model missing: {filename}")
    return path


@lru_cache(maxsize=2)
def _load_session(path: str, mtime_ns: int, size: int):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SamError("dependency_missing", "SAM requires onnxruntime") from exc
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 3
        with Path(path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        return session, digest
    except OSError:
        raise
    except Exception as exc:
        raise SamError("model_load_failed", f"SAM ONNX session failed: {exc}") from exc


def _signature(session):
    return {
        "inputs": [{"name": x.name, "shape": list(x.shape), "type": x.type} for x in session.get_inputs()],
        "outputs": [{"name": x.name, "shape": list(x.shape), "type": x.type} for x in session.get_outputs()],
    }


def _validate_sessions(encoder, decoder, family):
    width, height = _INPUT_SIZES[family]
    input_name, output_name = ("image", "image_embeddings") if family == "edge" else ("input", "output")
    inputs, outputs = encoder.get_inputs(), encoder.get_outputs()
    expected_type = "tensor(float)" if family == "edge" else "tensor(uint8)"
    if (len(inputs) != 1 or inputs[0].name != input_name
            or inputs[0].shape != [1,3,height,width] or inputs[0].type != expected_type
            or len(outputs) != 1 or outputs[0].name != output_name):
        raise SamError("unsupported_model", "SAM encoder I/O does not match the supplied model family")
    decoder_inputs = {value.name: value for value in decoder.get_inputs()}
    required = {"image_embeddings", "point_coords", "point_labels"}
    if family == "mobile":
        required |= {"mask_input", "has_mask_input", "orig_im_size"}
    expected_outputs = {"scores", "masks"} if family == "edge" else {
        "masks", "iou_predictions", "low_res_masks"}
    if (set(decoder_inputs) != required
            or {value.name for value in decoder.get_outputs()} != expected_outputs
            or any(v.type != "tensor(float)" for v in decoder_inputs.values())
            or decoder_inputs["image_embeddings"].shape != [1,256,64,64]):
        raise SamError("unsupported_model", "SAM decoder I/O does not match the supplied model family")


def _run(session, feeds, cancel_event):
    _cancel(cancel_event)
    watcher = None
    finished = threading.Event()
    options = None
    if cancel_event is not None:
        import onnxruntime as ort
        options = ort.RunOptions()

        def watch():
            while not finished.wait(.05):
                if cancel_event.is_set():
                    options.terminate = True
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
    try:
        values = session.run(None, feeds, options)
        _cancel(cancel_event)
        return {value.name: output for value, output in zip(session.get_outputs(), values)}
    except SamError:
        raise
    except Exception as exc:
        _cancel(cancel_event)
        raise SamError("inference_failed", f"SAM ONNX inference failed: {exc}") from exc
    finally:
        finished.set()
        if watcher is not None:
            watcher.join(timeout=1)


def _select_mask(outputs, family, input_size, original_size, threshold):
    masks = outputs.get("masks")
    scores = outputs.get("scores" if family == "edge" else "iou_predictions")
    if (not isinstance(masks, np.ndarray) or masks.ndim != 4 or masks.shape[0] != 1
            or min(masks.shape[1:]) == 0 or masks.dtype.kind != "f"
            or not np.isfinite(masks).all()
            or not isinstance(scores, np.ndarray) or scores.shape != (1, masks.shape[1])
            or scores.dtype.kind != "f" or not np.isfinite(scores).all()):
        raise SamError("unsupported_output", "Malformed SAM mask or IoU score tensor")
    if family == "mobile" and masks.shape[2:] != (input_size[1], input_size[0]):
        raise SamError("unsupported_output", "MobileSAM output dimensions differ from orig_im_size")
    for value in outputs.values():
        if not isinstance(value, np.ndarray) or not np.isfinite(value).all():
            raise SamError("unsupported_output", "Non-finite SAM decoder output")
    chosen = int(np.argmax(scores[0]))
    logits = masks[0, chosen]
    restored = cv2.resize(logits, original_size, interpolation=cv2.INTER_LINEAR)
    mask = np.where(restored > threshold, 255, 0).astype(np.uint8)
    return mask, {"selected_mask": chosen, "quality_score": float(scores[0, chosen]),
                  "candidate_scores": scores[0].astype(float).tolist(),
                  "mask_area": int(np.count_nonzero(mask)), "threshold": float(threshold)}


def segment(image, config: dict, runtime_root: Path, cancel_event=None) -> tuple[np.ndarray, dict]:
    """Return a 0/255 HxW ROI mask and JSON-safe provenance/quality metadata.

    points are [[x,y,0|1],...]; box is optional [x1,y1,x2,y2].
    threshold is a finite logit threshold (default 0), not a probability.
    encoder/decoder name one of the two supplied pairs, default EdgeSAM.
    """
    started = time.perf_counter()
    _cancel(cancel_event)
    if not isinstance(config, dict):
        raise SamError("invalid_configuration", "SAM configuration must be an object")
    image = _image_bgr(image)
    threshold = config.get("threshold", 0)
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)):
        raise SamError("invalid_configuration", "threshold must be a finite mask logit")
    model = config.get("model", {})
    if not isinstance(model, dict):
        raise SamError("invalid_configuration", "model must contain encoder/decoder filenames")
    encoder_name = config.get("encoder", model.get("encoder", "edge_sam_3x_encoder.onnx"))
    decoder_name = config.get("decoder", model.get("decoder", "edge_sam_3x_decoder.onnx"))
    if not isinstance(encoder_name, str) or not isinstance(decoder_name, str):
        raise SamError("invalid_configuration", "SAM model filenames must be strings")
    pair = (encoder_name, decoder_name)
    if pair not in _PAIRS:
        raise SamError("unsupported_model", "Encoder and decoder must be a supplied matching SAM pair")
    family = _PAIRS[pair]
    input_size = _INPUT_SIZES[family]
    original_size = (image.shape[1], image.shape[0])
    coords, labels = _prepare_prompts(config, original_size, input_size)
    try:
        encoder_path, decoder_path = (_asset(runtime_root, name) for name in pair)
        with _SESSION_LOCK:
            _cancel(cancel_event)
            encoder_stat, decoder_stat = encoder_path.stat(), decoder_path.stat()
            encoder, encoder_hash = _load_session(str(encoder_path), encoder_stat.st_mtime_ns, encoder_stat.st_size)
            decoder, decoder_hash = _load_session(str(decoder_path), decoder_stat.st_mtime_ns, decoder_stat.st_size)
        _validate_sessions(encoder, decoder, family)
        blob = _prepare_image(image, family)
        encoded = _run(encoder, {encoder.get_inputs()[0].name: blob}, cancel_event)
        embedding = next(iter(encoded.values()))
        if (embedding.shape != (1,256,64,64) or embedding.dtype != np.float32
                or not np.isfinite(embedding).all()):
            raise SamError("unsupported_output", "Invalid SAM image embeddings")
        feeds = {"image_embeddings": embedding, "point_coords": coords, "point_labels": labels}
        if family == "mobile":
            feeds.update(mask_input=np.zeros((1,1,256,256), np.float32),
                         has_mask_input=np.zeros(1, np.float32),
                         orig_im_size=np.array([input_size[1], input_size[0]], np.float32))
        outputs = _run(decoder, feeds, cancel_event)
        mask, selection = _select_mask(outputs, family, input_size, original_size, float(threshold))
        _cancel(cancel_event)
        metadata = {
            "inference_status": "complete", "family": family, "backend_used": "ONNX Runtime CPU",
            "encoder": encoder_name, "decoder": decoder_name,
            "encoder_sha256": encoder_hash, "decoder_sha256": decoder_hash,
            "encoder_signature": _signature(encoder), "decoder_signature": _signature(decoder),
            "input_shape": list(blob.shape), "input_dtype": str(blob.dtype),
            "encoder_output_shapes": [list(value.shape) for value in encoded.values()],
            "decoder_output_shapes": {key: list(value.shape) for key,value in outputs.items()},
            "points": config.get("points", []), "box": config.get("box"),
            "scaled_points": coords[0].tolist(), "point_labels": labels[0].tolist(),
            "preprocessing": "native_stretch_rgb_div255" if family == "edge" else "native_stretch_rgb_uint8",
            "coordinate_space": "input_roi", "mask_shape": list(mask.shape),
            "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
            "elapsed_ms": round((time.perf_counter()-started)*1000, 3), **selection,
        }
        return mask, metadata
    except SamError:
        raise
    except OSError as exc:
        raise SamError("asset_read_failed", f"Cannot read SAM asset: {exc}") from exc
    except cv2.error as exc:
        raise SamError("inference_failed", f"SAM image conversion failed: {exc}") from exc
