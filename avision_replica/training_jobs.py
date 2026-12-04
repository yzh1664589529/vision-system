"""Local-only Ultralytics training worker; torch is never imported by the GUI."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time


TASKS = ("detect", "segment", "pose", "obb", "classify")
ARCHITECTURES = ("yolo11n", "yolov8n")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
EVENT_PREFIX = "AVISION_EVENT "


@dataclass(frozen=True)
class TrainingRequest:
    python_path: str
    dataset_yaml: str
    output_dir: str
    approved_roots: tuple[str, ...]
    dependency_dirs: tuple[str, ...] = ()
    task: str = "detect"
    architecture: str = "yolo11n"
    mode: str = "train"
    weights_path: str = ""
    epochs: int = 100
    image_size: int = 640
    batch: int = 8
    device: str = "cpu"
    learning_rate: float = 0.001
    patience: int = 20
    seed: int = 0
    timeout_s: int = 86400
    opset: int = 17


@dataclass(frozen=True)
class DatasetReport:
    names: tuple[str, ...]
    counts: dict
    normalized: dict


@dataclass(frozen=True)
class TrainingResult:
    status: str
    output_dir: str
    message: str = ""
    onnx_path: str = ""
    weights_path: str = ""
    classes_path: str = ""


class TrainingCancelled(Exception):
    pass


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise TrainingCancelled("Training cancelled")


def local_path(value, roots, *, exists=True, directory=False):
    """Resolve junctions/symlinks before enforcing the user-approved local roots."""
    text = str(value)
    if not text or "\x00" in text or "://" in text or text.startswith(("\\\\", "//")):
        raise ValueError("Only approved local paths are allowed")
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ValueError("An absolute local path is required")
    if os.name == "nt" and ":" in str(path)[2:]:
        raise ValueError("Alternate data streams are not allowed")
    resolved = path.resolve()
    if str(resolved).startswith(("\\\\", "//")):
        raise ValueError("Network paths are not allowed")
    approved = tuple(Path(root).resolve() for root in roots)
    if not approved or not any(resolved.is_relative_to(root) for root in approved):
        raise ValueError(f"Path is outside approved folders: {path}")
    if exists and not (resolved.is_dir() if directory else resolved.is_file()):
        raise ValueError(f"Local {'folder' if directory else 'file'} does not exist: {path}")
    return resolved


def validate_request(request):
    if not isinstance(request, TrainingRequest):
        raise ValueError("A structured TrainingRequest is required")
    roots = tuple(Path(root).resolve() for root in request.approved_roots)
    if not roots or any(not root.is_dir() for root in roots):
        raise ValueError("Approved local folders are required")
    for root in request.approved_roots:
        local_path(root, roots, directory=True)
    python = Path(request.python_path)
    if (not python.is_absolute() or not python.is_file()
            or not re.fullmatch(r"python(?:w|3(?:\.\d+)?)?(?:\.exe)?", python.name, re.I)
            or str(python).startswith(("\\\\", "//"))):
        raise ValueError("Select a local Python interpreter executable")
    if request.task not in TASKS or request.mode not in ("train", "export", "validate"):
        raise ValueError("Unsupported training task or operation")
    if request.architecture not in ARCHITECTURES:
        raise ValueError("Select an approved packaged model architecture")
    integers = {
        "epochs": (1, 10000), "image_size": (32, 4096), "batch": (1, 256),
        "patience": (0, 10000), "seed": (0, 2147483647),
        "timeout_s": (1, 604800), "opset": (12, 20),
    }
    for field, (lower, upper) in integers.items():
        value = getattr(request, field)
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"Invalid {field}: expected {lower}..{upper}")
    if request.image_size % 32:
        raise ValueError("Image size must be a multiple of 32")
    if request.device != "cpu" and not re.fullmatch(r"\d{1,2}", request.device):
        raise ValueError("Device must be cpu or one local GPU index")
    if (isinstance(request.learning_rate, bool)
            or not isinstance(request.learning_rate, (int, float))
            or not math.isfinite(request.learning_rate) or not 0 < request.learning_rate <= 1):
        raise ValueError("Learning rate must be finite and in (0, 1]")
    output = local_path(request.output_dir, roots, exists=False)
    if output.exists():
        raise ValueError("Output must be a new run folder")
    for directory in request.dependency_dirs:
        local_path(directory, roots, directory=True)
    if request.mode in ("train", "validate"):
        local_path(request.dataset_yaml, roots)
    if request.weights_path:
        weights = local_path(request.weights_path, roots)
        if weights.suffix.lower() != ".pt":
            raise ValueError("Only explicitly selected local .pt weights are supported")
    elif request.mode == "export":
        raise ValueError("Select local .pt weights to export")
    return request


def _read_yaml(path):
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("PyYAML is missing in the selected training Python") from exc
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Dataset YAML exceeds 1 MiB")
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid or unsafe dataset YAML: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("Dataset YAML must be an object")
    allowed = {"path", "train", "val", "test", "names", "nc", "kpt_shape", "flip_idx"}
    if set(value) - allowed:
        raise ValueError("Unsupported dataset keys (download hooks are prohibited)")
    return value


def _images(folder, roots, cancel):
    images = []
    for path in folder.rglob("*"):
        _check_cancel(cancel)
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        path = local_path(path, roots)
        from PIL import Image
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            raise ValueError(f"Unreadable image: {path}") from exc
        images.append(path)
        if len(images) > 100000:
            raise ValueError("A split may contain at most 100000 images")
    if not images:
        raise ValueError(f"No readable images in {folder}")
    return images


def _label_path(image, roots):
    parts = list(image.parts)
    positions = [i for i, part in enumerate(parts) if part == "images"]
    if not positions:
        raise ValueError("Detection datasets require images/... and labels/... folders")
    parts[positions[-1]] = "labels"
    path = Path(*parts).with_suffix(".txt")
    try:
        return local_path(path, roots)
    except ValueError as exc:
        raise ValueError(f"Missing or unapproved label: {path}") from exc


def _validate_label(path, task, classes, kpt_shape):
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError(f"Label exceeds 2 MiB: {path}")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    count = 0
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        values = line.split()
        try:
            row = [float(item) for item in values]
        except ValueError as exc:
            raise ValueError(f"Non-numeric label: {path}:{number}") from exc
        expected = {"detect": 5, "obb": 9, "pose": 5 + math.prod(kpt_shape)}.get(task)
        valid_size = (len(row) >= 7 and len(row) % 2 == 1) if task == "segment" else len(row) == expected
        if (not valid_size or not all(math.isfinite(item) for item in row)
                or not row[0].is_integer() or not 0 <= row[0] < classes):
            raise ValueError(f"Invalid {task} label schema/class: {path}:{number}")
        coordinates = row[1:]
        if task == "pose":
            coordinates = row[1:5] + [
                row[i + axis] for i in range(5, len(row), kpt_shape[1]) for axis in (0, 1)]
            if kpt_shape[1] == 3 and any(row[i] not in (0, 1, 2) for i in range(7, len(row), 3)):
                raise ValueError(f"Keypoint visibility must be 0/1/2: {path}:{number}")
        if any(not 0 <= value <= 1 for value in coordinates):
            raise ValueError(f"Coordinates must be normalized to [0,1]: {path}:{number}")
        if task in ("detect", "pose"):
            x, y, width, height = row[1:5]
            if (width <= 0 or height <= 0 or x - width / 2 < -1e-6 or y - height / 2 < -1e-6
                    or x + width / 2 > 1.000001 or y + height / 2 > 1.000001):
                raise ValueError(f"Invalid bounding box: {path}:{number}")
        else:
            points = list(zip(row[1::2], row[2::2]))
            area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))
            if abs(area) < 1e-10:
                raise ValueError(f"Degenerate polygon: {path}:{number}")
        count += 1
    return count


def validate_dataset(dataset_yaml, task, approved_roots, cancel_event=None):
    if task not in TASKS:
        raise ValueError("Unsupported dataset task")
    path = local_path(dataset_yaml, approved_roots)
    data = _read_yaml(path)
    names = data.get("names")
    if isinstance(names, dict):
        if set(names) != set(range(len(names))):
            raise ValueError("Class IDs must be contiguous integers starting at zero")
        names = [names[index] for index in range(len(names))]
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name.strip()
                   or any(char in name for char in "\n\r\x00") for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Dataset needs unique nonempty class names")
    if "nc" in data and (type(data["nc"]) is not int or data["nc"] != len(names)):
        raise ValueError("nc does not match names")
    base_value = data.get("path", ".")
    if not isinstance(base_value, str):
        raise ValueError("Dataset path must be a local folder")
    base = local_path(path.parent / base_value, approved_roots, directory=True)
    kpt_shape = data.get("kpt_shape", [0, 0])
    if task == "pose":
        if (not isinstance(kpt_shape, list) or len(kpt_shape) != 2
                or any(type(item) is not int for item in kpt_shape)
                or not 1 <= kpt_shape[0] <= 1000 or kpt_shape[1] not in (2, 3)):
            raise ValueError("Pose requires kpt_shape: [count, 2 or 3]")
    elif "kpt_shape" in data or "flip_idx" in data:
        raise ValueError("Keypoint schema is only valid for pose datasets")
    normalized = {"path": str(base), "names": names}
    if task == "pose":
        flip = data.get("flip_idx", list(range(kpt_shape[0])))
        if (not isinstance(flip, list) or any(type(i) is not int for i in flip)
                or sorted(flip) != list(range(kpt_shape[0]))):
            raise ValueError("flip_idx must be a permutation of keypoint indices")
        normalized.update(kpt_shape=kpt_shape, flip_idx=flip)
    counts, seen = {}, set()
    for split in ("train", "val", "test"):
        if split not in data:
            if split != "test":
                raise ValueError(f"Dataset requires {split}")
            continue
        values = data[split] if isinstance(data[split], list) else [data[split]]
        if not values or any(not isinstance(item, str) or not item or "://" in item for item in values):
            raise ValueError(f"{split} must contain local image directories")
        folders = [local_path(base / value, approved_roots, directory=True) for value in values]
        if task == "classify":
            if len(folders) != 1 or folders[0] != base / split:
                raise ValueError("Classification requires path/train and path/val class folders")
            if sorted(child.name for child in folders[0].iterdir() if child.is_dir()) != sorted(names):
                raise ValueError(f"Classification folders must match all class names: {split}")
            if names != sorted(names):
                raise ValueError("Classification class names must follow alphabetical folder order")
            images = []
            for name in names:
                images.extend(_images(local_path(folders[0] / name, approved_roots, directory=True),
                                      approved_roots, cancel_event))
            positives = len(images)
        else:
            images = [image for folder in folders for image in _images(folder, approved_roots, cancel_event)]
            positives = 0
            for image in images:
                _check_cancel(cancel_event)
                positives += _validate_label(_label_path(image, approved_roots), task, len(names), kpt_shape)
        if len(set(images)) != len(images) or seen.intersection(images):
            raise ValueError("Duplicate images or train/validation overlap")
        if not positives:
            raise ValueError(f"{split} has no positive annotations")
        seen.update(images)
        counts[split] = len(images)
        normalized[split] = [str(folder) for folder in folders] if len(folders) > 1 else str(folders[0])
    return DatasetReport(tuple(names), counts, normalized)


class _ProcessTree:
    """Windows job closes all descendants, including those outliving their parent."""

    def __init__(self):
        self.handle = None
        if os.name != "nt":
            return
        import ctypes
        from ctypes import wintypes
        class Basic(ctypes.Structure):
            _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                        ("flags", wintypes.DWORD), ("minimum", ctypes.c_size_t),
                        ("maximum", ctypes.c_size_t), ("active", wintypes.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                        ("scheduling", wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in
                        ("read", "write", "other", "read_bytes", "write_bytes", "other_bytes")]
        class Extended(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", IO), ("process_memory", ctypes.c_size_t),
                        ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t),
                        ("peak_job", ctypes.c_size_t)]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int,
                                                   ctypes.c_void_p, wintypes.DWORD)
        kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        self.kernel = kernel
        self.handle = kernel.CreateJobObjectW(None, None)
        info = Extended()
        info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.handle or not kernel.SetInformationJobObject(
                self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            self.close()
            raise OSError("Cannot create bounded training process group")

    def attach(self, process):
        self.process = process
        if self.handle and not self.kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
            process.kill()
            process.wait(timeout=5)
            raise OSError("Cannot contain training child process")

    def terminate(self):
        if self.handle:
            self.kernel.TerminateJobObject(self.handle, 1)
        elif getattr(self, "process", None):
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


class TrainingRunner:
    def __init__(self, worker_path=None):
        self.worker_path = Path(worker_path or (
            Path(sys.executable).parent / "training_jobs.py" if getattr(sys, "frozen", False)
            else Path(__file__))).resolve()

    def run(self, request, cancel_event=None, log=None, progress=None, before_start=None):
        cancel = cancel_event if cancel_event is not None else threading.Event()
        output = Path(request.output_dir)
        if cancel.is_set():
            return TrainingResult("cancelled", str(output))
        validate_request(request)
        if before_start:
            before_start()
        if cancel.is_set():
            return TrainingResult("cancelled", str(output))
        if not self.worker_path.is_file():
            raise ValueError("Training worker source is missing from the application")
        output.mkdir(parents=True, exist_ok=False)
        request_file = output / "request.json"
        request_file.write_text(json.dumps(asdict(request), ensure_ascii=False, indent=2), encoding="utf-8")
        env = dict(os.environ)
        for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONINSPECT"):
            env.pop(key, None)
        # Both the import bootstrap and the interpreter itself use project-local caches.
        for name, folder in (
            ("TEMP", "temp"), ("TMP", "temp"), ("MPLCONFIGDIR", "matplotlib"),
            ("YOLO_CONFIG_DIR", "ultralytics"), ("TORCH_HOME", "torch"),
            ("XDG_CACHE_HOME", "cache"), ("HF_HOME", "huggingface"),
        ):
            target = output / folder
            target.mkdir(exist_ok=True)
            env[name] = str(target)
        env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", YOLO_AUTOINSTALL="false",
                   YOLO_OFFLINE="true", HF_HUB_OFFLINE="1", WANDB_DISABLED="true",
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        process = None
        tree = _ProcessTree()
        status, message, pending = "failed", "", ""
        start = time.monotonic()

        def emit(text):
            nonlocal pending
            pending += text
            lines = pending.replace("\r", "\n").split("\n")
            pending = lines.pop()
            if len(pending) > 65536:
                lines.append(pending[:65536])
                pending = ""
            for line in lines:
                if line.startswith(EVENT_PREFIX):
                    try:
                        event = json.loads(line[len(EVENT_PREFIX):])
                        if progress:
                            progress(event)
                    except (ValueError, TypeError):
                        pass
                if log and line:
                    log(line[:8192])

        try:
            with (output / "training.log").open("wb", buffering=0) as writer:
                if before_start:
                    before_start()
                _check_cancel(cancel)
                process = subprocess.Popen(
                    [request.python_path, "-I", "-B", "-u", "-X", "utf8",
                     str(self.worker_path), "--request", str(request_file)],
                    cwd=output, env=env, shell=False, stdin=subprocess.DEVNULL,
                    stdout=writer, stderr=subprocess.STDOUT,
                    creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
                    start_new_session=os.name != "nt",
                )
                tree.attach(process)
                with (output / "training.log").open("rb") as reader:
                    import codecs
                    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    while True:
                        emit(decoder.decode(reader.read(65536)))
                        if cancel.is_set():
                            status, message = "cancelled", "Training cancelled; partial outputs retained"
                            tree.terminate()
                            break
                        if time.monotonic() - start > request.timeout_s:
                            message = "Training exceeded the configured time limit"
                            tree.terminate()
                            break
                        if process.poll() is not None:
                            emit(decoder.decode(reader.read(), final=True) + "\n")
                            if process.returncode == 0:
                                status = "validated" if request.mode == "validate" else "completed"
                            else:
                                message = f"Training Python exited with code {process.returncode}; see training.log"
                            break
                        cancel.wait(0.05)
                process.wait(timeout=5)
            if cancel.is_set():
                status = "cancelled"
            artifacts = {}
            if status == "completed":
                manifest = output / "artifacts.json"
                if not manifest.is_file() or manifest.stat().st_size > 65536:
                    raise ValueError("Worker finished without a valid artifact manifest")
                artifacts = json.loads(manifest.read_text(encoding="utf-8"))
                for key in ("onnx_path", "weights_path", "classes_path"):
                    artifact = local_path(artifacts.get(key, ""), (output,))
                    if not artifact.stat().st_size:
                        raise ValueError("Worker produced an empty artifact")
            result = TrainingResult(status, str(output), message,
                                    **{key: artifacts[key] for key in
                                       ("onnx_path", "weights_path", "classes_path") if key in artifacts})
        except TrainingCancelled:
            result = TrainingResult("cancelled", str(output), "Cancelled before launching Python")
        except Exception as exc:
            if process and process.poll() is None:
                tree.terminate()
                process.wait(timeout=5)
            result = TrainingResult("failed", str(output), str(exc))
        finally:
            tree.close()
        if cancel.is_set() and result.status in ("completed", "validated"):
            result = TrainingResult("cancelled", str(output), "Cancelled before accepting artifacts")
        (output / "result.json").write_text(
            json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
        return result


def _event(kind, **fields):
    print(EVENT_PREFIX + json.dumps({"kind": kind, **fields}, ensure_ascii=False), flush=True)


def _worker(request_file):
    raw = json.loads(request_file.read_text(encoding="utf-8"))
    request = TrainingRequest(**raw)
    # The runner created this directory; validate with a fresh child path instead.
    from dataclasses import replace
    validate_request(replace(request, output_dir=str(Path(request.output_dir) / "_unused_validation")))
    output = local_path(request.output_dir, request.approved_roots, directory=True)
    for folder in reversed(request.dependency_dirs):
        folder = local_path(folder, request.approved_roots, directory=True)
        if (folder / "Lib" / "site-packages").is_dir():
            folder = local_path(folder / "Lib" / "site-packages", request.approved_roots, directory=True)
        sys.path.insert(0, str(folder))

    import socket
    def offline(*args, **kwargs):
        raise OSError("Network access is disabled for local training")
    socket.socket.connect = offline
    socket.socket.connect_ex = offline
    socket.create_connection = offline
    report = None
    if request.mode in ("train", "validate"):
        _event("validation", message="Validating dataset images and labels")
        report = validate_dataset(request.dataset_yaml, request.task, request.approved_roots)
        import yaml
        normalized = output / "dataset.yaml"
        normalized.write_text(yaml.safe_dump(report.normalized, allow_unicode=True), encoding="utf-8")
        (output / "dataset-report.json").write_text(json.dumps(
            {"names": report.names, "counts": report.counts}, ensure_ascii=False, indent=2), encoding="utf-8")
        _event("validated", counts=report.counts, classes=len(report.names))
        if request.mode == "validate":
            return
    import torch
    import ultralytics
    from ultralytics import YOLO, settings
    import ultralytics.utils as utils
    import ultralytics.utils.checks as checks
    import ultralytics.data.utils as data_utils
    utils.ONLINE = False
    utils.AUTOINSTALL = False
    checks.check_font = lambda *args, **kwargs: None
    data_utils.check_font = checks.check_font
    settings.update({key: False for key in (
        "sync", "clearml", "comet", "dvc", "hub", "mlflow", "neptune",
        "raytune", "tensorboard", "wandb") if key in settings})
    settings.update({"datasets_dir": str(output), "weights_dir": str(output),
                     "runs_dir": str(output)})
    torch.set_num_threads(2)
    _event("environment", python=sys.version, torch=torch.__version__,
           ultralytics=ultralytics.__version__, network="disabled")
    if request.mode == "train":
        suffix = {"detect": "", "segment": "-seg", "pose": "-pose",
                  "obb": "-obb", "classify": "-cls"}[request.task]
        family = "11" if request.architecture == "yolo11n" else "v8"
        package_cfg = Path(ultralytics.__file__).parent / "cfg" / "models" / family
        model_cfg = package_cfg / f"{request.architecture}{suffix}.yaml"
        # Ultralytics resolves the nano suffix to its packaged base YAML.
        base_cfg = package_cfg / f"{request.architecture[:-1]}{suffix}.yaml"
        if not base_cfg.is_file() and not model_cfg.is_file():
            raise ValueError("Selected architecture is not present in the installed Ultralytics package")
        model = YOLO(str(model_cfg), task=request.task)
        if request.weights_path:
            model.load(request.weights_path)
        model.add_callback("on_train_epoch_end", lambda trainer: _event(
            "epoch", done=trainer.epoch + 1, total=request.epochs))
        _event("training", total=request.epochs, initialization="local weights" if request.weights_path else "scratch")
        data = report.normalized["path"] if request.task == "classify" else str(normalized)
        model.train(data=data, epochs=request.epochs, imgsz=request.image_size, batch=request.batch,
                    device=request.device, workers=0, pretrained=False, amp=False, cache=False,
                    optimizer="AdamW", lr0=request.learning_rate, patience=request.patience,
                    seed=request.seed, project=str(output), name="fit", exist_ok=False,
                    plots=False, save=True, val=True, verbose=False, deterministic=True)
        best = Path(model.trainer.best)
        if not best.is_file():
            raise ValueError("Training did not create best.pt")
        model = YOLO(str(best), task=request.task)
    else:
        import shutil
        best = output / "source.pt"
        shutil.copyfile(request.weights_path, best)
        model = YOLO(str(best), task=request.task)
    if model.task != request.task:
        raise ValueError("Local model task does not match the selected task")
    _event("export", message="Exporting ONNX")
    exported = Path(model.export(format="onnx", imgsz=request.image_size, batch=1,
                                device="cpu", opset=request.opset, simplify=False,
                                dynamic=False, half=False, nms=False))
    exported = local_path(exported, (output,))
    import onnx
    onnx.checker.check_model(str(exported))
    classes = output / "classes.txt"
    classes.write_text("\n".join(model.names[index] for index in range(len(model.names))) + "\n",
                       encoding="utf-8")
    metadata = {"onnx_path": str(exported), "weights_path": str(best.resolve()),
                "classes_path": str(classes), "task": request.task,
                "architecture": request.architecture, "initialization":
                "local weights" if request.weights_path else "scratch",
                "image_size": request.image_size, "opset": request.opset}
    (output / "artifacts.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    _event("completed", **metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    args = parser.parse_args()
    _worker(args.request)
