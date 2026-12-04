"""Offline engine for the AIVision replica.

The engine reads the public project XML format found in the supplied program
bundle and executes the clean-room preprocessing implementation stored in the
project materials. Camera, MES, licensing, and production I/O are deliberately
kept outside this first offline build.
"""

from __future__ import annotations

import sys
import copy
import json
import math
import hashlib
import time
import uuid
from datetime import datetime, timezone
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from recipe_geometry import (
    asset_path, dependency_order, native_geometry, parse_extensions, position_slots, region_mask, slot_key,
    roi_angle, sample_roi, validate_rotated_roi,
)
from inspection_log import run_log_lines


IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
APP_NAME = "工业视觉检测系统"
BUILD_VERSION = "1.0.11"


def application_root() -> Path:
    """Writable data root beside the portable executable or in the project."""
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else project_root()


def project_root() -> Path:
    source_root = Path(__file__).resolve().parent.parent
    if (source_root / "tooling").is_dir() or (source_root / "runtime").is_dir():
        return source_root
    return Path(__file__).resolve().parents[2]


def find_install_root(root: Path | None = None) -> Path | None:
    """Find the supplied AIVision runtime without relying on Chinese paths."""
    if root is None:
        for portable in (application_root() / "runtime", application_root() / "samples"):
            if (portable / "prog").is_dir():
                return portable
    search_root = root or project_root() / "资料"
    if (search_root / "prog").is_dir():
        return search_root
    candidates = []
    for config_path in search_root.rglob("AIConfig.xml"):
        runtime = config_path.parent
        if (runtime / "AIVision.exe").is_file():
            candidates.append(runtime)
    return sorted(candidates, key=lambda p: len(str(p)))[0] if candidates else None


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read a Windows path through bytes so non-ASCII paths work reliably."""
    try:
        payload = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if payload.size == 0:
        return None
    try:
        return cv2.imdecode(payload, flags)
    except (ValueError, cv2.error):
        return None


def list_program_files(runtime: Path) -> list[Path]:
    prog_root = runtime / "prog"
    if not prog_root.is_dir():
        return []
    return sorted(
        (path for path in prog_root.rglob("Prog.xml") if path.is_file()),
        key=lambda path: str(path).casefold(),
    )


def find_sample_image(program_dir: Path) -> Path | None:
    preferred = ("CURRENT_1_1.JPG", "CURRENT_1_1.jpg", "current.jpg")
    for name in preferred:
        candidate = program_dir / name
        if candidate.is_file():
            return candidate
    images = sorted(
        (path for path in program_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: (path.name.casefold(), str(path).casefold()),
    )
    return images[0] if images else None


def _number(value: str, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


@dataclass
class WindowSpec:
    identifier: str
    raw_app_data: str
    index: int
    match_operator: str
    preprocess_operator: str
    rect: tuple[float, float, float, float]
    parameters: tuple[float, ...] = field(default_factory=tuple)
    template_path: Path | None = None
    enabled: bool = True
    source_element: str = "window"
    template_paths: tuple[Path, ...] = field(default_factory=tuple)
    component_id: str = ""
    camera: int = 1
    inspection: int = 1
    shape: int = 1
    center: tuple[float, float] | None = None
    size: tuple[int, int] | None = None
    parse_error: str | None = None
    extensions: dict = field(default_factory=dict)
    draft: bool = False

    @property
    def display_name(self) -> str:
        short_id = self.identifier.strip("{}")[:8]
        return f"{self.index:02d}  {self.preprocess_operator or 'Window'}  [{short_id}]"

    @property
    def x1(self) -> int:
        return int(round(min(self.rect[0], self.rect[2])))

    @property
    def y1(self) -> int:
        return int(round(min(self.rect[1], self.rect[3])))

    @property
    def x2(self) -> int:
        return int(round(max(self.rect[0], self.rect[2])))

    @property
    def y2(self) -> int:
        return int(round(max(self.rect[1], self.rect[3])))


@dataclass
class ComponentSpec:
    identifier: str
    kind: str
    mode: str
    window_indices: tuple[int, ...]
    raw_app_data: str = ""
    camera: int = 1
    inspection: int = 1
    subboard: int = 1
    skipped: bool = False
    protected: bool = False
    saved_count: int = 0


@dataclass
class ProgramSpec:
    name: str
    path: Path
    windows: list[WindowSpec]
    camera_count: int = 1
    limitations: tuple[str, ...] = field(default_factory=tuple)
    components: tuple[ComponentSpec, ...] = field(default_factory=tuple)
    runtime_root: Path | None = None
    extensions: dict = field(default_factory=dict)

    @property
    def image_path(self) -> Path | None:
        if self.extensions.get("editor_images"):
            from editor_images import scene_image_path
            camera = self.windows[0].camera if self.windows else 1
            return scene_image_path(self, camera)
        return find_sample_image(self.path.parent)


@dataclass
class DetectionRecord:
    index: int
    preprocess_operator: str
    match_operator: str
    result: str
    metric: float | None
    message: str
    rect: tuple[int, int, int, int]
    output: np.ndarray | None = None
    defect_area: float | None = None
    measurements: dict[str, float] = field(default_factory=dict)
    checks: list[dict] = field(default_factory=list)
    selected_template: Path | None = None
    attempts: list[dict] = field(default_factory=list)
    detections: list[dict] = field(default_factory=list)
    inference: dict = field(default_factory=dict)


@dataclass
class DetectionRun:
    image: np.ndarray
    records: list[DetectionRecord]
    overall: str
    limitations: list[str] = field(default_factory=list)
    source_path: Path | None = None
    run_id: str = ""
    started_at: str = ""
    duration_ms: float = 0.0
    input_pixel_sha256: str = ""
    recipe: dict = field(default_factory=dict)
    components: list[dict] = field(default_factory=list)
    alignment: list[dict] = field(default_factory=list)
    acquisition: dict = field(default_factory=dict)
    operator: dict = field(default_factory=dict)


class InspectionCancelled(Exception):
    pass


def _checkpoint(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InspectionCancelled()


def _image_digest(image: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str((image.shape, image.dtype.str)).encode("ascii"))
    digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()


def _file_digest(path: Path) -> str | None:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        return None


def write_image(path: Path, image: np.ndarray) -> None:
    """Write an image through encoded bytes so Windows paths stay Unicode-safe."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".png"
    if suffix not in IMAGE_EXTENSIONS:
        suffix = ".png"
        path = path.with_suffix(suffix)
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise OSError(f"无法编码图像: {path}")
    encoded.tofile(str(path))


def build_overlay(image: np.ndarray, program: ProgramSpec, run: DetectionRun) -> np.ndarray:
    """Build a result image with the configured search ROI and actual match bounds."""
    from region_labels import region_label, region_numbers
    output = image.copy()
    records = {record.index: record for record in run.records}
    numbers = region_numbers(program)
    for spec in program.windows:
        record = records.get(spec.index)
        if record is None:
            continue
        sx1, sy1, sx2, sy2 = (int(round(value)) for value in spec.rect)
        rx1, ry1, rx2, ry2 = record.rect
        search_polygon = record.inference.get("roi_polygon")
        result_polygon = record.inference.get("result_polygon")
        if search_polygon is not None:
            cv2.polylines(output, [np.rint(search_polygon).astype(np.int32)], True,
                          (255, 215, 0), 1)
        elif (sx2 > sx1 and sy2 > sy1
                and (sx1, sy1, sx2, sy2) != (rx1, ry1, rx2, ry2)):
            search_color = (255, 215, 0)
            cv2.rectangle(output, (sx1, sy1), (sx2, sy2), search_color, 1)
            cv2.putText(
                output,
                region_label(spec.index, numbers, overlay=True),
                (sx1, min(output.shape[0] - 2, max(12, sy1 + 14))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                search_color,
                1,
                cv2.LINE_AA,
            )
        x1, y1, x2, y2 = record.rect
        color = {
            "OK": (54, 211, 37),
            "NG": (92, 92, 255),
            "PREVIEW": (91, 199, 241),
        }.get(record.result, (211, 168, 95))
        if result_polygon is not None:
            cv2.polylines(output, [np.rint(result_polygon).astype(np.int32)], True, color, 4)
        else:
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 4)
        label = f"{region_label(record.index, numbers, overlay=True)} {record.result}"
        if record.metric is not None:
            label += f" {record.metric:.1f}"
        baseline_y = max(25, y1 - 8)
        cv2.putText(
            output,
            label,
            (x1, baseline_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )
    return output


def export_run(
    destination: Path,
    program: ProgramSpec,
    run: DetectionRun,
    source_image: np.ndarray,
) -> tuple[Path, Path]:
    """Preserve one completed inspection in a unique directory."""
    if run.overall in {"CANCELLED", "EMPTY"}:
        raise ValueError("取消或空检测不能导出为完成结果")
    if run.input_pixel_sha256 and run.input_pixel_sha256 != _image_digest(source_image):
        raise ValueError("导出图片与本次检测图片不一致，请重新检测")
    if run.recipe and run.recipe.get("path") != str(program.path.resolve()):
        raise ValueError("导出工程与本次检测工程不一致")
    destination.mkdir(parents=True, exist_ok=True)
    destination = destination / f"{run.run_id or uuid.uuid4().hex}_{uuid.uuid4().hex[:8]}"
    destination.mkdir(exist_ok=False)
    image_path = destination / "result.png"
    json_path = destination / "result.json"
    write_image(image_path, build_overlay(source_image, program, run))
    write_image(destination / "input.png", source_image)
    payload = {
        "program": program.name,
        "build_version": BUILD_VERSION,
        "source": str(run.source_path) if run.source_path else None,
        "acquisition": run.acquisition,
        "operator": run.operator,
        "run_id": run.run_id,
        "started_at": run.started_at,
        "duration_ms": run.duration_ms,
        "input_pixel_sha256": run.input_pixel_sha256,
        "recipe": run.recipe,
        "components": run.components,
        "alignment": run.alignment,
        "overall": run.overall,
        "limitations": run.limitations,
        "records": [
            {
                "index": record.index,
                "preprocess_operator": record.preprocess_operator,
                "match_operator": record.match_operator,
                "result": record.result,
                "metric": record.metric,
                "defect_area": record.defect_area,
                "measurements": record.measurements,
                "checks": record.checks,
                "selected_template": str(record.selected_template) if record.selected_template else None,
                "attempts": record.attempts,
                "detections": record.detections,
                "inference": record.inference,
                "message": record.message,
                "rect": list(record.rect),
                "output_shape": list(record.output.shape) if record.output is not None else None,
            }
            for record in run.records
        ],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (destination / "result.log").write_text(
        "\n".join(run_log_lines(program, run)) + "\n", encoding="utf-8")
    return image_path, json_path


def _window_from_app_data(app_data: str, index: int) -> WindowSpec:
    parts = app_data.split(",")
    identifier = parts[0].strip() if parts else ""
    match_operator = parts[13].strip() if len(parts) > 13 else ""
    preprocess_operator = parts[14].strip() if len(parts) > 14 else ""

    # Endpoints are display data; runtime crops use size and float32 center.
    rect_values = tuple(_number(parts[pos]) for pos in range(9, 13)) if len(parts) >= 13 else (0, 0, 0, 0)
    # Keep all numeric fields. Most preprocessors only use the first ten,
    # while CONTRAST_ANGLE stores diff and contour-filter settings later.
    params = tuple(_number(value) for value in parts[15:]) if len(parts) > 15 else ()
    spec = WindowSpec(
        identifier=identifier,
        raw_app_data=app_data,
        index=index,
        match_operator=match_operator,
        preprocess_operator=preprocess_operator,
        rect=rect_values,
        parameters=params,
    )
    try:
        spec.camera, spec.inspection, spec.shape = (int(parts[pos]) for pos in (1, 2, 3))
        spec.size = (int(parts[5]), int(parts[6]))
        center_values = (float(parts[7]), float(parts[8]))
        if not all(math.isfinite(value) and abs(value) <= float(np.finfo(np.float32).max)
                   for value in center_values):
            raise ValueError("invalid center")
        spec.center = tuple(float(np.float32(value)) for value in center_values)
        if not all(math.isfinite(value) for value in spec.center) or min(spec.size) <= 0:
            raise ValueError("invalid center or size")
        left = math.trunc(spec.center[0] - spec.size[0] / 2)
        top = math.trunc(spec.center[1] - spec.size[1] / 2)
        spec.rect = (left, top, left + spec.size[0], top + spec.size[1])
        if spec.camera < 1 or spec.inspection < 1:
            raise ValueError("invalid camera or inspection")
    except (ValueError, IndexError, OverflowError):
        spec.parse_error = "原工程区域尺寸、中心或相机编号无效"
    return spec


def _templates_for_window(program_dir: Path, identifier: str) -> tuple[Path, ...]:
    library = program_dir / "library"
    if not library.is_dir() or not identifier:
        return ()
    folder_name = identifier if identifier.startswith("{") else f"{{{identifier}}}"
    folder = library / folder_name
    if not folder.is_dir():
        return ()
    candidates = sorted(
        (
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )
    return tuple(candidates)


def load_program(path: Path) -> ProgramSpec:
    tree = ET.parse(path)
    root = tree.getroot()
    windows: list[WindowSpec] = []
    element_indices = {}
    for element in root.iter("window"):
        app_data = element.attrib.get("appData", "")
        spec = _window_from_app_data(app_data, len(windows) + 1)
        try:
            spec.extensions = parse_extensions(element.get("replicaConfig"))
            if "geometry" not in spec.extensions:
                geometry = native_geometry(spec)
                if geometry:
                    spec.extensions = {**spec.extensions, "version": 1, "geometry": geometry}
        except (ValueError, TypeError, RecursionError) as exc:
            spec.parse_error = f"工程扩展配置无效：{exc}"
        spec.enabled = element.attrib.get("replicaEnabled", "1").lower() not in {"0", "false"}
        spec.draft = element.get("replicaDraft") == "1"
        if spec.draft and not spec.parse_error:
            spec.parse_error = "新建测试项尚未配置，请在工程编辑中设置检测区域、算法和参数后保存。"
        spec.template_paths = _templates_for_window(path.parent, spec.identifier)
        spec.template_path = spec.template_paths[0] if spec.template_paths else None
        windows.append(spec)
        element_indices[element] = spec.index
    camera_count = max(
        1,
        sum(1 for element in root.iter() if element.tag.lower() == "camera"),
    )
    limitations = []
    components = []
    for position, component in enumerate(root.iter("component")):
        fields = component.attrib.get("appData", "").split(",")
        identifier = fields[0].strip() or f"component-{position}"
        kind = fields[3].strip() if len(fields) > 3 else ""
        grouping = fields[12].strip() if len(fields) > 12 else ""
        indices = tuple(element_indices[window] for window in component.iter("window"))
        try:
            selectors = [int(fields[index]) for index in (4, 5, 6)]
            skipped, protected = fields[1] == "1", fields[2] == "1"
            saved_count = int(fields[11])
        except (ValueError, IndexError):
            selectors, skipped, protected, saved_count = [0, 0, 0], False, False, 0
            limitations.append("元件相机/检测序号或子板参数无效")
        components.append(ComponentSpec(identifier, kind, grouping, indices,
                                        component.attrib.get("appData", ""),
                                        *selectors, skipped, protected, saved_count))
        for index in indices:
            windows[index - 1].component_id = identifier
        if skipped or not any(windows[index - 1].enabled for index in indices):
            continue
        if kind not in {"0", "1", "2"}:
            limitations.append("元件类型缺失或未知，无法确认整工程判定")
        if grouping not in {"0", "1"}:
            limitations.append("元件分组参数缺失或未知，无法确认整工程判定")
    camera_count = max(1, len({window.camera for window in windows}))
    runtime = next((parent.parent for parent in path.parents if parent.name == "prog"), None)
    try:
        extensions = parse_extensions(root.get("replicaConfig"))
    except (ValueError, TypeError, RecursionError) as exc:
        extensions = {}
        limitations.append(f"工程流程配置无效：{exc}")
    return ProgramSpec(path.parent.name, path, windows, camera_count,
                       tuple(dict.fromkeys(limitations)), tuple(components), runtime, extensions)


def load_programs(runtime: Path | None = None) -> list[ProgramSpec]:
    runtime = runtime or find_install_root()
    if runtime is None:
        return []
    programs = []
    for path in list_program_files(runtime):
        try:
            programs.append(load_program(path))
        except (ET.ParseError, OSError):
            continue
    return programs


def _preprocess_params(values: tuple[float, ...]):
    from viscore.preprocess import PreprocessParams

    # The recipe stores locating/matching fields at +0x29B0 first.
    # Preprocess operators start at +0x2A00, which is field 10 here.
    preprocess_values = values[10:20]
    padded = [255.0, 0.0] + [0.0] * 8
    padded[: len(preprocess_values)] = preprocess_values
    return PreprocessParams(*padded)


def _load_preprocess():
    try:
        from viscore.preprocess import apply_preprocess, list_operators
        return apply_preprocess, set(list_operators())
    except ModuleNotFoundError as exc:
        if exc.name not in {"viscore", "viscore.preprocess"}:
            raise
    rewrite_python = project_root() / "资料" / "AIVision-EMS-2026-04-27" / "rewrite" / "python"
    if str(rewrite_python) not in sys.path:
        sys.path.insert(0, str(rewrite_python))
    from viscore.preprocess import apply_preprocess, list_operators

    return apply_preprocess, set(list_operators())


def _crop(image: np.ndarray, spec: WindowSpec) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    x1 = max(0, min(width, spec.x1))
    y1 = max(0, min(height, spec.y1))
    x2 = max(x1 + 1, min(width, spec.x2))
    y2 = max(y1 + 1, min(height, spec.y2))
    return image[y1:y2, x1:x2], (x1, y1, x2, y2)


def _metric(roi: np.ndarray) -> float:
    if roi.ndim == 3 and roi.shape[2] == 4:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGRA2GRAY)
    else:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return float(np.mean(gray))


def _average_metric(image: np.ndarray) -> float:
    if image.ndim == 2:
        value = float(np.mean(image))
    else:
        means = np.mean(image[:, :, :3], axis=(0, 1))
        value = 0.114 * means[0] + 0.587 * means[1] + 0.299 * means[2]
    return float(math.trunc(value))


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _template_match(
    roi: np.ndarray,
    template_path: Path | None,
    *,
    template_image: np.ndarray | None = None,
    template_mask=None,
    search_mask=None,
    method=5,
    pyramid_levels=0,
    cancel_event=None,
    measurements=None,
) -> tuple[np.ndarray | None, float | None, tuple[int, int, int, int] | None, str]:
    if template_path is None:
        return None, None, None, "未找到模板图"
    template = template_image if template_image is not None else read_image(template_path)
    if template is None:
        return None, None, None, "模板图无法读取"
    source_gray = _gray(roi)
    template_gray = _gray(template)
    source_h, source_w = source_gray.shape[:2]
    template_h, template_w = template_gray.shape[:2]
    if template_h >= source_h or template_w >= source_w:
        return None, None, None, "模板宽高必须分别小于搜索区域，当前尺寸无法确认匹配"
    from extended_algorithms import match_template

    try:
        values = match_template(
            source_gray, template_gray, method=method, pyramid_levels=pyramid_levels,
            mask=template_mask, search_mask=search_mask, cancel_event=cancel_event)
    except InterruptedError as exc:
        raise InspectionCancelled() from exc
    if measurements is not None:
        measurements.update(values)
    x, y = values["x"], values["y"]
    matched = roi.copy()
    cv2.rectangle(matched, (x, y), (x + template_w, y + template_h), (0, 0, 255), 2)
    return matched, values["score"], (x, y, x + template_w, y + template_h), "模板匹配完成"


def _prepare_template(spec, path, apply_preprocess, cancel_event=None):
    """Use the same pixel transform, with mask paths relative to each template."""
    _checkpoint(cancel_event)
    if path is None:
        raise ValueError("未找到模板图")
    template = read_image(path)
    if template is None:
        raise ValueError("模板图无法读取")
    raw_image = template
    operator = spec.preprocess_operator or "PRIMAL"
    if operator == "3DDEPTH" or operator == "SAM" and spec.extensions.get("sam"):
        raise ValueError("模板预处理需要独立的深度输入或 SAM 提示，当前配方未配置")
    if apply_preprocess is not None:
        template = apply_preprocess(operator, template, _preprocess_params(spec.parameters))
    if not isinstance(template, np.ndarray) or template.size == 0:
        raise ValueError("模板预处理未产生有效图像")
    masks = spec.extensions.get("template_masks", {})
    if not isinstance(masks, dict):
        raise ValueError("template_masks 必须为模板文件名到掩码路径的映射")
    filename = masks.get(str(path), masks.get(path.name))
    mask = None
    if filename is not None:
        mask_path = asset_path(path.parent, filename)
        mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != template.shape[:2] or not np.any(mask > 127):
            raise ValueError("模板掩码尺寸不符、为空或无法读取")
        mask = np.asarray(mask > 127, dtype=np.uint8) * 255
    _checkpoint(cancel_event)
    return {"image": template, "mask": mask, "raw_image": raw_image}


def _parameter(values: tuple[float, ...], index: int, fallback: float = 0.0) -> float:
    return values[index] if index < len(values) else fallback


def _rotation_matrix(image: np.ndarray, angle: float) -> tuple[np.ndarray, tuple[int, int]]:
    """Return the expanded rotation from native helper FUN_1400a1ce0."""
    height, width = image.shape[:2]
    center_x, center_y = width // 2, height // 2
    matrix = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = int(width * cosine + height * sine)
    new_height = int(width * sine + height * cosine)
    # Native code divides each dimension before subtracting the centers.
    matrix[0, 2] += new_width // 2 - center_x
    matrix[1, 2] += new_height // 2 - center_y
    return matrix, (new_width, new_height)


def _rotate_expand(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate an image onto an expanded canvas, matching the runtime helper."""
    matrix, (new_width, new_height) = _rotation_matrix(image, angle)
    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _rotated_rect_to_source(
    matrix: np.ndarray,
    rect: tuple[int, int, int, int],
    source_shape: tuple[int, ...],
) -> tuple[int, int, int, int]:
    """Map a rectangle from the expanded rotation canvas back to source ROI."""
    x1, y1, x2, y2 = rect
    corners = np.array(
        [[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]],
        dtype=np.float32,
    )
    source_corners = cv2.transform(corners, cv2.invertAffineTransform(matrix))
    points = source_corners.reshape(-1, 2)
    height, width = source_shape[:2]
    left = max(0, min(width - 1, int(np.floor(np.min(points[:, 0])))))
    top = max(0, min(height - 1, int(np.floor(np.min(points[:, 1])))))
    right = max(left + 1, min(width, int(np.ceil(np.max(points[:, 0])))))
    bottom = max(top + 1, min(height, int(np.ceil(np.max(points[:, 1])))))
    return left, top, right, bottom


def _restore_rotated_output(
    image: np.ndarray,
    angle: float,
    source_shape: tuple[int, ...],
) -> np.ndarray:
    """Undo the expanded rotation and center-crop to the original ROI size."""
    restored = _rotate_expand(image, -angle)
    source_height, source_width = source_shape[:2]
    restored_height, restored_width = restored.shape[:2]
    if restored_height < source_height or restored_width < source_width:
        return restored
    x = (restored_width - source_width) // 2
    y = (restored_height - source_height) // 2
    return restored[y : y + source_height, x : x + source_width]


def _rotate_same_size(image: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate at the integer image center, as in native helper FUN_1400a2170."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width // 2, height // 2), angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return rotated, matrix


def _sift_pyramid_features(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract SIFT descriptors from the same three-level pyramid as the runtime."""
    gray = _gray(image)
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Verified native call 0x14006c4aa..0x14006c4d3 and its read-only constants.
    sift = cv2.SIFT_create(
        nfeatures=0,
        nOctaveLayers=3,
        contrastThreshold=0.04,
        edgeThreshold=10.0,
        sigma=1.6,
    )
    points: list[tuple[float, float]] = []
    descriptors: list[np.ndarray] = []
    pyramid = [gray]
    for _ in range(3):
        pyramid.append(cv2.pyrDown(pyramid[-1], borderType=cv2.BORDER_REFLECT_101))
    for level, layer in enumerate(pyramid):
        keypoints, layer_descriptors = sift.detectAndCompute(layer, None)
        if not keypoints or layer_descriptors is None or layer_descriptors.size == 0:
            continue
        scale = float(1 << level)
        points.extend((float(point.pt[0] * scale), float(point.pt[1] * scale)) for point in keypoints)
        descriptors.append(np.asarray(layer_descriptors, dtype=np.float32))
    if not descriptors:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 128), dtype=np.float32)
    return np.asarray(points, dtype=np.float32), np.vstack(descriptors)


def _contrast_sift(
    search: np.ndarray,
    template: np.ndarray | None,
    values: tuple[float, ...],
    *,
    measurements: dict[str, float] | None = None,
    cancel_event=None,
) -> tuple[
    np.ndarray | None,
    float | None,
    tuple[int, int, int, int] | None,
    float | None,
    str,
]:
    """Run the SIFT alignment and template-difference pipeline."""
    if template is None:
        return None, None, None, None, "未找到 SIFT 对比模板图"
    if search is None or search.size == 0 or template.size == 0:
        return None, None, None, None, "SIFT 对比输入图为空"

    search_gray = _gray(search)
    template_gray = _gray(template)
    if (
        template_gray.shape[0] > search_gray.shape[0]
        or template_gray.shape[1] > search_gray.shape[1]
    ):
        return None, None, None, None, "SIFT 对比模板尺寸大于搜索区域"

    _checkpoint(cancel_event)
    try:
        search_points, search_descriptors = _sift_pyramid_features(search_gray)
        template_points, template_descriptors = _sift_pyramid_features(template_gray)
    except (cv2.error, ValueError) as exc:
        return None, None, None, None, f"SIFT 特征提取异常: {exc}"
    if len(search_points) < 4 or len(template_points) < 4:
        return None, None, None, None, "SIFT 特征点不足"

    _checkpoint(cancel_event)
    try:
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        matches = matcher.match(search_descriptors, template_descriptors)
    except cv2.error as exc:
        return None, None, None, None, f"SIFT 特征匹配异常: {exc}"
    if len(matches) < 4:
        return None, None, None, None, "SIFT 有效匹配不足"

    source_points = np.float32(
        [search_points[match.queryIdx] for match in matches]
    ).reshape(-1, 1, 2)
    target_points = np.float32(
        [template_points[match.trainIdx] for match in matches]
    ).reshape(-1, 1, 2)
    try:
        cv2.setRNGSeed(0)
        homography, inlier_mask = cv2.findHomography(
            source_points,
            target_points,
            cv2.RANSAC,
            0.04,
            maxIters=2000,
            confidence=0.98,
        )
    except cv2.error as exc:
        return None, None, None, None, f"SIFT 单应矩阵异常: {exc}"
    if homography is None or not np.isfinite(homography).all():
        return None, None, None, None, "SIFT 无法建立单应矩阵"
    if inlier_mask is not None and int(np.count_nonzero(inlier_mask)) < 4:
        return None, None, None, None, "SIFT RANSAC 内点不足"

    angle = math.degrees(math.atan2(float(homography[1, 0]), float(homography[0, 0])))
    _checkpoint(cancel_event)
    aligned, rotation = _rotate_same_size(search, -angle)
    aligned_gray = _gray(aligned)
    if (
        template_gray.shape[0] > aligned_gray.shape[0]
        or template_gray.shape[1] > aligned_gray.shape[1]
    ):
        return None, None, None, None, "SIFT 对齐后模板尺寸大于搜索区域"

    match_result = cv2.matchTemplate(
        aligned_gray,
        template_gray,
        cv2.TM_CCOEFF_NORMED,
    )
    _, raw_score, _, location = cv2.minMaxLoc(match_result)
    score = float(raw_score * 100.0)
    if measurements is not None:
        measurements.update(angle_degrees=angle, score=score)
    template_height, template_width = template_gray.shape[:2]
    match_x, match_y = location
    rotated_rect = (
        match_x,
        match_y,
        match_x + template_width,
        match_y + template_height,
    )
    matched_rect = _rotated_rect_to_source(rotation, rotated_rect, search_gray.shape)

    if aligned.ndim == 2:
        annotated = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
    else:
        annotated = aligned.copy()
    cv2.rectangle(
        annotated,
        (match_x, match_y),
        (match_x + template_width, match_y + template_height),
        (0, 0, 255),
        2,
    )

    score_upper = _parameter(values, 2)
    score_lower = _parameter(values, 3)
    if not (score_lower <= score <= score_upper):
        restored, _ = _rotate_same_size(annotated, angle)
        return (
            restored,
            score,
            matched_rect,
            -1.0,
            f"SIFT 匹配得分 {score:.2f} 不在 "
            f"{score_lower:.2f}..{score_upper:.2f}，角度 {angle:.2f}°",
        )

    matched_patch = aligned_gray[
        match_y : match_y + template_height,
        match_x : match_x + template_width,
    ]
    difference = cv2.absdiff(matched_patch, template_gray)
    diff_threshold = max(0.0, _parameter(values, 4))
    _, defect_mask = cv2.threshold(
        difference,
        diff_threshold,
        255,
        cv2.THRESH_BINARY,
    )
    median_value = _parameter(values, 5)
    if median_value > 0:
        kernel_size = max(1, int(2.0 * (median_value - 1.0) + 1.0))
        if kernel_size % 2 == 0:
            kernel_size += 1
        defect_mask = cv2.medianBlur(defect_mask, kernel_size)

    contours, _ = cv2.findContours(
        defect_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    defect_area = 0.0
    for contour in contours:
        defect_area += float(cv2.contourArea(contour))
        shifted = contour + np.array([[[match_x, match_y]]], dtype=contour.dtype)
        cv2.drawContours(annotated, [shifted], -1, (0, 0, 255), -1)

    restored, _ = _rotate_same_size(annotated, angle)
    message = (
        f"SIFT 角度 {angle:.2f}°，匹配得分 {score:.2f}，"
        f"缺陷面积 {defect_area:.1f}"
    )
    return restored, score, matched_rect, defect_area, message


def _contrast_angle(
    search: np.ndarray,
    template: np.ndarray | None,
    values: tuple[float, ...],
    *,
    measurements: dict[str, float] | None = None,
    cancel_event=None,
) -> tuple[
    np.ndarray | None,
    float | None,
    tuple[int, int, int, int] | None,
    float | None,
    str,
]:
    """Run the supplied CONTRAST_ANGLE rotation and diff pipeline.

    The original operator rotates the search image through the configured
    angle range, matches the template at each angle, then measures the
    accepted difference contours. Judgment offsets are measured in the rotated
    canvas; the displayed rectangle is mapped back to the source ROI.
    """
    if template is None:
        return None, None, None, None, "未找到角度对比模板图"
    if search is None or search.size == 0 or template.size == 0:
        return None, None, None, None, "角度对比输入图为空"

    search_gray = _gray(search)
    template_gray = _gray(template)
    if template_gray.shape[0] > search_gray.shape[0] or template_gray.shape[1] > search_gray.shape[1]:
        return None, None, None, None, "角度对比模板尺寸大于搜索区域"

    angle_range = abs(_parameter(values, 0))
    angle_step = _parameter(values, 1, 1.0)
    if angle_step <= 0:
        angle_step = 1.0
    angle_count = max(1, int((2.0 * int(angle_range)) / angle_step))
    method = cv2.TM_CCOEFF_NORMED
    best_score = -1.0
    best_angle = 0.0
    best_location: tuple[int, int] | None = None
    best_rotated: np.ndarray | None = None
    best_matrix: np.ndarray | None = None

    for step_index in range(angle_count):
        _checkpoint(cancel_event)
        angle = step_index * angle_step - angle_range
        matrix, (rotated_width, rotated_height) = _rotation_matrix(search_gray, angle)
        rotated = cv2.warpAffine(
            search_gray,
            matrix,
            (rotated_width, rotated_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if rotated.shape[0] < template_gray.shape[0] or rotated.shape[1] < template_gray.shape[1]:
            continue
        match_result = cv2.matchTemplate(rotated, template_gray, method)
        _, score, _, location = cv2.minMaxLoc(match_result)
        if score > best_score:
            best_score = float(score)
            best_angle = float(angle)
            best_location = location
            best_rotated = rotated
            best_matrix = matrix

    if best_rotated is None or best_location is None or best_matrix is None:
        return None, None, None, None, "角度范围内没有可匹配的候选图"

    template_height, template_width = template_gray.shape[:2]
    match_x, match_y = best_location
    rotated_rect = (match_x, match_y, match_x + template_width, match_y + template_height)
    matched_rect = _rotated_rect_to_source(best_matrix, rotated_rect, search_gray.shape)
    matched_patch = best_rotated[
        match_y : match_y + template_height,
        match_x : match_x + template_width,
    ]
    if matched_patch.shape != template_gray.shape:
        return None, None, None, None, "角度匹配区域尺寸异常"

    annotated = cv2.cvtColor(best_rotated, cv2.COLOR_GRAY2BGR)
    match_end = (match_x + template_width, match_y + template_height)
    cv2.rectangle(annotated, best_location, match_end, (0, 0, 255), 2)

    score = best_score * 100.0
    judgment_angle = -best_angle
    if measurements is not None:
        measurements.update(
            offset_x=match_x + template_width * 0.5 - best_rotated.shape[1] * 0.5,
            offset_y=match_y + template_height * 0.5 - best_rotated.shape[0] * 0.5,
            angle_degrees=judgment_angle,
            score=float(score),
        )
    score_upper = _parameter(values, 8)
    score_lower = _parameter(values, 9)
    if not (score_lower <= score <= score_upper):
        output = _restore_rotated_output(annotated, best_angle, search_gray.shape)
        message = (
            f"角度匹配得分 {score:.2f} 不在 "
            f"{score_lower:.2f}..{score_upper:.2f}，角度 {judgment_angle:.2f}°"
        )
        return output, float(score), matched_rect, -1.0, message

    difference = cv2.absdiff(matched_patch, template_gray)
    diff_threshold = max(0.0, _parameter(values, 34))
    _, defect_mask = cv2.threshold(difference, diff_threshold, 255, cv2.THRESH_BINARY)
    median_half = _parameter(values, 35)
    if median_half > 0:
        kernel_size = max(1, int(2.0 * (median_half - 1.0) + 1.0))
        if kernel_size % 2 == 0:
            kernel_size += 1
        defect_mask = cv2.medianBlur(defect_mask, kernel_size)

    contours, _ = cv2.findContours(defect_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filter_areas = _parameter(values, 37) != 0.0
    area_upper = _parameter(values, 38)
    area_lower = _parameter(values, 39)
    defect_area = 0.0
    accepted_contours: list[np.ndarray] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        accepted = not filter_areas or area_lower <= area <= area_upper
        if accepted:
            defect_area += area
            accepted_contours.append(contour)

    for contour in accepted_contours:
        shifted = contour + np.array([[[match_x, match_y]]], dtype=contour.dtype)
        cv2.drawContours(annotated, [shifted], -1, (0, 0, 255), -1)

    output = _restore_rotated_output(annotated, best_angle, search_gray.shape)
    message = (
        f"角度 {judgment_angle:.2f}°，匹配得分 {score:.2f}，"
        f"缺陷面积 {defect_area:.1f}"
    )
    return output, float(score), matched_rect, defect_area, message


def _contrast_parameter_error(spec: WindowSpec) -> str | None:
    """Validate decision fields before defaults or preprocessing can hide errors."""
    values = spec.parameters
    is_angle = spec.match_operator.upper() == "CONTRAST_ANGLE"
    required = list(range(10)) + list(range(34, 40)) if is_angle else list(range(7))
    required += list(range(10, min(20, len(values))))
    raw_values = spec.raw_app_data.split(",")[15:] if spec.raw_app_data else None
    for index in required:
        if index >= len(values) or not math.isfinite(values[index]):
            return f"参数 p{index} 缺失或不是有限数值"
        if raw_values is not None and (
            index >= len(raw_values) or not math.isfinite(_number(raw_values[index], math.nan))
        ):
            return f"原工程参数 p{index} 不是有效数值"
    bounds = [(2, 3), (4, 5), (6, 7), (9, 8)] if is_angle else [(0, 1), (3, 2)]
    if is_angle and values[37] != 0:
        bounds.append((39, 38))
    for lower, upper in bounds:
        if values[lower] > values[upper]:
            return f"参数范围倒置：p{lower} > p{upper}"
    nonnegative = [0, 34, 35, 36] if is_angle else [4, 5, 6]
    if is_angle and values[37] != 0:
        nonnegative += [38, 39]
    if any(values[index] < 0 for index in nonnegative):
        return "参数中的角度搜索范围、差分阈值、滤波或面积不可为负"
    if is_angle and values[1] <= 0:
        return "角度步长参数必须大于零"
    return None


def _contrast_checks(spec: WindowSpec, measurements: dict[str, float]) -> list[dict]:
    values = spec.parameters
    if spec.match_operator.upper() == "CONTRAST_ANGLE":
        bounds = [
            ("offset_x", "X 位移", values[2], values[3]),
            ("offset_y", "Y 位移", values[4], values[5]),
            ("angle_degrees", "角度", values[6], values[7]),
            ("score", "匹配得分", values[9], values[8]),
            ("defect_area", "缺陷面积", 0.0, values[36]),
        ]
    else:
        bounds = [
            ("angle_degrees", "角度", values[0], values[1]),
            ("score", "匹配得分", values[3], values[2]),
            ("defect_area", "缺陷面积", 0.0, values[6]),
        ]
    checks = []
    for name, label, lower, upper in bounds:
        value = measurements.get(name)
        checks.append({
            "name": name, "label": label, "value": value, "lower": lower, "upper": upper,
            "passed": None if value is None else lower <= value <= upper,
        })
    return checks


def _run_contrast(
    spec: WindowSpec,
    search: np.ndarray,
    rect: tuple[int, int, int, int],
    apply_preprocess,
    cancel_event=None,
) -> DetectionRecord:
    """Try each template until its full set of window checks passes."""
    algorithm = _contrast_angle if spec.match_operator.upper() == "CONTRAST_ANGLE" else _contrast_sift
    candidates = spec.template_paths or ((spec.template_path,) if spec.template_path else (None,))
    attempts = []
    selected = None
    for path in candidates:
        _checkpoint(cancel_event)
        record = DetectionRecord(
            spec.index, spec.preprocess_operator or "PRIMAL", spec.match_operator,
            "PREVIEW", None, "未找到可读取的对比模板图", rect, selected_template=path,
        )
        try:
            template = read_image(path) if path else None
        except (ValueError, cv2.error) as exc:
            template = None
            record.message = f"模板图解码异常: {exc}"
        if template is not None:
            try:
                template = apply_preprocess(
                    spec.preprocess_operator or "PRIMAL", template, _preprocess_params(spec.parameters)
                )
                output, score, matched_rect, area, message = algorithm(
                    search, template, spec.parameters, measurements=record.measurements,
                    cancel_event=cancel_event,
                )
                record.output, record.metric, record.defect_area = output, score, area
                record.message = message
                if score is not None:
                    if area is not None and area >= 0:
                        record.measurements["defect_area"] = area
                    if not all(math.isfinite(value) for value in record.measurements.values()):
                        record.measurements = {
                            key: value for key, value in record.measurements.items() if math.isfinite(value)
                        }
                        record.metric = score if math.isfinite(score) else None
                        record.defect_area = area if area is not None and math.isfinite(area) else None
                        record.message = "对比测量包含无效数值，无法判定"
                    else:
                        record.checks = _contrast_checks(spec, record.measurements)
                        failures = [check for check in record.checks if check["passed"] is False]
                        if failures:
                            record.result = "NG"
                            reasons = [
                                f'{check["label"]} {check["value"]:.2f} 不在 '
                                f'{check["lower"]:g}..{check["upper"]:g}'
                                for check in failures
                            ]
                            record.message += "；" + "；".join(reasons)
                        elif all(check["passed"] is True for check in record.checks):
                            record.result = "OK"
                            record.message += f"；{len(record.checks)} 项检查通过"
                        else:
                            record.message += "；测量不完整，无法判定"
                if matched_rect is not None:
                    mx1, my1, mx2, my2 = matched_rect
                    record.rect = (rect[0] + mx1, rect[1] + my1, rect[0] + mx2, rect[1] + my2)
            except (ValueError, OverflowError, cv2.error) as exc:
                record.message = f"对比检测异常: {exc}"

        attempts.append({
            "template": str(path) if path else None,
            "result": record.result, "metric": record.metric, "defect_area": record.defect_area,
            "measurements": record.measurements, "checks": record.checks, "message": record.message,
        })
        if record.result == "OK":
            selected = record
            break
        if selected is None or selected.result != "PREVIEW" or record.result == "PREVIEW":
            selected = record
    selected.attempts = attempts
    if len(attempts) > 1:
        selected.message += f"；已尝试 {len(attempts)} 张模板"
    return selected


def _basic_parameter_error(spec: WindowSpec) -> str | None:
    values = spec.parameters
    required = list(range(10, min(20, len(values))))
    algorithm = spec.match_operator.upper()
    if algorithm in {"AVERAGE", "TEMPLATEMATCH"}:
        required += [0, 1]
    elif algorithm == "TEMPLATEMATCHSHIFT":
        required += list(range(6))
    raw = spec.raw_app_data.split(",")[15:] if spec.raw_app_data else None
    if algorithm == "TEMPLATEMATCH":
        required += list(range(2, 5 if raw is not None else min(5, len(values))))
    for index in required:
        if index >= len(values) or not math.isfinite(values[index]):
            return f"参数 p{index} 缺失或不是有限数值"
        if raw is not None and (
            index >= len(raw) or not math.isfinite(_number(raw[index], math.nan))
        ):
            return f"原工程参数 p{index} 不是有效数值"
    if algorithm == "TEMPLATEMATCHSHIFT":
        if any(values[lower] > values[upper] for lower, upper in ((0, 1), (2, 3), (5, 4))):
            return "位移匹配参数范围倒置"
    elif 0 in required and values[0] < values[1]:
        return "参数范围倒置：上限小于下限"
    if algorithm == "TEMPLATEMATCH":
        if _parameter(values, 2) not in {0, 1}:
            return "模板 OpenCL 参数必须为 0 或 1"
        pyramid = _parameter(values, 3)
        if not float(pyramid).is_integer() or not 0 <= pyramid <= 8:
            return "模板金字塔层数必须为 0..8 的整数"
        if _parameter(values, 4) not in {0, 1}:
            return "模板反向判定参数必须为 0 或 1"
    return None


def _roi_error(spec: WindowSpec, image: np.ndarray, *, check_bounds=True) -> str | None:
    if spec.parse_error:
        return spec.parse_error
    if spec.shape != 1 and not spec.extensions.get("geometry"):
        return "非矩形检测区域尚未接入"
    if spec.raw_app_data:
        raw = spec.raw_app_data.split(",")
        if len(raw) < 13 or not all(math.isfinite(_number(value, math.nan)) for value in raw[9:13]):
            return "原工程检测区域坐标无效"
    if len(spec.rect) != 4 or not all(math.isfinite(value) for value in spec.rect):
        return "检测区域坐标无效"
    if spec.x1 >= spec.x2 or spec.y1 >= spec.y2:
        return "检测区域宽高必须大于零"
    try:
        angle = roi_angle(spec.extensions)
        if spec.match_operator.upper() in {"COLOR_DIFF", "COLOR_DIFFERENCE"}:
            from algorithm_registry import validate_color_preprocess
            validate_color_preprocess(spec.match_operator, spec.preprocess_operator,
                                      spec.parameters[10:13])
        if angle and check_bounds:
            validate_rotated_roi(spec.rect, angle, image.shape[1::-1])
    except (ValueError, TypeError) as exc:
        return str(exc)
    height, width = image.shape[:2]
    if check_bounds and (spec.x1 < 0 or spec.y1 < 0 or spec.x2 > width or spec.y2 > height):
        return "检测区域超出图片范围，请确认图片尺寸或调整工作副本"
    return None


def _run_template(spec: WindowSpec, roi: np.ndarray, rect, cancel_event=None,
                  apply_preprocess=None, search_mask=None, inspection_roi=None) -> DetectionRecord:
    paths = spec.template_paths or ((spec.template_path,) if spec.template_path else (None,))
    attempts = []
    selected = None
    is_shift = spec.match_operator.upper() == "TEMPLATEMATCHSHIFT"
    inverted = not is_shift and _parameter(spec.parameters, 4) == 1
    for path in paths:
        _checkpoint(cancel_event)
        record = DetectionRecord(
            spec.index, spec.preprocess_operator or "PRIMAL", spec.match_operator,
            "PREVIEW", None, "未找到模板图", rect, selected_template=path,
        )
        try:
            prepared = _prepare_template(spec, path, apply_preprocess, cancel_event)
            parameters = spec.extensions.get("parameters", {})
            output, score, matched_rect, message = _template_match(
                roi, path, template_image=prepared["image"], template_mask=prepared["mask"],
                search_mask=search_mask, method=parameters.get("method", 5),
                pyramid_levels=parameters.get("pyramid_levels", 0 if is_shift else
                                               _parameter(spec.parameters, 3)),
                cancel_event=cancel_event, measurements=record.measurements)
            record.output, record.metric, record.message = output, score, message
            if score is not None and math.isfinite(score):
                lower, upper = (spec.parameters[5], spec.parameters[4]) if is_shift else (
                    spec.parameters[1], spec.parameters[0]
                )
                passed = lower <= score <= upper
                record.result = "OK" if passed else "NG"
                record.measurements["score"] = score
                record.checks = [{"name": "score", "label": "匹配得分", "value": score,
                                  "lower": lower, "upper": upper, "passed": passed}]
                record.message = f"模板得分 {score:.2f}，范围 {lower:g}..{upper:g}"
                if matched_rect is not None:
                    mx1, my1, mx2, my2 = matched_rect
                    record.rect = (rect[0] + mx1, rect[1] + my1, rect[0] + mx2, rect[1] + my2)
                    if is_shift:
                        for name, label, lower_index, upper_index in (
                            ("offset_x", "X 位移", 0, 1), ("offset_y", "Y 位移", 2, 3)
                        ):
                            value = record.measurements[name]
                            lo, hi = spec.parameters[lower_index], spec.parameters[upper_index]
                            record.checks.append({"name": name, "label": label, "value": value,
                                                  "lower": lo, "upper": hi, "passed": lo <= value <= hi})
                        record.result = "OK" if all(c["passed"] for c in record.checks) else "NG"
                from extended_algorithms import template_validation_settings, validate_template_content
                if ("template_validation" in spec.extensions
                        and not isinstance(spec.extensions["template_validation"], dict)):
                    raise ValueError("template_validation must be an object")
                inspection_image = roi if inspection_roi is None else inspection_roi
                inspection_template = prepared["image"] if inspection_roi is None else prepared["raw_image"]
                validation_enabled = template_validation_settings(spec.extensions.get("template_validation"))["enabled"]
                if (validation_enabled and not inverted and (
                        inspection_image.shape[:2] != roi.shape[:2]
                        or inspection_template.shape[:2] != prepared["image"].shape[:2])):
                    raise ValueError("内容校验需要预处理前后图像尺寸一致")
                validation = validate_template_content(
                    inspection_image, inspection_template, record.measurements,
                    spec.extensions.get("template_validation"), mask=prepared["mask"],
                    search_mask=search_mask, cancel_event=cancel_event, absence=inverted,
                    source="raw_grayscale" if inspection_roi is not None else "matched_grayscale_input")
                record.measurements.update(validation["measurements"])
                record.checks.extend(validation["checks"])
                record.inference["template_validation"] = validation["template_validation"]
                record.message += "；" + validation["message"]
                if not inverted:
                    record.result = "OK" if all(c["passed"] for c in record.checks) else "NG"
                if inverted:
                    record.result = "NG" if passed else "OK"
                    record.checks.append({"name": "absence", "label": "反向匹配（不得命中）",
                                          "value": int(passed), "lower": 0, "upper": 0,
                                          "passed": not passed})
                    record.message += "；反向判定"
            elif score is not None:
                record.metric = None
                record.message = "模板得分不是有效数值"
        except InterruptedError as exc:
            raise InspectionCancelled() from exc
        except (ValueError, TypeError, OSError, OverflowError, cv2.error) as exc:
            record.result = "PREVIEW"
            record.message = f"模板检测异常: {exc}"
        attempts.append({
            "template": str(path) if path else None, "result": record.result,
            "metric": record.metric, "message": record.message,
            "checks": record.checks, "measurements": record.measurements,
            "template_validation": record.inference.get("template_validation"),
        })
        if (record.result == "NG" if inverted else record.result == "OK"):
            selected = record
            break
        if selected is None or selected.result != "PREVIEW" or record.result == "PREVIEW":
            selected = record
    selected.attempts = attempts
    return selected


def run_program(
    program: ProgramSpec,
    image: np.ndarray,
    *,
    source_path: Path | None = None,
    cancel_event=None,
    progress=None,
    inputs=None,
    operator=None,
    apply_hooks=True,
) -> DetectionRun:
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8]
    records = []
    source = image.copy() if isinstance(image, np.ndarray) else np.empty((0, 0, 3), np.uint8)
    recipe = {
        "name": program.name, "path": str(program.path.resolve()),
        "template_sha256": {
            str(path): _file_digest(path)
            for spec in program.windows
            for path in (spec.template_paths or ((spec.template_path,) if spec.template_path else ()))
        },
        "windows": [{
            "index": spec.index, "identifier": spec.identifier, "enabled": spec.enabled,
            "match_operator": spec.match_operator, "preprocess_operator": spec.preprocess_operator,
            "rect": [value if math.isfinite(value) else None for value in spec.rect],
            "camera": spec.camera, "inspection": spec.inspection, "shape": spec.shape,
            "center": spec.center, "size": spec.size, "component_id": spec.component_id,
            "raw_app_data": spec.raw_app_data,
            "extensions": spec.extensions,
            "parameters": [value if math.isfinite(value) else None for value in spec.parameters],
            "templates": [str(path) for path in
                          (spec.template_paths or ((spec.template_path,) if spec.template_path else ()))],
        } for spec in program.windows],
    }
    recipe["xml_sha256"] = _file_digest(program.path)
    try:
        _checkpoint(cancel_event)
        if (source.size == 0 or source.ndim not in {2, 3} or source.dtype != np.uint8
                or source.ndim == 3 and source.shape[2] not in {3, 4}):
            run = DetectionRun(source, [], "PREVIEW", ["输入图片为空或不是受支持的 8 位图像"])
        else:
            run = _run_program(program, source, records, cancel_event, progress, inputs)
    except InspectionCancelled:
        run = DetectionRun(source, records, "CANCELLED", ["本次检测已取消，结果不完整"])
    run.source_path = Path(source_path).resolve() if source_path else None
    run.run_id, run.started_at = run_id, started_at
    run.duration_ms = (time.perf_counter() - started) * 1000.0
    run.input_pixel_sha256, run.recipe = _image_digest(source), recipe
    run.operator = copy.deepcopy(operator or {})
    try:
        _checkpoint(cancel_event)
        if apply_hooks and program.extensions.get("workflow") and run.overall != "CANCELLED":
            from text_comparison import apply_text_comparisons
            from workflow_config import apply_run_hook
            apply_text_comparisons((program, source, run), program, run)
            comparison_result = run.overall
            _checkpoint(cancel_event)
            try:
                if run.overall != "ERROR":
                    apply_run_hook(run, program, cancel_event)
            except ValueError as exc:
                if run.overall not in {"NG", "ERROR", "CANCELLED"}:
                    run.overall = "PREVIEW"
                run.limitations.append(f"工程流程配置无效：{exc}")
            # Default callers finalize a single image here; grouped/trigger
            # callers defer with apply_hooks=False until the full cycle exists.
            severity = {"OK": 0, "PREVIEW": 1, "NG": 2, "ERROR": 3}
            if comparison_result in severity and run.overall != "CANCELLED":
                proposed = run.overall
                run.overall = max(
                    (comparison_result, proposed if proposed in severity else "ERROR"),
                    key=severity.__getitem__)
                if run.overall != proposed and isinstance(run.recipe.get("result_script"), dict):
                    run.recipe["result_script"].update(result=run.overall, promotion_blocked=True)
        _checkpoint(cancel_event)
    except InspectionCancelled:
        run.overall = "CANCELLED"
        if "本次检测已取消，结果不完整" not in run.limitations:
            run.limitations.append("本次检测已取消，结果不完整")
    run.duration_ms = (time.perf_counter() - started) * 1000.0
    return run


def _mapped_rect(rect, matrix, image_shape):
    x1, y1, x2, y2 = rect
    points = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], np.float32)
    points = cv2.transform(points, matrix).reshape(-1, 2)
    height, width = image_shape[:2]
    return (
        max(0, math.floor(float(points[:, 0].min()))),
        max(0, math.floor(float(points[:, 1].min()))),
        min(width, math.ceil(float(points[:, 0].max()))),
        min(height, math.ceil(float(points[:, 1].max()))),
    )


def _mapped_polygon(rect, matrix):
    x1, y1, x2, y2 = rect
    points = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)
    return (points @ matrix[:, :2].T + matrix[:, 2]).tolist()


def _record_roi_mapping(record, spec, matrix, sampling):
    """Preserve local evidence while exposing geometry in the original frame."""
    record.inference.update(
        roi_to_image=matrix.tolist(), roi_sampling_to_image=sampling.tolist(),
        roi_polygon=_mapped_polygon((0, 0, spec.x2 - spec.x1, spec.y2 - spec.y1), matrix),
        result_polygon=_mapped_polygon(record.rect, matrix),
        detection_coordinate_space="roi_local",
    )
    for detection in record.detections:
        points = detection.get("polygon")
        if points is None and "bounds" in detection:
            x, y, width, height = detection["bounds"]
            points = [[x, y], [x + width, y], [x + width, y + height], [x, y + height]]
        if points is not None:
            points = np.asarray(points, np.float64)
            if points.ndim == 2 and points.shape[1:] == (2,) and np.isfinite(points).all():
                global_points = points @ matrix[:, :2].T + matrix[:, 2]
                detection["polygon_global"] = global_points.tolist()
                lo, hi = np.floor(global_points.min(axis=0)), np.ceil(global_points.max(axis=0))
                detection["bounds_global"] = [int(lo[0]), int(lo[1]),
                                               int(hi[0] - lo[0]), int(hi[1] - lo[1])]


def _prepare_alignment(program, image, cancel_event, inputs=None):
    """Resolve supported group localization before any dependent product check."""
    from mark_alignment import single_mark_correction, two_mark_correction

    corrections, overrides, limitations, alignment = {}, {}, [], []
    by_index = {spec.index: spec for spec in program.windows}
    groups = {}
    for component in program.components:
        if not component.skipped:
            groups.setdefault((component.camera, component.inspection, component.subboard), []).append(component)
    selectors = {(key[0], key[1]) for key in groups}
    for group, components in groups.items():
        specs = [by_index[index] for component in components for index in component.window_indices
                 if index in by_index and by_index[index].enabled]
        if not specs:
            continue
        marks = [component for component in components if component.kind == "1"]
        badmarks = [component for component in components if component.kind == "2"]
        reason = None
        if len(selectors) > 1:
            reason = "单张离线图片不能同时绑定多个相机/检测序号，请使用对应工作副本"
        elif min(group) < 1:
            reason = "元件相机、检测序号或子板编号无效"
        elif any((spec.camera, spec.inspection) != group[:2] for spec in specs):
            reason = "窗口与元件的相机/检测序号不一致"
        elif any(component.raw_app_data and component.saved_count != len(component.window_indices)
                 for component in components):
            reason = "元件保存的窗口数量与实际工程不一致"
        points = []
        for component in marks:
            _checkpoint(cancel_event)
            if reason:
                break
            children = [by_index[index] for index in component.window_indices
                        if index in by_index and by_index[index].enabled]
            if not children:
                continue
            local_records = []
            _run_program(replace(program, windows=children, components=(), limitations=()),
                         image, local_records, cancel_event, inputs=inputs)
            overrides.update({record.index: record for record in local_records})
            state, _ = _aggregate_components(
                replace(program, windows=children, components=(component,)), local_records)
            if state != "OK":
                reason = f"Mark 元件 {component.identifier} 的窗口组合未通过，依赖窗口无法确认"
                break
            candidates = []
            for spec in children:
                record = overrides[spec.index]
                algorithm = spec.match_operator.upper()
                if record.result != "OK" or algorithm not in {
                        "TEMPLATEMATCH", "TEMPLATEMATCHSHIFT", "TEMPLATEMATCHCIRCLE",
                        "EDGETEMPLATEMATCH", "CENTROID", "MAX_CIRCLE"}:
                    continue
                if algorithm == "TEMPLATEMATCH" and _parameter(spec.parameters, 4) == 1:
                    continue
                values = record.measurements
                x = values.get("offset_global_x", values.get("offset_x"))
                y = values.get("offset_global_y", values.get("offset_y"))
                angle = values.get("angle_degrees", 0) if algorithm == "TEMPLATEMATCHCIRCLE" else 0
                if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in (x, y, angle)):
                    continue
                p = spec.center or ((spec.rect[0] + spec.rect[2]) / 2,
                                     (spec.rect[1] + spec.rect[3]) / 2)
                q = (p[0] + x + values.get("slot_input_x", 0),
                     p[1] + y + values.get("slot_input_y", 0))
                candidates.append({"window_index": spec.index, "nominal": list(p),
                                   "measured": list(q), "angle_degrees": angle})
            if not candidates:
                reason = f"Mark 元件 {component.identifier} 缺少通过判定的正向定位坐标"
                for record in local_records:
                    if record.result == "OK":
                        record.result, record.message = "PREVIEW", reason
                break
            # OR windows are alternatives; AND windows can supply independent points.
            points.extend(candidates[:1] if component.mode == "1" else candidates)
        if not reason and points:
            try:
                mark_indices = {index for component in marks for index in component.window_indices}
                for spec in specs:
                    if spec.index in mark_indices:
                        continue
                    center = spec.center or ((spec.rect[0] + spec.rect[2]) / 2,
                                              (spec.rect[1] + spec.rect[3]) / 2)
                    if len(points) == 1:
                        point = points[0]
                        correction = single_mark_correction(
                            point["nominal"], point["measured"], center, point["angle_degrees"])
                    else:
                        correction = two_mark_correction(
                            points[0]["nominal"], points[0]["measured"],
                            points[1]["nominal"], points[1]["measured"], center
                        )
                    corrections[spec.index] = correction
                alignment.append({
                    "group": list(group), "points": points[:2],
                    "candidate_window_indices": [point["window_index"] for point in points],
                    "selection": "first_two_passing_points" if len(points) > 1 else "single_point",
                    "corrections": {str(spec.index): corrections[spec.index] for spec in specs
                                    if spec.index in corrections}})
            except ValueError as exc:
                reason = f"Mark 坐标校正无法执行：{exc}"

        badmark_hit = False
        if not reason:
            for component in badmarks:
                _checkpoint(cancel_event)
                children = [by_index[index] for index in component.window_indices
                            if index in by_index and by_index[index].enabled]
                if not children:
                    continue
                local_records = []
                _run_program(replace(program, windows=children, components=(), limitations=()),
                             image, local_records, cancel_event, inputs=inputs,
                             correction_overrides=corrections)
                overrides.update({record.index: record for record in local_records})
                state, _ = _aggregate_components(
                    replace(program, windows=children, components=(component,)), local_records)
                if state == "OK":
                    badmark_hit = True
                    break
                if state == "PREVIEW":
                    reason = f"Badmark 元件 {component.identifier} 无法确认是否需要跳过"
                    break
                if state == "NG":
                    for record in local_records:
                        record.result = "SKIP"
                        record.message = "Badmark 未命中，不触发子板跳过"
        if reason:
            limitations.append(f"组 {group}：{reason}")
            for spec in specs:
                if spec.index not in overrides or overrides[spec.index].result == "SKIP":
                    overrides[spec.index] = DetectionRecord(
                        spec.index, spec.preprocess_operator, spec.match_operator, "PREVIEW",
                        None, reason, (0, 0, 0, 0),
                    )
        elif badmark_hit:
            for spec in specs:
                record = overrides.get(spec.index) or DetectionRecord(
                    spec.index, spec.preprocess_operator, spec.match_operator, "SKIP",
                    None, "", tuple(int(value) for value in spec.rect),
                )
                record.result, record.message = "SKIP", "Badmark 命中，本子板跳过"
                overrides[spec.index] = record
    return corrections, overrides, limitations, alignment


def _aggregate_components(program: ProgramSpec, records: list[DetectionRecord]) -> tuple[str, list[dict]]:
    by_index = {record.index: record for record in records}
    summaries = []
    assigned = set()
    for component in program.components:
        items = [by_index[index] for index in component.window_indices if index in by_index]
        assigned.update(record.index for record in items)
        states = [record.result for record in items if record.result != "SKIP"]
        if not states:
            result = "SKIP"
        elif component.mode not in {"0", "1"}:
            result = "PREVIEW"
        elif component.mode == "1":
            result = "OK" if "OK" in states else "PREVIEW" if "PREVIEW" in states else "NG"
        else:
            result = "NG" if "NG" in states else "PREVIEW" if "PREVIEW" in states else "OK"
        summaries.append({
            "identifier": component.identifier, "kind": component.kind,
            "mode": "OR" if component.mode == "1" else "AND" if component.mode == "0" else "UNKNOWN",
            "result": result, "active_windows": len(items), "window_indices": list(component.window_indices),
        })
    states = [item["result"] for item in summaries if item["result"] != "SKIP"]
    states += [record.result for record in records if record.index not in assigned and record.result != "SKIP"]
    if not states:
        return ("SKIP" if records else "EMPTY"), summaries
    return ("NG" if "NG" in states else "PREVIEW" if "PREVIEW" in states else "OK"), summaries


def _run_program(program, image, records, cancel_event=None, progress=None, inputs=None,
                 correction_overrides=None) -> DetectionRun:
    apply_preprocess, supported = _load_preprocess()
    canvas = image.copy()
    skipped_indices = {index for component in program.components if component.skipped
                       for index in component.window_indices}
    active = [spec for spec in program.windows if spec.enabled and spec.index not in skipped_indices]
    active, dependency_errors = dependency_order(active)
    corrections, overrides, limitations, alignment = (dict(correction_overrides or {}), {}, [], [])
    if program.components:
        corrections, overrides, limitations, alignment = _prepare_alignment(
            program, image, cancel_event, inputs)
    mappings = {}
    sampling_mappings = {}
    slots = {}
    applied_slots = {}
    preprocess_evidence = {}

    def append_record(record, spec):
        _checkpoint(cancel_event)
        if preprocess_evidence:
            record.inference["preprocess"] = preprocess_evidence
        input_slot, output_slot = (0, 0)
        if spec.index not in dependency_errors:
            input_slot, output_slot = position_slots(spec)
        x, y = record.measurements.get("offset_x"), record.measurements.get("offset_y")
        finite_offset = all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y))
        if finite_offset:
            if spec.index in mappings:
                x, y = (float(v) for v in mappings[spec.index][:, :2] @ np.array([x, y]))
            else:
                x = record.measurements.get("offset_global_x", x)
                y = record.measurements.get("offset_global_y", y)
            record.measurements.update(offset_global_x=x, offset_global_y=y)
        if output_slot and record.result == "OK":
            if not finite_offset:
                record.result = "PREVIEW"
                record.message = "输出位置槽位需要有效的定位坐标"
            else:
                dx, dy = applied_slots.get(spec.index, (
                    record.measurements.get("slot_input_x", 0),
                    record.measurements.get("slot_input_y", 0)))
                slots[slot_key(spec, output_slot)] = (x + dx, y + dy)
                record.measurements.update(slot_output_x=x + dx, slot_output_y=y + dy)
        if input_slot and spec.index in applied_slots:
            x, y = applied_slots[spec.index]
            record.measurements.update(slot_input_x=x, slot_input_y=y)
        records.append(record)

    for spec in active:
        preprocess_evidence = {}
        if progress is not None:
            progress(len(records), len(active))
        _checkpoint(cancel_event)
        if spec.index in dependency_errors:
            append_record(DetectionRecord(
                spec.index, spec.preprocess_operator, spec.match_operator, "PREVIEW",
                None, dependency_errors[spec.index], (0, 0, 0, 0)), spec)
            continue
        if spec.index in overrides:
            append_record(overrides[spec.index], spec)
            continue
        input_slot, _ = position_slots(spec)
        if input_slot:
            offset = slots.get(slot_key(spec, input_slot))
            if offset is None:
                append_record(DetectionRecord(
                    spec.index, spec.preprocess_operator, spec.match_operator, "PREVIEW",
                    None, "定位窗口未通过，输入位置槽位没有有效坐标", (0, 0, 0, 0)), spec)
                continue
            applied_slots[spec.index] = offset
            nominal = spec.center or ((spec.rect[0] + spec.rect[2]) / 2,
                                      (spec.rect[1] + spec.rect[3]) / 2)
            correction = corrections.get(spec.index, {
                "center": nominal, "shift_x": 0, "shift_y": 0, "angle_degrees": 0, "scale": 1})
            corrections[spec.index] = {
                **correction, "center": (correction["center"][0] + offset[0],
                                        correction["center"][1] + offset[1]),
                "shift_x": correction["shift_x"] + offset[0],
                "shift_y": correction["shift_y"] + offset[1],
            }
        error = _roi_error(spec, image, check_bounds=spec.index not in corrections)
        if error:
            append_record(DetectionRecord(
                spec.index, spec.preprocess_operator, spec.match_operator,
                "PREVIEW", None, error, (0, 0, 0, 0),
            ), spec)
            continue
        manual_angle = roi_angle(spec.extensions)
        roi, rect = _crop(image, spec)
        if manual_angle:
            try:
                roi, matrix, sampling = sample_roi(image, spec, corrections.get(spec.index))
                mappings[spec.index], sampling_mappings[spec.index] = matrix, sampling
                rect = (0, 0, roi.shape[1], roi.shape[0])
            except (ValueError, TypeError, cv2.error) as exc:
                append_record(DetectionRecord(
                    spec.index, spec.preprocess_operator, spec.match_operator,
                    "PREVIEW", None, f"Rotated ROI cannot be inspected: {exc}", (0, 0, 0, 0),
                ), spec)
                continue
        elif spec.index in corrections:
            from mark_alignment import crop_aligned

            correction = corrections[spec.index]
            try:
                roi, _, matrix = crop_aligned(
                    image, correction["center"], spec.size or (
                        spec.x2 - spec.x1, spec.y2 - spec.y1), correction["angle_degrees"]
                )
                mappings[spec.index] = matrix
                rect = (0, 0, roi.shape[1], roi.shape[0])
            except (ValueError, cv2.error) as exc:
                append_record(DetectionRecord(
                    spec.index, spec.preprocess_operator, spec.match_operator,
                    "PREVIEW", None, f"Mark 校正后的区域无法检测：{exc}", (0, 0, 0, 0),
                ), spec)
                limitations.append(f"Mark 窗口 {spec.index} 的校正区域不可计算")
                continue
        match_operator = spec.match_operator.upper()
        error = (_contrast_parameter_error(spec)
                 if match_operator in {"CONTRAST_ANGLE", "CONTRAST_SIFT"}
                 else _basic_parameter_error(spec))
        if error:
            append_record(DetectionRecord(
                spec.index, spec.preprocess_operator, spec.match_operator,
                "PREVIEW", None, error, rect,
            ), spec)
            continue
        if roi.size == 0:
            append_record(DetectionRecord(
                spec.index, spec.preprocess_operator, spec.match_operator,
                "PREVIEW", None, "窗口不在输入图像内，无法判定", rect,
            ), spec)
            continue
        metric = _metric(roi)
        operator = spec.preprocess_operator or "PRIMAL"
        params = _preprocess_params(spec.parameters)
        message = "离线预览"
        result = "OK"
        output = None
        defect_area = None
        record_rect = rect
        mask = None
        if operator in supported or operator == "SAM" and spec.extensions.get("sam"):
            try:
                mask = region_mask(spec, roi.shape, program.path.parent)
                if operator == "3DDEPTH":
                    depth_config = spec.extensions.get("depth", {})
                    depth = (inputs or {}).get(depth_config.get("input", "depth"))
                    if depth is None and depth_config.get("path"):
                        depth = read_image(asset_path(program.path.parent, depth_config["path"]),
                                           cv2.IMREAD_UNCHANGED)
                    if (not isinstance(depth, np.ndarray) or depth.shape != image.shape[:2]
                            or depth.dtype != np.uint16):
                        raise ValueError("深度第二输入必须为同尺寸的16位深度图")
                    if manual_angle:
                        depth_roi, _, _ = sample_roi(depth, spec, corrections.get(spec.index))
                    elif spec.index in corrections:
                        depth_roi, _, _ = crop_aligned(
                            depth, corrections[spec.index]["center"], spec.size or (
                                spec.x2 - spec.x1, spec.y2 - spec.y1),
                            corrections[spec.index]["angle_degrees"])
                    else:
                        depth_roi, _ = _crop(depth, spec)
                    output = apply_preprocess(operator, roi, params, in2=depth_roi)
                elif operator == "SAM" and spec.extensions.get("sam"):
                    from sam_inference import segment
                    output, preprocess_evidence = segment(
                        roi, spec.extensions["sam"],
                        program.runtime_root or find_install_root() or program.path.parent,
                        cancel_event=cancel_event)
                    _checkpoint(cancel_event)
                else:
                    output = apply_preprocess(operator, roi, params)
                if manual_angle and output is not None and output.shape[:2] != roi.shape[:2]:
                    raise ValueError("Rotated ROI requires a size-preserving preprocessor.")
                if mask is not None and output is not None:
                    if output.shape[:2] != mask.shape:
                        raise ValueError("预处理结果与区域掩码尺寸不同")
                    output = cv2.bitwise_and(output, output, mask=mask)
                if output is None or output.size == 0:
                    result = "PREVIEW"
                    message = "算子未产生输出"
            except (ValueError, TypeError, ImportError, OSError, OverflowError, cv2.error) as exc:
                result = "PREVIEW"
                message = f"算子异常: {exc}"
        else:
            result = "PREVIEW"
            message = "未接入该定位/测量算子"

        upper = _parameter(spec.parameters, 0)
        lower = _parameter(spec.parameters, 1)
        if result == "OK" and match_operator == "AVERAGE":
            if mask is None:
                metric = _average_metric(output)
            else:
                means = cv2.mean(output, mask)
                metric = math.trunc(means[0] if output.ndim == 2 else
                                    means[0] * .114 + means[1] * .587 + means[2] * .299)
            passed = lower <= metric <= upper
            append_record(DetectionRecord(
                spec.index, operator, spec.match_operator, "OK" if passed else "NG", metric,
                f"平均灰度 {metric:.1f}（0..255），范围 {lower:g}..{upper:g}",
                record_rect, output=output, measurements={"mean": float(metric)},
                checks=[{"name": "mean", "label": "平均灰度（0..255）", "value": float(metric),
                         "lower": lower, "upper": upper, "passed": passed}],
                inference={"measurement_kind": "grayscale_mean", "unit": "gray_level",
                           "quantization": "truncate"},
            ), spec)
            continue
        elif result == "OK" and match_operator in {"TEMPLATEMATCH", "TEMPLATEMATCHSHIFT"}:
            append_record(_run_template(spec, output, rect, cancel_event, apply_preprocess, mask,
                                        inspection_roi=roi), spec)
            continue
        elif result == "OK" and match_operator in {"CONTRAST_ANGLE", "CONTRAST_SIFT"}:
            append_record(_run_contrast(spec, output, rect, apply_preprocess, cancel_event), spec)
            continue
        elif result == "OK" and match_operator == "YOLO_EX":
            from yolo_inference import detect_yolo

            _checkpoint(cancel_event)
            model_source = spec.extensions.get("model_source", "runtime")
            if model_source not in {"recipe", "runtime"}:
                append_record(DetectionRecord(
                    spec.index, operator, spec.match_operator, "PREVIEW", None,
                    "未知的 YOLO model_source，必须为 runtime 或 recipe", rect, output=output), spec)
                continue
            runtime = (program.path.parent if model_source == "recipe" else
                       program.runtime_root or find_install_root() or program.path.parent)
            evidence = detect_yolo(output, spec.raw_app_data, runtime,
                                   extensions=spec.extensions.get("yolo"), cancel_event=cancel_event)
            _checkpoint(cancel_event)
            message = (
                f"YOLO 检测到 {len(evidence['detections'])} 个目标，"
                f"计入 {int(evidence['measurements'].get('counted_total', 0))} 个；"
                f"数量与面积判定 {evidence['result']}"
                if evidence.get("inference_status") == "complete"
                else f"YOLO 无法计算：{evidence['message']}"
            )
            labels = {"total_count": "目标总数",
                      "minimum_present_class_count": "已检出类别最小数量",
                      "minimum_included_box_area": "计入目标最小面积"}
            checks = [
                {**check, "label": labels.get(check["name"], check["name"])}
                for check in evidence["checks"]
                if "lower" in check and "upper" in check
                and (check.get("value") is None or isinstance(check["value"], (int, float)))
            ]
            append_record(DetectionRecord(
                spec.index, operator, spec.match_operator, evidence["result"], evidence["metric"],
                message, rect, output=evidence["output"], measurements=evidence["measurements"],
                checks=checks, detections=evidence["detections"],
                inference={key: value for key, value in evidence.items() if key != "output"},
            ), spec)
            continue
        elif result == "OK":
            try:
                if match_operator in {"BARCODE", "QR_CODE", "DATAMATRIX", "AIOCR_EX"}:
                    from recognition import recognize
                    evidence = recognize(
                        output, match_operator, spec.extensions.get("recognition", {}),
                        runtime_root=program.runtime_root or find_install_root(),
                        cancel_event=cancel_event)
                else:
                    from extended_algorithms import evaluate
                    templates = ()
                    if match_operator in {
                            "TEMPLATEMATCHCIRCLE", "EDGETEMPLATEMATCH", "COUNTMATCH", "TEMPLATE_DIFF"}:
                        paths = spec.template_paths or (
                            (spec.template_path,) if spec.template_path else ())
                        if len(paths) > 32:
                            raise ValueError("模板数量不能超过 32")
                        templates = tuple(_prepare_template(
                            spec, path, apply_preprocess, cancel_event) for path in paths)
                    evidence = evaluate(
                        match_operator, output, spec.extensions,
                        templates=templates,
                        mask=mask, cancel_event=cancel_event,
                        inspection_image=roi)
                _checkpoint(cancel_event)
                if evidence is not None:
                    state = evidence.get("result", "PREVIEW")
                    if state not in {"OK", "NG", "PREVIEW"}:
                        raise ValueError("算法返回无效判定")
                    checks = evidence.get("checks", [])
                    if state == "OK" and (not checks or any(
                            check.get("passed") is not True for check in checks)):
                        raise ValueError("算法没有完整的合格判定依据")
                    append_record(DetectionRecord(
                        spec.index, operator, spec.match_operator, state,
                        evidence.get("metric"), evidence.get("message", ""),
                        rect, output=evidence.get("output", output),
                        measurements=evidence.get("measurements", {}),
                        checks=checks, detections=evidence.get("detections", []),
                        inference={key: value for key, value in evidence.items()
                                   if key not in {"output", "mask"} and not isinstance(value, np.ndarray)},
                    ), spec)
                    continue
                result = "PREVIEW"
                message = f"未知检测算子：{spec.match_operator or '(空)'}"
            except (ValueError, TypeError, ImportError, OSError, cv2.error) as exc:
                result = "PREVIEW"
                message = f"检测无法计算：{exc}"

        append_record(
            DetectionRecord(
                index=spec.index,
                preprocess_operator=operator,
                match_operator=spec.match_operator,
                result=result,
                metric=metric,
                message=message,
                rect=record_rect,
                output=output,
                defect_area=defect_area,
            ), spec,
        )

    if progress is not None:
        progress(len(records), len(active))
    _checkpoint(cancel_event)
    by_index = {spec.index: spec for spec in active}
    for record in records:
        if record.index in mappings:
            if record.index in sampling_mappings:
                spec = by_index[record.index]
                _record_roi_mapping(record, spec, mappings[record.index],
                                    sampling_mappings[record.index])
                record.measurements["roi_angle"] = roi_angle(spec.extensions)
            record.rect = _mapped_rect(record.rect, mappings[record.index], image.shape)
            if record.index in corrections:
                correction = corrections[record.index]
                record.measurements.update(
                    mark_shift_x=correction["shift_x"], mark_shift_y=correction["shift_y"],
                    mark_angle_degrees=correction["angle_degrees"], mark_scale=correction["scale"],
                )
    overall, components = _aggregate_components(program, records)
    limitations = list(program.limitations) + limitations
    if records and limitations:
        overall = "PREVIEW"
    return DetectionRun(canvas, records, overall, limitations, components=components, alignment=alignment)


def iter_images(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path
