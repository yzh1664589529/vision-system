"""Optional camera barcode start using the existing inspection ROI pipeline."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import time

from camera_group import acquisition_settings
from engine import InspectionCancelled, run_program
from recipe_geometry import position_slots


BARCODE_OPERATORS = frozenset({"BARCODE", "QRCODE", "QR_CODE", "QR", "DATAMATRIX", "DATA_MATRIX"})
DEFAULTS = {"enabled": False, "window_id": "", "interval_ms": 300,
            "stable_frames": 2, "clear_frames": 2}


def validate_camera_barcode(value):
    """Normalize the optional workflow field without calling workflow validators."""
    if not isinstance(value, dict) or set(value) - set(DEFAULTS):
        raise ValueError("摄像头扫码配置必须为对象，且不能包含未知字段。")
    config = {**DEFAULTS, **value}
    if type(config["enabled"]) is not bool:
        raise ValueError("摄像头扫码启用状态必须为布尔值。")
    identifier = config["window_id"]
    if (not isinstance(identifier, str) or len(identifier) > 4096
            or (config["enabled"] and not identifier.strip())):
        raise ValueError("请选择已保存的条码测试项。")
    for name, lower, upper in (("interval_ms", 100, 5000), ("stable_frames", 1, 10),
                               ("clear_frames", 1, 10)):
        if type(config[name]) is not int or not lower <= config[name] <= upper:
            label = {"interval_ms": "扫码间隔（毫秒）", "stable_frames": "连续确认帧数",
                     "clear_frames": "消失确认帧数"}[name]
            raise ValueError(f"{label}必须为 {lower} 至 {upper} 的整数。")
    return config


def validate_camera_barcode_program(program, config=None):
    """Validate references against program (including its proposed workflow).

    config, when supplied, is the candidate camera_barcode object. Read product
    and acquisition fields directly to avoid recursion through validate_workflow.
    """
    extensions = getattr(program, "extensions", {})
    workflow = extensions.get("workflow", {}) if isinstance(extensions, dict) else None
    if not isinstance(workflow, dict):
        raise ValueError("工程流程配置必须为对象。")
    config = validate_camera_barcode(workflow.get("camera_barcode", {}) if config is None else config)
    if not config["enabled"]:
        return config
    products = workflow.get("products", {})
    if not isinstance(products, dict) or products.get("mode", "single_product") != "single_product":
        raise ValueError("摄像头扫码启动仅支持单产品模式。")
    if acquisition_settings(program)["mode"] not in {"sequential", "concurrent"}:
        raise ValueError("摄像头扫码启动需要顺序或并发连续采集，不支持硬件外部触发模式。")
    matches = [window for window in program.windows if window.identifier == config["window_id"]]
    if len(matches) != 1:
        raise ValueError("扫码测试项不存在或标识重复，请重新选择唯一的已保存条码测试项。")
    window = matches[0]
    if (not window.enabled or window.draft or window.parse_error
            or window.match_operator.upper() not in BARCODE_OPERATORS):
        raise ValueError("扫码测试项必须已启用、已保存且配置有效，算法须为条码、二维码或 DataMatrix。")
    if (type(window.camera) is not int or not 1 <= window.camera <= 8
            or type(window.inspection) is not int or window.inspection < 1):
        raise ValueError("扫码测试项必须配置有效的相机编号（1 至 8）和检测步骤。")
    if sum(other.index == window.index for other in program.windows) != 1:
        raise ValueError("扫码测试项的窗口编号重复，请修复工程后重新选择。")
    if any(component.skipped and window.index in component.window_indices
           for component in program.components):
        raise ValueError("扫码测试项所属元件已设为跳过，不能用于启动检测。")
    try:
        slots = position_slots(window)
    except ValueError:
        raise ValueError("扫码测试项的位置槽配置无效，请选择独立的条码 ROI。") from None
    if any(slots):
        raise ValueError("摄像头扫码启动不支持位置槽输入或输出，请选择独立的条码 ROI。")
    # Alignment follows component membership and camera/inspection/subboard groups.
    groups = {(component.camera, component.inspection, component.subboard)
              for component in program.components
              if not component.skipped and window.index in component.window_indices}
    active_indices = {spec.index for spec in program.windows if spec.enabled}
    if any(not component.skipped and component.kind in {"1", "2"}
           and (component.camera, component.inspection, component.subboard) in groups
           and active_indices.intersection(component.window_indices)
           for component in program.components):
        raise ValueError("扫码测试项所在相机、检测步骤和子板组包含 Mark/Badmark 依赖，"
                         "请选择独立的条码 ROI。")
    return config


def _checkpoint(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise InspectionCancelled()


def decode_camera_barcode(program, frame, cancel_event=None):
    """Run the selected saved ROI, preprocessing, angle and recognition path.

    A completed zero-detection decode is absence. A failed/ambiguous decode is
    unknown and must never clear the latch. Return raw text for prepare_operator.
    """
    _checkpoint(cancel_event)
    config = validate_camera_barcode_program(program)
    if not config["enabled"] or frame is None:
        return {"status": "invalid"}
    window = next(w for w in program.windows if w.identifier == config["window_id"])
    if frame.metadata.get("channel") != window.camera:
        return {"status": "invalid"}
    # The recognition API accepts these aliases; the engine uses canonical names.
    operator = {"QRCODE": "QR_CODE", "QR": "QR_CODE", "DATA_MATRIX": "DATAMATRIX"}.get(
        window.match_operator.upper(), window.match_operator.upper())
    selected = replace(window, match_operator=operator)
    routed = replace(program, windows=[selected], components=())
    run = run_program(routed, frame.image, cancel_event=cancel_event,
                      inputs=frame.inputs, apply_hooks=False)
    _checkpoint(cancel_event)
    if len(run.records) != 1:
        return {"status": "invalid", "message": "扫码测试项未产生有效识别结果，请检查区域和配置。"}
    record = run.records[0]
    evidence = record.inference
    if record.result not in {"OK", "NG"} or evidence.get("error_code"):
        return {"status": "invalid", "message": record.message or evidence.get(
            "error_code") or "扫码识别未完成，请检查算法配置。"}
    detections = record.detections
    if not detections:
        completed = any(check.get("name") == "decoded" and check.get("value") == 0
                        for check in record.checks)
        return ({"status": "absent"} if completed else {
            "status": "invalid", "message": "扫码识别未完成，不能确认条码是否已移走。"})
    if record.result != "OK" or len(detections) != 1:
        return {"status": "invalid", "message": (
            "扫码区域包含多个条码，请缩小已选测试项的区域。"
            if len(detections) != 1 else record.message or "扫码内容未通过已选测试项的规则。")}
    detection = detections[0]
    raw = detection.get("raw_text")
    if (detection.get("ambiguous") or detection.get("region_conflict")
            or not isinstance(raw, str) or not raw.strip()):
        return {"status": "invalid", "message": "扫码内容为空或识别存在歧义，请调整区域、角度或图像。"}
    return {"status": "read", "raw_text": raw}


class CameraBarcodeTrigger:
    """One monitoring session; sampling on the job worker, observation on Qt.

    The worker never updates latch/candidate state. The GUI must reject cancelled,
    busy or obsolete observations before calling observe.
    """

    def __init__(self, config):
        self.config = validate_camera_barcode(config)
        self._next_decode = 0.0
        self._seen = deque(maxlen=64)
        self._last_order = None
        self._candidate = None
        self._stable = self._clear = 0
        self._latched = None

    def sample(self, frame, program, cancel_event=None, *, now=None):
        _checkpoint(cancel_event)
        now = time.monotonic() if now is None else now
        if now < self._next_decode:
            return None
        self._next_decode = now + self.config["interval_ms"] / 1000
        metadata = frame.metadata if frame is not None else {}
        token = tuple((name, metadata[name]) for name in ("frame_number", "device_timestamp_ticks")
                      if type(metadata.get(name)) is int and metadata[name] >= 0)
        identity = tuple(metadata.get(name) for name in ("channel", "backend", "identifier", "serial"))
        key = (identity, token)
        if not token or metadata.get("preview_waiting") or key in self._seen:
            return {"status": "stale"}
        ticks = metadata.get("device_timestamp_ticks")
        order_name = ("device_timestamp_ticks" if type(ticks) is int and ticks > 0
                      else "frame_number")
        order = metadata.get(order_name)
        if type(order) is not int:
            return {"status": "stale"}
        if self._last_order is not None:
            last_identity, last_name, last_order = self._last_order
            if identity != last_identity or (order_name == last_name and order <= last_order):
                return {"status": "stale"}
        self._last_order = identity, order_name, order
        self._seen.append(key)
        try:
            observation = decode_camera_barcode(program, frame, cancel_event)
            _checkpoint(cancel_event)
            return observation
        except InspectionCancelled:
            raise
        except Exception as exc:
            _checkpoint(cancel_event)
            return {"status": "invalid", "message": str(exc)}

    def interrupt(self):
        """Break a consecutive streak without rearming an already read code."""
        self._candidate = None
        self._stable = self._clear = 0

    def observe(self, observation):
        if observation is None:
            return None
        status = observation.get("status")
        if status == "absent":
            self._candidate, self._stable = None, 0
            self._clear += 1
            if self._clear >= self.config["clear_frames"]:
                self._latched = None
            return None
        raw = observation.get("raw_text")
        if status != "read" or not isinstance(raw, str) or not raw.strip():
            self.interrupt()
            return None
        self._clear = 0
        self._stable = self._stable + 1 if raw == self._candidate else 1
        self._candidate = raw
        if self._stable < self.config["stable_frames"] or raw == self._latched:
            return None
        self._latched = raw
        return raw
