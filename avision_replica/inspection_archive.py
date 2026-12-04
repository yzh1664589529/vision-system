"""Archive completed barcode inspections with their captured camera images."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import uuid

from camera_group import GroupRun, SequenceRun
from engine import BUILD_VERSION, application_root, export_run
from inspection_log import log_value, run_log_lines


def _safe_part(value, fallback):
    text = str(value or "").strip()
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text).rstrip(" .")
    return text[:96] or fallback


def _entries(payload):
    if isinstance(payload, SequenceRun):
        for inspection, group in payload.steps.items():
            for channel, item in group.channels.items():
                yield inspection, channel, item.program, item.run, item.image
        return
    if isinstance(payload, GroupRun):
        for channel, item in payload.channels.items():
            yield None, channel, item.program, item.run, item.image
        return

    program, image, run = payload
    channel = run.acquisition.get("channel")
    if type(channel) is not int or channel < 1:
        channel = next((spec.camera for spec in program.windows
                        if spec.enabled and type(spec.camera) is int and spec.camera > 0), 1)
    inspection = run.acquisition.get("inspection")
    if type(inspection) is not int or inspection < 1:
        inspection = None
    yield inspection, channel, program, run, image


def _cycle_identity(payload):
    if isinstance(payload, (SequenceRun, GroupRun)):
        return payload.cycle_id, payload.overall
    run = payload[2]
    return run.run_id, run.overall


def _cycle_acquisition(payload):
    return payload.acquisition if isinstance(payload, (GroupRun, SequenceRun)) else payload[2].acquisition


def cycle_log_lines(payload, *, field_limit=None):
    cycle_id, result = _cycle_identity(payload)
    yield f"检测完成 | 记录={log_value(cycle_id, field_limit)} | 整轮判定={result}"
    for inspection, channel, program, run, _image in _entries(payload):
        yield from run_log_lines(
            program, run, channel=channel, inspection=inspection, field_limit=field_limit)
    quote = lambda value: log_value(value, field_limit)
    for comparison in _cycle_acquisition(payload).get("text_comparisons", []):
        yield (f"文字比较={quote(comparison['name'])} | 判定={comparison['result']}"
               f" | 原因={quote(comparison['reason'])}")
        for side, label in (("left", "左"), ("right", "右")):
            source = comparison[side]
            yield (f"  {label}来源 | 相机={quote(source['channel'])}"
                   f" | 步骤={quote(source['inspection'])} | 窗口ID={quote(source['window_id'])}"
                   f" | 记录={quote(source['run_id'])} | 测试项={quote(source['index'])}"
                   f" | 原始内容={quote(source['raw_text'])} | 识别内容={quote(source['text'])}"
                   f" | 规范化内容={quote(source['normalized_text'])}"
                   f" | 判定={source['result']} | 原因={quote(source['reason'])}")
    if isinstance(payload, (GroupRun, SequenceRun)):
        for limitation in payload.acquisition.get("limitations", []):
            yield f"整轮提示：{log_value(limitation, field_limit)}"


def archive_detection_cycle(payload, program, operator, communication, *, root=None,
                            completed_at=None):
    """Save one complete cycle and return its named JSON log path."""
    completed_at = completed_at or datetime.now(timezone.utc)
    cycle_id, result = _cycle_identity(payload)
    barcode = str(operator.get("barcode", "") or "")
    barcode_part = _safe_part(barcode, "无条码")
    result_part = _safe_part(result, "UNKNOWN")
    run_part = _safe_part(cycle_id, uuid.uuid4().hex)[:24]
    timestamp = completed_at.astimezone().strftime("%Y%m%d-%H%M%S-%f")
    stem = f"{barcode_part}_{result_part}_{timestamp}_{run_part}"

    output_root = Path(root) if root is not None else application_root()
    output_root = output_root / "检测记录"
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / stem
    if destination.exists():
        destination = output_root / f"{stem}_{uuid.uuid4().hex[:8]}"

    staging = output_root / f".pending_{uuid.uuid4().hex}"
    staging.mkdir()
    camera_runs = []
    try:
        for inspection, channel, run_program, run, image in _entries(payload):
            image_path, run_log = export_run(staging, run_program, run, image)
            label = (f"step_{inspection}_camera_{channel}" if inspection is not None
                     else f"camera_{channel}")
            run_directory = run_log.parent
            target = staging / label
            if target.exists():
                target = staging / f"{label}_{uuid.uuid4().hex[:8]}"
            run_directory.rename(target)
            prefix = target.relative_to(staging).as_posix()
            camera_runs.append({
                "inspection": inspection,
                "camera": channel,
                "result": run.overall,
                "input_image": f"{prefix}/input.png",
                "result_image": f"{prefix}/result.png",
                "run_log": f"{prefix}/result.json",
                "run_text_log": f"{prefix}/result.log",
            })

        text_log = staging / f"{stem}.log"
        text_log.write_text(
            f"完成时间={completed_at.isoformat()} | 软件版本={BUILD_VERSION}\n"
            + "\n".join(cycle_log_lines(payload)) + "\n", encoding="utf-8")
        log = {
            "build_version": BUILD_VERSION,
            "run_id": cycle_id,
            "barcode": barcode,
            "project": program.name,
            "result": result,
            "completed_at": completed_at.isoformat(),
            "communication": communication,
            "acquisition": _cycle_acquisition(payload),
            "text_comparisons": _cycle_acquisition(payload).get("text_comparisons", []),
            "camera_runs": camera_runs,
            "text_log": text_log.name,
        }
        pending_log = staging / f"{stem}.pending.json"
        pending_log.write_text(
            json.dumps(log, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        log_path = staging / f"{stem}.json"
        pending_log.replace(log_path)
        staging.rename(destination)
        return destination / log_path.name
    except Exception:
        try:
            shutil.rmtree(staging)
        except OSError:
            pass
        raise
