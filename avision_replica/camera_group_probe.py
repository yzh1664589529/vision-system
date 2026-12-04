"""Explicit serial-only diagnostics; preview is the only permitted mode change."""

from __future__ import annotations

import copy
from dataclasses import asdict
from datetime import datetime, timezone
import math
from pathlib import Path
import uuid

import numpy as np

from camera_backend import CameraError, CameraManager, MVCC_ENUMVALUE
from camera_group import (
    _copy_frame, _safe_directory, capture_group, export_camera_group, run_camera_group,
)
from engine import BUILD_VERSION, ProgramSpec, WindowSpec, write_image


_RESTORE_FIELDS = (
    "exposure_us", "gain", "trigger_mode_raw", "acquisition_mode",
    "trigger_mode", "width", "height", "pixel_format",
)
_DIAGNOSTIC_LIMITATION = (
    "Diagnostic image routing and acquisition only; not a product inspection."
)


def _error(exc: Exception) -> str:
    message = f"{type(exc).__name__}: {exc}"
    cleanup = getattr(exc, "cleanup_errors", ())
    if cleanup:
        message += "; cleanup: " + "; ".join(cleanup)
    return message


def _parameters(manager: CameraManager) -> dict:
    try:
        values = copy.deepcopy(manager.get_parameters())
        if not isinstance(values, dict):
            raise ValueError("Parameter readback must be a dictionary.")
    except Exception as exc:
        return {"errors": {"parameters": _error(exc)}}
    errors = values.setdefault("errors", {})
    # Public readback omits these raw enums in existing builds. Read both under
    # the backend lock so preview restoration has direct evidence for each mode.
    for key, node in (("trigger_mode_raw", "TriggerMode"), ("acquisition_mode", "AcquisitionMode")):
        if values.get(key) is not None:
            continue
        try:
            with manager._lock:
                values[key] = int(manager._read(node, MVCC_ENUMVALUE).nCurValue)
        except Exception as exc:
            values[key] = None
            errors[key] = _error(exc)
    for key, value in list(values.items()):
        if isinstance(value, float) and not math.isfinite(value):
            values[key] = None
            errors[key] = "Parameter readback was not finite."
    return values


def _restoration(before: dict | None, after: dict | None) -> dict:
    before, after = before or {}, after or {}
    errors = {**before.get("errors", {}), **after.get("errors", {})}
    unavailable = [
        key for key in _RESTORE_FIELDS
        if before.get(key) is None or after.get(key) is None or key in errors
    ]
    changed = {
        key: {"before": before.get(key), "after": after.get(key)}
        for key in (*_RESTORE_FIELDS, "trigger_source")
        if key not in unavailable and before.get(key) != after.get(key)
    }
    if "trigger_source" in errors:
        unavailable.append("trigger_source")
    return {"ok": not unavailable and not changed, "changed": changed, "unavailable": unavailable}


def _channel_row(channel: int, serial: str) -> dict:
    return {
        "channel": channel, "serial": serial, "ok": False, "status": "pending",
        "device": None, "connected": False, "error": None,
        "parameters_before": None, "parameters_after": None, "parameters_after_group": None,
        "restoration": None, "group_restoration": None, "preview": None,
        "cleanup": {"ok": False, "error": None, "connected": None, "pending": None},
    }


def _preview_channel(manager: CameraManager, row: dict, destination: Path) -> None:
    try:
        manager.connect(row["_device"])
        row["connected"] = bool(manager.connected)
        if not row["connected"]:
            raise CameraError("Connection did not produce a connected camera.")
        row["parameters_before"] = _parameters(manager)
        try:
            frame = _copy_frame(manager.capture_preview(timeout_ms=2000), row["channel"])
            if frame.metadata.get("serial") != row["serial"]:
                raise CameraError("Preview serial does not match the explicitly requested camera.")
            image = frame.image
            preview = {
                "ok": False, "image": None, "shape": list(image.shape),
                "metadata": frame.metadata,
                "brightness": {
                    "mean": float(np.mean(image)), "std": float(np.std(image)),
                    "min": int(np.min(image)), "max": int(np.max(image)),
                },
            }
            row["preview"] = preview
            image_path = destination / f"camera_{row['channel']}" / "preview.png"
            write_image(image_path, image)
            preview.update(ok=True, image=str(image_path.resolve()))
        finally:
            row["parameters_after"] = _parameters(manager)
            row["restoration"] = _restoration(row["parameters_before"], row["parameters_after"])
        if not row["restoration"]["ok"]:
            raise CameraError("Parameter restoration could not be proven by readback.")
        row["ok"], row["status"] = True, "preview_complete"
    except Exception as exc:
        row["error"], row["status"] = _error(exc), "error"


def probe_camera_group(runtime: Path | None, serials: list[str], destination: Path) -> dict:
    """Probe 1..8 exact serials, clean up all managers, then publish group evidence.

    Individual failures retain successful preview evidence. No original recipe
    or camera configuration is written. The caller persists this JSON report.
    """
    report = {
        "version": BUILD_VERSION, "time": datetime.now(timezone.utc).isoformat(),
        "ok": False, "requested_serials": [], "devices": [], "channels": [],
        "destination": None, "error": None, "cleanup_errors": [], "group_result_json": None,
        "group": {
            "attempted": False, "capture_ok": False, "restoration_ok": False,
            "run_ok": False, "export_ok": False, "overall": None, "error": None,
            "purpose": _DIAGNOSTIC_LIMITATION,
        },
    }
    managers = {}
    candidate = None
    try:
        if (not isinstance(serials, list) or not 1 <= len(serials) <= 8
                or any(not isinstance(serial, str) or not serial or serial != serial.strip()
                       for serial in serials)
                or len(set(serials)) != len(serials)):
            raise ValueError("Provide 1 through 8 distinct, nonempty, exact camera serials.")
        report["requested_serials"] = list(serials)
        output = _safe_directory(destination)
        output.mkdir(parents=True, exist_ok=True)
        output = output / f"camera_group_probe_{uuid.uuid4().hex}"
        output.mkdir(exist_ok=False)
        report["destination"] = str(output)
        rows = [_channel_row(channel, serial) for channel, serial in enumerate(serials, 1)]
        report["channels"] = rows
        for row in rows:
            try:
                managers[row["channel"]] = CameraManager(runtime)
            except Exception as exc:
                row["error"], row["status"] = _error(exc), "error"
        if not managers:
            raise CameraError("No camera manager could be initialized.")
        devices = next(iter(managers.values())).enumerate_devices("mvs")
        report["devices"] = [asdict(device) for device in devices]
        identities = {}
        for row in rows:
            if row["error"]:
                continue
            matches = [device for device in devices if device.serial == row["serial"]]
            if len(matches) != 1:
                row["error"] = "Requested serial must match exactly one enumerated device."
                row["status"] = "error"
                continue
            device = matches[0]
            row["device"], row["_device"] = asdict(device), device
            identity = (device.backend, device.identifier)
            if not device.identifier:
                row["error"], row["status"] = "Device has no stable identifier.", "error"
            elif identity in identities:
                previous = identities[identity]
                for duplicate in (row, previous):
                    duplicate["error"] = "Requested serials resolve to the same physical device."
                    duplicate["status"] = "error"
            else:
                identities[identity] = row
        for row in rows:
            if not row["error"]:
                _preview_channel(managers[row["channel"]], row, output)
        if all(row["ok"] for row in rows):
            group_status = report["group"]
            group_status["attempted"] = True
            frames = None
            try:
                frames = capture_group(managers, [row["channel"] for row in rows], None, preview=True)
                group_status["capture_ok"] = True
            except Exception as exc:
                group_status["error"] = _error(exc)
            finally:
                for row in rows:
                    row["parameters_after_group"] = _parameters(managers[row["channel"]])
                    row["group_restoration"] = _restoration(
                        row["parameters_before"], row["parameters_after_group"])
                    if not row["group_restoration"]["ok"]:
                        row["ok"] = False
                        row["error"] = "Parameter restoration after group capture could not be proven."
            group_status["restoration_ok"] = all(row["group_restoration"]["ok"] for row in rows)
            if frames is not None and group_status["restoration_ok"]:
                try:
                    windows = [
                        WindowSpec(
                            f"diagnostic-camera-{channel}", "", channel, "AVERAGE", "PRIMAL",
                            (0, 0, frame.image.shape[1], frame.image.shape[0]),
                            (255, 0), camera=channel,
                        )
                        for channel, frame in frames.items()
                    ]
                    program = ProgramSpec(
                        "Camera group diagnostic", output / "diagnostic-recipe.xml", windows,
                        camera_count=len(windows), limitations=(_DIAGNOSTIC_LIMITATION,),
                        runtime_root=Path(runtime) if runtime is not None else None,
                    )
                    candidate = run_camera_group(
                        program, frames, operator={"task": "camera-group-diagnostic"})
                    group_status.update(run_ok=True, overall=candidate.overall)
                except Exception as exc:
                    group_status["error"] = _error(exc)
            elif not group_status["error"]:
                group_status["error"] = "Group capture restoration could not be proven."
    except Exception as exc:
        report["error"] = _error(exc)
    finally:
        for row in report["channels"]:
            row.pop("_device", None)
        for channel, manager in reversed(list(managers.items())):
            row = report["channels"][channel - 1]
            cleanup = row["cleanup"]
            try:
                manager.disconnect()
            except Exception as exc:
                cleanup["error"] = _error(exc)
            try:
                cleanup["connected"] = bool(manager.connected)
                cleanup["pending"] = bool(manager.cleanup_pending)
                if (cleanup["connected"] or cleanup["pending"]) and not cleanup["error"]:
                    cleanup["error"] = "Disconnect left a connected camera or pending cleanup."
            except Exception as exc:
                cleanup["error"] = cleanup["error"] or _error(exc)
            cleanup["ok"] = cleanup["error"] is None
            if not cleanup["ok"]:
                row["ok"] = False
                report["cleanup_errors"].append({"channel": channel, "error": cleanup["error"]})

    if (candidate is not None and not report["error"] and not report["cleanup_errors"]
            and all(row["ok"] and row["cleanup"]["ok"] for row in report["channels"])):
        try:
            result_path = export_camera_group(Path(report["destination"]) / "group", candidate)
            report["group_result_json"] = str(result_path.resolve())
            report["group"]["export_ok"] = True
            report["ok"] = True
        except Exception as exc:
            report["group"]["error"] = _error(exc)
    if not report["ok"] and not report["error"]:
        errors = [
            f"Camera {row['channel']}: {row['error'] or row['cleanup']['error']}"
            for row in report["channels"] if row["error"] or row["cleanup"]["error"]
        ]
        if report["group"]["error"]:
            errors.append(report["group"]["error"])
        report["error"] = "; ".join(errors) or "The requested camera group did not complete."
    return report
