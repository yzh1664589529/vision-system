"""Explicit command-line camera diagnostics for an independent field release."""

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from camera_backend import CameraManager
from engine import BUILD_VERSION, write_image


def probe_camera(runtime: Path | None, serial: str | None = None,
                 destination: Path | None = None) -> dict:
    manager = CameraManager(runtime)
    report = {
        "version": BUILD_VERSION, "time": datetime.now(timezone.utc).isoformat(),
        "ok": False, "devices": [], "capture_requested": serial,
        "capture": None, "error": None,
    }
    try:
        devices = manager.enumerate_devices("mvs")
        report["devices"] = [asdict(device) for device in devices]
        if serial is not None:
            matches = [device for device in devices if serial in {device.serial, device.identifier}]
            if len(matches) != 1:
                raise ValueError("The requested camera serial/identifier must match exactly one enumerated device.")
            if destination is None:
                raise ValueError("A report destination is required when saving a camera frame.")
            manager.connect(matches[0])
            report["parameters"] = manager.get_parameters()
            frame = manager.capture(timeout_ms=3000)
            path = destination / "camera-capture.png"
            write_image(path, frame.image)
            report["capture"] = {"image": str(path.resolve()), "shape": list(frame.image.shape),
                                 "metadata": frame.metadata}
        report["ok"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            manager.disconnect()
        except Exception as exc:
            report["ok"] = False
            report["cleanup_error"] = f"{type(exc).__name__}: {exc}"
    return report
