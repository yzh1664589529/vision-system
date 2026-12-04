"""Camera groups and ordered inspection sequences with owned frame snapshots."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import hashlib
import math
from fractions import Fraction
from pathlib import Path
import re
import stat
import threading
import uuid

import numpy as np

from camera_backend import (
    CameraDevice, CameraError, CameraFrame, CameraManager, PreviewFramePending,
    _same_physical_device,
)
from engine import (
    BUILD_VERSION, DetectionRun, InspectionCancelled, ProgramSpec,
    export_run, run_program, write_image,
)


@dataclass
class ChannelRun:
    program: ProgramSpec
    image: np.ndarray
    run: DetectionRun
    inputs: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class GroupRun:
    channels: dict[int, ChannelRun]
    overall: str
    cycle_id: str
    acquisition: dict = field(default_factory=dict)


@dataclass
class SequenceRun:
    steps: dict[int, GroupRun]
    overall: str
    cycle_id: str
    acquisition: dict = field(default_factory=dict)


def _checkpoint(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InspectionCancelled()


def _valid_channel(channel) -> bool:
    return type(channel) is int and 1 <= channel <= 8


def camera_channels(program: ProgramSpec) -> list[int]:
    """Return sorted enabled camera IDs; one positive inspection step is supported."""
    active = [window for window in program.windows if window.enabled]
    if not active:
        raise ValueError("The recipe has no enabled camera windows.")
    if any(not _valid_channel(window.camera) for window in active):
        raise ValueError("Enabled windows must use camera channels 1 through 8.")
    if any(type(window.inspection) is not int or window.inspection < 1 for window in active):
        raise ValueError("Enabled windows must have a positive inspection step.")
    if len({window.inspection for window in active}) != 1:
        raise ValueError("Multiple inspection steps are not supported in a camera cycle.")
    return sorted({window.camera for window in active})


def _validate_components(program: ProgramSpec) -> None:
    by_index = {window.index: window for window in program.windows}
    if len(by_index) != len(program.windows):
        raise ValueError("Window indices must be unique across the recipe.")
    owners = set()
    for component in program.components:
        if any(index not in by_index for index in component.window_indices):
            raise ValueError(f"Component {component.identifier} references a missing window.")
        for index in component.window_indices:
            if index in owners:
                raise ValueError(f"Window {index} belongs to multiple component entries.")
            owners.add(index)
            window = by_index[index]
            if component.camera != window.camera or (window.enabled and (
                component.inspection != window.inspection or not _valid_channel(component.camera)
                or type(component.inspection) is not int
            )):
                raise ValueError(f"Window {index} and its component select different camera/inspection pairs.")


def program_for_channel(program: ProgramSpec, channel: int) -> ProgramSpec:
    """Copy a channel's complete windows/components without renumbering indices."""
    if not _valid_channel(channel) or channel not in camera_channels(program):
        raise ValueError("The selected channel has no enabled windows in this recipe.")
    _validate_components(program)
    routed = copy.deepcopy(program)
    routed.windows = [window for window in routed.windows if window.camera == channel]
    routed.components = tuple(component for component in routed.components if component.camera == channel)
    routed.camera_count = 1
    return routed


def sequence_steps(program: ProgramSpec) -> dict[int, list[int]]:
    """Validate all routes before acquisition; inspection indices need not be contiguous."""
    active = [window for window in program.windows if window.enabled]
    if not active:
        raise ValueError("The recipe has no enabled camera windows.")
    if any(not _valid_channel(window.camera) for window in active):
        raise ValueError("Enabled windows must use camera channels 1 through 8.")
    if any(type(window.inspection) is not int or window.inspection < 1 for window in active):
        raise ValueError("Enabled windows must have a positive inspection step.")
    _validate_components(program)
    return {
        step: sorted({window.camera for window in active if window.inspection == step})
        for step in sorted({window.inspection for window in active})
    }


def program_for_step_channel(program: ProgramSpec, inspection: int, channel: int) -> ProgramSpec:
    """Preserve indices/component membership; position dependencies belong to the engine."""
    routes = sequence_steps(program)
    if type(inspection) is not int or channel not in routes.get(inspection, []) or not _valid_channel(channel):
        raise ValueError("The selected step/channel has no enabled windows.")
    routed = copy.deepcopy(program)
    routed.components = tuple(
        component for component in routed.components
        if (component.inspection, component.camera) == (inspection, channel)
    )
    members = {index for component in routed.components for index in component.window_indices}
    routed.windows = [
        window for window in routed.windows
        if (window.inspection, window.camera) == (inspection, channel) or window.index in members
    ]
    retained = {window.index for window in routed.windows}
    if any(index not in retained for component in routed.components for index in component.window_indices):
        raise ValueError("A routed component references a window in a different step.")
    routed.camera_count = 1
    return routed


def _copy_frame(frame: CameraFrame, channel: int) -> CameraFrame:
    image = frame.image
    if (
        not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.size == 0
        or image.ndim not in {2, 3}
        or (image.ndim == 3 and image.shape[2] not in {3, 4})
    ):
        raise ValueError(f"Camera {channel} did not provide a nonempty 8-bit image.")
    if not isinstance(frame.metadata, dict):
        raise ValueError(f"Camera {channel} metadata must be a dictionary.")
    metadata = copy.deepcopy(frame.metadata)
    if "channel" in metadata and (
        type(metadata["channel"]) is not int or metadata["channel"] != channel
    ):
        raise ValueError(f"Frame metadata does not match camera channel {channel}.")
    metadata["channel"] = channel
    inputs = getattr(frame, "inputs", {})
    if not isinstance(inputs, dict):
        raise ValueError("Camera auxiliary inputs must be a dictionary.")
    snapshots = {}
    for name, value in inputs.items():
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name)
                or not isinstance(value, np.ndarray) or value.dtype != np.uint16
                or value.shape != image.shape[:2]):
            raise ValueError("Camera depth inputs must have safe names and matching uint16 HxW pixels.")
        snapshots[name] = value.copy()
    return CameraFrame(image.copy(), metadata, snapshots)


def _input_evidence(inputs):
    return {
        name: {"dtype": str(image.dtype), "shape": list(image.shape),
               "pixel_sha256": hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()}
        for name, image in inputs.items()
    }


def _device_identity(device: CameraDevice | None) -> tuple[str, str, str, str]:
    if device is None or not device.backend or not device.identifier:
        raise CameraError("A connected camera must have a stable device identity.")
    return device.backend, device.identifier, device.serial, device.physical_id


def _capture_options(channels, timeout_ms, preview, mode, max_skew_ms):
    if not channels or any(not _valid_channel(channel) for channel in channels):
        raise ValueError("Capture requires channels 1 through 8.")
    if len(set(channels)) != len(channels):
        raise ValueError("Capture channels must be distinct.")
    if type(timeout_ms) is not int or not 1 <= timeout_ms <= 60000:
        raise ValueError("timeout_ms must be an integer from 1 to 60000.")
    if type(preview) is not bool:
        raise ValueError("preview must be a boolean.")
    if mode not in ("sequential", "concurrent", "external_trigger"):
        raise ValueError("mode must be sequential, concurrent or external_trigger.")
    if preview and mode == "external_trigger":
        raise ValueError("External trigger capture cannot be a free-running preview.")
    if (isinstance(max_skew_ms, bool) or not isinstance(max_skew_ms, (int, float))
            or not math.isfinite(max_skew_ms) or max_skew_ms < 0):
        raise ValueError("max_skew_ms must be a finite, nonnegative number.")


def acquisition_settings(program: ProgramSpec) -> dict:
    """Canonical recipe workflow settings, suitable for **kwargs at capture_sequence."""
    extensions = getattr(program, "extensions", {})
    if not isinstance(extensions, dict):
        raise ValueError("Recipe extensions must be an object.")
    workflow = extensions.get("workflow", {})
    if not isinstance(workflow, dict):
        raise ValueError("Recipe workflow must be an object.")
    config = workflow.get("acquisition", {})
    if not isinstance(config, dict):
        raise ValueError("Recipe workflow acquisition must be an object.")
    settings = {"mode": config.get("mode", "sequential"),
                "timeout_ms": config.get("timeout_ms", 2000),
                "max_skew_ms": config.get("max_skew_ms", 1.0)}
    _capture_options([1], settings["timeout_ms"], False, settings["mode"], settings["max_skew_ms"])
    return settings


def _capture_bindings(managers, channels, mode):
    bindings, objects, identities, bound_devices = {}, set(), set(), []
    for channel in channels:
        manager = managers.get(channel)
        if manager is None or not manager.connected:
            raise CameraError(f"Camera channel {channel} is not connected.")
        identity = _device_identity(manager.device)
        if (id(manager) in objects or identity[:2] in identities
                or any(_same_physical_device(manager.device, device) for device in bound_devices)):
            raise CameraError("Each camera channel must use a distinct physical device.")
        objects.add(id(manager))
        identities.add(identity[:2])
        bound_devices.append(manager.device)
        if mode == "external_trigger" and not callable(getattr(manager, "external_capture", None)):
            raise CameraError(f"Camera channel {channel} does not support external trigger arming.")
        bindings[channel] = (manager, identity)
    return bindings


def _check_binding(manager, identity, channel):
    if not manager.connected or _device_identity(manager.device) != identity:
        raise CameraError(f"Camera channel {channel} changed after acquisition validation.")


def _synchronization(frames, mode, max_skew_ms):
    result = {
        "status": "unverified" if mode == "external_trigger" else "not_requested",
        "max_skew_ms": None, "limit_ms": max_skew_ms, "clock_domain": None,
        "physical_sync_verified": False,
    }
    if mode != "external_trigger" or len(frames) < 2:
        return result
    stamps, domains = [], []
    for frame in frames.values():
        domain = frame.metadata.get("clock_domain")
        ticks = frame.metadata.get("device_timestamp_ticks")
        frequency = frame.metadata.get("device_timestamp_frequency_hz")
        if (not isinstance(domain, str) or not domain or type(ticks) is not int or ticks < 0
                or isinstance(frequency, bool) or not isinstance(frequency, (int, float))
                or not math.isfinite(frequency) or frequency <= 0):
            return result
        domains.append(domain)
        stamps.append(Fraction(ticks) / Fraction(frequency))
    if len(set(domains)) != 1:
        return result
    skew = float((max(stamps) - min(stamps)) * 1000)
    result.update(max_skew_ms=skew, clock_domain=domains[0],
                  status="skew_exceeded" if skew > max_skew_ms else "within_tolerance")
    if skew > max_skew_ms:
        error = CameraError(f"External trigger device timestamp skew {skew:g} ms exceeds {max_skew_ms:g} ms.")
        error.synchronization = result
        raise error
    return result


def capture_group(
    managers: dict[int, CameraManager],
    channels: list[int],
    cancel_event,
    timeout_ms: int = 2000,
    preview: bool = False,
    mode: str = "sequential",
    max_skew_ms: float = 1.0,
    *,
    live: bool = False,
) -> dict[int, CameraFrame]:
    """Acquire a complete group, joining workers and releasing owned acquisition.

    A timeout is per camera, including external arm/barrier/read time for MVS.
    Concurrent reads do not establish synchronized exposure. External-capable
    backends provide a context manager yielding a one-shot read callable.
    """
    _checkpoint(cancel_event)
    channels = list(channels)
    _capture_options(channels, timeout_ms, preview, mode, max_skew_ms)
    if type(live) is not bool or (live and not preview):
        raise ValueError("Continuous live acquisition is only available for preview.")
    bindings = _capture_bindings(managers, channels, mode)
    capture_id = uuid.uuid4().hex
    started_at = datetime.now(timezone.utc).isoformat()
    barrier = threading.Barrier(len(channels)) if mode == "external_trigger" else None

    def acquire(channel):
        _checkpoint(cancel_event)
        manager, identity = bindings[channel]
        _check_binding(manager, identity, channel)
        try:
            if mode == "external_trigger":
                with manager.external_capture(timeout_ms=timeout_ms) as read:
                    _checkpoint(cancel_event)
                    barrier.wait(timeout=timeout_ms / 1000)
                    _checkpoint(cancel_event)
                    frame = _copy_frame(read(), channel)
            else:
                if live:
                    read = getattr(manager, "capture_live", manager.capture_preview)
                    frame = read(timeout_ms=timeout_ms)
                else:
                    frame = (manager.capture_preview(timeout_ms=timeout_ms) if preview
                             else manager.capture(timeout_ms=timeout_ms))
                frame = _copy_frame(frame, channel)
            _checkpoint(cancel_event)
            _check_binding(manager, identity, channel)
        except BaseException:
            if barrier is not None:
                barrier.abort()
            raise
        for name, value in zip(("backend", "identifier", "serial"), identity):
            supplied = frame.metadata.get(name)
            if supplied and supplied != value:
                raise CameraError(f"Camera channel {channel} returned a different device identity.")
            frame.metadata[name] = value
        frame.metadata.update(
            capture_id=capture_id, capture_order=channels.index(channel), capture_mode=mode,
            capture_started_at=started_at, preview=preview, synchronized=False,
        )
        return frame

    if mode == "sequential":
        frames = {channel: acquire(channel) for channel in channels}
    else:
        # Leaving the pool waits for every context's cleanup, even on failure.
        with ThreadPoolExecutor(max_workers=len(channels), thread_name_prefix="camera-group") as pool:
            futures = {channel: pool.submit(acquire, channel) for channel in channels}
            frames, errors = {}, []
            for channel, future in futures.items():
                try:
                    frames[channel] = future.result()
                except BaseException as exc:
                    errors.append(exc)
        if errors:
            fatal = [error for error in errors
                     if not isinstance(error, (threading.BrokenBarrierError, PreviewFramePending))]
            primary = next(iter(fatal), next(
                (error for error in errors if not isinstance(error, threading.BrokenBarrierError)),
                CameraError("External trigger arm barrier timed out or failed.")))
            for error in errors:
                if error is not primary and not isinstance(error, threading.BrokenBarrierError):
                    primary.add_note(f"Another camera failed: {error}")
                    if (isinstance(primary, CameraError) and isinstance(error, CameraError)
                            and not isinstance(error, PreviewFramePending)):
                        primary._add_cleanup_error(error)
            raise primary
    synchronization = _synchronization(frames, mode, max_skew_ms)
    for frame in frames.values():
        frame.metadata["synchronization"] = copy.deepcopy(synchronization)
    _checkpoint(cancel_event)
    return frames


def _overall(channels: dict[int, ChannelRun]) -> str:
    runs = [item.run for item in channels.values()]
    states = {run.overall for run in runs}
    if not states:
        return "EMPTY"
    if "CANCELLED" in states:
        return "CANCELLED"
    if "ERROR" in states or any(record.result == "ERROR" for run in runs for record in run.records):
        return "ERROR"
    if "EMPTY" in states:
        return "EMPTY"
    if "PREVIEW" in states or any(run.limitations for run in runs):
        return "PREVIEW"
    if states - {"OK", "NG", "SKIP"}:
        return "PREVIEW"
    return "NG" if "NG" in states else "OK" if "OK" in states else "SKIP"


def _retain_preview_reasons(run):
    if run.overall == "PREVIEW":
        run.limitations = list(dict.fromkeys([
            *run.limitations,
            *(record.message for record in run.records if record.result == "PREVIEW" and record.message),
        ]))


def run_camera_group(
    program: ProgramSpec,
    frames: dict[int, CameraFrame],
    cancel_event=None,
    operator: dict | None = None,
) -> GroupRun:
    """Run exactly one frame per required channel, retaining independent snapshots."""
    _checkpoint(cancel_event)
    program = copy.deepcopy(program)
    required = camera_channels(program)
    _validate_components(program)
    if any(not _valid_channel(channel) for channel in frames) or set(frames) != set(required):
        raise ValueError(f"Frame channels must exactly match recipe channels {required}.")
    if len({id(frame) for frame in frames.values()}) != len(frames):
        raise ValueError("One frame cannot be substituted for another camera channel.")
    snapshots = {channel: _copy_frame(frame, channel) for channel, frame in frames.items()}
    inspection = next(window.inspection for window in program.windows if window.enabled)
    modes = {frame.metadata.get("capture_mode", "sequential") for frame in snapshots.values()}
    if len(modes) != 1 or not modes <= {"sequential", "concurrent", "external_trigger"}:
        raise ValueError("Frames must belong to the same acquisition mode.")
    for frame in snapshots.values():
        if "inspection" in frame.metadata and (
            type(frame.metadata["inspection"]) is not int or frame.metadata["inspection"] != inspection
        ):
            raise ValueError("Frame evidence belongs to a different inspection step.")
    capture_ids = [frame.metadata.get("capture_id") for frame in snapshots.values()]
    if any(capture_ids) and (not all(capture_ids) or any(value != capture_ids[0] for value in capture_ids)):
        raise ValueError("Frames must belong to the same capture cycle.")
    for order, frame in enumerate(snapshots.values()):
        if "capture_order" in frame.metadata and frame.metadata["capture_order"] != order:
            raise ValueError("Frame order differs from the declared acquisition order.")
    operator = copy.deepcopy(operator or {})
    cycle_id = uuid.uuid4().hex
    results = {}
    for channel, frame in snapshots.items():
        _checkpoint(cancel_event)
        routed = program_for_channel(program, channel)
        run = run_program(routed, frame.image, cancel_event=cancel_event, inputs=frame.inputs,
                          apply_hooks=False)
        _checkpoint(cancel_event)
        if run.overall == "CANCELLED":
            raise InspectionCancelled()
        _retain_preview_reasons(run)
        run.acquisition = copy.deepcopy(frame.metadata)
        run.acquisition.update(channel=channel, cycle_id=cycle_id)
        if frame.inputs:
            run.acquisition["auxiliary_inputs"] = _input_evidence(frame.inputs)
        run.operator = copy.deepcopy(operator)
        results[channel] = ChannelRun(routed, frame.image, run, frame.inputs)
    _checkpoint(cancel_event)
    acquisition = {
        "mode": next(iter(snapshots.values())).metadata.get("capture_mode", "sequential"),
        "synchronized": False, "cycle_id": cycle_id,
        "capture_id": capture_ids[0], "channel_order": list(results),
        "frames": [copy.deepcopy(item.run.acquisition) for item in results.values()],
    }
    return GroupRun(results, _overall(results), cycle_id, acquisition)


def capture_sequence(
    managers: dict[int, CameraManager],
    program: ProgramSpec,
    cancel_event,
    timeout_ms: int = 2000,
    progress=None,
    mode: str = "sequential",
    *,
    max_skew_ms: float = 1.0,
) -> SequenceRun:
    """Capture and inspect each sorted step independently, returning no partial sequence."""
    _checkpoint(cancel_event)
    program = copy.deepcopy(program)
    routes = sequence_steps(program)
    initial = {}
    for channels in routes.values():
        _capture_options(channels, timeout_ms, False, mode, max_skew_ms)
        initial.update(_capture_bindings(managers, channels, mode))
    programs = {(step, channel): program_for_step_channel(program, step, channel)
                for step, channels in routes.items() for channel in channels}
    total = sum(window.enabled for window in program.windows)
    completed = 0
    sequence_id = uuid.uuid4().hex
    steps, seen = {}, {}
    for step, channels in routes.items():
        _checkpoint(cancel_event)
        for channel in channels:
            manager, identity = initial[channel]
            if managers.get(channel) is not manager:
                raise CameraError(f"Camera channel {channel} changed during the sequence.")
            _check_binding(manager, identity, channel)
        frames = capture_group(managers, channels, cancel_event, timeout_ms=timeout_ms,
                               mode=mode, max_skew_ms=max_skew_ms)
        cycle_id = uuid.uuid4().hex
        for channel, frame in frames.items():
            identity = initial[channel][1]
            # Frame numbers may restart after StartGrabbing; a changing device
            # timestamp disambiguates them. Repeated pixels alone are legitimate.
            token = tuple((key, frame.metadata[key]) for key in ("frame_number", "device_timestamp_ticks")
                          if frame.metadata.get(key) is not None)
            if token and token in seen.setdefault(identity, set()):
                raise CameraError(f"Camera {channel} returned a repeated frame; step {step} is not fresh.")
            if token:
                seen[identity].add(token)
            frame.metadata.update(inspection=step, sequence_id=sequence_id, cycle_id=cycle_id)
        results = {}
        for channel, frame in frames.items():
            _checkpoint(cancel_event)
            routed = programs[step, channel]
            def report(done, _total):
                if progress is not None:
                    progress(completed + done, total)
                _checkpoint(cancel_event)
            run = run_program(routed, frame.image, cancel_event=cancel_event,
                              progress=report, inputs=frame.inputs, apply_hooks=False)
            _checkpoint(cancel_event)
            if run.overall == "CANCELLED":
                raise InspectionCancelled()
            _retain_preview_reasons(run)
            run.acquisition = copy.deepcopy(frame.metadata)
            if frame.inputs:
                run.acquisition["auxiliary_inputs"] = _input_evidence(frame.inputs)
            results[channel] = ChannelRun(routed, frame.image, run, frame.inputs)
            completed += sum(window.enabled for window in routed.windows)
        acquisition = {
            "mode": mode, "synchronized": False, "cycle_id": cycle_id,
            "sequence_id": sequence_id, "inspection": step,
            "capture_id": frames[channels[0]].metadata["capture_id"], "channel_order": channels,
            "synchronization": copy.deepcopy(frames[channels[0]].metadata["synchronization"]),
            "frames": [copy.deepcopy(item.run.acquisition) for item in results.values()],
        }
        steps[step] = GroupRun(results, _overall(results), cycle_id, acquisition)
    _checkpoint(cancel_event)
    acquisition = {
        "mode": mode, "synchronized": False, "physical_sync_verified": False,
        "timeout_ms": timeout_ms, "max_skew_ms": max_skew_ms,
        "sequence_id": sequence_id, "step_order": list(routes),
        "routes": [{"inspection": step, "channels": channels} for step, channels in routes.items()],
        "steps": [copy.deepcopy(group.acquisition) for group in steps.values()],
    }
    return SequenceRun(steps, _overall({
        (step, channel): item for step, group in steps.items() for channel, item in group.channels.items()
    }), sequence_id, acquisition)


def _safe_directory(path: Path) -> Path:
    path = Path(path).absolute()
    for item in (path, *path.parents):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise ValueError(f"Export paths must not contain links or reparse points: {item}")
    return path.resolve()


def _final_result_consistent(value, measured, acquisition, *, payload=None):
    decision = acquisition.get("decision", {})
    severity = {"OK": 0, "PREVIEW": 1, "NG": 2}
    if payload is not None:
        from text_comparison import text_comparison_export_result
        try:
            comparison_result = text_comparison_export_result(payload, measured)
        except (ValueError, TypeError, KeyError, AttributeError):
            return False
        if comparison_result is not None:
            return (isinstance(decision, dict)
                    and decision.get("text_comparisons_enabled") is True
                    and decision.get("visual_result") == measured
                    and decision.get("comparison_result") == comparison_result
                    and decision.get("final_result") == value
                    and comparison_result in severity and value in severity
                    and severity[value] >= severity[comparison_result]
                    and (value == comparison_result or decision.get("script_enabled") is True))
    elif (acquisition.get("text_comparisons") or isinstance(decision, dict)
          and decision.get("text_comparisons_enabled")):
        return False
    if value == measured:
        return True
    return (isinstance(decision, dict) and decision.get("script_enabled") is True
            and decision.get("visual_result") == measured
            and decision.get("final_result") == value
            and measured in severity and value in severity
            and severity[value] >= severity[measured])


def _validate_group_export(group, *, comparisons_checked=False):
    if (not group.channels or not group.cycle_id or group.overall in {"CANCELLED", "EMPTY", "ERROR"}
            or not _final_result_consistent(
                group.overall, _overall(group.channels), group.acquisition,
                payload=None if comparisons_checked else group)):
        raise ValueError("Only a complete, consistent camera cycle can be exported.")
    if group.acquisition.get("channel_order") != list(group.channels):
        raise ValueError("The group acquisition order does not match its channel results.")
    for channel, item in group.channels.items():
        if not _valid_channel(channel) or camera_channels(item.program) != [channel]:
            raise ValueError("An exported channel must contain its own recipe windows.")
        if (item.run.acquisition.get("channel") != channel
                or item.run.acquisition.get("cycle_id") != group.cycle_id):
            raise ValueError("Channel evidence does not belong to this camera cycle.")
        if not isinstance(item.run.run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", item.run.run_id):
            raise ValueError("Channel run IDs must be safe directory names.")
        if (not isinstance(item.run.input_pixel_sha256, str)
                or not re.fullmatch(r"[0-9a-f]{64}", item.run.input_pixel_sha256)):
            raise ValueError("Each channel must retain its input pixel SHA-256.")
        checked = _copy_frame(CameraFrame(item.image, item.run.acquisition, item.inputs), channel)
        if _input_evidence(checked.inputs) != item.run.acquisition.get("auxiliary_inputs", {}):
            raise ValueError("Camera auxiliary input pixels changed after inspection.")


def export_camera_group(output_dir: Path, group: GroupRun) -> Path:
    """Publish result.json only after every channel's existing exporter succeeds."""
    _validate_group_export(group)
    output_dir = _safe_directory(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"camera_group_{uuid.uuid4().hex}"
    return _export_group_into(destination, group)


def _export_group_into(destination: Path, group: GroupRun, *, comparisons_checked=False) -> Path:
    _validate_group_export(group, comparisons_checked=comparisons_checked)
    destination = _safe_directory(destination)
    destination.mkdir(exist_ok=False)
    rows = []
    for channel, item in group.channels.items():
        channel_dir = _safe_directory(destination / f"camera_{channel}")
        image_path, report_path = export_run(channel_dir, item.program, item.run, item.image)
        auxiliary = {}
        for name, image in item.inputs.items():
            path = _safe_directory(report_path.parent) / f"input_{name}.png"
            write_image(path, image)
            auxiliary[name] = {**item.run.acquisition["auxiliary_inputs"][name],
                               "path": path.relative_to(destination).as_posix()}
        input_path = report_path.parent / "input.png"
        paths = (image_path, report_path, input_path)
        if any(not path.resolve().is_relative_to(destination) for path in paths):
            raise ValueError("Channel export escaped the camera cycle directory.")
        rows.append({
            "channel": channel, "overall": item.run.overall,
            "run_id": item.run.run_id,
            "result_json": report_path.relative_to(destination).as_posix(),
            "annotated_image": image_path.relative_to(destination).as_posix(),
            "input_image": input_path.relative_to(destination).as_posix(),
            "input_pixel_sha256": item.run.input_pixel_sha256,
            "auxiliary_inputs": auxiliary,
        })
    manifest = {
        "build_version": BUILD_VERSION, "cycle_id": group.cycle_id, "overall": group.overall,
        "acquisition": group.acquisition, "channels": rows,
    }
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)
    _safe_directory(destination)
    pending = destination / "result.pending.json"
    pending.write_text(payload, encoding="utf-8")
    result = destination / "result.json"
    pending.replace(result)
    return result


def export_camera_sequence(output_dir: Path, sequence: SequenceRun) -> Path:
    """Publish a complete step/channel manifest after every child report succeeds."""
    flattened = {(step, channel): item for step, group in sequence.steps.items()
                 for channel, item in group.channels.items()}
    if (not flattened or not sequence.cycle_id or sequence.overall in {"CANCELLED", "EMPTY", "ERROR"}
            or not _final_result_consistent(
                sequence.overall, _overall(flattened), sequence.acquisition, payload=sequence)
            or sequence.acquisition.get("sequence_id") != sequence.cycle_id
            or sequence.acquisition.get("step_order") != list(sequence.steps)
            or sequence.acquisition.get("routes") != [
                {"inspection": step, "channels": list(group.channels)} for step, group in sequence.steps.items()
            ]):
        raise ValueError("Only a complete, consistent camera sequence can be exported.")
    capture_ids = set()
    for step, group in sequence.steps.items():
        if type(step) is not int or step < 1 or not group.channels or group.overall != _overall(group.channels):
            raise ValueError("Invalid sequence step.")
        if (group.acquisition.get("inspection") != step
                or group.acquisition.get("sequence_id") != sequence.cycle_id
                or group.acquisition.get("cycle_id") != group.cycle_id):
            raise ValueError("Sequence step evidence belongs to a different sequence.")
        capture_id = group.acquisition.get("capture_id")
        if not isinstance(capture_id, str) or not capture_id or capture_id in capture_ids:
            raise ValueError("Sequence steps must have distinct capture IDs.")
        capture_ids.add(capture_id)
        for channel, item in group.channels.items():
            if sequence_steps(item.program) != {step: [channel]}:
                raise ValueError("Sequence report contains windows from another step/channel.")
            meta = item.run.acquisition
            if (meta.get("inspection") != step or meta.get("sequence_id") != sequence.cycle_id
                    or meta.get("capture_id") != capture_id):
                raise ValueError("Sequence report evidence belongs to another capture.")
        # Cross-step comparisons were checked against the complete sequence.
        _validate_group_export(group, comparisons_checked=True)
    # Validate JSON before creating any export directory.
    json.dumps(sequence.acquisition, allow_nan=False)
    output_dir = _safe_directory(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"camera_sequence_{uuid.uuid4().hex}"
    destination.mkdir(exist_ok=False)
    rows = []
    for step, group in sequence.steps.items():
        report = _export_group_into(destination / f"step_{step}", group, comparisons_checked=True)
        child = json.loads(report.read_text(encoding="utf-8"))
        channels = child["channels"]
        for channel in channels:
            for key in ("result_json", "annotated_image", "input_image"):
                path = (report.parent / channel[key]).resolve()
                if not path.is_relative_to(destination):
                    raise ValueError("Sequence export escaped its destination.")
                channel[key] = path.relative_to(destination).as_posix()
            for entry in channel.get("auxiliary_inputs", {}).values():
                path = (report.parent / entry["path"]).resolve()
                if not path.is_relative_to(destination):
                    raise ValueError("Sequence auxiliary input escaped its destination.")
                entry["path"] = path.relative_to(destination).as_posix()
        rows.append({"inspection": step, "overall": group.overall, "cycle_id": group.cycle_id,
                     "result_json": report.relative_to(destination).as_posix(), "channels": channels})
    payload = json.dumps({
        "build_version": BUILD_VERSION, "cycle_id": sequence.cycle_id, "overall": sequence.overall,
        "acquisition": sequence.acquisition, "steps": rows,
    }, ensure_ascii=False, indent=2, allow_nan=False)
    _safe_directory(destination)
    pending = destination / "result.pending.json"
    pending.write_text(payload, encoding="utf-8")
    result = destination / "result.json"
    pending.replace(result)
    return result
