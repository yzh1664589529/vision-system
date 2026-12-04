"""Synchronous session ownership with optional capture across distinct devices."""

import copy
from contextlib import contextmanager
import json
import math
from pathlib import Path
import stat
import uuid

from camera_backend import (
    CameraDevice, CameraError, CameraFrame, CameraManager, PreviewFramePending,
    _same_physical_device,
)
from camera_group import acquisition_settings, capture_group, capture_sequence, sequence_steps
from engine import InspectionCancelled


def _checkpoint(cancel):
    if cancel is not None and cancel.is_set():
        raise InspectionCancelled()


def _frames_copy(frames):
    return {
        channel: CameraFrame(frame.image.copy(), copy.deepcopy(frame.metadata),
                             {name: value.copy() for name, value in frame.inputs.items()})
        for channel, frame in frames.items()
    }


def _share_preview_frames(frames):
    """Publish immutable owned snapshots; metadata stays private to each cache."""
    cached = {}
    for channel, frame in frames.items():
        # capture_group has already detached the SDK buffers. A view of a
        # locked owner cannot accidentally be made writable by a consumer.
        frame.image.setflags(write=False)
        for name, pixels in frame.inputs.items():
            pixels.setflags(write=False)
        frames[channel] = CameraFrame(
            frame.image.view(), frame.metadata,
            {name: pixels.view() for name, pixels in frame.inputs.items()})
        cached[channel] = CameraFrame(
            frame.image.view(), copy.deepcopy(frame.metadata),
            {name: pixels.view() for name, pixels in frame.inputs.items()})
    return cached


def _identity(device):
    return device.backend, device.identifier, device.serial, device.physical_id


def _device_record(device):
    return {key: getattr(device, key) for key in ("backend", "identifier", "serial", "physical_id")}


def _valid_parameter(key, value):
    if key == "trigger_mode":
        return value in ("continuous", "software", "external")
    return (key in ("exposure_us", "gain") and type(value) in (int, float)
            and math.isfinite(value))


def _parameter_matches(key, actual, expected):
    if not _valid_parameter(key, actual) or not _valid_parameter(key, expected):
        return False
    return (actual == expected if key == "trigger_mode" else
            math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6))


def _verified_parameter(key, values, expected):
    auto = {"exposure_us": "exposure_auto", "gain": "gain_auto"}.get(key)
    return (key not in values.get("errors", {})
            and _parameter_matches(key, values.get(key), expected)
            and (auto is None or (values.get(auto) in (None, 0)
                                  and auto not in values.get("errors", {}))))


class CameraSession:
    """No Qt or cached-frame capture; authorized configuration mutators save.

    The job runner must serialize session methods, including rollback_connect
    and disconnect. Concurrent group capture uses one worker per distinct
    manager and joins them before return. Configuration changes and UI reads happen only between jobs.
    parameter_snapshots and frames are display caches; parameters() reads SDK.
    Profiles contain only explicit, successful writes verified by fresh readback.
    A new connection restores only its own profile after physical identity checks.
    """

    def __init__(self, runtime, settings_path=None, manager_factory=CameraManager):
        self.runtime = runtime
        self.settings_path = Path(settings_path) if settings_path is not None else None
        self.manager_factory = manager_factory
        self.count = 1
        self.bindings: dict[int, str] = {}
        self.managers: dict[int, CameraManager] = {}
        self.devices: dict[str, CameraDevice] = {}
        self.frames: dict[int, CameraFrame] = {}
        self.parameter_snapshots: dict[int, dict] = {}
        self.errors: dict[int, str] = {}
        self._bound_devices: dict[int, CameraDevice] = {}
        self._profiles: dict[int, dict] = {}
        self._last_opened: list[int] = []
        self._auto_connect_channels: list[int] = []
        self._connect_previous_open_channels: list[int] = []
        if self.settings_path is not None and self.settings_path.exists():
            self._load()

    @staticmethod
    def _count(value):
        if type(value) is not int or not 1 <= value <= 8:
            raise ValueError("Camera count must be an integer from 1 to 8.")
        return value

    def _channel(self, channel):
        if type(channel) is not int or not 1 <= channel <= self.count:
            raise ValueError(f"Camera channel must be an integer from 1 to {self.count}.")
        return channel

    def _channels(self, channels):
        result = list(channels)
        for channel in result:
            self._channel(channel)
        if not result or len(result) != len(set(result)):
            raise ValueError("Choose distinct camera channels.")
        return result

    def _owned(self, channel):
        manager = self.managers.get(channel)
        return manager is not None and (manager.connected or manager.cleanup_pending)

    def _profile_for(self, channel, device):
        profile = copy.deepcopy(self._profiles.get(channel, {}))
        previous = profile.get("identity")
        if previous is None or not _same_physical_device(CameraDevice(**previous), device):
            profile, previous = {"parameters": {}}, {}
        identity = _device_record(device)
        for key in ("serial", "physical_id"):
            if not identity[key]:
                identity[key] = previous.get(key, "")
        profile["identity"] = identity
        return profile

    def _load(self):
        try:
            data = json.loads(self.settings_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Camera settings must be an object.")
            version = data.get("version", 1)
            if type(version) is not int or version not in (1, 2):
                raise ValueError("Unsupported camera settings version.")
            count = self._count(data["count"])
            raw = data["bindings"]
            if not isinstance(raw, dict):
                raise ValueError("Invalid camera bindings.")
            bindings = {}
            for key, value in raw.items():
                channel = int(key)
                if str(channel) != key or not 1 <= channel <= count or not isinstance(value, str) or not value:
                    raise ValueError("Invalid camera binding.")
                bindings[channel] = value
            if len(set(bindings.values())) != len(bindings):
                raise ValueError("Camera bindings must be unique.")
            open_channels = data.get("open_channels", [])
            if (not isinstance(open_channels, list)
                    or len(set(open_channels)) != len(open_channels)
                    or any(type(channel) is not int or channel not in bindings
                           for channel in open_channels)):
                raise ValueError("Invalid open camera channels.")
            raw_profiles = data.get("profiles", {})
            if not isinstance(raw_profiles, dict):
                raise ValueError("Invalid camera profiles.")
            profiles, bound_devices = {}, {}
            for key, profile in raw_profiles.items():
                channel = int(key)
                if (str(channel) != key or channel not in bindings or not isinstance(profile, dict)
                        or set(profile) - {"identity", "parameters", "trigger_source"}):
                    raise ValueError("Invalid camera profile.")
                identity = profile["identity"]
                if (not isinstance(identity, dict) or set(identity) - {
                        "backend", "identifier", "serial", "physical_id"}
                        or not all(isinstance(value, str) for value in identity.values())
                        or identity.get("backend") != "mvs"
                        or identity.get("identifier") != bindings[channel]
                        or "serial" not in identity):
                    raise ValueError("Invalid camera profile identity.")
                device = CameraDevice(**identity)
                parameters = profile["parameters"]
                if (not isinstance(parameters, dict)
                        or any(not _valid_parameter(name, value) for name, value in parameters.items())):
                    raise ValueError("Invalid saved camera parameters.")
                if parameters.get("trigger_mode") == "external":
                    source = profile.get("trigger_source")
                    if type(source) is not int or not 0 <= source <= 0xFFFFFFFF or source == 7:
                        raise ValueError("External trigger profile needs its verified trigger source.")
                profiles[channel] = copy.deepcopy(profile)
                bound_devices[channel] = device
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid camera settings: {self.settings_path}") from exc
        self.count, self.bindings = count, bindings
        self._profiles, self._bound_devices = profiles, bound_devices
        self._auto_connect_channels = sorted(open_channels)

    @contextmanager
    def _configuration_change(self):
        names = ("bindings", "devices", "managers", "frames", "parameter_snapshots", "errors",
                 "_bound_devices", "_profiles", "_auto_connect_channels")
        previous = {name: getattr(self, name).copy() for name in names}
        count, opened = self.count, self._last_opened[:]
        try:
            yield
            self.save()
        except Exception:
            self.count, self._last_opened = count, opened
            for name, values in previous.items():
                setattr(self, name, values)
            raise

    def set_count(self, n):
        n = self._count(n)
        removed = list(range(n + 1, self.count + 1))
        if any(self._owned(channel) for channel in removed):
            raise ValueError("Disconnect removed channels and complete cleanup first.")
        with self._configuration_change():
            for channel in removed:
                for mapping in (self.bindings, self.managers, self.frames, self.parameter_snapshots,
                                self.errors, self._bound_devices, self._profiles):
                    mapping.pop(channel, None)
            self._last_opened = [channel for channel in self._last_opened if channel <= n]
            self._auto_connect_channels = [channel for channel in self._auto_connect_channels
                                           if channel <= n]
            self.count = n

    def bind(self, channel, identifier):
        self._channel(channel)
        if not isinstance(identifier, str):
            raise ValueError("Camera identifier must be a string.")
        device = self.devices.get(identifier) if identifier else None
        if identifier and device is None:
            raise ValueError("Scan and select an available camera.")
        if self._owned(channel):
            current = self.managers[channel].device
            if current is not None and device is not None and _identity(current) == _identity(device):
                return
            raise ValueError("Disconnect this channel and complete cleanup before rebinding.")
        for other, bound in self.bindings.items():
            if other == channel or not identifier:
                continue
            other_device = self._bound_devices.get(other) or self.devices.get(bound)
            if bound == identifier or (other_device is not None
                                      and _same_physical_device(device, other_device)):
                raise ValueError("A physical camera can be bound to only one channel.")
        with self._configuration_change():
            self._auto_connect_channels = [item for item in self._auto_connect_channels
                                           if item != channel]
            for mapping in (self.frames, self.parameter_snapshots, self.errors, self._bound_devices):
                mapping.pop(channel, None)
            if device is None:
                self.bindings.pop(channel, None)
                self._profiles.pop(channel, None)
            else:
                self.bindings[channel] = identifier
                self._bound_devices[channel] = device
                self._profiles[channel] = self._profile_for(channel, device)

    def save(self):
        """Atomically save binding identities, verified parameters and open channels.

        Saving never reads/writes hardware or copies display caches into profiles.
        """
        if self.settings_path is None:
            return
        path = self.settings_path.absolute()
        for item in (path, *path.parents):
            if not item.exists() and not item.is_symlink():
                continue
            info = item.lstat()
            if stat.S_ISLNK(info.st_mode) or (
                getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            ):
                raise ValueError("Camera settings must not use links or reparse points.")
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with pending.open("x", encoding="utf-8") as stream:
                json.dump({"version": 2, "count": self.count, "bindings": self.bindings,
                           "profiles": self._profiles, "open_channels": self._auto_connect_channels},
                          stream, indent=2, allow_nan=False)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)

    @property
    def auto_connect_channels(self):
        return list(self._auto_connect_channels)

    def _remember_open_channels(self):
        with self._configuration_change():
            self._auto_connect_channels = [channel for channel in sorted(self.bindings)
                                           if self._owned(channel)]

    def scan(self) -> list[CameraDevice]:
        devices = list(self.manager_factory(self.runtime).enumerate_devices("mvs"))
        mapping = {device.identifier: device for device in devices}
        if len(mapping) != len(devices) or "" in mapping:
            raise CameraError("Device enumeration returned ambiguous identifiers.")
        self.devices = mapping
        resolved = {}
        for channel, identifier in self.bindings.items():
            if self._owned(channel):
                continue
            record = self._profiles.get(channel, {}).get("identity")
            expected = CameraDevice(**record) if record is not None else self._bound_devices.get(channel)
            if expected is None:
                # Legacy files have no identity evidence beyond their exact ID.
                matches = [mapping[identifier]] if identifier in mapping else []
            else:
                matches = [device for device in devices if _same_physical_device(expected, device)]
            if len(matches) == 1:
                device = matches[0]
                profile = self._profile_for(channel, device)
                if (identifier != device.identifier or self._profiles.get(channel) != profile
                        or channel not in self._bound_devices
                        or _identity(self._bound_devices[channel]) != _identity(device)):
                    resolved[channel] = device, profile
        if resolved:
            with self._configuration_change():
                for channel, (device, profile) in resolved.items():
                    self.bindings[channel] = device.identifier
                    self._bound_devices[channel] = device
                    self._profiles[channel] = profile
                    self.frames.pop(channel, None)
                    self.parameter_snapshots.pop(channel, None)
        return devices

    def _validate_bindings(self, channels):
        identifiers, bound_devices = set(), []
        for channel in channels:
            identifier = self.bindings.get(channel)
            device = self._bound_devices.get(channel)
            if not identifier or device is None:
                raise ValueError(f"Channel {channel} needs an available, scanned camera binding.")
            if identifier not in self.devices:
                raise CameraError(
                    f"Channel {channel} camera {device.serial or identifier} is offline or unavailable; "
                    "check power, network/USB and search again.")
            if sum(_same_physical_device(device, candidate) for candidate in self.devices.values()) > 1:
                raise CameraError(
                    f"Channel {channel} camera {device.serial or identifier} has an ambiguous physical identity; "
                    "resolve duplicate device entries and search again.")
            if _identity(device) != _identity(self.devices[identifier]):
                raise ValueError(f"Channel {channel} device changed; explicitly rebind it.")
            if identifier in identifiers or any(
                    _same_physical_device(device, previous) for previous in bound_devices):
                raise ValueError("Camera channels must use distinct physical devices.")
            identifiers.add(identifier)
            bound_devices.append(device)

    def _manager(self, channel):
        self._channel(channel)
        manager = self.managers.get(channel)
        if manager is None or not manager.connected or manager.device is None:
            raise CameraError(f"Camera channel {channel} is not connected.")
        device = manager.device
        expected = self._bound_devices.get(channel)
        if (self.bindings.get(channel) != device.identifier or expected is None
                or _identity(device) != _identity(expected)):
            raise CameraError(f"Camera channel {channel} identity no longer matches its binding.")
        return manager

    def connect(self, channels, cancel=None) -> dict[int, CameraFrame]:
        channels = self._channels(channels)
        self._last_opened = []
        self._connect_previous_open_channels = self._auto_connect_channels[:]
        for channel in channels:
            self.frames.pop(channel, None)
        try:
            _checkpoint(cancel)
            self._validate_bindings(channels)
            for channel in channels:
                manager = self.managers.get(channel)
                if manager is not None and manager.cleanup_pending:
                    raise CameraError(f"Channel {channel} has pending cleanup; disconnect it first.")
                if manager is not None and manager.connected:
                    self._manager(channel)
            for channel in channels:
                _checkpoint(cancel)
                manager = self.managers.get(channel)
                if manager is None:
                    manager = self.manager_factory(self.runtime)
                    self.managers[channel] = manager
                try:
                    if not manager.connected:
                        # Register before open so a partially failed open is released.
                        self._last_opened.append(channel)
                        manager.connect(self._bound_devices[channel])
                        _checkpoint(cancel)
                        self._reconcile_opened_device(channel)
                        self._restore_parameters(channel, cancel)
                    else:
                        self.parameters(channel)
                    _checkpoint(cancel)
                except InspectionCancelled:
                    raise
                except Exception as exc:
                    device = self._bound_devices[channel]
                    exc.args = (f"Channel {channel} ({device.serial or device.identifier}): {exc}",)
                    raise
            frames = capture_group(self.managers, channels, cancel, preview=True)
            _checkpoint(cancel)
            # Preview temporarily changes trigger nodes; cache restored readback.
            for channel in channels:
                self.parameters(channel)
                _checkpoint(cancel)
            self.frames.update(_frames_copy(frames))
            self._remember_open_channels()
            return _frames_copy(frames)
        except Exception as exc:
            for channel in channels:
                self.frames.pop(channel, None)
                self.errors[channel] = str(exc) or type(exc).__name__
            try:
                self.rollback_connect()
            except Exception as cleanup:
                exc.add_note(f"Connect rollback: {cleanup}")
                exc.args = (f"{str(exc) or type(exc).__name__}; connect rollback: {cleanup}",)
                if isinstance(exc, CameraError):
                    exc.cleanup_errors.append(str(cleanup))
            raise

    def _reconcile_opened_device(self, channel):
        device = self.managers[channel].device
        expected = self._bound_devices[channel]
        record = self._profiles.get(channel, {}).get("identity")
        verified = CameraDevice(**record) if record is not None else expected
        if device is None or not _same_physical_device(verified, device):
            raise CameraError("Opened camera identity changed; explicitly rebind it.")
        if _identity(expected) == _identity(device):
            return
        for other, identifier in self.bindings.items():
            if other == channel:
                continue
            bound = self._bound_devices.get(other)
            if identifier == device.identifier or (bound and _same_physical_device(bound, device)):
                raise CameraError("Opened camera is already bound to another channel.")
        with self._configuration_change():
            self.bindings[channel] = device.identifier
            self._bound_devices[channel] = device
            self._profiles[channel] = self._profile_for(channel, device)
            self.devices.pop(expected.identifier, None)
            self.devices[device.identifier] = device

    def rollback_connect(self) -> None:
        """Undo new opens from the last connect, including late UI cancellation.

        Run through the same serialized worker, uncancellable. The channel list
        is retained until the next connect; repeated cleanup is safe to retry.
        """
        previous = self._connect_previous_open_channels[:]
        try:
            if self._last_opened:
                self.disconnect(list(self._last_opened), remember=False)
        finally:
            with self._configuration_change():
                self._auto_connect_channels = previous

    def disconnect(self, channels=None, *, remember=True) -> None:
        channels = (sorted(set(self.managers) | set(self._auto_connect_channels))
                    if channels is None else self._channels(channels))
        failures = []
        for channel in channels:
            self.frames.pop(channel, None)
            self.parameter_snapshots.pop(channel, None)
            manager = self.managers.get(channel)
            if manager is None or not (manager.connected or manager.cleanup_pending):
                continue
            stop = getattr(manager, "stop_live", None)
            if stop is not None:
                try:
                    stop()
                except Exception as exc:
                    message = f"Channel {channel}: {exc}"
                    self.errors[channel] = message
                    failures.append(message)
            try:
                manager.disconnect()
            except Exception as exc:
                message = f"Channel {channel}: {exc}"
                self.errors[channel] = message
                failures.append(message)
        if remember:
            with self._configuration_change():
                self._auto_connect_channels = [channel for channel in self._auto_connect_channels
                                               if channel not in channels]
        if failures:
            error = CameraError("; ".join(failures), operation="disconnect")
            error.cleanup_errors = failures
            raise error

    @property
    def live_active(self):
        return any(getattr(manager, "live_active", False) for manager in self.managers.values())

    def stop_live(self):
        """Restore all live devices, attempting every channel even after failure."""
        errors = []
        for channel, manager in self.managers.items():
            stop = getattr(manager, "stop_live", None)
            if stop is None:
                continue
            try:
                stop()
            except Exception as exc:
                self.errors[channel] = str(exc)
                self.frames.pop(channel, None)
                self.parameter_snapshots.pop(channel, None)
                errors.append(exc)
        if errors:
            self.frames.clear()
            error = CameraError("; ".join(str(item) for item in errors), operation="stop_live")
            for item in errors:
                if isinstance(item, CameraError):
                    error._add_cleanup_error(item)
            raise error

    def capture_live(self, channels, cancel=None, timeout_ms=2000):
        """Immutable preview snapshots; no queued playback or inspection reuse."""
        channels = self._channels(channels)
        for channel in channels:
            self.frames.pop(channel, None)
        try:
            _checkpoint(cancel)
            for channel in channels:
                self._manager(channel)
            frames = capture_group(self.managers, channels, cancel, preview=True,
                                   timeout_ms=timeout_ms, mode="concurrent", live=True)
            _checkpoint(cancel)
            self.frames.update(_share_preview_frames(frames))
            for channel in channels:
                self.errors.pop(channel, None)
            return frames
        except PreviewFramePending:
            # Only the continuous-preview no-data condition may retain streams.
            # Cancellation and every real SDK/identity/cleanup failure stop all.
            if cancel is None or not cancel.is_set():
                raise
            self.stop_live()
            _checkpoint(cancel)
        except BaseException as exc:
            try:
                self.stop_live()
            except CameraError as cleanup:
                exc.add_note(str(cleanup))
                if isinstance(exc, CameraError):
                    exc._add_cleanup_error(cleanup)
            for channel in channels:
                self.errors[channel] = str(exc) or type(exc).__name__
            raise

    def _snapshot(self, channel, values):
        device = self._manager(channel).device
        snapshot = copy.deepcopy(values)
        snapshot.update(channel=channel, identifier=device.identifier,
                        serial=device.serial, backend=device.backend, physical_id=device.physical_id)
        saved = self._profiles.get(channel, {}).get("parameters", {})
        snapshot["parameters_saved"] = bool(
            self.settings_path is not None and saved
            and not snapshot.get("readback_error")
            and all(_verified_parameter(key, snapshot, value) for key, value in saved.items()))
        self.parameter_snapshots[channel] = snapshot
        return copy.deepcopy(snapshot)

    def _restore_parameters(self, channel, cancel):
        actual = self.parameters(channel)
        _checkpoint(cancel)
        profile = self._profiles.get(channel, {})
        parameters = profile.get("parameters", {})
        if not parameters:
            return
        manager = self._manager(channel)
        identity = profile["identity"]
        if not (identity.get("serial") or identity.get("physical_id")):
            raise CameraError("Saved parameters have no verified stable physical identity; explicitly rebind it.")
        if not _same_physical_device(CameraDevice(**profile["identity"]), manager.device):
            raise CameraError("Saved parameters belong to a different physical camera; explicitly rebind it.")
        if parameters.get("trigger_mode") == "external" and (
                actual.get("trigger_source") != profile.get("trigger_source")
                or "trigger_mode" in actual.get("errors", {})):
            raise CameraError(
                "Saved external TriggerSource no longer matches; select the saved trigger source in MVS "
                "and reconnect. No input/output line is chosen automatically.")
        changes = {key: value for key, value in parameters.items()
                   if not _verified_parameter(key, actual, value)}
        if changes:
            _checkpoint(cancel)
            self._apply_parameters(channel, manager.device.identifier, changes, remember=False)
        _checkpoint(cancel)

    def parameters(self, channel) -> dict:
        self._channel(channel)
        self.parameter_snapshots.pop(channel, None)
        try:
            result = self._snapshot(channel, self._manager(channel).get_parameters())
        except Exception as exc:
            self.errors[channel] = str(exc)
            raise
        self.errors.pop(channel, None)
        return result

    def apply_parameters(self, channel, expected_identifier, **kwargs) -> dict:
        if set(kwargs) - {"exposure_us", "gain", "trigger_mode"}:
            raise ValueError("Only exposure_us, gain and trigger_mode can be applied.")
        changes = {key: value for key, value in kwargs.items() if value is not None}
        return self._apply_parameters(channel, expected_identifier, changes, remember=True)

    def _apply_parameters(self, channel, expected_identifier, changes, *, remember):
        manager = self._manager(channel)
        if expected_identifier != manager.device.identifier:
            raise ValueError("Parameter request belongs to a different camera.")
        snapshot = self.parameter_snapshots.get(channel)
        device = manager.device
        if (snapshot is None or snapshot.get("channel") != channel
                or snapshot.get("identifier") != device.identifier
                or snapshot.get("backend") != device.backend
                or snapshot.get("serial") != device.serial
                or snapshot.get("physical_id") != device.physical_id
                or snapshot.get("readback_error")):
            raise ValueError("Read this camera's parameters before applying changes.")
        self.frames.pop(channel, None)
        self.parameter_snapshots.pop(channel, None)
        try:
            if changes:
                manager.set_parameters(**changes)
            actual = self.parameters(channel)
            invalid = [key for key, value in changes.items()
                       if not _verified_parameter(key, actual, value)]
            if invalid:
                error = CameraError(f"Parameter readback unavailable or mismatched: {', '.join(invalid)}")
                error.parameters = copy.deepcopy(actual)
                raise error
            if remember and changes:
                profile = self._profile_for(channel, device)
                profile["parameters"].update({key: actual[key] for key in changes})
                if "trigger_mode" in changes:
                    profile.pop("trigger_source", None)
                    if changes["trigger_mode"] == "external":
                        source = actual.get("trigger_source")
                        if type(source) is not int or not 0 <= source <= 0xFFFFFFFF or source == 7:
                            raise CameraError("External trigger source readback is unavailable or mismatched.")
                        profile["trigger_source"] = source
                try:
                    with self._configuration_change():
                        self._profiles[channel] = profile
                except (OSError, ValueError) as exc:
                    error = CameraError(f"Camera parameters applied, but settings not saved: {exc}", operation="save")
                    error.parameters = copy.deepcopy(actual)
                    raise error from exc
            return self._snapshot(channel, actual)
        except Exception as exc:
            partial = getattr(exc, "parameters", None)
            if partial is not None:
                self._snapshot(channel, partial)
            try:
                actual = self.parameters(channel)
                if isinstance(exc, CameraError):
                    exc.parameters = copy.deepcopy(actual)
            except Exception as read_error:
                # Backend partial readback remains useful, clearly accompanied by
                # the failed fresh read and the original write error.
                if partial is not None:
                    partial = copy.deepcopy(partial)
                    partial["readback_error"] = str(read_error)
                    self._snapshot(channel, partial)
                    if isinstance(exc, CameraError):
                        exc.parameters = copy.deepcopy(self.parameter_snapshots[channel])
                exc.add_note(f"Fresh parameter readback failed: {read_error}")
                exc.args = (f"{str(exc) or type(exc).__name__}; fresh parameter readback failed: {read_error}",)
            self.errors[channel] = str(exc)
            raise

    def capture(self, channels, cancel=None, preview=False, timeout_ms=2000,
                mode="sequential") -> dict[int, CameraFrame]:
        channels = self._channels(channels)
        for channel in channels:
            self.frames.pop(channel, None)
        try:
            self.stop_live()
            _checkpoint(cancel)
            for channel in channels:
                self._manager(channel)
            frames = capture_group(self.managers, channels, cancel, preview=preview,
                                   timeout_ms=timeout_ms, mode=mode)
            _checkpoint(cancel)
            self.frames.update(_frames_copy(frames))
            for channel in channels:
                self.errors.pop(channel, None)
            return _frames_copy(frames)
        except Exception as exc:
            for channel in channels:
                self.errors[channel] = str(exc) or type(exc).__name__
            raise

    def capture_sequence(self, program, cancel=None, timeout_ms=None, progress=None,
                         mode=None, *, max_skew_ms=None):
        """Use recipe workflow defaults unless overridden; commit only complete captures."""
        self.frames.clear()
        channels = []
        try:
            self.stop_live()
            settings = acquisition_settings(program)
            settings.update({key: value for key, value in (
                ("timeout_ms", timeout_ms), ("mode", mode), ("max_skew_ms", max_skew_ms)
            ) if value is not None})
            routes = sequence_steps(program)
            channels = self._channels(sorted({channel for group in routes.values() for channel in group}))
            _checkpoint(cancel)
            for channel in channels:
                self._manager(channel)
            result = capture_sequence(self.managers, program, cancel, progress=progress, **settings)
            _checkpoint(cancel)
            latest = {}
            for group in result.steps.values():
                for channel, item in group.channels.items():
                    latest[channel] = CameraFrame(item.image.copy(), copy.deepcopy(item.run.acquisition),
                                                  {name: value.copy() for name, value in item.inputs.items()})
            self.frames.update(latest)
            for channel in channels:
                self.errors.pop(channel, None)
            return result
        except Exception as exc:
            self.frames.clear()
            for channel in channels:
                self.errors[channel] = str(exc) or type(exc).__name__
                manager = self.managers.get(channel)
                if manager is not None and not manager.connected:
                    self.parameter_snapshots.pop(channel, None)
            raise
