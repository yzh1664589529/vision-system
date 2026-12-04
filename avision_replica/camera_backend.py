"""Windows Hikrobot MVS GigE/USB3Vision backend, independent of the GUI.

ABI source: Hikrobot's MVS STD 4.0.0 (221208) C SDK headers CameraParams.h,
MvCameraControl.h, MvObsoleteInterfaces.h and PixelType.h, archived unchanged in
tests' camera-ui-2026-11-12/sdk-reference directory. Vendor distribution mirror:
https://cncu.co.za/FlatCUT-Flatbed-Cutting-Machine/MDR%20Oscillating%20Blade%20CNC%20Router/
Hikrobot%20MVS%20%28Machine%20Vision%20Software%29%20STD%204.0.0%20%28221208%29%20Installation/
Development/Includes/

Uses the legacy ABI also exported by the supplied 3.4.2 runtime. All native
functions are stdcall, with explicit Windows-width integer/pointer types.
GetOneFrameTimeout writes into OUR buffer; FreeImageBuffer must NOT be called.
Every returned image owns its pixels and survives subsequent calls/disconnect.

Run all public operations on a worker thread. capture bounds lock waiting and
the SDK's frame wait (1..60000 ms); SDK control/cleanup calls have their own
driver timeouts and cannot be preempted safely from Python. disconnect waits
for any current capture. Call it explicitly on shutdown; there is no __del__
that might call a DLL during interpreter teardown.
If cleanup fails, cleanup_pending remains True and disconnect retries only
unfinished cleanup steps. Such a handle cannot be used or replaced by connect.
cleanup_errors retains all nested SDK failures as a flat list of messages.

External group acquisition requires ClearImageBuffer BEFORE StartGrabbing so a
unique external frame cannot be discarded. Ordinary capture retains its legacy
late-clear compatibility for continuous acquisition/software triggering. No such
fallback is used by external_capture.

connect only opens exclusive access, without starting acquisition or setting
nodes. set_parameters changes volatile manual exposure/gain/trigger nodes
only when explicitly requested; it never saves a user set, changes IP, packet
size, trigger output lines, ROI, pixel format, or persistent configuration.
"""

from __future__ import annotations

import ctypes as C
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

__all__ = ["CameraError", "PreviewFramePending", "CameraDevice", "CameraFrame", "CameraManager"]

PIXEL_MONO8 = 0x01080001
PIXEL_RGB8 = 0x02180014
PIXEL_BGR8 = 0x02180015
_GIGE, _USB = 1, 4
_MAX_BUFFER_BYTES = 512 * 1024 * 1024
_ENUM_LOCK = threading.RLock()
_SDK_LOCK = threading.Lock()
_SDK_CACHE: dict[str, object] = {}
_U8P = C.POINTER(C.c_ubyte)


class CameraError(RuntimeError):
    """SDK/validation error; code is unsigned; parameters may contain readback."""

    def __init__(self, message: str, *, code: int | None = None, operation: str = ""):
        super().__init__(message)
        self.code = code
        self.operation = operation
        self.parameters: dict | None = None
        self.cleanup_errors: list[str] = []

    def _add_cleanup_error(self, error: CameraError) -> None:
        self.cleanup_errors.append(str(error))
        self.cleanup_errors.extend(error.cleanup_errors)


class PreviewFramePending(CameraError):
    """Only a live GetOneFrameTimeout no-data result; acquisition remains owned."""


@dataclass
class _PendingCleanup:
    handle: C.c_void_p
    needs_close: bool


@dataclass(frozen=True)
class CameraDevice:
    backend: str = "mvs"
    identifier: str = ""
    label: str = ""
    serial: str = ""
    model: str = ""
    ip: str = ""
    physical_id: str = ""


def _same_physical_device(expected: CameraDevice, current: CameraDevice) -> bool:
    if expected.backend != current.backend:
        return False
    if expected.serial and current.serial and expected.serial != current.serial:
        return False
    if expected.physical_id or current.physical_id:
        return bool(expected.physical_id and current.physical_id
                    and expected.physical_id == current.physical_id)
    if expected.serial and current.serial:
        return expected.serial == current.serial
    return expected.identifier == current.identifier and expected.serial == current.serial


@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    metadata: dict
    inputs: dict[str, np.ndarray] = field(default_factory=dict)


class MV_GIGE_DEVICE_INFO(C.Structure):
    _fields_ = [
        ("nIpCfgOption", C.c_uint32), ("nIpCfgCurrent", C.c_uint32),
        ("nCurrentIp", C.c_uint32), ("nCurrentSubNetMask", C.c_uint32),
        ("nDefultGateWay", C.c_uint32), ("chManufacturerName", C.c_char * 32),
        ("chModelName", C.c_char * 32), ("chDeviceVersion", C.c_char * 32),
        ("chManufacturerSpecificInfo", C.c_char * 48),
        ("chSerialNumber", C.c_char * 16), ("chUserDefinedName", C.c_char * 16),
        ("nNetExport", C.c_uint32), ("nReserved", C.c_uint32 * 4),
    ]


class MV_USB3_DEVICE_INFO(C.Structure):
    _fields_ = [
        ("CrtlInEndPoint", C.c_ubyte), ("CrtlOutEndPoint", C.c_ubyte),
        ("StreamEndPoint", C.c_ubyte), ("EventEndPoint", C.c_ubyte),
        ("idVendor", C.c_uint16), ("idProduct", C.c_uint16),
        ("nDeviceNumber", C.c_uint32),
        *[(name, C.c_char * 64) for name in (
            "chDeviceGUID", "chVendorName", "chModelName", "chFamilyName",
            "chDeviceVersion", "chManufacturerName", "chSerialNumber", "chUserDefinedName",
        )],
        ("nbcdUSB", C.c_uint32), ("nDeviceAddress", C.c_uint32),
        ("nReserved", C.c_uint32 * 2),
    ]


class _DeviceUnion(C.Union):
    _fields_ = [("stGigEInfo", MV_GIGE_DEVICE_INFO), ("stUsb3VInfo", MV_USB3_DEVICE_INFO),
                ("stCamLInfo", C.c_ubyte * 536)]


class MV_CC_DEVICE_INFO(C.Structure):
    _fields_ = [
        ("nMajorVer", C.c_uint16), ("nMinorVer", C.c_uint16),
        ("nMacAddrHigh", C.c_uint32), ("nMacAddrLow", C.c_uint32),
        ("nTLayerType", C.c_uint32), ("nReserved", C.c_uint32 * 4),
        ("SpecialInfo", _DeviceUnion),
    ]


class MV_CC_DEVICE_INFO_LIST(C.Structure):
    _fields_ = [("nDeviceNum", C.c_uint32),
                ("pDeviceInfo", C.POINTER(MV_CC_DEVICE_INFO) * 256)]


class _ChunkUnion(C.Union):
    _fields_ = [("pUnparsedChunkContent", C.c_void_p), ("nAligning", C.c_int64)]


class MV_FRAME_OUT_INFO_EX(C.Structure):
    _fields_ = [
        ("nWidth", C.c_uint16), ("nHeight", C.c_uint16), ("enPixelType", C.c_uint32),
        ("nFrameNum", C.c_uint32), ("nDevTimeStampHigh", C.c_uint32),
        ("nDevTimeStampLow", C.c_uint32), ("nReserved0", C.c_uint32),
        ("nHostTimeStamp", C.c_int64), ("nFrameLen", C.c_uint32),
        ("nSecondCount", C.c_uint32), ("nCycleCount", C.c_uint32),
        ("nCycleOffset", C.c_uint32), ("fGain", C.c_float),
        ("fExposureTime", C.c_float), ("nAverageBrightness", C.c_uint32),
        ("nRed", C.c_uint32), ("nGreen", C.c_uint32), ("nBlue", C.c_uint32),
        ("nFrameCounter", C.c_uint32), ("nTriggerIndex", C.c_uint32),
        ("nInput", C.c_uint32), ("nOutput", C.c_uint32),
        ("nOffsetX", C.c_uint16), ("nOffsetY", C.c_uint16),
        ("nChunkWidth", C.c_uint16), ("nChunkHeight", C.c_uint16),
        ("nLostPacket", C.c_uint32), ("nUnparsedChunkNum", C.c_uint32),
        ("UnparsedChunkList", _ChunkUnion), ("nReserved", C.c_uint32 * 36),
    ]


class MV_CC_PIXEL_CONVERT_PARAM(C.Structure):
    _fields_ = [
        ("nWidth", C.c_uint16), ("nHeight", C.c_uint16),
        ("enSrcPixelType", C.c_uint32), ("pSrcData", _U8P), ("nSrcDataLen", C.c_uint32),
        ("enDstPixelType", C.c_uint32), ("pDstBuffer", _U8P),
        ("nDstLen", C.c_uint32), ("nDstBufferSize", C.c_uint32),
        ("nRes", C.c_uint32 * 4),
    ]


class MVCC_INTVALUE(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in ("nCurValue", "nMax", "nMin", "nInc")]
    _fields_ += [("nReserved", C.c_uint32 * 4)]


class MVCC_FLOATVALUE(C.Structure):
    _fields_ = [(name, C.c_float) for name in ("fCurValue", "fMax", "fMin")]
    _fields_ += [("nReserved", C.c_uint32 * 4)]


class MVCC_ENUMVALUE(C.Structure):
    _fields_ = [("nCurValue", C.c_uint32), ("nSupportedNum", C.c_uint32),
                ("nSupportValue", C.c_uint32 * 64), ("nReserved", C.c_uint32 * 4)]


def _bind_sdk(sdk):
    specs = {
        "MV_CC_GetSDKVersion": [],
        "MV_CC_EnumDevices": [C.c_uint32, C.POINTER(MV_CC_DEVICE_INFO_LIST)],
        "MV_CC_CreateHandleWithoutLog": [C.POINTER(C.c_void_p), C.POINTER(MV_CC_DEVICE_INFO)],
        "MV_CC_OpenDevice": [C.c_void_p, C.c_uint32, C.c_uint16],
        **{name: [C.c_void_p] for name in (
            "MV_CC_CloseDevice", "MV_CC_DestroyHandle", "MV_CC_StartGrabbing",
            "MV_CC_StopGrabbing", "MV_CC_ClearImageBuffer",
        )},
        "MV_CC_GetOneFrameTimeout": [
            C.c_void_p, _U8P, C.c_uint32, C.POINTER(MV_FRAME_OUT_INFO_EX), C.c_uint32,
        ],
        "MV_CC_ConvertPixelType": [C.c_void_p, C.POINTER(MV_CC_PIXEL_CONVERT_PARAM)],
        "MV_CC_GetIntValue": [C.c_void_p, C.c_char_p, C.POINTER(MVCC_INTVALUE)],
        "MV_CC_GetFloatValue": [C.c_void_p, C.c_char_p, C.POINTER(MVCC_FLOATVALUE)],
        "MV_CC_GetEnumValue": [C.c_void_p, C.c_char_p, C.POINTER(MVCC_ENUMVALUE)],
        "MV_CC_SetFloatValue": [C.c_void_p, C.c_char_p, C.c_float],
        "MV_CC_SetEnumValue": [C.c_void_p, C.c_char_p, C.c_uint32],
        "MV_CC_SetCommandValue": [C.c_void_p, C.c_char_p],
    }
    for name, args in specs.items():
        try:
            func = getattr(sdk, name)
        except AttributeError as exc:
            raise CameraError(f"MVS runtime is missing {name}; install a complete compatible SDK.") from exc
        func.argtypes = args
        func.restype = C.c_uint32 if name == "MV_CC_GetSDKVersion" else C.c_int32
    return sdk


def _sdk_candidates(runtime: Path | None) -> list[Path]:
    roots = []
    if runtime is not None:
        roots.append(Path(runtime))
    if os.environ.get("AVISION_MVS_RUNTIME"):
        roots.append(Path(os.environ["AVISION_MVS_RUNTIME"]))
    if os.environ.get("MVCAM_COMMON_RUNENV"):
        roots.append(Path(os.environ["MVCAM_COMMON_RUNENV"]))
    app = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
    roots.extend((app, app / "runtime"))
    for key in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(key):
            roots.append(Path(os.environ[key]) / "MVS")
    arch = "Win64_x64" if C.sizeof(C.c_void_p) == 8 else "Win32_i86"
    paths = []
    for root in roots:
        if root.name.lower() == "mvcameracontrol.dll":
            paths.append(root)
        else:
            for folder in (root, root / arch, root / "Runtime" / arch,
                           root / "Development" / "Bin" / arch):
                paths.append(folder / "MvCameraControl.dll")
    return list(dict.fromkeys(path.resolve() for path in paths))


def _load_sdk(runtime: Path | None):
    if os.name != "nt":
        raise CameraError("Hikrobot MVS backend requires Windows.")
    failures = []
    for path in _sdk_candidates(runtime):
        if not path.is_file():
            continue
        with _SDK_LOCK:
            key = str(path).casefold()
            if key in _SDK_CACHE:
                return _SDK_CACHE[key]
            directory = None
            try:
                directory = os.add_dll_directory(str(path.parent))
                sdk = C.WinDLL(str(path))
                _bind_sdk(sdk)
                # Legacy 3.4.2 uses LoadLibrary for these at enumeration/conversion
                # time, which ignores AddDllDirectory. Absolute preloads work
                # without changing PATH, CWD or system DLL search policy.
                dependencies = []
                for name in ("MVGigEVisionSDK.dll", "MvUsb3vTL.dll", "MvISPControl.dll",
                             "FormatConversion.dll", "MediaProcess.dll"):
                    dependency = path.parent / name
                    if dependency.is_file():
                        dependencies.append(C.WinDLL(str(dependency)))
            except (OSError, CameraError) as exc:
                if directory is not None:
                    directory.close()
                failures.append(f"{path}: {exc}")
                continue
            # Transports can be loaded lazily after enumeration. Keep the DLL
            # search directory and SDK alive for the entire process, not a call.
            sdk._avision_directory = directory
            sdk._avision_dependencies = dependencies
            _SDK_CACHE[key] = sdk
            return sdk
    detail = "; ".join(failures) if failures else "MvCameraControl.dll was not found."
    raise CameraError(
        f"Cannot load Hikrobot MVS ({C.sizeof(C.c_void_p) * 8}-bit process). "
        "Supply runtime=Path(...) or AVISION_MVS_RUNTIME pointing to the matching "
        f"runtime and its dependencies, or install Hikrobot MVS. {detail}"
    )


_ERROR_HINTS = {
    0x80000000: "invalid handle or device disconnected",
    0x80000001: "operation not supported",
    0x80000003: "invalid SDK call order",
    0x80000004: "invalid parameter",
    0x80000002: "buffer overflow",
    0x80000006: "SDK resource allocation failed; check transport DLLs, driver installation and dependencies",
    0x80000007: "no frame before timeout; check trigger source, exposure and camera link",
    0x8000000A: "insufficient buffer",
    0x80000102: "value is outside the camera range",
    0x80000106: "node unavailable or not writable in the current camera state",
    0x80000107: "camera communication timed out",
    0x80000203: "camera access denied; close other camera software",
    0x80000206: "network error; check NIC and camera subnet",
}


def _check(result: int, operation: str):
    code = int(result) & 0xFFFFFFFF
    if code:
        hint = _ERROR_HINTS.get(code, "see Hikrobot MVS error definitions")
        raise CameraError(f"{operation} failed (0x{code:08X}): {hint}.", code=code, operation=operation)


def _text(raw) -> str:
    data = bytes(raw).split(b"\0", 1)[0]
    for encoding in ("utf-8", "gb18030"):
        try:
            return data.decode(encoding).strip()
        except UnicodeDecodeError:
            pass
    return data.decode("ascii", errors="replace").strip()


def _device_info(info: MV_CC_DEVICE_INFO) -> CameraDevice | None:
    if info.nTLayerType == _GIGE:
        sub = info.SpecialInfo.stGigEInfo
        transport = "GigE"
        ip = ".".join(str((sub.nCurrentIp >> shift) & 255) for shift in (24, 16, 8, 0))
        fallback = f"mac:{info.nMacAddrHigh:08x}{info.nMacAddrLow:08x}"
        if not info.nMacAddrHigh and not info.nMacAddrLow:
            fallback = ""
    elif info.nTLayerType == _USB:
        sub = info.SpecialInfo.stUsb3VInfo
        transport, ip = "USB3", ""
        guid = _text(sub.chDeviceGUID)
        fallback = f"guid:{guid}" if guid else ""
    else:
        # Do not expose virtual cameras or reinterpret a GenTL/CameraLink union.
        return None
    serial, model, name = _text(sub.chSerialNumber), _text(sub.chModelName), _text(sub.chUserDefinedName)
    identity = f"serial:{serial}" if serial else fallback
    if not identity:
        return None
    identifier = f"mvs:{transport.lower()}:{identity}"
    label = f"{name or model or 'Hikrobot'} | {transport} | {serial or fallback}"
    if ip:
        label += f" | {ip}"
    return CameraDevice("mvs", identifier, label, serial, model, ip, fallback)


class CameraManager:
    def __init__(self, runtime: Path | None = None):
        self.runtime = Path(runtime) if runtime is not None else None
        self._sdk = None
        self._handle: C.c_void_p | None = None
        self._device: CameraDevice | None = None
        self._pending_cleanup: _PendingCleanup | None = None
        self._lock = threading.RLock()
        self._external_active = False
        self._live_state = None

    @property
    def live_active(self) -> bool:
        return self._live_state is not None

    @property
    def connected(self) -> bool:
        return self._handle is not None and not self.cleanup_pending

    @property
    def device(self) -> CameraDevice | None:
        return self._device if self.connected else None

    @property
    def cleanup_pending(self) -> bool:
        """True means disconnect must be retried before any connection is used."""
        return self._pending_cleanup is not None

    def _ensure_sdk(self):
        if self._sdk is None:
            self._sdk = _bind_sdk(_load_sdk(self.runtime))
        return self._sdk

    def _require_cleanup_complete(self):
        if self.cleanup_pending:
            raise CameraError("Camera cleanup is pending; retry disconnect() before using or reconnecting.")

    def _require_connected(self):
        self._require_cleanup_complete()
        if self._handle is None:
            raise CameraError("No camera is connected.")

    def _call(self, name: str, *args):
        _check(getattr(self._sdk, name)(*args), name)

    def _enumerate(self):
        sdk = self._ensure_sdk()
        listing = MV_CC_DEVICE_INFO_LIST()
        result = []
        # Native enumeration owns and may replace the pointed-to structures.
        with _ENUM_LOCK:
            _check(sdk.MV_CC_EnumDevices(_GIGE | _USB, C.byref(listing)), "MV_CC_EnumDevices")
            if listing.nDeviceNum > 256:
                raise CameraError("MVS returned an invalid device count.")
            for index in range(listing.nDeviceNum):
                pointer = listing.pDeviceInfo[index]
                if not pointer:
                    raise CameraError("MVS returned a null device description.")
                info = MV_CC_DEVICE_INFO.from_buffer_copy(pointer.contents)
                device = _device_info(info)
                if device is not None:
                    result.append((device, info))
        by_identifier = {}
        for device, info in result:
            by_identifier.setdefault(device.identifier, []).append((device, info))
        normalized = []
        for entries in by_identifier.values():
            if len(entries) == 1:
                normalized.extend(entries)
                continue
            physical_ids = [device.physical_id for device, _ in entries]
            if (any(not physical_id for physical_id in physical_ids)
                    or len(set(physical_ids)) != len(physical_ids)):
                raise CameraError(
                    "MVS returned duplicate camera identifiers without unique stable hardware IDs.")
            normalized.extend(
                (replace(device, identifier=f"{device.identifier}|{device.physical_id}"), info)
                for device, info in entries
            )
        return sorted(normalized, key=lambda item: item[0].identifier)

    def enumerate_devices(self, backend: str = "mvs") -> list[CameraDevice]:
        if not isinstance(backend, str) or backend.lower() != "mvs":
            raise CameraError(f"Unsupported camera backend: {backend}. Choose mvs.")
        with self._lock:
            return [device for device, _ in self._enumerate()]

    def connect(self, device: CameraDevice) -> None:
        if not isinstance(device, CameraDevice) or device.backend != "mvs" or not device.identifier:
            raise CameraError("Select a device returned by enumerate_devices('mvs').")
        with self._lock:
            self._require_cleanup_complete()
            if self.connected:
                if _same_physical_device(device, self._device):
                    return
                raise CameraError("Disconnect the current camera before selecting another.")
            matches = [(dev, info) for dev, info in self._enumerate()
                       if _same_physical_device(device, dev)]
            name = device.serial or device.identifier
            if not matches:
                raise CameraError(
                    f"Camera {name} is missing, offline or its identity changed; "
                    "check power, network/USB and enumerate again. Explicitly rebind a replacement camera.")
            if len(matches) != 1:
                raise CameraError(
                    f"Camera {name} has an ambiguous physical identity; check duplicate devices and enumerate again.")
            current, info = matches[0]
            if device.serial and current.serial and current.serial != device.serial:
                raise CameraError("Selected camera serial no longer matches.")
            handle = C.c_void_p()
            self._call("MV_CC_CreateHandleWithoutLog", C.byref(handle), C.byref(info))
            if not handle.value:
                raise CameraError("MVS created a null camera handle.")
            try:
                self._call("MV_CC_OpenDevice", handle, 1, 0)
            except BaseException as exc:
                if isinstance(exc, CameraError):
                    exc.args = (f"Camera {name}: {exc}",)
                self._pending_cleanup = _PendingCleanup(handle, needs_close=False)
                try:
                    self.disconnect()
                except CameraError as cleanup:
                    if isinstance(exc, CameraError):
                        exc._add_cleanup_error(cleanup)
                    else:
                        exc.add_note("\n".join([str(cleanup), *cleanup.cleanup_errors]))
                raise
            self._handle, self._device = handle, current

    def disconnect(self) -> None:
        """Release access; failed destroy retains the handle for a later retry."""
        with self._lock:
            if self._live_state is not None:
                self.stop_live()
            if self._handle is not None:
                self._pending_cleanup = _PendingCleanup(self._handle, needs_close=True)
                self._handle, self._device = None, None
            pending = self._pending_cleanup
            if pending is None:
                return
            errors = []
            if pending.needs_close:
                try:
                    self._call("MV_CC_CloseDevice", pending.handle)
                except CameraError as exc:
                    errors.append(exc)
                else:
                    pending.needs_close = False
            try:
                self._call("MV_CC_DestroyHandle", pending.handle)
            except CameraError as exc:
                errors.append(exc)
            else:
                # Successful destruction ends ownership even if CloseDevice
                # reported an error. Never retry operations on a freed handle.
                self._pending_cleanup = None
            if errors:
                for error in errors[1:]:
                    errors[0]._add_cleanup_error(error)
                raise errors[0]

    def _read(self, node: str, kind):
        item = kind()
        name = {MVCC_INTVALUE: "MV_CC_GetIntValue", MVCC_FLOATVALUE: "MV_CC_GetFloatValue",
                MVCC_ENUMVALUE: "MV_CC_GetEnumValue"}[kind]
        _check(getattr(self._sdk, name)(self._handle, node.encode("ascii"), C.byref(item)),
               f"{name}({node})")
        return item

    def _trigger(self) -> tuple[str, int | None]:
        mode = self._read("TriggerMode", MVCC_ENUMVALUE).nCurValue
        if mode == 0:
            return "continuous", None
        if mode != 1:
            raise CameraError(f"Unsupported TriggerMode value: {mode}.")
        source = self._read("TriggerSource", MVCC_ENUMVALUE).nCurValue
        return ("software" if source == 7 else "external"), source

    def stop_live(self) -> None:
        """Stop preview acquisition and restore original volatile mode nodes."""
        with self._lock:
            state, self._live_state = self._live_state, None
            if state is None:
                return
            errors = []
            if state["started"]:
                try:
                    self._call("MV_CC_StopGrabbing", self._handle)
                except CameraError as exc:
                    errors.append(exc)
            # After a failed stop, node writes are unsafe. Release the handle.
            if not errors:
                for node, original in reversed(state["restore"]):
                    try:
                        _check(self._sdk.MV_CC_SetEnumValue(
                            self._handle, node.encode("ascii"), original),
                            f"MV_CC_SetEnumValue({node})")
                    except CameraError as exc:
                        errors.append(exc)
                for node, original in state["restore"]:
                    try:
                        if self._read(node, MVCC_ENUMVALUE).nCurValue != original:
                            raise CameraError(f"Live preview restore readback failed: {node}={original}.")
                    except CameraError as exc:
                        errors.append(exc)
            if errors:
                try:
                    self.disconnect()
                except CameraError as exc:
                    errors.append(exc)
                for error in errors[1:]:
                    errors[0]._add_cleanup_error(error)
                raise errors[0]

    def capture_live(self, timeout_ms: int = 2000) -> CameraFrame:
        """Read a fresh preview while retaining one acquisition and raw buffer.

        Only preview drops buffered frames. Normal capture, parameter access and
        disconnect stop this stream and restore modes before doing their work.
        Calls remain serialized by the session; each returned image owns pixels.
        """
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= 60000:
            raise CameraError("timeout_ms must be an integer from 1 to 60000.")
        deadline = time.monotonic() + timeout_ms / 1000
        if not self._lock.acquire(timeout=timeout_ms / 1000):
            raise CameraError("Camera is busy; live preview timed out waiting for access.")
        start_uncertain = False

        def remaining():
            value = int((deadline - time.monotonic()) * 1000)
            if value < 1:
                raise CameraError("Live preview deadline elapsed before the frame wait.")
            return value

        try:
            self._require_connected()
            if self._external_active:
                raise CameraError("An external trigger acquisition is already armed.")
            remaining()
            if self._live_state is None:
                trigger = int(self._read("TriggerMode", MVCC_ENUMVALUE).nCurValue)
                acquisition = int(self._read("AcquisitionMode", MVCC_ENUMVALUE).nCurValue)
                if trigger not in (0, 1) or acquisition not in (0, 1, 2):
                    raise CameraError("Unsupported trigger/acquisition mode for live preview.")
                payload = int(self._read("PayloadSize", MVCC_INTVALUE).nCurValue)
                if not 0 < payload <= _MAX_BUFFER_BYTES:
                    raise CameraError(f"Invalid or excessive camera payload size: {payload}.")
                state = {"trigger": trigger, "acquisition": acquisition, "restore": [],
                         "started": False, "raw": (C.c_ubyte * payload)()}
                self._live_state = state
                for node, original, temporary in (
                    ("TriggerMode", trigger, 0), ("AcquisitionMode", acquisition, 2),
                ):
                    if original != temporary:
                        remaining()
                        state["restore"].append((node, original))
                        _check(self._sdk.MV_CC_SetEnumValue(
                            self._handle, node.encode("ascii"), temporary),
                            f"MV_CC_SetEnumValue({node})")
                for node, expected in (("TriggerMode", 0), ("AcquisitionMode", 2)):
                    if self._read(node, MVCC_ENUMVALUE).nCurValue != expected:
                        raise CameraError(f"Live preview mode readback failed: {node}.")
                remaining()
                start_uncertain = state["started"] = True
                self._call("MV_CC_StartGrabbing", self._handle)
                start_uncertain = False
            state = self._live_state
            # Clear after start for legacy MVS compatibility. This is only a
            # free-running preview, never an external/one-shot inspection read.
            self._call("MV_CC_ClearImageBuffer", self._handle)
            raw = state["raw"]
            info = MV_FRAME_OUT_INFO_EX()
            self._call("MV_CC_GetOneFrameTimeout", self._handle, raw, len(raw),
                       C.byref(info), remaining())
            image = self._decode(raw, info)
            device = self._device
            return CameraFrame(image, {
                "backend": device.backend, "identifier": device.identifier,
                "serial": device.serial, "model": device.model,
                "frame_number": int(info.nFrameNum),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "device_timestamp_ticks": (int(info.nDevTimeStampHigh) << 32) | info.nDevTimeStampLow,
                "host_timestamp": int(info.nHostTimeStamp),
                "pixel_format": int(info.enPixelType), "trigger_mode": "continuous",
                "buffer_clear_timing": "after_start", "preview": True,
                "original_trigger_mode": state["trigger"],
                "original_acquisition_mode": state["acquisition"],
            })
        except BaseException as primary:
            if (isinstance(primary, CameraError) and primary.code == 0x80000007
                    and primary.operation == "MV_CC_GetOneFrameTimeout"
                    and self._live_state is not None and not start_uncertain):
                # MV_E_NODATA is not a transport failure. The UI bounds retries;
                # normal inspection capture retains its strict failure path.
                raise PreviewFramePending(str(primary), code=primary.code,
                                          operation=primary.operation) from primary
            try:
                self.stop_live()
                if start_uncertain:
                    self.disconnect()
            except CameraError as cleanup:
                if isinstance(primary, CameraError):
                    primary._add_cleanup_error(cleanup)
                else:
                    primary.add_note("\n".join([str(cleanup), *cleanup.cleanup_errors]))
            raise
        finally:
            self._lock.release()

    def capture_preview(self, timeout_ms: int = 2000) -> CameraFrame:
        """Capture free-running preview, restoring volatile modes before return.

        Only TriggerMode and AcquisitionMode may be written. Metadata marks
        preview=True and records their original raw enums as
        original_trigger_mode and original_acquisition_mode. Lock waiting and
        setup consume the frame-wait budget; SDK control/cleanup calls retain
        their own driver timeouts, as with capture().
        """
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or not 1 <= timeout_ms <= 60000:
            raise CameraError("timeout_ms must be an integer from 1 to 60000.")
        deadline = time.monotonic() + timeout_ms / 1000
        if not self._lock.acquire(timeout=timeout_ms / 1000):
            raise CameraError("Camera is busy; preview timed out waiting for access.")
        try:
            if self._live_state is not None:
                self.stop_live()
            self._require_connected()
            if self._external_active:
                raise CameraError("An external trigger acquisition is already armed.")
            if time.monotonic() >= deadline:
                raise CameraError("Preview deadline elapsed before reading camera modes.")
            trigger = self._read("TriggerMode", MVCC_ENUMVALUE).nCurValue
            acquisition = self._read("AcquisitionMode", MVCC_ENUMVALUE).nCurValue
            restore = []
            primary = None
            try:
                # Disable triggering first; restore it last, after acquisition.
                for node, original, temporary in (
                    ("TriggerMode", trigger, 0), ("AcquisitionMode", acquisition, 2),
                ):
                    if original == temporary:
                        continue
                    if time.monotonic() >= deadline:
                        raise CameraError("Preview deadline elapsed before changing camera modes.")
                    # Even a failed write may have reached the device.
                    restore.append((node, original))
                    _check(self._sdk.MV_CC_SetEnumValue(self._handle, node.encode("ascii"), temporary),
                           f"MV_CC_SetEnumValue({node})")
                remaining = int((deadline - time.monotonic()) * 1000)
                if remaining < 1:
                    raise CameraError("Preview deadline elapsed before capture.")
                frame = self.capture(remaining)
            except BaseException as exc:
                primary = exc
                raise
            finally:
                errors = []
                for node, original in reversed(restore):
                    try:
                        if self._handle is None:
                            # capture already releases an unsafe handle on stop
                            # failure. Never restore through that freed handle.
                            raise CameraError(
                                f"Cannot restore {node}={original}: camera was released during capture.",
                                operation=f"MV_CC_SetEnumValue({node})",
                            )
                        _check(self._sdk.MV_CC_SetEnumValue(self._handle, node.encode("ascii"), original),
                               f"MV_CC_SetEnumValue({node})")
                    except CameraError as cleanup:
                        errors.append(cleanup)
                if errors:
                    if self._handle is not None:
                        try:
                            self.disconnect()
                        except CameraError as closing:
                            errors.append(closing)
                    if primary is None:
                        failure = CameraError(
                            "Preview cleanup failed; could not restore original camera settings.",
                            code=errors[0].code, operation=errors[0].operation,
                        )
                        for error in errors:
                            failure._add_cleanup_error(error)
                        raise failure
                    for error in errors:
                        if isinstance(primary, CameraError):
                            primary._add_cleanup_error(error)
                        else:
                            primary.add_note("\n".join([str(error), *error.cleanup_errors]))
            return CameraFrame(frame.image, {
                **frame.metadata, "preview": True,
                "original_trigger_mode": trigger,
                "original_acquisition_mode": acquisition,
            })
        finally:
            self._lock.release()

    def capture(self, timeout_ms: int = 2000) -> CameraFrame:
        """Acquire one fresh frame. timeout_ms bounds the SDK frame wait."""
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or not 1 <= timeout_ms <= 60000:
            raise CameraError("timeout_ms must be an integer from 1 to 60000.")
        deadline = time.monotonic() + timeout_ms / 1000
        if not self._lock.acquire(timeout=timeout_ms / 1000):
            raise CameraError("Camera is busy; capture timed out waiting for access.")
        try:
            if self._live_state is not None:
                self.stop_live()
            self._require_connected()
            if self._external_active:
                raise CameraError("An external trigger acquisition is already armed.")
            payload = self._read("PayloadSize", MVCC_INTVALUE).nCurValue
            if not 0 < payload <= _MAX_BUFFER_BYTES:
                raise CameraError(f"Invalid or excessive camera payload size: {payload}.")
            mode, _ = self._trigger()
            raw = (C.c_ubyte * payload)()
            info = MV_FRAME_OUT_INFO_EX()
            late_clear = False
            try:
                self._call("MV_CC_ClearImageBuffer", self._handle)
            except CameraError as exc:
                if exc.code != 0x80000003:
                    raise
                # Field SDK 3.4.2 requires acquisition before clearing. A
                # free-running SingleFrame could lose its only frame then.
                acquisition = self._read("AcquisitionMode", MVCC_ENUMVALUE).nCurValue
                if acquisition != 2 and mode != "software":
                    raise CameraError(
                        f"{exc} This MVS runtime requires clearing after acquisition starts. "
                        "Use continuous AcquisitionMode or software triggering in MVS "
                        "before capturing; camera settings were not changed.",
                        code=exc.code, operation="MV_CC_ClearImageBuffer",
                    ) from exc
                late_clear = True
            self._call("MV_CC_StartGrabbing", self._handle)
            primary = None
            try:
                if late_clear:
                    self._call("MV_CC_ClearImageBuffer", self._handle)
                if mode == "software":
                    self._call("MV_CC_SetCommandValue", self._handle, b"TriggerSoftware")
                remaining = int((deadline - time.monotonic()) * 1000)
                if remaining < 1:
                    raise CameraError("Capture deadline elapsed before the frame wait.")
                self._call("MV_CC_GetOneFrameTimeout", self._handle, raw, payload, C.byref(info), remaining)
                image = self._decode(raw, info)
                device = self._device
                frame = CameraFrame(image, {
                    "backend": device.backend, "identifier": device.identifier,
                    "serial": device.serial, "model": device.model,
                    "frame_number": int(info.nFrameNum),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "device_timestamp_ticks": (int(info.nDevTimeStampHigh) << 32) | info.nDevTimeStampLow,
                    "host_timestamp": int(info.nHostTimeStamp),
                    "pixel_format": int(info.enPixelType), "trigger_mode": mode,
                    "buffer_clear_timing": "after_start" if late_clear else "before_start",
                })
            except BaseException as exc:
                primary = exc
                raise
            finally:
                try:
                    self._call("MV_CC_StopGrabbing", self._handle)
                except CameraError as cleanup:
                    # Failed stop leaves acquisition state unknown. Close/destroy
                    # rather than issuing another stop on the same acquisition.
                    try:
                        self.disconnect()
                    except CameraError as closing:
                        cleanup._add_cleanup_error(closing)
                    if primary is None:
                        raise
                    if isinstance(primary, CameraError):
                        primary._add_cleanup_error(cleanup)
                    else:
                        primary.add_note("\n".join([str(cleanup), *cleanup.cleanup_errors]))
            return frame
        finally:
            self._lock.release()

    @contextmanager
    def external_capture(self, timeout_ms: int = 2000):
        """Arm the configured physical input and yield a one-shot read callable.

        Enter, read and exit on the same worker thread. The context owns the
        acquisition and temporary nodes, not the caller's existing connection.
        It keeps the device lock across the group arm barrier. No software pulse,
        exposure/gain write, persistent configuration or clock assumption occurs.
        Runtimes that cannot clear before arming fail without a late-clear fallback.
        """
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= 60000:
            raise CameraError("timeout_ms must be an integer from 1 to 60000.")
        deadline = time.monotonic() + timeout_ms / 1000
        if not self._lock.acquire(timeout=timeout_ms / 1000):
            raise CameraError("Camera is busy; external arm timed out waiting for access.")
        restore, started, primary = [], False, None
        active = False

        def remaining():
            value = int((deadline - time.monotonic()) * 1000)
            if value < 1:
                raise CameraError("External trigger capture deadline elapsed.")
            return value

        try:
            if self._live_state is not None:
                self.stop_live()
            self._require_connected()
            if self._external_active:
                raise CameraError("An external trigger acquisition is already armed.")
            remaining()
            source_info = self._read("TriggerSource", MVCC_ENUMVALUE)
            source = int(source_info.nCurValue)
            if source not in (0, 1, 2, 3):
                raise CameraError("Select a physical Line0..Line3 TriggerSource in MVS before external capture.")
            if source_info.nSupportedNum > 64:
                raise CameraError("Camera returned an invalid TriggerSource enumeration.")
            if source_info.nSupportedNum and source not in source_info.nSupportValue[:source_info.nSupportedNum]:
                raise CameraError("The configured physical TriggerSource is not supported.")
            trigger = int(self._read("TriggerMode", MVCC_ENUMVALUE).nCurValue)
            acquisition = int(self._read("AcquisitionMode", MVCC_ENUMVALUE).nCurValue)
            if trigger not in (0, 1):
                raise CameraError("Unsupported TriggerMode for external capture.")
            payload = int(self._read("PayloadSize", MVCC_INTVALUE).nCurValue)
            if not 0 < payload <= _MAX_BUFFER_BYTES:
                raise CameraError(f"Invalid or excessive camera payload size: {payload}.")
            raw = (C.c_ubyte * payload)()
            self._external_active = active = True
            for node, original, temporary in (
                ("TriggerMode", trigger, 0),
                ("TriggerSource", source, source),
                ("AcquisitionMode", acquisition, 2),
                ("TriggerMode", 0, 1),
            ):
                if node == "AcquisitionMode" and original == temporary:
                    continue
                remaining()
                # A failed native write may still have reached the camera.
                restore.append((node, original))
                _check(self._sdk.MV_CC_SetEnumValue(self._handle, node.encode("ascii"), temporary),
                       f"MV_CC_SetEnumValue({node})")
            for node, expected in (("TriggerMode", 1), ("TriggerSource", source), ("AcquisitionMode", 2)):
                remaining()
                if self._read(node, MVCC_ENUMVALUE).nCurValue != expected:
                    raise CameraError(f"External trigger {node} readback did not match the requested value.")
            remaining()
            self._call("MV_CC_ClearImageBuffer", self._handle)
            remaining()
            started = True
            self._call("MV_CC_StartGrabbing", self._handle)
            owner, consumed = threading.get_ident(), False

            def read():
                nonlocal consumed
                if (not active or not self._external_active or threading.get_ident() != owner
                        or consumed):
                    raise CameraError("External frame reader is one-shot and belongs to its arm context.")
                consumed = True
                self._require_connected()
                info = MV_FRAME_OUT_INFO_EX()
                self._call("MV_CC_GetOneFrameTimeout", self._handle, raw, payload,
                           C.byref(info), remaining())
                image = self._decode(raw, info)
                remaining()
                device = self._device
                return CameraFrame(image, {
                    "backend": device.backend, "identifier": device.identifier,
                    "serial": device.serial, "model": device.model,
                    "frame_number": int(info.nFrameNum), "frame_id": int(info.nFrameNum),
                    "device_timestamp_ticks": (int(info.nDevTimeStampHigh) << 32) | info.nDevTimeStampLow,
                    "host_timestamp": int(info.nHostTimeStamp),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "pixel_format": int(info.enPixelType), "trigger_mode": "external",
                    "trigger_source": source, "trigger_index": int(info.nTriggerIndex),
                    "frame_counter": int(info.nFrameCounter), "buffer_clear_timing": "before_start",
                    "original_trigger_mode": trigger, "original_acquisition_mode": acquisition,
                    "physical_sync_verified": False,
                })

            yield read
        except BaseException as exc:
            primary = exc
            raise
        finally:
            errors = []
            if started and self._handle is not None:
                try:
                    self._call("MV_CC_StopGrabbing", self._handle)
                except CameraError as exc:
                    errors.append(exc)
                    try:
                        self.disconnect()
                    except CameraError as closing:
                        errors.append(closing)
            for node, original in reversed(restore):
                try:
                    if self._handle is None:
                        raise CameraError(f"Cannot restore {node}: external acquisition released the camera.")
                    _check(self._sdk.MV_CC_SetEnumValue(self._handle, node.encode("ascii"), original),
                           f"MV_CC_SetEnumValue({node})")
                except CameraError as exc:
                    errors.append(exc)
            if self._handle is not None and restore:
                originals = {}
                for node, original in restore:
                    originals.setdefault(node, original)
                for node, original in originals.items():
                    try:
                        if self._read(node, MVCC_ENUMVALUE).nCurValue != original:
                            raise CameraError(f"External trigger restore readback differs for {node}.")
                    except CameraError as exc:
                        errors.append(exc)
            if errors and self._handle is not None:
                try:
                    self.disconnect()
                except CameraError as closing:
                    errors.append(closing)
            if active:
                self._external_active = active = False
            self._lock.release()
            if errors:
                if primary is None:
                    primary = CameraError("External trigger cleanup failed; capture is not complete.")
                    for error in errors:
                        primary._add_cleanup_error(error)
                    raise primary
                for error in errors:
                    if isinstance(primary, CameraError):
                        primary._add_cleanup_error(error)
                    else:
                        primary.add_note("\n".join([str(error), *error.cleanup_errors]))

    def _decode(self, raw, info: MV_FRAME_OUT_INFO_EX) -> np.ndarray:
        width, height, length = int(info.nWidth), int(info.nHeight), int(info.nFrameLen)
        total = width * height * 3
        if not width or not height or total > _MAX_BUFFER_BYTES:
            raise CameraError(f"Invalid or excessive frame dimensions: {width}x{height}.")
        if not 0 < length <= len(raw) or info.nLostPacket:
            raise CameraError("Camera returned an incomplete frame or invalid frame length.")
        pixel = int(info.enPixelType)
        packed_size = width * height * (1 if pixel == PIXEL_MONO8 else 3)
        if pixel in (PIXEL_MONO8, PIXEL_RGB8, PIXEL_BGR8):
            if length < packed_size:
                raise CameraError("Camera frame is shorter than its pixel dimensions.")
            view = np.ctypeslib.as_array(raw)[:packed_size]
            if pixel == PIXEL_MONO8:
                return np.repeat(view.reshape(height, width, 1), 3, axis=2)
            view = view.reshape(height, width, 3)
            return (view[:, :, ::-1] if pixel == PIXEL_RGB8 else view).copy()
        # Bayer, packed Mono10/12, YUV etc. use the vendor's pixel definitions,
        # packing and demosaic implementation. Unsupported formats raise errors.
        converted = (C.c_ubyte * total)()
        param = MV_CC_PIXEL_CONVERT_PARAM()
        param.nWidth, param.nHeight = width, height
        param.enSrcPixelType, param.pSrcData, param.nSrcDataLen = pixel, raw, length
        param.enDstPixelType, param.pDstBuffer = PIXEL_BGR8, converted
        param.nDstBufferSize = total
        self._call("MV_CC_ConvertPixelType", self._handle, C.byref(param))
        if param.nDstLen != total:
            raise CameraError(f"MVS conversion returned {param.nDstLen} bytes; expected {total}.")
        return np.ctypeslib.as_array(converted).reshape(height, width, 3).copy()

    def get_parameters(self) -> dict:
        """Read actual nodes. Unavailable values are None with errors entries."""
        with self._lock:
            if self._live_state is not None:
                self.stop_live()
            self._require_connected()
            result = {
                "exposure_us": None, "gain": None, "trigger_mode": "unknown",
                "trigger_source": None, "exposure_min_us": None, "exposure_max_us": None,
                "gain_min": None, "gain_max": None, "width": None, "height": None,
                "pixel_format": None, "errors": {},
            }
            for node, key, low, high in (
                ("ExposureTime", "exposure_us", "exposure_min_us", "exposure_max_us"),
                ("Gain", "gain", "gain_min", "gain_max"),
            ):
                try:
                    item = self._read(node, MVCC_FLOATVALUE)
                    result[key], result[low], result[high] = item.fCurValue, item.fMin, item.fMax
                except CameraError as exc:
                    result["errors"][key] = str(exc)
            for node, key in (("ExposureAuto", "exposure_auto"), ("GainAuto", "gain_auto")):
                try:
                    result[key] = self._read(node, MVCC_ENUMVALUE).nCurValue
                except CameraError as exc:
                    result[key] = None
                    if exc.code not in (0x80000001, 0x80000101, 0x80000106):
                        result["errors"][key] = str(exc)
            try:
                result["trigger_mode"], result["trigger_source"] = self._trigger()
            except CameraError as exc:
                result["errors"]["trigger_mode"] = str(exc)
            for node, key, kind in (("Width", "width", MVCC_INTVALUE), ("Height", "height", MVCC_INTVALUE),
                                    ("PixelFormat", "pixel_format", MVCC_ENUMVALUE)):
                try:
                    result[key] = self._read(node, kind).nCurValue
                except CameraError as exc:
                    result["errors"][key] = str(exc)
            return result

    def set_parameters(self, exposure_us=None, gain=None, trigger_mode=None) -> dict:
        """Set explicit volatile nodes and return readback; errors include readback.

        trigger_mode: continuous, software, external. external retains the
        camera's existing nonsoftware source; it never chooses an input/output
        line. Select that source in MVS first. Manual exposure/gain requests
        disable the corresponding auto node when supported. On any write error,
        earlier writes may have taken effect; CameraError.parameters reports it.
        """
        with self._lock:
            if self._live_state is not None:
                self.stop_live()
            self._require_connected()
            if self._external_active:
                raise CameraError("Cannot change parameters while an external trigger acquisition is armed.")
            writes = []
            for requested, node, auto in ((exposure_us, "ExposureTime", "ExposureAuto"),
                                          (gain, "Gain", "GainAuto")):
                if requested is None:
                    continue
                if isinstance(requested, (bool, str, bytes)):
                    raise CameraError(f"{node} must be a finite number.")
                try:
                    number = float(requested)
                except (ValueError, TypeError, OverflowError) as exc:
                    raise CameraError(f"{node} must be a finite number.") from exc
                if not math.isfinite(number):
                    raise CameraError(f"{node} must be a finite number.")
                item = self._read(node, MVCC_FLOATVALUE)
                if not item.fMin <= number <= item.fMax:
                    raise CameraError(f"{node} must be between {item.fMin:g} and {item.fMax:g}.")
                try:
                    auto_value = self._read(auto, MVCC_ENUMVALUE).nCurValue
                except CameraError as exc:
                    # Missing/unavailable optional auto nodes do not prevent
                    # trying the manual float node. Its own write/readback
                    # remains authoritative; communication errors still abort.
                    if exc.code not in (0x80000001, 0x80000101, 0x80000106):
                        raise
                    auto_value = 0
                if auto_value:
                    writes.append(("MV_CC_SetEnumValue", auto, 0))
                writes.append(("MV_CC_SetFloatValue", node, number))
            if trigger_mode is not None:
                if trigger_mode not in ("continuous", "software", "external"):
                    raise CameraError("trigger_mode must be continuous, software or external.")
                if trigger_mode == "external":
                    source = self._read("TriggerSource", MVCC_ENUMVALUE).nCurValue
                    if source == 7:
                        raise CameraError("Select an external TriggerSource in MVS first; no line is chosen automatically.")
                # Source changes are often locked while TriggerMode is On.
                writes.append(("MV_CC_SetEnumValue", "TriggerMode", 0))
                if trigger_mode == "software":
                    writes.append(("MV_CC_SetEnumValue", "TriggerSource", 7))
                if trigger_mode != "continuous":
                    writes.append(("MV_CC_SetEnumValue", "TriggerMode", 1))
            try:
                for name, node, number in writes:
                    arg = C.c_float(number) if name == "MV_CC_SetFloatValue" else number
                    _check(getattr(self._sdk, name)(self._handle, node.encode("ascii"), arg), f"{name}({node})")
            except CameraError as exc:
                exc.parameters = self.get_parameters()
                raise
            return self.get_parameters()
