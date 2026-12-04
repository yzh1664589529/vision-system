"""Independent per-camera products; a batch summary is never a product verdict."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import threading
import time
import uuid

from camera_group import (
    GroupRun, SequenceRun, _capture_bindings, _check_binding, _safe_directory,
    acquisition_settings, capture_sequence, export_camera_group, export_camera_sequence,
)
from engine import BUILD_VERSION, InspectionCancelled, application_root
from inspection_archive import _safe_part
from inspection_cycle import finish_detection_payload
from production_io import validate_config
from workflow_config import prepare_operator, product_channels, product_mode


@dataclass
class ProductRun:
    channel: int
    operator: dict
    payload: SequenceRun | GroupRun | None
    error: str = ""
    _acquisition: dict = field(default_factory=dict, repr=False)

    @property
    def overall(self) -> str:
        return "ERROR" if self.error or self.payload is None else self.payload.overall

    @property
    def acquisition(self) -> dict:
        return self.payload.acquisition if self.payload is not None else self._acquisition


@dataclass
class ProductBatch:
    products: dict[int, ProductRun]
    cycle_id: str
    acquisition: dict = field(default_factory=dict)

    @property
    def overall(self) -> str:
        """Display-only aggregate; consumers must count each ProductRun separately."""
        states = {product.overall for product in self.products.values()}
        if not states:
            return "EMPTY"
        for state in ("CANCELLED", "ERROR", "EMPTY", "PREVIEW"):
            if state in states:
                return state
        if states - {"OK", "NG", "SKIP"}:
            return "PREVIEW"
        return "NG" if "NG" in states else "OK" if "OK" in states else "SKIP"


class _BatchCancel:
    """Propagate a worker cancellation to peers without mutating the caller event."""

    def __init__(self, parent):
        self.parent = parent
        self.local = threading.Event()

    def is_set(self):
        return self.local.is_set() or bool(self.parent is not None and self.parent.is_set())

    def set(self):
        self.local.set()

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self.is_set():
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                break
            self.local.wait(0.02 if remaining is None else min(0.02, remaining))
        return bool(self.is_set())


def _checkpoint(cancel):
    if cancel is not None and cancel.is_set():
        raise InspectionCancelled()


def product_communication_config(program, config):
    config = validate_config(copy.deepcopy(config))
    if (product_mode(program) == "per_camera" and len(product_channels(program)) > 1
            and config["enabled"] and any(
                route["enabled"] and route["protocol"] in {"native_file", "modbus_rtu"}
                for route in config["routes"])):
        raise ValueError(
            "独立产品模式不能共用单个MES结果文件或不带产品编号的PLC结果线圈；"
            "请停用对应通信目标，或使用支持逐件条码与回执的接口。")
    return config


def _groups(payload):
    if isinstance(payload, SequenceRun):
        return list(payload.steps.values())
    if isinstance(payload, GroupRun):
        return [payload]
    raise ValueError("A product requires a camera sequence or group.")


def _validate_product(product, *, finalized=False):
    if type(product.channel) is not int or not 1 <= product.channel <= 8:
        raise ValueError("A product must use camera channel 1 through 8.")
    if product.error or product.payload is None:
        return
    groups = _groups(product.payload)
    if not groups or any(set(group.channels) != {product.channel} for group in groups):
        raise ValueError("A product payload contains another camera channel.")
    if finalized and any(
            item.run.operator.get("barcode") != product.operator.get("barcode")
            for group in groups for item in group.channels.values()):
        raise ValueError("A product barcode differs from its captured detection evidence.")


def _error_log(product, cycle_id, program_name):
    return {
        "build_version": BUILD_VERSION, "batch_cycle_id": cycle_id,
        "run_id": product.acquisition.get("product_run_id", ""),
        "channel": product.channel, "barcode": product.operator.get("barcode", ""),
        "operator": copy.deepcopy(product.operator),
        "project": program_name or product.acquisition.get("project", ""),
        "result": "ERROR", "error": product.error or "No complete detection payload.",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "acquisition": copy.deepcopy(product.acquisition), "camera_runs": [],
    }


def _write_error_files(destination, product, cycle_id, program_name, *, stem="error"):
    log = _error_log(product, cycle_id, program_name)
    log["text_log"] = f"{stem}.log"
    text = (
        f"result=ERROR | batch={cycle_id} | channel={product.channel}\n"
        f"barcode={json.dumps(product.operator.get('barcode', ''), ensure_ascii=False)}\n"
        f"error={json.dumps(log['error'], ensure_ascii=False)}\n")
    for name, content in ((log["text_log"], text),
                          (f"{stem}.json", json.dumps(log, ensure_ascii=False, indent=2, allow_nan=False))):
        with (destination / name).open("x", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    return destination / f"{stem}.json"


def _archive_product_error(product, cycle_id, program, *, root=None):
    output = _safe_directory(Path(root) if root is not None else application_root())
    output = _safe_directory(output / "\u68c0\u6d4b\u8bb0\u5f55" / "product_errors")
    output.mkdir(parents=True, exist_ok=True)
    identifier = uuid.uuid4().hex
    barcode_part = _safe_part(product.operator.get("barcode"), "\u65e0\u6761\u7801")
    run_part = _safe_part(product.acquisition.get("product_run_id"), identifier)[:24]
    timestamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d-%H%M%S-%f")
    suffix = f"_ERROR_{timestamp}_camera_{product.channel}_{run_part}"
    if os.name == "nt":
        # The final folder and log repeat the stem within Win32's path limit.
        output_length = len(str(output).encode("utf-16-le")) // 2
        barcode_limit = (259 - output_length - 2 - len(".json")) // 2 - len(suffix)
        if barcode_limit < 1:
            raise ValueError("Product error archive path is too long.")
        barcode_part = barcode_part.encode("utf-16-le")[:barcode_limit * 2].decode(
            "utf-16-le", errors="ignore")
        if not barcode_part:
            raise ValueError("Product error archive path is too long.")
    stem = barcode_part + suffix
    staging = _safe_directory(output / f".pending_{identifier}")
    destination = _safe_directory(output / stem)
    staging.mkdir()
    try:
        log_path = _write_error_files(staging, product, cycle_id, program.name, stem=stem)
        staging.rename(destination)
        return destination / log_path.name
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _failure(channel, operator, exc, cycle_id, *, phase="capture", acquisition=None):
    metadata = copy.deepcopy(acquisition or {})
    metadata.update(
        batch_cycle_id=cycle_id, channel=channel, product_mode="per_camera",
        product_run_id=metadata.get("product_run_id", uuid.uuid4().hex),
        synchronized=False, physical_sync_verified=False, failure_phase=phase)
    metadata.setdefault("communication", {
        "communicationStatus": "uncertain" if phase == "finish" else "not_sent",
        "message": "Finalization failed; inspect durable evidence." if phase == "finish"
        else "Acquisition failed before publication.",
    })
    return ProductRun(channel, copy.deepcopy(operator), None,
                      f"{type(exc).__name__}: {exc}", metadata)


def run_product_batch(
    managers, program, operators: dict[int, dict], rules, communication_config,
    cancel_event=None, *, root=None, progress=None,
) -> ProductBatch:
    """Acquire independently, then commit each product using its own barcode.

    The caller owns session serialization and stops live acquisition first.
    Cancellation before commit joins all workers without publishing any product.
    Once commit_started is true, cancellation is deferred and the complete batch
    must be accepted by the UI, even if the caller event was set during commit.
    Blocking camera reads remain bounded by the configured camera timeout.
    """
    cancel = _BatchCancel(cancel_event)
    _checkpoint(cancel)
    program = copy.deepcopy(program)
    if product_mode(program) != "per_camera":
        raise ValueError("run_product_batch requires per_camera product mode.")
    channels = product_channels(program)
    settings = acquisition_settings(program)
    config = product_communication_config(program, communication_config)
    if not isinstance(managers, dict):
        raise ValueError("Camera managers must be a channel mapping.")
    if (not isinstance(operators, dict) or any(type(c) is not int for c in operators)
            or set(operators) != set(channels)):
        raise ValueError("Supply one operator/barcode for every enabled product channel.")
    bindings = _capture_bindings(managers, channels, settings["mode"])
    if any(getattr(manager, "live_active", False) for manager, _ in bindings.values()):
        raise ValueError("Stop live acquisition before starting independent products.")
    prepared, barcodes, routed = {}, set(), {}
    for channel in channels:
        _checkpoint(cancel)
        operator = operators[channel]
        if (not isinstance(operator, dict)
                or not isinstance(operator.get("raw_barcode", operator.get("barcode", "")), str)):
            raise ValueError(f"Camera {channel} requires a text barcode.")
        prepared[channel] = prepare_operator(operator, program, rules, cancel)
        barcode = prepared[channel].get("barcode")
        if not isinstance(barcode, str) or not barcode.strip():
            raise ValueError(f"Camera {channel} requires a nonempty prepared barcode.")
        if barcode in barcodes:
            raise ValueError("Independent product barcodes must be distinct after preparation.")
        barcodes.add(barcode)
        # Do not use program_for_channel: it deliberately rejects multiple steps.
        selected = copy.deepcopy(program)
        selected.windows = [w for w in selected.windows if w.camera == channel]
        selected.components = tuple(c for c in selected.components if c.camera == channel)
        selected.camera_count = 1
        product_channels(selected)
        routed[channel] = selected
    _checkpoint(cancel)
    cycle_id = uuid.uuid4().hex
    totals = {c: sum(w.enabled for w in routed[c].windows) for c in channels}
    counts = {c: 0 for c in channels}
    total = sum(totals.values())
    progress_lock = threading.Lock()

    def report(channel, done):
        _checkpoint(cancel)
        if progress is not None:
            with progress_lock:
                counts[channel] = max(counts[channel], min(done, totals[channel]))
                progress(sum(counts.values()), total)
        _checkpoint(cancel)

    def acquire(channel):
        try:
            _checkpoint(cancel)
            manager, identity = bindings[channel]
            _check_binding(manager, identity, channel)
            payload = capture_sequence(
                {channel: manager}, routed[channel], cancel,
                progress=lambda done, _total: report(channel, done), **settings)
            _checkpoint(cancel)
            product = ProductRun(channel, copy.deepcopy(prepared[channel]), payload)
            _validate_product(product)
            if payload.overall == "CANCELLED":
                raise InspectionCancelled()
            payload.acquisition.update(
                batch_cycle_id=cycle_id, product_mode="per_camera", channel=channel,
                product_run_id=payload.cycle_id, synchronized=False, physical_sync_verified=False)
            if payload.overall in {"ERROR", "EMPTY"}:
                reasons = [record.message for group in _groups(payload)
                           for item in group.channels.values() for record in item.run.records
                           if record.result == "ERROR" and record.message]
                return _failure(
                    channel, prepared[channel],
                    ValueError("; ".join(reasons) or f"Detection returned {payload.overall}."),
                    cycle_id, phase="inspection", acquisition=payload.acquisition)
            for group in _groups(payload):
                group.acquisition.update(batch_cycle_id=cycle_id, product_channel=channel)
                for item in group.channels.values():
                    item.run.acquisition.update(batch_cycle_id=cycle_id, product_channel=channel)
            report(channel, totals[channel])
            return product
        except InspectionCancelled:
            cancel.set()
            raise
        except Exception as exc:
            _checkpoint(cancel)
            return _failure(channel, prepared[channel], exc, cycle_id)

    products = {}
    with ThreadPoolExecutor(max_workers=min(8, len(channels)),
                            thread_name_prefix="product-batch") as pool:
        futures = {c: pool.submit(acquire, c) for c in channels}
        try:
            for channel, future in futures.items():
                products[channel] = future.result()
            _checkpoint(cancel)
        except BaseException:
            cancel.set()
            for future in futures.values():
                future.cancel()
            raise
    _checkpoint(cancel)
    for channel, product in products.items():
        if product.error:
            report(channel, totals[channel])
    _checkpoint(cancel)
    batch = ProductBatch(products, cycle_id, {
        "product_mode": "per_camera", "channel_order": channels,
        "synchronized": False, "physical_sync_verified": False,
        "commit_started": True, "cancellation_deferred": False,
    })
    # No cancellable calls after this boundary: publication cannot be rolled back.
    # Serial finalization also avoids concurrent writes to shared PLC/MES targets.
    for channel, product in list(products.items()):
        product.acquisition["project"] = program.name
        if not product.error and product.payload is not None:
            try:
                product.payload = finish_detection_payload(
                    product.payload, routed[channel], product.operator, copy.deepcopy(config),
                    None, root=root)
            except InspectionCancelled:
                # This is not caused by the caller event, which is detached at commit.
                raise
            except Exception as exc:
                product = products[channel] = _failure(
                    channel, prepared[channel], exc, cycle_id, phase="finish",
                    acquisition=product.acquisition)
        if product.error or product.payload is None:
            try:
                path = _archive_product_error(product, cycle_id, program, root=root)
                archive = {"status": "saved", "log_path": str(path), "kind": "product_error"}
            except InspectionCancelled:
                raise
            except Exception as exc:
                archive = {"status": "error", "message": f"{type(exc).__name__}: {exc}",
                           "kind": "product_error"}
            product.acquisition["local_archive"] = archive
            product.acquisition["error_archive"] = copy.deepcopy(archive)
    batch.acquisition["cancellation_deferred"] = bool(cancel_event is not None and cancel_event.is_set())
    return batch


def export_product_batch(output_dir, batch: ProductBatch) -> Path:
    """Atomically publish one folder containing independent product evidence."""
    if not isinstance(batch, ProductBatch) or not batch.products or not batch.cycle_id:
        raise ValueError("Only a nonempty product batch can be exported.")
    for channel, product in batch.products.items():
        if type(channel) is not int or channel != product.channel:
            raise ValueError("Product mapping does not match its camera channel.")
        _validate_product(product, finalized=True)
    json.dumps(batch.acquisition, allow_nan=False)
    output = _safe_directory(Path(output_dir))
    output.mkdir(parents=True, exist_ok=True)
    identifier = uuid.uuid4().hex
    staging = _safe_directory(output / f".pending_{identifier}")
    destination = _safe_directory(output / f"product_batch_{identifier}")
    staging.mkdir()
    try:
        rows = []
        for channel, product in sorted(batch.products.items()):
            folder = _safe_directory(staging / f"product_{channel}")
            folder.mkdir()
            row = {"channel": channel, "barcode": product.operator.get("barcode", ""),
                   "operator": copy.deepcopy(product.operator), "overall": product.overall,
                   "acquisition": copy.deepcopy(product.acquisition)}
            if product.error or product.payload is None:
                error = _write_error_files(folder, product, batch.cycle_id, "")
                row.update(error=product.error or "No complete detection payload.",
                           error_json=error.relative_to(staging).as_posix())
            else:
                export = (export_camera_sequence if isinstance(product.payload, SequenceRun)
                          else export_camera_group)
                report = export(folder, product.payload)
                row.update(run_id=product.payload.cycle_id,
                           result_json=report.relative_to(staging).as_posix())
            rows.append(row)
        manifest = {"build_version": BUILD_VERSION, "cycle_id": batch.cycle_id,
                    "overall": batch.overall, "aggregate_display_only": True,
                    "acquisition": batch.acquisition, "products": rows}
        with (staging / "result.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        staging.rename(destination)
        return destination / "result.json"
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
