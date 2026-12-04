"""Offline functional checks embedded in the released EXE.

Default requires a frozen interpreter. --allow-source is for preparing the
checker only and must never be treated as standalone EXE verification.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import traceback


def check_onnx():
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper
    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "x"], ["y"])], "release-check",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    value = session.run(None, {"x": np.array([1, 2], dtype=np.float32)})[0]
    np.testing.assert_array_equal(value, [2, 4])
    return {"output": value.tolist(), "providers": session.get_providers()}


def check_barcode():
    import numpy as np
    import zxingcpp
    from recognition import recognize
    texts = []
    application_results = {}
    for kind, operator, text in (("QRCode", "QRCODE", "RELEASE-QR-123"),
                                 ("DataMatrix", "DATAMATRIX", "RELEASE-DM-123"),
                                 ("Code128", "BARCODE", "RELEASE-C128-123")):
        code = zxingcpp.create_barcode(text, getattr(zxingcpp.BarcodeFormat, kind))
        image = np.asarray(zxingcpp.write_barcode_to_image(code, scale=6)).copy()
        decoded = zxingcpp.read_barcode(image)
        if decoded is None or decoded.text != text:
            raise ValueError(f"ZXing round trip failed: {kind}")
        if kind != "Code128":
            texts.append(decoded.text)
        matched = recognize(image, operator, {"expected_text": text})
        rejected = recognize(image, operator, {"expected_text": "WRONG-CONTENT"})
        if matched["result"] != "OK" or matched["text"] != text or rejected["result"] != "NG":
            raise ValueError(f"Application recognition failed: {operator}: {matched}; {rejected}")
        application_results[operator] = {"text": matched["text"],
                                         "match": matched["result"], "mismatch": rejected["result"]}
    return {"texts": texts, "application_results": application_results}


def check_geometry():
    from shapely.geometry import box
    import pyclipper
    area = box(0, 0, 4, 4).intersection(box(2, 2, 6, 6)).area
    clip = pyclipper.Pyclipper()
    clip.AddPath([(0, 0), (4, 0), (4, 4), (0, 4)], pyclipper.PT_SUBJECT, True)
    clip.AddPath([(2, 2), (6, 2), (6, 6), (2, 6)], pyclipper.PT_CLIP, True)
    polygons = clip.Execute(pyclipper.CT_INTERSECTION)
    clipped_area = sum(abs(pyclipper.Area(p)) for p in polygons)
    if area != 4 or clipped_area != 4:
        raise ValueError("Native geometry operation failed")
    return {"intersection_area": area, "pyclipper_area": clipped_area}


def check_serial_modbus():
    import serial
    from pymodbus.client import ModbusBaseClient
    with serial.serial_for_url("loop://", timeout=1, write_timeout=1) as port:
        port.write(b"offline-release-check")
        received = port.read(21)
    if received != b"offline-release-check":
        raise ValueError("In-memory serial loopback failed")
    registers = ModbusBaseClient.convert_to_registers(123456, ModbusBaseClient.DATATYPE.UINT32)
    value = ModbusBaseClient.convert_from_registers(registers, ModbusBaseClient.DATATYPE.UINT32)
    if value != 123456:
        raise ValueError("Modbus register conversion failed")
    return {"serial_loopback": received.decode("ascii"), "register_value": value,
            "network_connections": 0, "hardware_ports": 0}


def check_lua():
    from lupa.lua54 import LuaRuntime
    from script_rules import filter_barcode
    value = LuaRuntime().eval("6 * 7")
    if value != 42:
        raise ValueError("Lua54 native runtime failed")
    result = filter_barcode("release", 'function barcode_filter(s) return "checked-" .. s end',
                            timeout_ms=10000)
    if result.get("result") != "OK" or result.get("text") != "checked-release":
        raise ValueError(f"Spawned Lua application worker failed: {result}")
    return {"native_value": value, "text": result["text"], "spawned_application_worker": True}


def check_ocr():
    import cv2
    import numpy as np
    import rapidocr_onnxruntime
    from recognition import recognize
    root = Path(rapidocr_onnxruntime.__file__).resolve().parent
    models = ("ch_PP-OCRv4_det_infer.onnx", "ch_PP-OCRv4_rec_infer.onnx",
              "ch_ppocr_mobile_v2.0_cls_infer.onnx")
    for name in ("config.yaml", *[f"models/{n}" for n in models]):
        if not (root / name).is_file():
            raise ValueError(f"Missing bundled RapidOCR resource: {name}")
    engine = rapidocr_onnxruntime.RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1,
                                         print_verbose=False)
    image = np.full((100, 420, 3), 255, np.uint8)
    cv2.putText(image, "TEST 123", (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 3)
    result, elapsed = engine(image)
    texts = [str(item[1]) for item in (result or [])]
    if not any("123" in text.replace(" ", "") for text in texts):
        raise ValueError(f"Bundled OCR failed to recognize the deterministic fixture: {texts}")
    # Execute classifier and recognizer even if detector behavior changes.
    classified, labels, _ = engine.text_cls([image])
    recognized, _ = engine.text_rec(classified)
    if not labels or not recognized:
        raise ValueError("Bundled OCR classifier/recognizer produced no result")
    application_results = {}
    for operator in ("AIOCR", "AIOCR_EX"):
        options = {"remove_spaces": True, "expected_text": "TEST123", "timeout_ms": 60000}
        matched = recognize(image, operator, options)
        rejected = recognize(image, operator, {**options, "expected_text": "WRONG-CONTENT"})
        if matched["result"] != "OK" or matched["text"] != "TEST123" or rejected["result"] != "NG":
            raise ValueError(f"Application OCR failed: {operator}: {matched}; {rejected}")
        application_results[operator] = {"text": matched["text"],
                                         "match": matched["result"], "mismatch": rejected["result"]}
    return {"texts": texts, "three_models_executed": True, "elapsed": elapsed,
            "resource_root": str(root), "application_results": application_results}


def check_sam(runtime):
    import cv2
    import numpy as np
    import sam_inference
    image = np.full((144, 240, 3), 235, np.uint8)
    cv2.rectangle(image, (15, 25), (90, 120), (40, 70, 220), -1)
    cv2.circle(image, (175, 72), 43, (210, 80, 30), -1)
    evidence = []
    for encoder, decoder in (("edge_sam_3x_encoder.onnx", "edge_sam_3x_decoder.onnx"),
                             ("mobile_sam_preprocess.onnx", "mobile_sam.onnx")):
        mask, metadata = sam_inference.segment(
            image, {"encoder": encoder, "decoder": decoder,
                    "points": [[50, 70, 1], [175, 72, 0]], "box": [10, 20, 100, 125]}, runtime)
        foreground = int(np.count_nonzero(mask))
        if mask.shape != image.shape[:2] or mask.dtype != np.uint8 or not 0 < foreground < mask.size:
            raise ValueError(f"Supplied SAM model produced an invalid fixture mask: {encoder}")
        evidence.append({"encoder": encoder, "foreground_pixels": foreground,
                         "encoder_sha256": metadata["encoder_sha256"],
                         "decoder_sha256": metadata["decoder_sha256"]})
    return {"models": evidence}


def check_origins(profile, require_frozen):
    native_modules = ["numpy", "cv2", "onnx", "onnxruntime", "zxingcpp", "lupa.lua54",
                      "serial", "pymodbus", "shapely", "pyclipper", "rapidocr_onnxruntime",
                      "ml_dtypes", "google.protobuf", "flatbuffers", "coloredlogs",
                      "humanfriendly", "PySide6.QtWidgets"]
    origins = {}
    bundle = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)).resolve()
    for name in dict.fromkeys(native_modules + profile.get("modules", [])):
        module = importlib.import_module(name)
        origin = getattr(module, "__file__", None)
        if not origin:
            raise ValueError(f"Module has no verifiable origin: {name}")
        path = Path(origin).resolve()
        if require_frozen and not path.is_relative_to(bundle):
            raise ValueError(f"Module escaped the frozen bundle: {name}: {path}")
        origins[name] = str(path)
    versions = {}
    for name, expected in profile.get("dependencies", {}).items():
        versions[name] = importlib.metadata.version(name)
        if versions[name] != expected:
            raise ValueError(f"Dependency version mismatch: {name}: {versions[name]} != {expected}")
    return {"origins": origins, "versions": versions}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependency-self-check", action="store_true")
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--allow-source", action="store_true")
    args = parser.parse_args(argv)
    frozen = bool(getattr(sys, "frozen", False))
    profile_path = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "release-profile.json"
    report = {"frozen": frozen, "ok": False, "executable": sys.executable, "checks": {}}
    try:
        if not frozen and not args.allow_source:
            raise ValueError("Standalone verification requires the released EXE")
        if frozen:
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            worker = Path(sys.executable).parent / "training_jobs.py"
            if not worker.is_file():
                raise ValueError("Frozen TrainingRunner requires training_jobs.py beside the EXE")
            from training_jobs import TrainingRunner
            if TrainingRunner().worker_path.resolve() != worker.resolve():
                raise ValueError("TrainingRunner is not using the packaged worker source")
            compile(worker.read_text(encoding="utf-8"), str(worker), "exec")
        else:
            # Keep build-time tooling out of the frozen module graph.
            builder = importlib.import_module("build_full_dependencies_release")
            profile = {"dependencies": builder.installed_versions(),
                       "modules": builder.source_modules()}
        checks = {"origins": lambda: check_origins(profile, frozen),
                  "onnx": check_onnx, "barcode": check_barcode, "geometry": check_geometry,
                  "serial_modbus": check_serial_modbus, "lua_spawn": check_lua,
                  "rapidocr": check_ocr, "sam": lambda: check_sam(args.runtime)}
        for name, check in checks.items():
            started = time.perf_counter()
            try:
                detail = check()
                report["checks"][name] = {"ok": True, "seconds": time.perf_counter() - started, **detail}
            except Exception:
                report["checks"][name] = {"ok": False, "seconds": time.perf_counter() - started,
                                         "error": traceback.format_exc()}
        report["ok"] = all(item["ok"] for item in report["checks"].values())
    except Exception:
        report["error"] = traceback.format_exc()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
