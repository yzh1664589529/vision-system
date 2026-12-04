"""Shared command-line diagnostics, independent of the GUI toolkit."""

import argparse
import json
from pathlib import Path
import sys
from engine import BUILD_VERSION, application_root, find_install_root, load_programs, read_image, run_program, export_run


def _verify_samples(programs, destination: Path) -> list[dict]:
    samples = []
    for program in programs:
        sample = {
            "program": program.name, "program_path": str(program.path.resolve()),
            "source": None, "status": "skipped", "overall": None, "reason": None,
            "record_count": 0, "counts": {}, "detection_count": 0, "errors": [], "unresolved": [],
            "limitations": [], "result_json": None, "annotated_image": None,
            "input_image": None, "model_metadata": [], "mark_metadata": None,
        }
        samples.append(sample)
        try:
            source = program.image_path
            sample["source"] = str(source.resolve()) if source else None
            if source is None or not source.is_file():
                sample["reason"] = "Sample image not found."
                continue
            source = source.resolve()
            image = read_image(source)
            if image is None:
                raise ValueError(f"Cannot decode sample image: {source}")
            run = run_program(program, image, source_path=source)
            sample.update(overall=run.overall, record_count=len(run.records),
                          limitations=list(run.limitations))
            for position, record in enumerate(run.records):
                counts = sample["counts"]
                counts[record.result] = counts.get(record.result, 0) + 1
                sample["detection_count"] += len(record.detections)
                if record.result == "ERROR":
                    sample["errors"].append(f"Window {record.index}: {record.message}")
                if record.inference:
                    inference = record.inference
                    sample["model_metadata"].append({
                        "window": record.index, "path": None,
                        "pointer": f"/records/{position}/inference",
                        **{key: inference.get(key) for key in (
                            "model_path", "model_sha256", "inference_status", "reason_code")},
                    })
                    status = inference.get("inference_status")
                    reason = str(inference.get("reason_code") or "")
                    configuration = inference.get("configuration") or {}
                    missing_setting = {"model_missing": "model_file", "classes_missing": "classes_file"}.get(reason)
                    source_issue = reason == "invalid_configuration" or (
                        missing_setting is not None and configuration.get(missing_setting) == ""
                    )
                    # An absent recipe filename differs from a named file missing in the package.
                    if status == "unavailable" and (source_issue or reason.startswith("unsupported_")):
                        sample["unresolved"].append({
                            "window": record.index, "reason_code": reason, "message": record.message,
                            "classification": "source_configuration" if source_issue else "unsupported_inference",
                        })
                    elif status in {"error", "failed", "unavailable"}:
                        sample["errors"].append(f"Window {record.index}: {reason or status}: {record.message}")
            if run.overall == "ERROR":
                sample["errors"].append("Detection returned ERROR.")
            image_path, json_path = export_run(destination, program, run, image)
            json_path, image_path = json_path.resolve(), image_path.resolve()
            sample.update(result_json=str(json_path), annotated_image=str(image_path),
                          input_image=str(json_path.parent / "input.png"))
            for model in sample["model_metadata"]:
                model["path"] = str(json_path)
            sample["mark_metadata"] = {
                "path": str(json_path), "pointer": "/alignment", "group_count": len(run.alignment),
            }
        except Exception as exc:
            sample["errors"].append(f"{type(exc).__name__}: {exc}")
        sample["status"] = "error" if sample["errors"] else "completed"
    return samples


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AIVision camera and offline replica")
    parser.add_argument("--runtime", type=Path, default=None, help="AIVision runtime directory")
    parser.add_argument("--self-test", action="store_true", help="run a non-GUI smoke test")
    parser.add_argument("--self-test-report", type=Path, help="write self-test JSON for windowed builds")
    parser.add_argument("--verify-samples", action="store_true", help="execute all available offline recipe samples")
    parser.add_argument("--sample-output", type=Path, help="destination for sample detection evidence")
    parser.add_argument("--camera-probe", action="store_true", help="enumerate cameras without connecting")
    parser.add_argument("--camera-report", type=Path, help="write camera diagnostic JSON")
    parser.add_argument("--camera-capture", help="explicit serial/identifier to connect and capture one image")
    parser.add_argument("--camera-group-probe", help="explicit comma-separated serials for a multi-camera preview diagnostic")
    args = parser.parse_args(argv)
    if args.camera_group_probe:
        if not args.camera_report or args.camera_probe or args.camera_capture or args.self_test or args.verify_samples:
            parser.error("--camera-group-probe requires --camera-report and cannot combine with other tests")
        from camera_group_probe import probe_camera_group
        report_path = args.camera_report
        if not report_path.is_absolute():
            report_path = application_root() / report_path
        report = probe_camera_group(args.runtime or find_install_root(),
                                    [value.strip() for value in args.camera_group_probe.split(",")],
                                    report_path.parent)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if sys.stdout is not None:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 2
    if (args.camera_report or args.camera_capture) and not args.camera_probe:
        parser.error("--camera-report and --camera-capture require --camera-probe")
    if args.camera_capture and not args.camera_report:
        parser.error("--camera-capture requires --camera-report")
    if args.camera_probe and (args.self_test or args.verify_samples):
        parser.error("--camera-probe cannot be combined with --self-test")
    if args.camera_probe:
        from camera_probe import probe_camera
        report_path = args.camera_report
        if report_path and not report_path.is_absolute():
            report_path = application_root() / report_path
        report = probe_camera(args.runtime or find_install_root(), args.camera_capture,
                              report_path.parent if report_path else None)
        if report_path:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if sys.stdout is not None:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 2
    if args.self_test_report and not args.self_test:
        parser.error("--self-test-report requires --self-test")
    if args.verify_samples and not args.self_test:
        parser.error("--verify-samples requires --self-test")
    if args.verify_samples and args.sample_output is None:
        parser.error("--verify-samples requires --sample-output")
    if args.sample_output is not None and not args.verify_samples:
        parser.error("--sample-output requires --verify-samples")
    if args.self_test:
        report = {"version": BUILD_VERSION, "ok": False, "runtime": None,
                  "program_count": 0, "programs": [], "error": None}
        try:
            runtime = args.runtime or find_install_root()
            report["runtime"] = str(runtime.resolve()) if runtime else None
            programs = load_programs(runtime) if runtime else []
            report["programs"] = [
                {"name": program.name, "window_count": len(program.windows), "path": str(program.path)}
                for program in programs
            ]
            report["program_count"] = len(programs)
            report["ok"] = bool(runtime and programs)
            if not report["ok"]:
                report["error"] = "Runtime or Prog.xml not found."
            if args.verify_samples:
                destination = args.sample_output
                if not destination.is_absolute():
                    destination = application_root() / destination
                destination = destination.resolve()
                report["sample_output"] = str(destination)
                report["samples"] = _verify_samples(programs, destination)
                report["sample_counts"] = {
                    state: sum(sample["status"] == state for sample in report["samples"])
                    for state in ("completed", "skipped", "error")
                }
                if report["sample_counts"]["error"]:
                    report["ok"] = False
                    report["error"] = f'Sample verification failed for {report["sample_counts"]["error"]} program(s).'
        except Exception as exc:
            report["ok"] = False
            report["error"] = f"{type(exc).__name__}: {exc}"
        if args.self_test_report:
            try:
                path = args.self_test_report
                if not path.is_absolute():
                    path = application_root() / path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError as exc:
                if sys.stderr is not None:
                    print(f"Cannot write self-test report: {exc}", file=sys.stderr)
                return 3
        if sys.stdout is not None:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 2
    from qt_app import launch
    return launch(args.runtime)


if __name__ == "__main__":
    raise SystemExit(main())
