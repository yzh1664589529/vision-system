"""Exercise QR_CODE through a released executable's normal recipe and export path."""

import argparse
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from build_full_dependencies_release import clean_environment

PAYLOAD = "QR-RELEASE-CHECK-123"
CASES = {
    "match": (PAYLOAD, "OK", PAYLOAD),
    "wrong-content": ("DIFFERENT", "NG", PAYLOAD),
    "no-code": (PAYLOAD, "NG", ""),
}


def write_fixtures(runtime):
    import cv2
    import numpy as np

    # Generate independently of the ZXing decoder shipped in the executable.
    modules = cv2.QRCodeEncoder_create().encode(PAYLOAD)
    image = cv2.resize(np.pad(modules, 4, constant_values=255), None,
                       fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    height, width = image.shape
    for case, (expected, _, _) in CASES.items():
        directory = runtime / "prog" / case
        directory.mkdir(parents=True)
        pixels = np.full_like(image, 255) if case == "no-code" else image
        ok, png = cv2.imencode(".png", pixels)
        if not ok:
            raise ValueError("Cannot encode QR test image")
        (directory / "sample.png").write_bytes(png.tobytes())
        recipe = ET.Element("program")
        fields = ["qr", 1, 1, 1, 0, width, height, width / 2, height / 2,
                  0, 0, width, height, "QR_CODE", "PRIMAL"]
        ET.SubElement(recipe, "window", appData=",".join(map(str, fields)),
                      replicaConfig=json.dumps({"version": 1, "recognition": {"expected_text": expected}}))
        ET.ElementTree(recipe).write(directory / "Prog.xml", encoding="utf-8", xml_declaration=True)


def verify_release_qr(release, evidence):
    release, evidence = Path(release).resolve(), Path(evidence).resolve()
    executable = release / "AIVisionReplica.exe"
    if not executable.is_file():
        raise FileNotFoundError(executable)
    evidence.mkdir(parents=True, exist_ok=False)
    runtime, report = evidence / "runtime", evidence / "self-test.json"
    write_fixtures(runtime)
    temp = evidence / "tmp"
    temp.mkdir()
    args = [str(executable), "--runtime", str(runtime), "--self-test", "--self-test-report", str(report),
            "--verify-samples", "--sample-output", str(evidence / "results")]
    subprocess.run(args, cwd=evidence, env=clean_environment(temp), check=True, timeout=90)
    run = json.loads(report.read_text(encoding="utf-8"))
    samples = run["samples"]
    if not run["ok"] or len(samples) != len(CASES) or {s["program"] for s in samples} != set(CASES):
        raise ValueError(f"QR sample inventory failed; see {report}")
    results = {}
    for sample in samples:
        name = sample["program"]
        _, verdict, text = CASES[name]
        result_path = Path(sample["result_json"])
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        record, = saved["records"]
        rec = record.get("inference") or {}
        if (sample["status"] != "completed" or sample["overall"] != verdict or record["result"] != verdict
                or record["match_operator"] != "QR_CODE" or rec.get("backend") != "zxingcpp"
                or rec.get("text") != text or rec.get("raw_text") != text):
            raise ValueError(f"QR {name}: expected {verdict}/{text!r}, got {record['result']}/{rec.get('text')!r}: "
                             f"{record['message']} (see {result_path})")
        if text and f'识别内容="{text}"' not in result_path.with_suffix(".log").read_text(encoding="utf-8"):
            raise ValueError(f"QR {name}: decoded text missing from {result_path.with_suffix('.log')}")
        results[name] = {"result": record["result"], "text": rec["text"]}
    result = {"version": run["version"], "executable": str(executable), "cases": results}
    (evidence / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    options = parser.parse_args()
    print(json.dumps(verify_release_qr(options.release, options.evidence), indent=2))
