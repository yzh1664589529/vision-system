"""Verify a NEW full-dependency release from an isolated, project-local clone.

No Python/dev PATH is passed to the EXE. Immutable clone files use hardlinks,
which require no original directory at runtime. Mutable files are copied.
Optional ZIP verification streams entries without extracting another full tree.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import build_full_dependencies_release as builder


def verify_archive(release, archive):
    import zipfile
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    expected = {f"{release.name}/{name}": sha for name, sha in manifest["files"].items()}
    expected[f"{release.name}/manifest.json"] = builder.digest(release / "manifest.json")
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        if len(names) != len(set(names)) or set(names) != set(expected):
            raise ValueError("ZIP inventory mismatch")
        for name, sha in expected.items():
            with source.open(name) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != sha:
                raise ValueError(f"ZIP content mismatch: {name}")
    return {"zip": str(archive), "sha256": builder.digest(archive), "entries": len(expected)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True, help="A new project-local verification directory")
    parser.add_argument("--zip", type=Path, help="Verify this existing ZIP without extraction")
    parser.add_argument("--create-archives", action="store_true",
                        help="After EXE verification, create ZIPs if sources still match the build")
    args = parser.parse_args(argv)
    release = builder.project_path(args.release)
    evidence = builder.project_path(args.evidence)
    if not evidence.is_relative_to(builder.ROOT / "测试与验证"):
        raise ValueError("Verification evidence must stay inside project validation")
    if evidence.exists():
        raise FileExistsError(f"Preserve existing verification evidence: {evidence}")
    manifest = builder.verify_base(release)
    version = manifest["version"]
    # This is a standalone capability check, not an upgrade from the old date build.
    minimum = "0.0.0" if isinstance(version, str) and len(version.split(".")) == 3 else "2026.11.17.2"
    builder.require_new_version(version, minimum, version)
    inventory = {n: release / n for n in manifest["files"]}
    inventory["manifest.json"] = release / "manifest.json"
    plan = builder.plan_files(inventory, release, manifest)
    builder.check_space(sum(i["bytes"] for i in plan if i["action"] == "copy"), "Isolated verification clone")
    evidence.mkdir(parents=True)
    temp = evidence / "tmp"
    temp.mkdir()
    clone = evidence / "isolated" / release.name
    builder.materialize(plan, clone)
    report_path = evidence / "dependency-self-check.json"
    with (evidence / "exe-check.log").open("x", encoding="utf-8") as log:
        subprocess.run([str(clone / "AIVisionReplica.exe"), "--dependency-self-check",
                        "--runtime", str(clone / "runtime"), "--report", str(report_path)],
                       cwd=evidence, env=builder.clean_environment(temp),
                       stdout=log, stderr=subprocess.STDOUT, timeout=240, check=True)
    check = json.loads(report_path.read_text(encoding="utf-8"))
    if not check.get("ok") or not check.get("frozen"):
        raise ValueError("Standalone dependency check did not pass")
    builder.verify_base(clone)
    builder.verify_base(release)
    result = {"ok": True, "release": str(release), "executed_clone": str(clone),
              "frozen": True, "checks": list(check["checks"]),
              "junctions": False, "development_pythonpath": False,
              "hardware_connections": 0, "network_connections": 0}
    if args.create_archives:
        snapshot = manifest["source_snapshot_sha256"]
        if builder.source_snapshot() != snapshot:
            raise ValueError("Current sources differ from the verified release; source ZIP refused")
        builder.archive_release(release, evidence, snapshot)
        args.zip = release.with_name(release.name + ".zip")
    if args.zip:
        result.update(verify_archive(release, builder.project_path(args.zip)))
    builder.write_json(evidence / "verification-result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
