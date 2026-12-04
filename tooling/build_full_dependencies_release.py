"""Plan by default; explicitly build a fresh EXE with an expanded dependency set.

No application imports during planning. No COLLECT tree, junctions, in-place
updates, or compression of shared files. A failed stage is retained as evidence.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import zipfile

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
SOURCE = ROOT / "avision_replica"
if not SOURCE.is_dir():
    SOURCE = ROOT / "交付物" / "avision_replica"
DEPS = TOOLS / "python-deps"
DEFAULT_BASE = (ROOT / "测试与验证" / "feature-completion-2026-11-17" /
                "package-validation-corrected" / "unpacked" / "AIVisionReplica-2026.11.17.2")
DEFAULT_ARCHIVE = ROOT / "交付物" / "AIVisionReplica-2026.11.17.2.zip"
DEFAULT_RUNTIME = ROOT / "资料" / "AIVision-EMS-2026-04-27" / "AIVision-EMS-2026-04-27"
EXCLUDED = {"legacy_app", "camera_ui", "camera_channels_ui", "operator_ui"}
SOURCE_EXCLUDED_DIRS = {"__pycache__", ".venv"}
DEPENDENCIES = {
    "onnxruntime": "1.32.0", "onnx": "1.23.2", "zxing_cpp": "3.1.1",
    "lupa": "2.8", "rapidocr_onnxruntime": "1.4.4", "pyserial": "3.5",
    "pymodbus": "3.16.2", "shapely": "2.2.0", "pyclipper": "1.4.0",
    "ml_dtypes": "0.7.0", "protobuf": "6.33.6", "flatbuffers": "25.12.19",
    "coloredlogs": "15.0.1", "humanfriendly": "10.0",
}
SUPPORT_METADATA = ("numpy", "opencv-python", "Pillow", "PyYAML",
                    "PySide6-Essentials", "shiboken6")
BASE_RUNTIME_FILES = frozenset({
    "msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll",
})
SAM_FILES = ("edge_sam_3x_encoder.onnx", "edge_sam_3x_decoder.onnx",
             "mobile_sam_preprocess.onnx", "mobile_sam.onnx")
OCR_FILES = ("ch_PP-OCRv4_det_infer.onnx", "ch_PP-OCRv4_rec_infer.onnx",
             "ch_ppocr_mobile_v2.0_cls_infer.onnx")
MiB = 1024 * 1024
sys.dont_write_bytecode = True


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def no_reparse(path):
    """Check lexical ancestors before resolving, including Windows junctions."""
    path = Path(os.path.abspath(path))
    for candidate in (path, *path.parents):
        if not candidate.exists() and not candidate.is_symlink():
            continue
        info = candidate.lstat()
        if candidate.is_symlink() or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Reparse point is forbidden: {candidate}")
    return path


def project_path(path):
    path = no_reparse(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Path must stay inside this project: {path}")
    return path


def relative_name(name):
    name = str(name).replace("\\", "/")
    pieces = name.split("/")
    reserved = {"CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1, 10)],
                *[f"LPT{i}" for i in range(1, 10)]}
    if (not name or ":" in name or any(ord(c) < 32 for c in name)
            or any(c in name for c in '<>"|?*')
            or any(p in ("", ".", "..") or p.endswith((" ", "."))
                   or p.split(".")[0].upper() in reserved for p in pieces)):
        raise ValueError(f"Unsafe release path: {name!r}")
    return name


def read_version(path=SOURCE / "engine.py"):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "BUILD_VERSION" for target in node.targets):
            version = ast.literal_eval(node.value)
            if isinstance(version, str) and re.fullmatch(r"\d+\.\d+\.\d+(?:\.\d+)?", version):
                return version
    raise ValueError("BUILD_VERSION must be a literal three-part or legacy four-part numeric string")


def require_new_version(version, base_version, expected, allow_same=False):
    pattern = r"\d+\.\d+\.\d+(?:\.\d+)?"
    if not all(isinstance(value, str) and re.fullmatch(pattern, value)
               for value in (version, base_version, expected)):
        raise ValueError("Invalid release version")
    current, previous = tuple(map(int, version.split("."))), tuple(map(int, base_version.split(".")))
    # One explicit transition from date builds to the requested public 1.0.0.
    reset = (version == "1.0.0" and len(previous) == 4
             and 2000 <= previous[0] <= 9999
             and 1 <= previous[1] <= 12 and 1 <= previous[2] <= 31)
    increasing = len(current) == len(previous) and current > previous
    same = allow_same and version == base_version
    if version != expected or not (reset or increasing or same):
        raise ValueError(f"Version {version} must match --expected-version and be newer than {base_version}")


def source_modules(source=SOURCE):
    modules = []
    for path in sorted(source.rglob("*.py")):
        if SOURCE_EXCLUDED_DIRS.intersection(path.parts):
            continue
        name = ".".join(path.relative_to(source).with_suffix("").parts).removesuffix(".__init__")
        if name not in EXCLUDED:
            modules.append(name)
    return modules


def source_snapshot(source=SOURCE):
    return {p.relative_to(source).as_posix(): digest(no_reparse(p))
            for p in sorted(source.rglob("*")) if p.is_file()
            and not SOURCE_EXCLUDED_DIRS.intersection(p.parts) and
            (p.suffix.lower() in (".py", ".md", ".txt", ".cmd") or p.is_relative_to(source / "assets"))}


def verify_base(base, archive=None):
    base = no_reparse(base)
    raw = no_reparse(base / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if archive is not None:
        with zipfile.ZipFile(no_reparse(archive)) as published:
            entries = [n for n in published.namelist() if n == "manifest.json"
                       or (n.count("/") == 1 and n.endswith("/manifest.json"))]
            if len(entries) != 1 or published.read(entries[0]) != raw:
                raise ValueError("Extracted base manifest does not match the published ZIP")
    seen = set()
    for name, expected in manifest["files"].items():
        name = relative_name(name)
        if name.casefold() in seen:
            raise ValueError(f"Duplicate base file: {name}")
        seen.add(name.casefold())
        path = no_reparse(base / name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Modified base release file: {name}")
    return manifest


def prefer_base_runtime(toc, base):
    resolved = [list(entry) for entry in toc]
    found = set()
    for entry in resolved:
        key = str(entry[0]).replace("\\", "/").casefold()
        if key not in BASE_RUNTIME_FILES:
            continue
        source = no_reparse(base / "_internal" / key)
        if not source.is_file():
            raise ValueError(f"Verified base runtime file is missing: {key}")
        entry[1] = str(source)
        found.add(key)
    if found != BASE_RUNTIME_FILES:
        raise ValueError(f"Verified base runtime files are incomplete: {sorted(BASE_RUNTIME_FILES - found)}")
    return resolved


def dependency_inventory(toc):
    inventory, folded = {}, {}
    for name, source, kind in toc:
        if kind not in ("BINARY", "EXTENSION", "DATA", "ZIPFILE"):
            raise ValueError(f"Unsupported dependency kind: {kind}")
        name = "_internal/" + relative_name(name)
        source = no_reparse(source)
        if not source.is_file():
            raise ValueError(f"Missing dependency: {source}")
        key = name.casefold()
        if key in folded:
            if digest(inventory[folded[key]]) != digest(source):
                raise ValueError(f"Dependency destination collision: {name}")
            continue
        folded[key], inventory[name] = name, source
    for key in folded:
        if any(parent.as_posix().casefold() in folded for parent in Path(key).parents):
            raise ValueError(f"File/directory collision: {key}")
    return inventory


def immutable(name):
    return (name.startswith(("_internal/", "runtime/models/")) or
            (Path(name).parent.as_posix() == "runtime" and name.lower().endswith(".dll")))


def plan_files(inventory, base, manifest):
    old = {n.casefold(): (n, sha) for n, sha in manifest["files"].items()}
    result, seen = [], set()
    for name, source in sorted(inventory.items()):
        name = relative_name(name)
        if name.casefold() in seen:
            raise ValueError(f"File collision: {name}")
        seen.add(name.casefold())
        source = no_reparse(source)
        sha = digest(source)
        previous = old.get(name.casefold())
        action = "copy"
        if immutable(name) and previous and previous[1] == sha:
            prior = no_reparse(base / previous[0])
            if digest(prior) != sha:
                raise ValueError(f"Modified base file: {previous[0]}")
            source, action = prior, "hardlink"
        result.append(dict(name=name, source=str(source), sha256=sha,
                           bytes=source.stat().st_size, action=action))
    return result


def materialize(plan, release, *, compress_new=False):
    no_reparse(release)
    for item in plan:
        target = no_reparse(release / relative_name(item["name"]))
        if target.exists():
            raise FileExistsError(f"Preserve existing output: {target}")
    for item in plan:
        source = no_reparse(item["source"])
        if digest(source) != item["sha256"]:
            raise ValueError(f"Source changed after planning: {source}")
        target = release / item["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if item["action"] == "hardlink":
            os.link(source, target)  # Fail closed; never silently duplicate a large tree.
        else:
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            if compress_new and os.name == "nt" and item["bytes"] >= MiB:
                subprocess.run(["compact.exe", "/C", "/I", "/Q", str(target)],
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if digest(target) != item["sha256"]:
            raise ValueError(f"Materialized file changed: {target}")


def audit_dependencies(inventory):
    names = [name.casefold() for name in inventory]
    patterns = [
        f"_internal/python{sys.version_info.major}{sys.version_info.minor}.dll",
        "_internal/onnxruntime/capi/*pybind*.pyd",
        "_internal/onnxruntime/capi/onnxruntime.dll",
        "_internal/onnxruntime/capi/onnxruntime_providers_shared.dll",
        "_internal/zxingcpp/*.pyd", "_internal/lupa/lua54*.pyd",
        "_internal/onnx/*onnx_cpp2py_export*.pyd", "_internal/ml_dtypes/*.pyd",
        "_internal/shapely.libs/*geos_c*.dll", "_internal/shapely.libs/geos-*.dll",
        "_internal/pyclipper/*.pyd", "_internal/rapidocr_onnxruntime/config.yaml",
        *[f"_internal/rapidocr_onnxruntime/models/{n}".casefold() for n in OCR_FILES],
    ]
    missing = [p for p in patterns if not any(fnmatch.fnmatchcase(n, p) for n in names)]
    if missing:
        raise ValueError(f"Missing frozen native libraries/models: {missing}")


def installed_versions():
    sys.path.insert(0, str(DEPS))
    versions = {name: importlib.metadata.version(name) for name in (*DEPENDENCIES, *SUPPORT_METADATA)}
    for name, expected in DEPENDENCIES.items():
        if versions[name] != expected:
            raise ValueError(f"Unexpected {name} version: {versions[name]} != {expected}")
        dist = importlib.metadata.distribution(name)
        if not Path(dist.locate_file("")).resolve().is_relative_to(DEPS):
            raise ValueError(f"New dependency comes from outside project: {name}")
    return versions


def filesystem_submodules(package):
    root = no_reparse(DEPS / package)
    modules = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        parts = relative.parent.parts if relative.name == "__init__.py" else relative.with_suffix("").parts
        modules.append(".".join((package, *parts)))
    return sorted(modules)


def render_spec(stage, modules):
    # Import hooks only when the parent explicitly authorizes an actual build.
    return f'''from pathlib import Path
import json
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata
datas = {[(str(SOURCE / "assets"), "assets"),
          (str(stage / "release-profile.json"), ".")]!r}
binaries = []
for package in ("onnxruntime", "onnx", "lupa", "zxingcpp", "pyclipper", "ml_dtypes", "shapely"):
    binaries += collect_dynamic_libs(package)
for package in ("rapidocr_onnxruntime", "onnx"):
    datas += collect_data_files(package, excludes=["**/test/**", "**/tests/**", "**/backend/**"])
for sibling in ("onnx.libs", "ml_dtypes.libs", "shapely.libs"):
    folder = Path({str(DEPS)!r}) / sibling
    if folder.is_dir():
        datas += [(str(p), sibling) for p in folder.iterdir() if p.is_file()]
for distribution in {list(DEPENDENCIES) + list(SUPPORT_METADATA)!r}:
    datas += copy_metadata(distribution)
hidden = {modules!r} + [
    "release_dependency_check", "lupa.lua54", "zxingcpp", "onnxruntime",
    "onnx", "onnx.onnx_cpp2py_export", "ml_dtypes", "pyclipper",
    "shapely.geometry", "shapely._geos", "serial", "serial.serialwin32",
    "serial.urlhandler.protocol_loop", "pymodbus.client", "pymodbus.framer",
    "google.protobuf", "flatbuffers", "coloredlogs", "humanfriendly"]
hidden += {filesystem_submodules("rapidocr_onnxruntime")!r}
a = Analysis([{str(TOOLS / "release_launcher.py")!r}],
    pathex={[str(SOURCE), str(DEPS), str(TOOLS)]!r},
    binaries=binaries, datas=datas, hiddenimports=hidden,
    excludes={sorted(EXCLUDED | {"tkinter", "_tkinter", "torch", "torchvision", "ultralytics", "tensorflow", "matplotlib", "pytest"})!r},
    noarchive=False, optimize=0)
Path({str(stage / "dependencies.json")!r}).write_text(
    json.dumps(list(a.binaries) + list(a.datas)), encoding="utf-8")
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True,
    name="AIVisionReplica", console=False, debug=False, strip=False, upx=False,
    disable_windowed_traceback=False, contents_directory="_internal")
'''


def runtime_inventory(base, manifest, runtime):
    inventory = {}
    for name in manifest["files"]:
        if name.startswith("runtime/"):
            inventory[name] = base / name
    for name in SAM_FILES:
        path = no_reparse(runtime / "models" / "sam" / name)
        if not path.is_file():
            raise FileNotFoundError(path)
        inventory[f"runtime/models/sam/{name}"] = path
    for name in ("README.md", "现场对照验证.md", "颜色与色差参数填写说明.md",
                 "training_jobs.py"):
        path = SOURCE / name
        if path.is_file():
            inventory[name] = path
        elif name == "training_jobs.py":
            raise FileNotFoundError(path)
    return inventory


def write_json(path, value):
    project_path(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def verify_compiled(stage, modules):
    from PyInstaller.archive.readers import CArchiveReader, ZlibArchiveReader
    work = stage / "work" / "AIVisionReplica"
    pyz = work / "PYZ-00.pyz"
    compiled = ZlibArchiveReader(str(pyz))
    for name in modules:
        path = SOURCE.joinpath(*name.split(".")).with_suffix(".py")
        if not path.is_file():
            path = SOURCE.joinpath(*name.split(".")) / "__init__.py"
        if name not in compiled.toc:
            raise ValueError(f"Missing compiled application module: {name}")
        code = compiled.extract(name)
        text = path.read_text(encoding="utf-8")
        if "\ufffd" in text or code != compile(
                text, code.co_filename, "exec", dont_inherit=True, optimize=0):
            raise ValueError(f"Compiled application differs from source: {name}")
    candidates = [path for path in (
        work / "AIVisionReplica.exe", stage / "dist" / "AIVisionReplica.exe") if path.is_file()]
    if len(candidates) != 1:
        raise ValueError("Expected one fresh executable from the build stage")
    executable = candidates[0]
    if CArchiveReader(str(executable)).extract("PYZ.pyz") != pyz.read_bytes():
        raise ValueError("Executable does not contain the verified PYZ")
    return executable


def check_space(required, label):
    free = shutil.disk_usage(ROOT).free
    if free < required + 128 * MiB:
        raise OSError(f"{label}: need {required + 128 * MiB} bytes including reserve, only {free} free")
    return free


def clean_environment(temp):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("PYTHON", "QT_", "QML", "PYSIDE", "VIRTUAL_ENV", "CONDA")):
            env.pop(key)
    env.update(TEMP=str(temp), TMP=str(temp), PYTHONDONTWRITEBYTECODE="1",
               PATH=str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"))
    return env


class ZipSizeCounter(io.RawIOBase):
    """Seekable ZIP destination that measures compressed bytes without storing them."""

    def __init__(self):
        super().__init__()
        self.position = self.size = 0

    def writable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        target = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if whence not in (0, 1, 2) or target < 0:
            raise ValueError("Invalid ZIP counter seek")
        self.position = target
        return target

    def write(self, data):
        self.position += len(data)
        self.size = max(self.size, self.position)
        return len(data)


def compressed_archive_size(release, files):
    counter = ZipSizeCounter()
    with zipfile.ZipFile(counter, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for path in files:
            output.write(no_reparse(path), str(Path(release.name) / path.relative_to(release)))
    return counter.size


def archive_release(release, stage, snapshot):
    """Separate opt-in phase; an existing release/ZIP is never overwritten."""
    archive = release.with_name(release.name + ".zip")
    source_zip = release.with_name(release.name + "-source.zip")
    if archive.exists() or source_zip.exists():
        raise FileExistsError("Preserve existing release/source archives")
    files = sorted(p for p in release.rglob("*") if p.is_file())
    print("Measuring compressed archive size before creating output", flush=True)
    required = compressed_archive_size(release, files)
    check_space(required + 16 * MiB, "Measured archive plus source-package allowance")
    print(f"Archive budget verified: {required} compressed bytes", flush=True)
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for path in files:
            output.write(no_reparse(path), str(Path(release.name) / path.relative_to(release)))
    with zipfile.ZipFile(source_zip, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for name, expected in snapshot.items():
            path = SOURCE / name
            if digest(path) != expected:
                raise ValueError(f"Source changed before archive: {name}")
            output.write(path, str(Path("avision_replica") / name))
        for name in ("build_full_dependencies_release.py", "release_launcher.py",
                     "release_dependency_check.py", "verify_full_dependencies_release.py",
                     "test_full_dependencies_release.py", "verify_release_qr.py", "full-dependencies-release-plan.md"):
            output.write(TOOLS / name, str(Path("tooling") / name))
    write_json(stage / "archives.json", {
        "zip": str(archive), "sha256": digest(archive), "bytes": archive.stat().st_size,
        "source_zip": str(source_zip), "source_sha256": digest(source_zip)})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--base-archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--evidence", type=Path,
                        default=ROOT / "测试与验证" / "full-completion-2026-11-17" / "release")
    parser.add_argument("--build", action="store_true", help="Explicit build authorization; default is a read-only plan")
    parser.add_argument("--expected-version", default=read_version())
    parser.add_argument("--archive", action="store_true", help="Also create ZIPs after the frozen self-check passes")
    parser.add_argument("--allow-same-version", action="store_true",
                        help="Explicitly rebuild the base version into a new destination")
    parser.add_argument("--compress-new", action="store_true", help="NTFS-compress only newly copied large files")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    base, archive, runtime = (project_path(p) for p in (args.base, args.base_archive, args.runtime))
    evidence = project_path(args.evidence)
    if not evidence.is_relative_to(ROOT / "测试与验证"):
        raise ValueError("Build evidence must be in this project's validation directory")
    version = read_version()
    manifest = verify_base(base, archive)
    versions = installed_versions()
    modules = source_modules()
    snapshot = source_snapshot()
    runtime_files = runtime_inventory(base, manifest, runtime)
    runtime_plan = plan_files(runtime_files, base, manifest)
    # All new wheel bytes plus a bounded build workspace. Exact counts follow Analysis.
    new_bytes = 0
    for name in DEPENDENCIES:
        dist = importlib.metadata.distribution(name)
        new_bytes += sum(Path(dist.locate_file(p)).stat().st_size for p in dist.files or []
                         if Path(dist.locate_file(p)).is_file())
    copy_bytes = sum(i["bytes"] for i in runtime_plan if i["action"] == "copy")
    report = dict(mode="build" if args.build else "plan-only", source_version=version,
                  expected_version=args.expected_version, base=str(base),
                  base_manifest_matches_published_archive=True,
                  dependency_versions=versions, application_modules=modules,
                  training_worker_at_release_root=True,
                  free_bytes=shutil.disk_usage(ROOT).free,
                  new_wheel_bytes=new_bytes, runtime_copy_bytes=copy_bytes,
                  estimated_build_budget_bytes=new_bytes + copy_bytes + 256 * MiB,
                  budget_note="Estimate before Analysis; exact copy budget enforced afterward. ZIP is a separate worst-case check.",
                  archive_requested=args.archive, source_snapshot=snapshot)
    report["minimum_prebuild_free_bytes"] = report["estimated_build_budget_bytes"] + 128 * MiB
    report["build_blockers"] = []
    if (version != args.expected_version or
            (version == manifest["version"] and not args.allow_same_version)):
        report["build_blockers"].append("Source version must match the new expected version")
    if report["free_bytes"] < report["minimum_prebuild_free_bytes"]:
        report["build_blockers"].append("Insufficient free disk space for the provisional build budget")
    if not args.build:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    require_new_version(version, manifest["version"], args.expected_version,
                        allow_same=args.allow_same_version)
    stage = evidence / f"build-{version}"
    release = ROOT / "交付物" / f"AIVisionReplica-{version}"
    for path in (stage, release, release.with_name(release.name + ".zip"),
                 release.with_name(release.name + "-source.zip")):
        project_path(path)
        if path.exists():
            raise FileExistsError(f"Preserve existing output: {path}")
    check_space(report["estimated_build_budget_bytes"], "Pre-build budget")
    stage.mkdir(parents=True)
    for name in ("tmp", "cache"):
        (stage / name).mkdir()
    write_json(stage / "preflight.json", report)
    write_json(stage / "release-profile.json",
               {"version": version, "dependencies": versions, "modules": modules})
    (stage / "AIVisionReplica.spec").write_text(render_spec(stage, modules), encoding="utf-8")
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(DEPS), PYINSTALLER_CONFIG_DIR=str(stage / "cache"),
               TEMP=str(stage / "tmp"), TMP=str(stage / "tmp"))
    with (stage / "build.log").open("x", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm",
                        "--distpath", str(stage / "dist"), "--workpath", str(stage / "work"),
                        str(stage / "AIVisionReplica.spec")],
                       cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if snapshot != source_snapshot():
        raise ValueError("Application source/assets changed during build")
    executable = verify_compiled(stage, modules)
    dependencies = json.loads((stage / "dependencies.json").read_text(encoding="utf-8"))
    inventory = dependency_inventory(prefer_base_runtime(dependencies, base))
    audit_dependencies(inventory)
    inventory.update(runtime_files)
    inventory["AIVisionReplica.exe"] = executable
    plan = plan_files(inventory, base, manifest)
    write_json(stage / "file-plan.json", plan)
    check_space(sum(i["bytes"] for i in plan if i["action"] == "copy"), "Exact copy budget")
    materialize(plan, release, compress_new=args.compress_new)
    # The only child is the NEW release executable. No process enumeration/termination.
    with (stage / "self-check.log").open("x", encoding="utf-8") as log:
        subprocess.run([str(release / "AIVisionReplica.exe"), "--dependency-self-check",
                        "--runtime", str(release / "runtime"),
                        "--report", str(stage / "dependency-self-check.json")],
                       cwd=stage, env=clean_environment(stage / "tmp"),
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
    check = json.loads((stage / "dependency-self-check.json").read_text(encoding="utf-8"))
    if not check.get("ok") or not check.get("frozen"):
        raise ValueError("Frozen dependency self-check failed")
    from verify_release_qr import verify_release_qr
    qr_check = verify_release_qr(release, stage / "qr-recipe-check")
    if snapshot != source_snapshot():
        raise ValueError("Source changed before release completion")
    verify_base(base, archive)
    result_manifest = dict(version=version, gui_framework=manifest.get("gui_framework"),
                           camera_sdk=manifest.get("camera_sdk"), dependency_versions=versions,
                           build_method="Fresh Analysis/PYZ/EXE; verified immutable hardlinks; new dependencies copied",
                           build_base=str(base), source_snapshot_sha256=snapshot, qr_backend_check=qr_check,
                           source_sha256={k: v for k, v in snapshot.items() if k.endswith(".py")},
                           source_assets_sha256={k: v for k, v in snapshot.items() if k.startswith("assets/")},
                           files={i["name"]: i["sha256"] for i in plan})
    # Verify again after executing checks to detect accidental runtime mutation.
    for name, expected in result_manifest["files"].items():
        if digest(release / name) != expected:
            raise ValueError(f"Packaged file changed during self-check: {name}")
    write_json(release / "manifest.json", result_manifest)
    write_json(stage / "build-result.json", dict(
        version=version, release=str(release), frozen_self_check_passed=True,
        hardlink_bytes=sum(i["bytes"] for i in plan if i["action"] == "hardlink"),
        copy_bytes=sum(i["bytes"] for i in plan if i["action"] == "copy"),
        compiled_modules=modules))
    if args.archive:
        archive_release(release, stage, snapshot)
    print(json.dumps({"release": str(release), "evidence": str(stage),
                      "archive_created": args.archive}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
