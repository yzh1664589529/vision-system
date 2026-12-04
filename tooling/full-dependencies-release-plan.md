# Full Dependency Release Preparation

Status updated 2026-11-18: the `.3` release was built and passed its real frozen
dependency self-check. The retained successful build is under
`full-completion-2026-11-17/release-final/build-2026.11.17.3`.
Standalone workflow/ZIP evidence is recorded separately.

## Scope and Entry Points

- `build_full_dependencies_release.py`: read-only plan by default; explicit
  `--build` produces a new EXE and directory using Analysis/PYZ/EXE, without
  a duplicate COLLECT directory.
- `release_launcher.py`: calls `multiprocessing.freeze_support()` before
  diagnostics, argument parsing, or application imports. Normal launch executes
  the application's `app` module. Parent's `app.py` also now calls
  `freeze_support()` before importing `replica_cli`.
- `release_dependency_check.py`: embedded offline functional checks.
- `verify_full_dependencies_release.py`: runs the new EXE in an isolated clone
  with development Python/Qt environment variables removed and a Windows-only
  PATH. It can verify ZIP contents without extracting another full copy.
- `test_full_dependencies_release.py`: focused tooling tests only.

Existing release builders, application source, `.2` archives and the old EXE
process are not modified. These tools never enumerate or terminate old processes.

## Included Content

Pinned project dependencies: ONNX Runtime 1.32.0, ONNX 1.23.2, ZXing-C++ 3.1.1,
Lupa 2.8 (explicit Lua 5.4 extension), RapidOCR 1.4.4, pyserial 3.5,
pymodbus 3.16.2, Shapely 2.2.0, pyclipper 1.4.0, ml_dtypes 0.7.0,
protobuf 6.33.6, flatbuffers 25.12.19, coloredlogs 15.0.1 and humanfriendly 10.0.
Their distribution metadata is collected, along with existing NumPy, OpenCV,
Pillow, PyYAML, Qt and shiboken metadata.

Collection explicitly covers ONNX Runtime provider DLLs, `.libs` sibling
directories, Lua's dynamically imported `lupa.lua54`, serial's loopback handler,
RapidOCR configuration and all three bundled ONNX models. Both supplied SAM
encoder/decoder pairs are added under `runtime/models/sam`.

Application module discovery includes every current `.py` module, including
future additions before the build, except the four retired Tk UI modules.
`app`, `inspection_cycle`, `production_triggers`, `qt_workflow_dialog`,
`qt_recognition_tools`, image sequence modules and training modules are covered.
`training_jobs.py` is also copied beside the EXE for TrainingRunner's subprocess.

Training intentionally continues to use the user's configured external Python
and local training dependencies. Torch, Torchvision and Ultralytics are excluded
from the GUI bundle, as required by that existing worker design. Packaging the
worker does not claim a bundled training environment or a completed training run.

## File and Disk Rules

The default base is the corrected `.2` validation extraction. Its complete
manifest inventory is checked against file hashes, and its manifest bytes must
match the published `.2` ZIP. Reuse is allowed only for identical immutable
runtime files. New or changed dependencies are copied. Recipe/configuration
files and the EXE are always copied. Stale `_internal` files are not carried
forward. No junctions or symlinks are accepted.

Nothing overwrites existing releases, archives, staging directories or evidence.
There is no implicit resume. A failed stage remains available for inspection.
`--compress-new` applies NTFS compression only to newly copied files of at least
1 MiB; it never compresses shared hardlinks or recurses through the base.

Planning measured about 116 MB of new wheel content and 102 MB of copied runtime
content (including SAM and mutable sample programs). The provisional build
budget is about 487 MB plus a 128 MiB free-space reserve. Analysis determines the
exact new/changed dependency copy budget before materialization. New NumPy or
OpenCV bytes may increase the exact copy budget.

Disk availability changed substantially during concurrent work. Re-run the plan
immediately before build. ZIP creation is a separate phase: an actual compression
pass into a seekable byte counter measures the required size without creating a
temporary archive. Space is checked for that size, a 16 MiB source-package allowance,
and the existing 128 MiB reserve. Do not delete `.2` or shared baseline resources.

## Commands

Run from the project root. All output paths below stay inside this project.

Read-only preflight, permitted while the parent finishes integration:

```powershell
& 'C:\Users\Administrator\AppData\Local\Programs\Python\Python311\python.exe' '工具\build_full_dependencies_release.py'
```

Only after the parent authorizes building and bumps `.3`:

```powershell
& 'C:\Users\Administrator\AppData\Local\Programs\Python\Python311\python.exe' '工具\build_full_dependencies_release.py' --build --expected-version 2026.11.17.3 --compress-new
```

This automatically runs the new EXE's dependency self-check. A valid manifest
is written only after that check, fresh source comparisons and base verification.
The build stage is `测试与验证/full-completion-2026-11-17/release/build-2026.11.17.3`.

Independent standalone check, then archive creation when space permits:

```powershell
& 'C:\Users\Administrator\AppData\Local\Programs\Python\Python311\python.exe' '工具\verify_full_dependencies_release.py' --release '交付物\AIVisionReplica-2026.11.17.3' --evidence '测试与验证\full-completion-2026-11-17\release-standalone' --create-archives
```

Omit `--create-archives` to verify the EXE first with minimal disk use. Later use
a new evidence directory when creating archives. Existing ZIPs may be checked
with `--zip '交付物\AIVisionReplica-2026.11.17.3.zip'`.

## Acceptance Checks

1. Tooling tests must pass: hash-based reuse/copy, mutable recipe isolation,
   output preservation, source mutation detection, path/collision rejection,
   version guard, new-module discovery, training worker placement, dependency
   inclusion, and corrupt ZIP detection.
2. EXE report must state `frozen: true`, `ok: true`. Source-mode success is
   explicitly rejected as standalone evidence.
3. ONNX constructs, validates and executes a real in-memory Add graph.
4. ZXing encodes and decodes both QR and Data Matrix fixtures.
5. Shapely and pyclipper calculate a known polygon intersection.
6. pyserial exchanges bytes through `loop://`; pymodbus converts registers.
   Neither check connects to production hardware or network endpoints.
7. Lua54 executes native code and `script_rules.filter_barcode` uses a real
   spawned worker. A recursive GUI launch, missing extension or spawn failure
   fails the check.
8. RapidOCR detects and recognizes the generated `TEST 123` image; its detector,
   classifier and recognizer all execute from bundled model files.
9. Both supplied SAM pairs execute point/box prompts and return nontrivial
   uint8 masks. Their weight hashes and foreground counts are recorded.
10. All application/dependency module origins must be under the frozen bundle;
    pinned distribution versions must match. TrainingRunner must resolve its
    worker beside the actual EXE.
11. The standalone clone uses ordinary files and hardlinks, no junctions.
    Verify its and the original release's manifests after execution.
12. Parent separately verifies GUI workflows, recipe integration, export, and
    any opt-in production I/O. These packaging checks do not claim field tests.

## Preparation Evidence

`工具/release-preparation-evidence/source-dependency-check.json` records eight
passing source-mode groups, including actual OCR, spawned Lua and both SAM pairs.
It correctly reports `frozen: false`; no standalone EXE test is claimed yet.
Tooling test/preflight evidence is retained in that same small directory.
