"""Tooling-only tests. Temporary fixtures always stay in this project."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

TOOLS = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "python-deps"))
sys.path.insert(0, str(TOOLS.parent / "交付物" / "avision_replica"))
sys.path.insert(0, str(TOOLS.parent / "avision_replica"))
if importlib.util.find_spec("build_full_dependencies_release"):
    import build_full_dependencies_release as builder
else:
    builder = None


class BuilderTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(builder, "Full dependency builder is not implemented")
        self.temp = tempfile.TemporaryDirectory(prefix="release-test-", dir=TOOLS)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / "base"
        self.base.mkdir()
        self.fresh = self.root / "fresh"
        self.fresh.mkdir()

    def file(self, root, name, data=b"fixture"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def manifest(self, files):
        value = {"version": "2026.11.17.2",
                 "files": {n: builder.digest(self.base / n) for n in files}}
        (self.base / "manifest.json").write_text(json.dumps(value), encoding="utf-8")
        return value

    def test_identical_runtime_is_hardlinked_changed_and_new_files_are_copied(self):
        names = ["_internal/same.dll", "_internal/changed.dll", "_internal/stale.dll"]
        for name in names:
            self.file(self.base, name, b"old")
        manifest = self.manifest(names)
        same = self.file(self.fresh, "same.dll", b"old")
        changed = self.file(self.fresh, "changed.dll", b"new")
        added = self.file(self.fresh, "new.dll", b"added")
        plan = builder.plan_files(
            {"_internal/same.dll": same, "_internal/changed.dll": changed,
             "_internal/new.dll": added}, self.base, manifest)
        self.assertEqual({p["name"]: p["action"] for p in plan},
                         {"_internal/same.dll": "hardlink",
                          "_internal/changed.dll": "copy", "_internal/new.dll": "copy"})
        target = self.root / "release"
        builder.materialize(plan, target)
        self.assertTrue(os.path.samefile(target / names[0], self.base / names[0]))
        self.assertFalse(os.path.samefile(target / names[1], self.base / names[1]))
        self.assertEqual((self.base / names[1]).read_bytes(), b"old")
        self.assertFalse((target / names[2]).exists())

    def test_verified_base_crt_replaces_only_the_four_host_runtime_files(self):
        names = ["msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"]
        toc = []
        for name in names:
            base_file = self.file(self.base, f"_internal/{name}", b"verified-" + name.encode())
            host_file = self.file(self.fresh, name, b"host-" + name.encode())
            toc.append([name, str(host_file), "BINARY"])
        python = self.file(self.fresh, "python312.dll", b"host-python")
        toc.append(["python312.dll", str(python), "BINARY"])

        resolved = builder.prefer_base_runtime(toc, self.base)

        self.assertEqual([Path(entry[1]) for entry in resolved[:4]],
                         [self.base / "_internal" / name for name in names])
        self.assertEqual(resolved[4][1], str(python))
        with self.assertRaisesRegex(ValueError, "runtime"):
            builder.prefer_base_runtime(toc[:3], self.base)

    def test_mutable_recipes_are_never_hardlinked(self):
        name = "runtime/prog/demo/Prog.xml"
        path = self.file(self.base, name)
        plan = builder.plan_files({name: path}, self.base, self.manifest([name]))
        self.assertEqual(plan[0]["action"], "copy")

    def test_zip_budget_matches_real_compression_without_temporary_archive(self):
        files = [self.file(self.fresh, "compressible.txt", b"repeat\n" * 10000),
                 self.file(self.fresh, "random.bin", os.urandom(8192))]
        measured = builder.compressed_archive_size(self.fresh, files)
        archive = self.root / "budget.zip"
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as output:
            for path in files:
                output.write(path, str(Path(self.fresh.name) / path.relative_to(self.fresh)))
        self.assertEqual(measured, archive.stat().st_size)

    def test_compiled_check_uses_source_flags_and_no_collect_executable(self):
        source = self.file(self.root, "source/fixture.py", b"x: int = 1\n")
        stage = self.root / "stage"
        pyz = self.file(stage, "work/AIVisionReplica/PYZ-00.pyz", b"pyz")
        executable = self.file(stage, "work/AIVisionReplica/AIVisionReplica.exe", b"exe")
        compiled = Mock(toc={"fixture": object()})
        compiled.extract.return_value = compile(
            source.read_text(encoding="utf-8"), str(source), "exec", dont_inherit=True)
        archive = Mock()
        archive.extract.return_value = pyz.read_bytes()
        with patch.object(builder, "SOURCE", source.parent), \
                patch("PyInstaller.archive.readers.ZlibArchiveReader", return_value=compiled), \
                patch("PyInstaller.archive.readers.CArchiveReader", return_value=archive):
            self.assertEqual(builder.verify_compiled(stage, ["fixture"]), executable)
            source.write_text("x: int = 2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs"):
                builder.verify_compiled(stage, ["fixture"])

    def test_source_change_between_plan_and_copy_is_rejected(self):
        file = self.file(self.fresh, "new.dll")
        plan = builder.plan_files({"_internal/new.dll": file}, self.base,
                                  self.manifest([]))
        file.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "changed"):
            builder.materialize(plan, self.root / "release")

    def test_existing_destination_is_never_overwritten(self):
        file = self.file(self.fresh, "new.dll")
        plan = builder.plan_files({"_internal/new.dll": file}, self.base,
                                  self.manifest([]))
        target = self.root / "release"
        protected = self.file(target, "_internal/new.dll", b"protected")
        with self.assertRaises(FileExistsError):
            builder.materialize(plan, target)
        self.assertEqual(protected.read_bytes(), b"protected")

    def test_paths_cannot_escape_or_collide_on_windows(self):
        file = self.file(self.fresh, "x")
        for name in ("../escape", "C:/outside", "/absolute", "x:stream", "a/../../b",
                     "a/./b", "a//b", "NUL", "folder./file", "a\\..\\b"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                builder.dependency_inventory([[name, str(file), "DATA"]])
        with self.assertRaisesRegex(ValueError, "collision"):
            builder.dependency_inventory([["a.dll", str(file), "BINARY"],
                                          ["A.DLL", str(self.file(self.fresh, "y", b"other")), "DATA"]])
        with self.assertRaises(ValueError):
            builder.dependency_inventory([["a", str(file), "SYMLINK"]])
        with self.assertRaises(ValueError):
            builder.dependency_inventory([["a", str(file), "DATA"],
                                          ["a/b", str(file), "DATA"]])

    def test_identical_case_insensitive_hook_duplicates_are_deduplicated(self):
        file = self.file(self.fresh, "x")
        inventory = builder.dependency_inventory([
            ["shapely.libs/geos.dll", str(file), "DATA"],
            ["Shapely.libs/geos.dll", str(file), "DATA"]])
        self.assertEqual(len(inventory), 1)

    def test_base_integrity_and_published_archive_identity(self):
        name = "_internal/x.dll"
        self.file(self.base, name)
        self.manifest([name])
        archive = self.root / "published.zip"
        with zipfile.ZipFile(archive, "x") as output:
            output.write(self.base / "manifest.json", "AIVisionReplica/manifest.json")
        builder.verify_base(self.base, archive)
        (self.base / name).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "base"):
            builder.verify_base(self.base, archive)

    def test_manifest_symlink_is_rejected(self):
        original = self.file(self.fresh, "manifest.json", b'{"files":{}}')
        try:
            os.symlink(original, self.base / "manifest.json")
        except OSError as exc:
            self.skipTest(f"Host does not permit symlink creation: {exc}")
        with self.assertRaisesRegex(ValueError, "Reparse"):
            builder.verify_base(self.base)

    def test_flat_update_manifest_verifies_the_entire_base(self):
        name = "_internal/x.dll"
        self.file(self.base, name)
        expected = self.manifest([name])
        archive = self.root / "published-update.zip"
        with zipfile.ZipFile(archive, "x") as output:
            output.write(self.base / "manifest.json", "manifest.json")
        self.assertEqual(builder.verify_base(self.base, archive), expected)
        (self.base / name).write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "base release file"):
            builder.verify_base(self.base, archive)

    def test_flat_update_rejects_mismatched_or_ambiguous_manifests(self):
        self.manifest([])
        for case in ("mismatch", "ambiguous"):
            with self.subTest(case=case):
                archive = self.root / f"{case}.zip"
                with zipfile.ZipFile(archive, "x") as output:
                    if case == "mismatch":
                        output.writestr("manifest.json", b"{}")
                    else:
                        output.write(self.base / "manifest.json", "manifest.json")
                        output.write(self.base / "manifest.json", "AIVisionReplica/manifest.json")
                with self.assertRaisesRegex(ValueError, "published ZIP"):
                    builder.verify_base(self.base, archive)

    def test_version_is_read_without_importing_engine(self):
        engine = self.file(self.fresh, "engine.py",
                           b'raise RuntimeError("must not import")\nBUILD_VERSION = "2026.11.17.3"\n')
        self.assertEqual(builder.read_version(engine), "2026.11.17.3")
        with self.assertRaises(ValueError):
            builder.require_new_version("2026.11.17.2", "2026.11.17.2", "2026.11.17.3")
        with self.assertRaises(ValueError):
            builder.require_new_version("2026.11.17.1", "2026.11.17.2", "2026.11.17.1")

    def test_module_inventory_includes_new_source_and_app(self):
        for name in ("app.py", "sam_inference.py", "recognition.py", "script_rules.py",
                     "future_module.py", "qt_workflow_dialog.py", "viscore/__init__.py",
                     "viscore/preprocess.py", "legacy_app.py"):
            self.file(self.fresh, name, b"pass\n")
        modules = builder.source_modules(self.fresh)
        self.assertTrue({"app", "sam_inference", "recognition", "script_rules",
                         "future_module", "qt_workflow_dialog", "viscore.preprocess"} <= set(modules))
        self.assertNotIn("legacy_app", modules)

    def test_semantic_version_reset_and_future_releases(self):
        engine = self.file(self.fresh, "engine.py", b'BUILD_VERSION = "1.0.0"\n')
        self.assertEqual(builder.read_version(engine), "1.0.0")
        builder.require_new_version("1.0.0", "2026.11.25.5", "1.0.0")
        builder.require_new_version("1.0.1", "1.0.0", "1.0.1")
        builder.require_new_version("1.1.0", "1.0.9", "1.1.0")
        for version, base, expected in (
                ("1.0.0", "1.0.0", "1.0.0"),
                ("1.0.0", "1.0.1", "1.0.0"),
                ("1.0.0", "2026.11.25.5", "1.0.1"),
                ("1.0.1", "2026.11.25.5", "1.0.1"),
                ("2026.11.26.1", "1.0.0", "2026.11.26.1"),
                ("1.0", "1.0.0", "1.0"),
                ("1.0.0", "invalid", "1.0.0")):
            with self.subTest(version=version, base=base), self.assertRaises(ValueError):
                builder.require_new_version(version, base, expected)

    def test_same_version_rebuild_requires_explicit_option(self):
        with self.assertRaises(ValueError):
            builder.require_new_version("1.0.10", "1.0.10", "1.0.10")
        args = builder.parse_args(["--allow-same-version"])
        self.assertTrue(args.allow_same_version)
        builder.require_new_version("1.0.10", "1.0.10", "1.0.10", allow_same=True)
        with self.assertRaises(ValueError):
            builder.require_new_version("1.0.9", "1.0.10", "1.0.9", allow_same=True)

    def test_isolated_verifier_accepts_followup_semantic_versions(self):
        import verify_full_dependencies_release as verifier
        with patch.object(builder, "verify_base", return_value={"version": "1.0.1", "files": {}}), \
                patch.object(builder, "plan_files", side_effect=RuntimeError("version accepted")):
            with self.assertRaisesRegex(RuntimeError, "version accepted"):
                verifier.main(["--release", str(self.base),
                               "--evidence", str(TOOLS.parent / "测试与验证" / self.root.name)])

    def test_spec_collects_dynamic_imports_models_and_metadata_without_collect(self):
        spec = builder.render_spec(self.root, ["app", "sam_inference"])
        compile(spec, "<spec>", "exec")
        for required in ("lupa.lua54", "serial.urlhandler.protocol_loop",
                         "rapidocr_onnxruntime", "collect_dynamic_libs", "copy_metadata",
                         "release_dependency_check", "dependencies.json"):
            self.assertIn(required, spec)
        self.assertNotIn("COLLECT(", spec)
        self.assertIn("upx=False", spec)

    def test_ocr_submodules_are_discovered_from_files_without_importing_the_package(self):
        package = self.root / "rapidocr_onnxruntime"
        self.file(self.root, "rapidocr_onnxruntime/__init__.py", b"")
        self.file(self.root, "rapidocr_onnxruntime/main.py", b"")
        self.file(self.root, "rapidocr_onnxruntime/utils/__init__.py", b"")
        self.file(self.root, "rapidocr_onnxruntime/utils/infer_engine.py", b"")
        with patch.object(builder, "DEPS", self.root):
            self.assertEqual(builder.filesystem_submodules("rapidocr_onnxruntime"), [
                "rapidocr_onnxruntime", "rapidocr_onnxruntime.main",
                "rapidocr_onnxruntime.utils", "rapidocr_onnxruntime.utils.infer_engine"])
        spec = builder.render_spec(self.root, ["app"])
        self.assertIn("hidden += ['rapidocr_onnxruntime'", spec)
        self.assertNotIn('collect_submodules("rapidocr_onnxruntime")', spec)

    def test_release_audit_rejects_missing_ocr_or_native_resources(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            builder.audit_dependencies({})

    def test_release_audit_accepts_current_python_runtime(self):
        python_dll = f"_internal/python{sys.version_info.major}{sys.version_info.minor}.dll"
        names = [
            python_dll, "_internal/onnxruntime/capi/pybind11_state.pyd",
            "_internal/onnxruntime/capi/onnxruntime.dll",
            "_internal/onnxruntime/capi/onnxruntime_providers_shared.dll",
            "_internal/zxingcpp/zxingcpp.pyd", "_internal/lupa/lua54.pyd",
            "_internal/onnx/onnx_cpp2py_export.pyd", "_internal/ml_dtypes/ext.pyd",
            "_internal/shapely.libs/geos_c.dll", "_internal/shapely.libs/geos-any.dll",
            "_internal/pyclipper/pyclipper.pyd", "_internal/rapidocr_onnxruntime/config.yaml",
            *[f"_internal/rapidocr_onnxruntime/models/{name}" for name in builder.OCR_FILES],
        ]
        builder.audit_dependencies(dict.fromkeys(names))

    def test_default_cli_is_plan_only(self):
        args = builder.parse_args([])
        self.assertFalse(args.build)
        self.assertFalse(args.archive)

    def test_training_worker_source_is_packaged_next_to_executable(self):
        runtime = self.root / "runtime"
        for name in builder.SAM_FILES:
            self.file(runtime, f"models/sam/{name}")
        inventory = builder.runtime_inventory(self.base, self.manifest([]), runtime)
        self.assertEqual(inventory["training_jobs.py"], builder.SOURCE / "training_jobs.py")
        self.assertIn("runtime/models/sam/mobile_sam.onnx", inventory)

    def test_training_frameworks_are_not_accidentally_frozen(self):
        # TrainingRunner deliberately uses a user-selected external interpreter.
        spec = builder.render_spec(self.root, ["training_jobs"])
        self.assertIn("'ultralytics'", spec.rsplit("excludes=", 1)[1])
        self.assertIn("'torchvision'", spec.rsplit("excludes=", 1)[1])

    def test_zip_verifier_checks_bytes_without_extracting(self):
        self.assertIsNotNone(importlib.util.find_spec("verify_full_dependencies_release"),
                             "Standalone release verifier is not implemented")
        from verify_full_dependencies_release import verify_archive
        self.file(self.base, "_internal/a.dll")
        self.manifest(["_internal/a.dll"])
        archive = self.root / "release.zip"
        with zipfile.ZipFile(archive, "x") as output:
            for path in self.base.rglob("*"):
                if path.is_file():
                    output.write(path, f"{self.base.name}/{path.relative_to(self.base).as_posix()}")
        verify_archive(self.base, archive)
        corrupt = self.root / "bad.zip"
        with zipfile.ZipFile(corrupt, "x") as output:
            output.write(self.base / "manifest.json", f"{self.base.name}/manifest.json")
            output.writestr(f"{self.base.name}/_internal/a.dll", b"wrong")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_archive(self.base, corrupt)

    def test_snapshot_detects_changed_deleted_and_added_source(self):
        self.file(self.fresh, "a.py")
        before = builder.source_snapshot(self.fresh)
        self.file(self.fresh, "b.py")
        self.assertNotEqual(before, builder.source_snapshot(self.fresh))

    def test_virtual_environment_is_excluded_from_source_collection(self):
        self.file(self.fresh, "app.py")
        self.file(self.fresh, ".venv/Lib/site-packages/dependency.py")
        self.file(self.fresh, ".venv/README.md")
        self.assertEqual(builder.source_modules(self.fresh), ["app"])
        self.assertEqual(set(builder.source_snapshot(self.fresh)), {"app.py"})


class FakeCameraManager:
    def __init__(self, runtime, devices):
        self.runtime = runtime
        self.devices = devices
        self.connected = False
        self.cleanup_pending = False
        self.live_active = False
        self.device = None

    def enumerate_devices(self, backend):
        return list(self.devices)

    def connect(self, device):
        self.device = device
        self.connected = True

    def disconnect(self):
        if getattr(self, "fail_disconnect", False):
            self.cleanup_pending = True
            raise RuntimeError("cleanup failed")
        self.connected = False

    def stop_live(self):
        self.live_active = False

    def get_parameters(self):
        return {}

    def capture_preview(self, timeout_ms=2000):
        import numpy as np
        from camera_backend import CameraFrame
        return CameraFrame(np.zeros((2, 2, 3), dtype=np.uint8), {})


class CameraSessionTests(unittest.TestCase):
    def test_open_channels_survive_restart_and_close_but_not_explicit_disconnect(self):
        from camera_backend import CameraDevice
        from camera_session import CameraSession
        devices = [
            CameraDevice(identifier="camera-a", serial="A", physical_id="usb-a"),
            CameraDevice(identifier="camera-b", serial="B", physical_id="usb-b"),
        ]
        factory = lambda runtime: FakeCameraManager(runtime, devices)
        with tempfile.TemporaryDirectory(prefix="camera-session-", dir=TOOLS) as temporary:
            settings = Path(temporary) / "camera-settings.json"
            session = CameraSession(None, settings, manager_factory=factory)
            session.set_count(2)
            session.scan()
            session.bind(1, "camera-a")
            session.bind(2, "camera-b")
            session.connect([1])
            session.connect([2])
            self.assertEqual(json.loads(settings.read_text(encoding="utf-8"))["open_channels"], [1, 2])

            session.disconnect([1])
            self.assertEqual(json.loads(settings.read_text(encoding="utf-8"))["open_channels"], [2])
            session.disconnect(remember=False)
            restored = CameraSession(None, settings, manager_factory=factory)
            self.assertEqual(restored.auto_connect_channels, [2])

            session.disconnect([2])
            restored = CameraSession(None, settings, manager_factory=factory)
            self.assertEqual(restored.auto_connect_channels, [])

    def test_rollback_restores_previous_open_channels(self):
        from camera_backend import CameraDevice
        from camera_session import CameraSession
        devices = [
            CameraDevice(identifier="camera-a", serial="A", physical_id="usb-a"),
            CameraDevice(identifier="camera-b", serial="B", physical_id="usb-b"),
        ]
        factory = lambda runtime: FakeCameraManager(runtime, devices)
        with tempfile.TemporaryDirectory(prefix="camera-rollback-", dir=TOOLS) as temporary:
            settings = Path(temporary) / "camera-settings.json"
            session = CameraSession(None, settings, manager_factory=factory)
            session.set_count(2)
            session.scan()
            session.bind(1, "camera-a")
            session.bind(2, "camera-b")
            session.connect([1])
            session.rollback_connect()
            self.assertEqual(CameraSession(None, settings, manager_factory=factory).auto_connect_channels, [])

            session.connect([1])
            session.connect([2])
            session.rollback_connect()
            self.assertEqual(CameraSession(None, settings, manager_factory=factory).auto_connect_channels, [1])

    def test_explicit_disconnect_forgets_channel_even_if_cleanup_fails(self):
        from camera_backend import CameraDevice
        from camera_session import CameraSession
        device = CameraDevice(identifier="camera-a", serial="A", physical_id="usb-a")
        factory = lambda runtime: FakeCameraManager(runtime, [device])
        with tempfile.TemporaryDirectory(prefix="camera-disconnect-", dir=TOOLS) as temporary:
            settings = Path(temporary) / "camera-settings.json"
            session = CameraSession(None, settings, manager_factory=factory)
            session.scan()
            session.bind(1, "camera-a")
            session.connect([1])
            session.managers[1].fail_disconnect = True
            with self.assertRaisesRegex(Exception, "cleanup failed"):
                session.disconnect([1])
            self.assertEqual(CameraSession(None, settings, manager_factory=factory).auto_connect_channels, [])

    def test_restore_connects_all_saved_channels_once(self):
        from engine import ProgramSpec, WindowSpec
        from qt_app import MainWindow
        connected = []
        session = type("Session", (), {})()
        session.auto_connect_channels = [1, 2]
        session.managers = {}
        session.live_active = False
        session.scan = lambda: None
        session.connect = lambda channels, cancel=None: connected.extend(channels) or {}
        window = type("Window", (), {})()
        window.current_program = ProgramSpec(
            "demo", Path("Prog.xml"),
            [WindowSpec("window-1", "", 1, "AVERAGE", "PRIMAL", (0, 0, 10, 10), camera=1)],
            camera_count=2)
        window.session = session
        window.frames = {}
        window.channel = 1
        window.current_image = None
        window.capture_context = {}
        window.jobs = type("Jobs", (), {"busy": False})()
        window._closing = window._live = window._monitoring = False
        window._auto_connect_attempted = set()
        window._idle = lambda: MainWindow._idle(window)
        window._set_state = lambda state, detail: None
        window._accept_frames = lambda frames: None
        window._submit = lambda kind, work, accepted: work(None, None)

        MainWindow._restore_camera_connections(window)
        MainWindow._restore_camera_connections(window)
        self.assertEqual(connected, [1, 2])

    def test_restore_connects_channels_when_program_has_no_enabled_windows(self):
        from engine import ProgramSpec
        from qt_app import MainWindow
        connected = []
        window = type("Window", (), {})()
        window.current_program = ProgramSpec("empty", Path("Prog.xml"), [], camera_count=0)
        window.session = type("Session", (), {
            "auto_connect_channels": [1], "managers": {}, "live_active": False})()
        window.session.scan = lambda: None
        window.session.connect = lambda channels, cancel=None: connected.extend(channels) or {}
        window.jobs = type("Jobs", (), {"busy": False})()
        window._closing = window._live = window._monitoring = False
        window._auto_connect_attempted = set()
        window._idle = lambda: True
        window._set_state = lambda state, detail: None
        window._accept_frames = lambda frames: None
        window._submit = lambda kind, work, accepted: work(None, None)
        MainWindow._restore_camera_connections(window)
        self.assertEqual(connected, [1])

    def test_open_program_restores_after_call_and_edit_only(self):
        from engine import ProgramSpec, WindowSpec
        from qt_app import MainWindow, QDialog

        class Dialog:
            accepted = True
            edit = False
            production = False

            def __init__(self, *args, **kwargs):
                self.edit_requested = self.edit
                self.production_requested = self.production

            def exec(self):
                return QDialog.DialogCode.Accepted if self.accepted else QDialog.DialogCode.Rejected

            def deleteLater(self):
                pass

        program = ProgramSpec(
            "demo", Path("Prog.xml"),
            [WindowSpec("window-1", "", 1, "AVERAGE", "PRIMAL", (0, 0, 10, 10), camera=1)])
        for name, accepted, edit, production, expected in (
                ("call", True, False, False, "restore"),
                ("edit", True, True, False, "restore"),
                ("cancel", False, False, False, None),
                ("production", True, False, True, "monitor")):
            with self.subTest(name=name), patch("qt_app.ProgramDialog", Dialog):
                Dialog.accepted, Dialog.edit, Dialog.production = accepted, edit, production
                window = type("Window", (), {})()
                window.program_catalog = object()
                window.current_program = program
                window._idle = lambda: True
                window._confirm_editor_change = lambda: True
                window.load_program = lambda *args, **kwargs: True
                window.refresh_programs = lambda: None
                window.set_edit = lambda value: calls.append("edit")
                window._select_window = lambda index: None
                calls = []
                window._restore_camera_connections = lambda: calls.append("restore")
                window.start_monitor = lambda: calls.append("monitor")
                MainWindow.open_program(window)
                if expected is None:
                    self.assertEqual(calls, [])
                else:
                    self.assertIn(expected, calls)
                    self.assertEqual(calls.count("restore"), 1 if expected == "restore" else 0)


class DependencyCheckTests(unittest.TestCase):
    def test_barcode_check_executes_application_success_and_rejection(self):
        from release_dependency_check import check_barcode
        result = check_barcode()
        self.assertIn('application_results', result,
                      'Frozen checks must exercise the application recognition path')
        self.assertEqual(set(result['application_results']), {'QRCODE', 'DATAMATRIX', 'BARCODE'})
        for details in result['application_results'].values():
            self.assertEqual(details['match'], 'OK')
            self.assertEqual(details['mismatch'], 'NG')

    def test_ocr_check_executes_application_success_and_rejection(self):
        from release_dependency_check import check_ocr
        result = check_ocr()
        self.assertIn('application_results', result,
                      'OCR imports alone cannot prove application detection works')
        for operator in ('AIOCR', 'AIOCR_EX'):
            self.assertEqual(result['application_results'][operator]['match'], 'OK')
            self.assertEqual(result['application_results'][operator]['mismatch'], 'NG')

    def test_source_mode_cannot_report_standalone_success(self):
        self.assertIsNotNone(importlib.util.find_spec("release_dependency_check"))
        from release_dependency_check import main
        with tempfile.TemporaryDirectory(prefix="check-test-", dir=TOOLS) as temporary:
            report = Path(temporary) / "check.json"
            status = main(["--runtime", temporary, "--report", str(report)])
            self.assertEqual(status, 1)
            value = json.loads(report.read_text(encoding="utf-8"))
            self.assertFalse(value["frozen"])
            self.assertFalse(value["ok"])
            self.assertIn("requires the released EXE", value["error"])

    def test_real_dependency_operations(self):
        self.assertIsNotNone(importlib.util.find_spec("release_dependency_check"),
                             "Standalone dependency check is not implemented")
        from release_dependency_check import check_onnx, check_barcode, check_geometry
        from release_dependency_check import check_serial_modbus, check_lua
        self.assertEqual(check_onnx()["output"], [2.0, 4.0])
        self.assertEqual(check_barcode()["texts"], ["RELEASE-QR-123", "RELEASE-DM-123"])
        self.assertEqual(check_geometry()["intersection_area"], 4.0)
        self.assertEqual(check_serial_modbus()["register_value"], 123456)
        self.assertEqual(check_lua()["text"], "checked-release")


if __name__ == "__main__":
    unittest.main(verbosity=2)
