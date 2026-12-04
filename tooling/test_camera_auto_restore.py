"""Regression tests for restoring previously opened cameras at startup."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avision_replica"))

from qt_app import MainWindow, launch


class CameraAutoRestoreTests(unittest.TestCase):
    def test_restores_all_saved_channels_without_a_loaded_program(self):
        session = SimpleNamespace(
            auto_connect_channels=[1, 2],
            managers={1: SimpleNamespace(connected=True)},
            scan=Mock(),
            connect=Mock(return_value={}),
        )
        window = SimpleNamespace(
            session=session,
            current_program=None,
            _auto_connect_attempted=set(),
            _idle=lambda: True,
            _set_state=Mock(),
            _submit=Mock(return_value=True),
            _accept_frames=Mock(),
        )

        MainWindow._restore_camera_connections(window)

        window._submit.assert_called_once()
        kind, work, accepted = window._submit.call_args.args
        self.assertEqual(kind, "connect")
        self.assertIs(accepted, window._accept_frames)
        self.assertEqual(window._auto_connect_attempted, {2})
        work(None, None)
        session.scan.assert_called_once_with()
        session.connect.assert_called_once_with([2], None)

    def test_connected_cameras_refresh_an_old_project_image(self):
        frames = {1: SimpleNamespace(image=object()), 2: SimpleNamespace(image=object())}
        session = SimpleNamespace(
            auto_connect_channels=[1, 2],
            managers={1: SimpleNamespace(connected=True), 2: SimpleNamespace(connected=True)},
            capture=Mock(return_value={}),
        )
        window = SimpleNamespace(
            session=session,
            current_program=None,
            frames=frames,
            channel=1,
            current_image=object(),
            current_image_path=Path("old-project-image.png"),
            capture_context=None,
            _auto_connect_attempted={1, 2},
            _idle=lambda: True,
            _set_state=Mock(),
            _submit=Mock(return_value=True),
            _accept_frames=Mock(),
        )

        MainWindow._restore_camera_connections(window)

        window._submit.assert_called_once()
        kind, work, accepted = window._submit.call_args.args
        self.assertEqual(kind, "capture")
        self.assertIs(accepted, window._accept_frames)
        work(None, None)
        session.capture.assert_called_once_with([1, 2], None, preview=True)

    def test_project_restore_starts_live_after_refresh(self):
        frame = SimpleNamespace(image=object())
        session = SimpleNamespace(
            auto_connect_channels=[1],
            managers={1: SimpleNamespace(connected=True)},
            capture=Mock(return_value={1: frame}),
        )
        window = SimpleNamespace(
            session=session,
            current_program=object(),
            frames={},
            channel=1,
            current_image=object(),
            current_image_path=Path("old-project-image.png"),
            capture_context=None,
            _auto_connect_attempted={1},
            _idle=lambda: True,
            _set_state=Mock(),
            _submit=Mock(return_value=True),
            _accept_frames=Mock(),
            start_live=Mock(),
        )

        MainWindow._restore_camera_connections(window)

        kind, work, accepted = window._submit.call_args.args
        self.assertEqual(kind, "capture")
        accepted(work(None, None))
        window._accept_frames.assert_called_once_with({1: frame})
        window.start_live.assert_called_once_with([1])

    def test_production_previews_all_connected_channels(self):
        from engine import load_program
        from production_io import default_config

        program = load_program(Path("runtime/prog/cc/Prog.xml").resolve())
        self.assertEqual({window.camera for window in program.windows if window.enabled}, {1})
        window = SimpleNamespace(
            current_program=program,
            session=SimpleNamespace(
                count=2,
                bindings={1: "camera-a", 2: "camera-b"},
                managers={1: SimpleNamespace(connected=True), 2: SimpleNamespace(connected=True)},
            ),
            communication_store=SimpleNamespace(load=lambda: default_config()),
            _idle=lambda: True,
            _confirm_editor_change=lambda: True,
            _independent_products=lambda: False,
            _edit=False,
            _invalidate=Mock(),
            _clear_camera_barcode=Mock(),
            _clear_product_barcodes=Mock(),
            _set_state=Mock(),
            _start_external_trigger=Mock(return_value=True),
            _live_next=Mock(),
            _sync_controls=Mock(),
            focus_barcode=Mock(),
            barcode_entry=Mock(),
            production_status=Mock(),
            set_overview=Mock(),
        )

        MainWindow.start_monitor(window)

        self.assertEqual(window._live_channels, [1, 2])
        window.set_overview.assert_called_once_with(True)
        window._live_next.assert_called_once_with()

    def test_open_close_restart_restores_the_real_session(self):
        import numpy as np
        from camera_backend import CameraDevice, CameraFrame
        from camera_session import CameraSession

        device = CameraDevice(identifier="camera-a", serial="A", physical_id="usb-a")

        class Manager:
            def __init__(self, runtime):
                self.connected = self.cleanup_pending = self.live_active = False
                self.device = None

            def enumerate_devices(self, backend):
                return [device]

            def connect(self, selected):
                self.device = selected
                self.connected = True

            def disconnect(self):
                self.connected = False

            def stop_live(self):
                self.live_active = False

            def get_parameters(self):
                return {}

            def capture_preview(self, timeout_ms=2000):
                return CameraFrame(np.zeros((2, 2, 3), dtype=np.uint8), {})

        with tempfile.TemporaryDirectory(prefix="camera-auto-restore-",
                                         dir=Path(__file__).resolve().parent) as temporary:
            settings = Path(temporary) / "camera-settings.json"
            session = CameraSession(None, settings, manager_factory=Manager)
            session.scan()
            session.bind(1, device.identifier)
            session.connect([1])
            session.disconnect(remember=False)

            restored = CameraSession(None, settings, manager_factory=Manager)
            window = SimpleNamespace(
                session=restored,
                current_program=None,
                _auto_connect_attempted=set(),
                _idle=lambda: True,
                _set_state=Mock(),
                _accept_frames=Mock(),
            )

            def submit(kind, work, accepted):
                accepted(work(None, None))
                return True

            window._submit = submit
            MainWindow._restore_camera_connections(window)

            self.assertTrue(restored.managers[1].connected)
            self.assertEqual(restored.auto_connect_channels, [1])
            restored.disconnect(remember=False)

    @patch("qt_app.QTimer")
    @patch("qt_app.MainWindow")
    @patch("qt_app.QApplication")
    def test_launch_schedules_camera_restore(self, application_class, window_class, timer):
        application = application_class.instance.return_value
        application.exec.return_value = 0
        window = window_class.return_value
        window.access.needs_setup = False
        window.access.configuration_error = ""

        self.assertEqual(launch(), 0)

        callbacks = [call.args[1] for call in timer.singleShot.call_args_list
                     if call.args and call.args[0] == 0]
        self.assertIn(window._restore_camera_connections, callbacks)


if __name__ == "__main__":
    unittest.main()
