"""Regression tests for copy, paste and delete commands on editor regions."""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avision_replica"))

from PySide6.QtCore import QEvent, QEventLoop, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton
from qt_edit_history import EditorHistory


class EditorRoiCommandTests(unittest.TestCase):
    def test_sift_template_match_has_a_clear_display_name(self):
        from qt_recipe_editor import ALGORITHM_CHOICES

        label = next(label for label, value in ALGORITHM_CHOICES if value == "CONTRAST_SIFT")
        self.assertIn("模板匹配（SIFT 旋正）", label)
        self.assertNotIn("特征对比", label)

    def test_ctrl_c_and_ctrl_v_operate_on_the_selected_region(self):
        surface = SimpleNamespace()
        window = SimpleNamespace(
            _edit=True,
            image_view=surface,
            property_editor=None,
            isAncestorOf=lambda widget: True,
            copy_editor_roi=Mock(return_value=True),
            paste_editor_roi=Mock(return_value=True),
        )
        history = SimpleNamespace(
            window=window,
            _text_input=lambda widget: False,
            _surface=lambda watched: surface,
        )

        for key, command in ((Qt.Key.Key_C, window.copy_editor_roi),
                             (Qt.Key.Key_V, window.paste_editor_roi)):
            with self.subTest(key=key), \
                    patch("qt_edit_history.QApplication.focusWidget", return_value=Mock()), \
                    patch("qt_edit_history.QApplication.activeModalWidget", return_value=None):
                event = Mock()
                event.type.return_value = QEvent.Type.KeyPress
                event.key.return_value = key
                event.modifiers.return_value = Qt.KeyboardModifier.ControlModifier

                self.assertTrue(EditorHistory.eventFilter(history, surface, event))
                command.assert_called_once_with()

    def test_region_context_menu_offers_copy_paste_and_delete(self):
        surface = Mock()
        surface._hit.return_value = (1, None)
        surface._editable = True
        window = SimpleNamespace(
            image_view=surface,
            current_program=object(),
            access=SimpleNamespace(generation=7),
            _selected_index=None,
            copy_roi_action=Mock(),
            paste_roi_action=Mock(),
            delete_item_action=Mock(),
        )
        window._select_window = lambda index: setattr(window, "_selected_index", index)
        history = SimpleNamespace(
            window=window,
            _generation=7,
            _allowed=lambda: True,
        )
        menus = []

        class Menu:
            def __init__(self, parent):
                self.added = []
                menus.append(self)

            def setObjectName(self, name):
                pass

            def setAttribute(self, attribute):
                pass

            def addAction(self, *args):
                self.added.append(args)
                return Mock()

            def popup(self, position):
                pass

        with patch("qt_edit_history.QMenu", Menu):
            EditorHistory.context_menu(history, surface, Mock())

        self.assertIn((window.copy_roi_action,), menus[0].added)
        self.assertIn((window.paste_roi_action,), menus[0].added)
        labels = [args[1] for args in menus[0].added
                  if len(args) == 2 and isinstance(args[1], str)]
        self.assertIn("删除检测框 (Delete)", labels)


class EditorRoiQtIntegrationTests(unittest.TestCase):
    def setUp(self):
        from access_control import AccessControl
        from barcode_rules import BarcodeRuleStore
        from camera_session import CameraSession
        from program_catalog import ProgramCatalog
        from qt_app import MainWindow

        self.application = QApplication.instance() or QApplication([])
        self.temporary = tempfile.TemporaryDirectory(
            prefix="editor-roi-", dir=Path(__file__).resolve().parent)
        root = Path(self.temporary.name)
        (root / "prog").mkdir()
        self.access = AccessControl(root / "access-control.json")
        self.access.initialize("debug-password", "debug-password")
        catalog = ProgramCatalog(root / "prog", settings_path=root / "program-settings.json",
                                 access=self.access)
        program = catalog.create("demo")
        self.window = MainWindow(
            Path("runtime").resolve(), session=CameraSession(None), access=self.access,
            catalog=catalog, rule_store=BarcodeRuleStore(root / "barcode-settings.json"))
        self.window.show()
        self.window.load_program(program)
        self.window.set_edit(True)
        self.application.processEvents()

    def tearDown(self):
        self.window._allow_close = True
        self.window.close()
        self.application.processEvents()
        self.temporary.cleanup()

    def test_shortcuts_work_from_non_text_editor_controls(self):
        button = self.window.engineering_toolbar.widgetForAction(self.window.editor_save_action)
        button.setFocus()
        self.application.processEvents()
        self.assertIs(self.application.focusWidget(), button)

        QTest.keyClick(button, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        self.application.processEvents()

        self.assertIsNotNone(self.window._copied_roi)

    def test_paste_requires_a_valid_mouse_image_position(self):
        source = self.window._selected_index
        self.window.image_view.setFocus()
        self.application.processEvents()
        QTest.keyClick(self.window.image_view, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        self.application.processEvents()
        self.assertIsNotNone(self.window._copied_roi)

        QTest.keyClick(self.window.image_view, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
        self.application.processEvents()

        self.assertEqual(len(self.window.current_program.windows), 1)
        self.assertEqual(self.window._selected_index, source)

    def test_paste_centers_the_same_size_region_at_the_mouse(self):
        import cv2
        import numpy as np

        image_path = Path(self.temporary.name) / "scene.png"
        self.assertTrue(cv2.imwrite(str(image_path), np.zeros((100, 120, 3), dtype=np.uint8)))
        self.assertTrue(self.window.load_image(image_path))
        self.assertTrue(self.window.property_editor.set_rect((10, 10, 30, 20)))
        self.window.property_editor._roi_angle.setValue(10)
        self.assertTrue(self.window.save_editor())
        source = self.window._selected_index
        self.window.image_view.setFocus()
        self.application.processEvents()
        QTest.keyClick(self.window.image_view, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        copied = self.window._copied_roi
        self.assertIsNotNone(copied)

        target = self.window.image_view.mapFromScene(80, 60)
        QTest.mouseMove(self.window.image_view, target)
        self.application.processEvents()
        QTest.keyClick(self.window.image_view, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
        self.application.processEvents()

        self.assertEqual(len(self.window.current_program.windows), 2)
        self.assertNotEqual(self.window._selected_index, source)
        rectangle = tuple(float(field.text()) for field in self.window.property_editor._roi_fields)
        self.assertEqual(rectangle, (70.0, 55.0, 90.0, 65.0))
        self.assertNotEqual(rectangle, copied["rect"])
        self.assertEqual(rectangle[2] - rectangle[0], copied["rect"][2] - copied["rect"][0])
        self.assertEqual(rectangle[3] - rectangle[1], copied["rect"][3] - copied["rect"][1])
        self.assertEqual(self.window.property_editor._geometry_config()["kind"],
                         copied["geometry"]["kind"])
        self.assertEqual(self.window.property_editor._roi_angle.value(), copied["angle"])
        self.assertTrue(self.window.save_editor())

    def test_new_region_preserves_zoom_and_pan_and_starts_drawing(self):
        import cv2
        import numpy as np

        image_path = Path(self.temporary.name) / "large-scene.png"
        self.assertTrue(cv2.imwrite(str(image_path), np.zeros((600, 800, 3), dtype=np.uint8)))
        self.assertTrue(self.window.load_image(image_path))
        view = self.window.image_view
        view.zoom_in()
        view.centerOn(200, 150)
        self.application.processEvents()
        transform = view.transform()
        center = view.mapToScene(view.viewport().rect().center())
        horizontal = view.horizontalScrollBar().value()
        vertical = view.verticalScrollBar().value()
        self.assertFalse(view._fit_to_view)

        self.window.add_subwindow()
        self.application.processEvents()

        self.assertEqual(len(self.window.current_program.windows), 2)
        self.assertEqual(view.transform(), transform)
        self.assertEqual(view.mapToScene(view.viewport().rect().center()), center)
        self.assertEqual(view.horizontalScrollBar().value(), horizontal)
        self.assertEqual(view.verticalScrollBar().value(), vertical)
        self.assertFalse(view._fit_to_view)
        self.assertEqual(view._roi_tool, "rectangle")

    def test_recommended_parameters_fill_and_save_from_the_editor(self):
        from engine import load_program

        form = self.window.property_editor
        form._match.setCurrentIndex(form._match.findData("CONTRAST_SIFT"))
        self.application.processEvents()
        self.assertTrue(hasattr(form, "_recommended_button"))
        form._recommended_button.click()
        self.application.processEvents()
        expected = (-180.0, 180.0, 100.01, 80.0, 30.0, 1.0, 1000.0)
        actual = tuple(float(form._parameter_fields[index].text()) for index in range(7))
        self.assertEqual(actual, expected)
        self.assertTrue(form.is_dirty())

        self.assertTrue(self.window.save_editor())
        saved = load_program(self.window.current_program.path)
        self.assertEqual(saved.windows[0].parameters[:7], expected)

    def test_other_template_algorithms_have_recommended_parameters(self):
        form = self.window.property_editor
        cases = {
            "TEMPLATEMATCH": {0: 100.01, 1: 80.0, 2: 0.0, 3: 0.0, 4: 0.0},
            "TEMPLATEMATCHSHIFT": {0: -20.0, 1: 20.0, 2: -20.0, 3: 20.0,
                                    4: 100.01, 5: 80.0, 6: 0.0},
            "CONTRAST_ANGLE": {0: 5.0, 1: 1.0, 6: -5.0, 7: 5.0, 8: 100.01, 9: 80.0,
                                34: 30.0, 35: 1.0, 36: 1000.0, 37: 0.0},
        }
        from qt_recipe_editor import ALGORITHM_CHOICES

        for operator, expected in cases.items():
            with self.subTest(operator=operator):
                value = next(value for label, value in ALGORITHM_CHOICES if value.upper() == operator)
                form._match.setCurrentIndex(form._match.findData(value))
                self.application.processEvents()
                self.assertTrue(form._recommended_button.isEnabled())
                form._recommended_button.click()
                self.application.processEvents()
                for index, value in expected.items():
                    self.assertEqual(float(form._parameter_fields[index].text()), value)
                if operator == "TEMPLATEMATCH":
                    self.assertEqual(
                        int(form._extension_fields["template_validation:local_window_size"].text()), 32)

    def test_grid_circle_area_can_be_configured_and_saved_in_the_editor(self):
        from engine import load_program

        form = self.window.property_editor
        form._match.setCurrentIndex(form._match.findData("GridCircleArea"))
        self.application.processEvents()
        for name in ("grid_x", "grid_y", "radius_a", "radius_b", "area_min", "area_max"):
            self.assertIn(name, form._extension_fields)
        form._limit_fields["area_a"][0].setText("20")
        form._limit_fields["area_a"][1].setText("35")
        form._limit_fields["area_b"][0].setText("20")
        form._limit_fields["area_b"][1].setText("35")

        self.assertTrue(self.window.save_editor())
        saved = load_program(self.window.current_program.path)
        self.assertEqual(saved.windows[0].match_operator.upper(), "GRIDCIRCLEAREA")
        self.assertEqual(saved.windows[0].extensions["limits"]["area_a"], [20.0, 35.0])
        self.assertEqual(saved.windows[0].extensions["limits"]["area_b"], [20.0, 35.0])

    def test_range_algorithm_can_be_configured_and_saved_in_the_editor(self):
        from engine import load_program

        form = self.window.property_editor
        form._match.setCurrentIndex(form._match.findData("ColorAnalysisHSV"))
        self.application.processEvents()
        for name in ("h_lower", "h_upper", "s_lower", "s_upper", "v_lower", "v_upper"):
            self.assertIn(name, form._extension_fields)
        form._limit_fields["area"][0].setText("0")
        form._limit_fields["area"][1].setText("1000")

        self.assertTrue(self.window.save_editor())
        saved = load_program(self.window.current_program.path)
        self.assertEqual(saved.windows[0].match_operator.upper(), "COLORANALYSISHSV")
        self.assertEqual(saved.windows[0].extensions["limits"]["area"], [0.0, 1000.0])

    def test_hsv_good_part_button_reads_and_saves_suggested_parameters(self):
        import cv2
        import numpy as np
        from engine import load_program

        image_path = Path(self.temporary.name) / "blue-good-part.png"
        image = np.zeros((100, 120, 3), dtype=np.uint8)
        image[:, :] = (255, 0, 0)
        self.assertTrue(cv2.imwrite(str(image_path), image))
        self.assertTrue(self.window.load_image(image_path))
        form = self.window.property_editor
        form._match.setCurrentIndex(form._match.findData("ColorAnalysisHSV"))
        form._preprocess.setCurrentIndex(form._preprocess.findData("R"))
        self.assertTrue(form.set_rect((10, 10, 30, 20)))
        self.application.processEvents()

        button = form.findChild(QPushButton, "read_hsv_parameters")
        self.assertIsNotNone(button)
        self.assertTrue(button.isEnabled())
        button.click()
        self.application.processEvents()

        expected = {
            "h_lower": "115", "h_upper": "125",
            "s_lower": "235", "s_upper": "255",
            "v_lower": "235", "v_upper": "255",
        }
        for name, value in expected.items():
            self.assertEqual(form._extension_fields[name].text(), value)
        self.assertEqual(form._preprocess.currentData(), "PRIMAL")
        self.assertEqual(form._limit_fields["area"][0].text(), "160")
        self.assertEqual(form._limit_fields["area"][1].text(), "200")
        self.assertIn("初始建议", form._reference_status.text())
        self.assertTrue(self.window.editor_reference_action.isEnabled())

        self.assertTrue(self.window.save_editor())
        saved = load_program(self.window.current_program.path)
        self.assertEqual(saved.windows[0].preprocess_operator, "PRIMAL")
        self.assertEqual(saved.windows[0].extensions["parameters"], {
            name: int(value) for name, value in expected.items()})
        self.assertEqual(saved.windows[0].extensions["limits"]["area"], [160.0, 200.0])

    def test_save_and_test_shows_detailed_results_in_the_editor(self):
        import cv2
        import numpy as np
        from inspection_log import result_metric_text, result_output_text

        image_path = Path(self.temporary.name) / "inspection.png"
        self.assertTrue(cv2.imwrite(str(image_path), np.zeros((100, 120, 3), dtype=np.uint8)))
        self.assertTrue(self.window.load_image(image_path))
        loop = QEventLoop()
        self.window.jobs.finished.connect(
            lambda kind, payload: loop.quit() if kind == "detect" else None)
        self.window.jobs.failed.connect(lambda kind, message: loop.quit())
        QTimer.singleShot(30000, loop.quit)

        self.window.save_and_test()
        loop.exec()

        run = self.window.current_run
        self.assertIsNotNone(run)
        self.assertTrue(run.records)
        headers = [self.window.window_table.horizontalHeaderItem(column).text()
                   for column in range(self.window.window_table.columnCount())]
        for title in ("分数/实测值（范围）", "识别输出", "面积", "判定依据"):
            self.assertIn(title, headers)
        record = run.records[0]
        self.assertEqual(self.window.window_table.item(0, 3).text(), record.result)
        self.assertEqual(self.window.window_table.item(0, 4).text(), result_metric_text(record))
        self.assertEqual(self.window.window_table.item(0, 5).text(), result_output_text(record))
        self.assertEqual(self.window.window_table.item(0, 7).text(), record.message)


if __name__ == "__main__":
    unittest.main()
