"""Qt operator workstation using the existing inspection and camera engines."""

from __future__ import annotations

import copy
from collections import deque
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
import time

import cv2
from PySide6.QtCore import Qt, QTimer, QSize, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget,
    QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QInputDialog, QLayout, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QScrollArea, QSpinBox, QSplitter, QStackedWidget, QTableWidget,
    QTableWidgetItem, QTabWidget, QToolBar, QToolButton, QVBoxLayout, QWidget, QStyle,
)

from camera_session import CameraSession
from camera_backend import CameraError, CameraFrame, PreviewFramePending
from camera_barcode_trigger import CameraBarcodeTrigger, validate_camera_barcode_program
from access_control import AccessControl, AccessError
from camera_group import (
    SequenceRun, acquisition_settings, camera_channels, export_camera_group,
    export_camera_sequence, run_camera_group, sequence_steps,
)
from engine import (
    APP_NAME, BUILD_VERSION, DetectionRun, ProgramSpec, WindowSpec, application_root, build_overlay,
    export_run, find_install_root, project_root, read_image, run_program,
)
from qt_camera_dialog import CameraDialog
from qt_access import AccessController, PasswordDialog
from qt_image_view import ImageView
from qt_jobs import JobRunner
from qt_recipe_editor import WindowEditorDialog
from qt_program_dialog import ProgramDialog
from qt_item_presets import NewTestItemDialog
from program_catalog import ProgramCatalog
from recipe_editor import RecipeEditor, is_working_copy
from editor_images import scene_image_path
from recipe_geometry import validate_rotated_roi
from barcode_rules import BarcodeRuleStore, DEFAULT_RULES
from workflow_config import apply_run_hook, prepare_operator, validate_workflow
from production_io import CommunicationsStore, ProductionIO
from inspection_cycle import finish_detection_payload
from inspection_archive import cycle_log_lines
from inspection_log import log_value, result_metric_text, result_output_text
from region_labels import region_label, region_numbers
from product_batch import (
    ProductBatch, export_product_batch, product_channels, product_communication_config,
    product_mode, run_product_batch,
)


STYLE = """
QMainWindow, QDialog, QWidget { background: #292b2d; color: #e6e6e6; }
QMenuBar, QMenu, QToolBar { background: #323537; }
QMenu::item:selected, QMenuBar::item:selected { background: #455b60; }
QToolBar { spacing: 4px; border-bottom: 1px solid #55595b; padding: 4px; }
QToolButton { padding: 5px 9px; border: 1px solid transparent; }
QToolButton:hover, QToolButton:checked { background: #414b4e; border-color: #648b96; }
QPushButton { background: #3a3d40; padding: 6px 12px; border: 1px solid #62676b; border-radius: 3px; }
QPushButton:hover { background: #4a5055; }
QPushButton:disabled, QToolButton:disabled { color: #777c80; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QListWidget {
    background: #1b1d1f; border: 1px solid #565b5f; padding: 4px; selection-background-color: #396b7b;
}
QComboBox:disabled, QLineEdit:disabled { color: #8b9094; }
QTableWidget { background: #1b1d1f; gridline-color: #3d4246; selection-background-color: #365b67; selection-color: #f2f5f7; }
QHeaderView::section { background: #3a3d40; padding: 5px; border: 1px solid #4e5356; }
QTabWidget::pane { border: 1px solid #4e5356; }
QTabBar::tab { background: #34383b; padding: 7px 12px; }
QTabBar::tab:selected { background: #48616a; }
QSplitter::handle { background: #44484c; }
QProgressBar { border: 1px solid #555b60; background: #1b1d1f; text-align: center; }
QProgressBar::chunk { background: #559d87; }
QStatusBar { background: #202325; }
QScrollArea { border: 0; }
"""


class MainWindow(QMainWindow):
    external_trigger = Signal(object)
    external_trigger_error = Signal(object)

    def __init__(self, runtime=None, *, session=None, access=None, catalog=None, rule_store=None):
        super().__init__()
        self.access = access or AccessControl(application_root() / "access-control.json")
        self.rule_store = rule_store or BarcodeRuleStore(application_root() / "barcode-settings.json")
        self.communication_store = CommunicationsStore(application_root() / "communications-settings.json")
        self.communication_report = {}
        self._rules_error = None
        try:
            self._saved_rules = self.rule_store.load()
        except (OSError, ValueError) as exc:
            self._saved_rules = DEFAULT_RULES
            self._rules_error = f"条码规则无法读取，请由管理员重新保存：{exc}"
        self.runtime = runtime or find_install_root()
        self.program_catalog = catalog or ProgramCatalog(
            (Path(self.runtime) if self.runtime else application_root() / "runtime") / "prog",
            settings_path=application_root() / "program-settings.json", access=self.access)
        settings_error = None
        try:
            self.session = session or CameraSession(self.runtime, application_root() / "camera-settings.json")
        except (OSError, ValueError) as exc:
            settings_error = str(exc)
            self.session = CameraSession(self.runtime)
            self.session.settings_path = application_root() / "camera-settings.json"
        self.jobs = JobRunner(self)
        self.current_program = self.current_image = self.current_run = None
        self.current_image_path = self.group_result = self.capture_context = None
        self.sequence_result = None
        self.batch_result = None
        self.result_program = self.result_image = None
        self.channel = 1
        self.frames = {}
        self.counts = {"OK": 0, "NG": 0, "PREVIEW": 0, "SKIP": 0, "ERROR": 0}
        self._monitoring = self._live = self._closing = self._allow_close = False
        self._live_channels = []
        self._live_started = 0.0
        self._live_times = deque(maxlen=30)
        self._live_timeouts = 0
        self._preview_notice = ""
        self._paused_live_preview = False
        self._pending_operator = None
        self._camera_barcode = None
        self._camera_barcode_program = None
        self._camera_barcode_generation = 0
        self._camera_barcode_error = ""
        self._template_capture = None
        self._scan_active = False
        self._auto_connect_attempted = set()
        self._trigger_service = None
        self._trigger_retired = []
        self._trigger_generation = 0
        self._trigger_event = None
        self.external_trigger.connect(self._external_trigger_received)
        self.external_trigger_error.connect(self._external_trigger_failed)
        self._live_timer = QTimer(self)
        self._live_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._live_timer.setSingleShot(True)
        self._live_timer.timeout.connect(self._live_next)
        self._callback = None
        self._edit = False
        self._split = False
        self._overview = False
        self._gain = 1.0
        self.property_editor = None
        self._property_editors = {}
        self._property_update = False
        self._selected_index = None
        self._copied_roi = None
        self.camera_dialog = None
        self.overview_views = {}
        self.overview_labels = {}
        self._guarded = []
        self._admin_actions = []
        self._update_window_title()
        self.resize(1440, 900)
        self.setMinimumSize(1000, 720)
        self.setStyleSheet(STYLE)
        self._build_ui()
        self.access_controller = AccessController(self.access, self)
        self.access_controller.changed.connect(self._access_changed)
        self.access_controller.changed.connect(self._edit_history.clear)
        self.jobs.finished.connect(self._job_finished)
        self.jobs.failed.connect(self._job_failed)
        self.jobs.cancelled.connect(self._job_cancelled)
        self.jobs.busy_changed.connect(self._sync_controls)
        self.jobs.progress.connect(self._progress)
        self.programs = self._catalog_programs()
        self._sync_channels()
        self._render()
        if settings_error:
            self._error(f"相机绑定文件无法读取，请重新设置：{settings_error}")
        if self._rules_error:
            self._error(self._rules_error)
        self._sync_controls()

    def _action(self, text, method, icon=None, checkable=False, guarded=True, admin=False):
        action = QAction(self._icon(icon), text, self)
        action.setCheckable(checkable)
        action.triggered.connect(lambda checked=False: method(checked) if checkable else method())
        action.setToolTip(text)
        if guarded:
            self._guarded.append(action)
        if admin:
            self._admin_actions.append(action)
        return action

    def _icon(self, name):
        return QIcon(str(Path(__file__).parent / "assets" / "toolbar" / f"{name}.png")) if name else QIcon()

    def _build_ui(self):
        bar = self._toolbar("主工具栏")
        self.production_toolbar = bar
        self.start_action = self._action("开始生产", self.start_monitor, "start")
        self.start_action.setToolTip("启动相机直播并等待条码")
        self.stop_action = self._action("停止", self.stop, "stop", guarded=False)
        self.edit_action = self._action(
            "工程编辑", self.set_edit, "edit", checkable=True, admin=True)
        self.edit_action.setToolTip(
            "工程编辑：选中或双击窗口，在左侧配置算法、AI标签、参数和模板")
        self.template_capture_action = self._action(
            "定格设模板", self.freeze_template_frame, "templates", guarded=False, admin=True)
        self.template_capture_action.setToolTip(
            "暂停直播和扫码等待，保留当前相机原图，进入模板配置；仅管理员可用")
        self.overview_action = self._action("多相机画面", self.set_overview, "camera-list", checkable=True)
        self.split_action = self._action("分屏", self.set_split, "split", checkable=True)
        self.export_action = self._action("导出结果", self.export_clicked, "save")
        self.program_action = self._action("切换项目", self.open_program, "program")
        self.barcode_action = self._action("条码", self.focus_barcode, "barcode")
        self.manual_action = self._action("手动测试", self.run_once, "manual")
        self.role_action = self._action("管理员登录", self.toggle_access, "modify", guarded=False)
        for action in (
            self.program_action, self.start_action, self.stop_action, self.manual_action,
            self.overview_action, self.edit_action, self.role_action,
        ):
            bar.addAction(action)
        production_tools = self._toolbar("生产操作", compact=True)
        self.production_toolbars = (bar, production_tools)
        for action in (
            self._action("复位统计", self.reset, "reset"),
            self._action("相机设置", self.open_cameras, "open-camera"),
            self._action("关闭相机", self.disconnect_cameras, "close-camera"),
            self.barcode_action, self.split_action, self.template_capture_action, self.export_action,
        ):
            production_tools.addAction(action)
        bar.widgetForAction(self.start_action).setStyleSheet(
            "QToolButton { background: #286448; border: 1px solid #69bd8f; "
            "border-radius: 3px; font-weight: bold; }"
            "QToolButton:disabled { background: #343b37; border-color: #53665b; }")
        menus = {}
        for name in ("文件", "系统", "程序", "工具", "人工智能", "通信", "帮助"):
            menus[name] = self.menuBar().addMenu(name)
        for title, method, icon in (
            ("打开图片", self.open_image, "import-image"),
            ("选择程序", self.open_program, "program"),
            ("另存为工作副本", self.save_working_copy, "copy"),
            ("打开工作副本", self.open_program, "program"),
        ):
            menus["文件"].addAction(self._action(title, method, icon, admin=method == self.save_working_copy))
        menus["文件"].addAction(self.export_action)
        menus["文件"].addSeparator()
        menus["文件"].addAction("退出", self.close)
        menus["系统"].addAction(self._action("相机设置", self.show_camera_dialog, "camera-list"))
        menus["系统"].addSeparator()
        self.unlock_action = self._action("切换到管理员", self.unlock_access, guarded=False)
        self.lock_action = self._action("切换到操作员", self.lock_access, guarded=False)
        self.password_action = self._action("修改管理员密码", self.change_password, admin=True)
        for action in (self.unlock_action, self.lock_action, self.password_action):
            menus["系统"].addAction(action)
        menus["程序"].addAction(self.program_action)
        menus["程序"].addAction(self._action("刷新程序", self.refresh_programs, "refresh"))
        menus["程序"].addAction(self._action("执行检测", self.run_once, "manual"))
        menus["程序"].addAction(self._action("执行离线检测", lambda: self.run_once(offline=True), "manual"))
        menus["程序"].addAction(self._action("分步骤图片测试", self.run_image_sequence))
        menus["程序"].addAction(self._action("取图验证工程", self.build_camera_test_program, "test-all", admin=True))
        menus["工具"].addAction(self.edit_action)
        menus["工具"].addAction(self.template_capture_action)
        editor_tools = []
        self.add_subwindow_action = None
        for title, caption, method, icon, admin in (
                ("配置当前窗口：算法、AI标签与模板", "窗口属性", self.edit_window, "modify", True),
                ("查看工程XML", "工程XML", self.show_xml, "program", False),
                ("工程流程", "工程流程", self.show_workflow, "test-all", True),
                ("新增同组区域", "新增同组区域", self.add_subwindow, "component", True),
                ("复制当前测试项", "复制测试项", self.duplicate_test_item, "copy", True),
                ("复制参数到其他窗口", "复制参数", self.copy_test_parameters, "copy-parameters", True),
                ("阵列复制", "阵列复制", self.array_test_items, "array", True),
                ("码图生成与校验和", "码图工具", self.show_recognition_tools, "barcode", False)):
            action = self._action(title, method, icon, admin=admin)
            action.setIconText(caption)
            menus["工具"].addAction(action)
            editor_tools.append(action)
            if title == "新增同组区域":
                self.add_subwindow_action = action
        self.add_blank_subwindow_action = self._action(
            "新增空白子窗口", self.add_blank_subwindow, "component", admin=True)
        menus["工具"].addAction(self.add_blank_subwindow_action)
        self.tools_menu = menus["工具"]
        menus["人工智能"].addAction(self._action("模型列表", self.show_models))
        menus["人工智能"].addAction(self._action("训练与模型准备", self.show_training, admin=True))
        menus["通信"].addAction(self._action("相机列表", self.show_camera_dialog, "camera-list"))
        menus["通信"].addAction(self._action("全部直播", self.start_live, "open-camera"))
        menus["通信"].addAction(self.stop_action)
        menus["通信"].addSeparator()
        menus["通信"].addAction(self._action("生产通信设置", self.show_communication, admin=True))
        menus["通信"].addAction(self._action("重试待发结果", self.retry_communication, admin=True))
        menus["帮助"].addAction("关于", self.show_about)
        body = QWidget()
        outer = QVBoxLayout(body)
        outer.setContentsMargins(8, 6, 8, 6)
        row = QHBoxLayout()
        self.source_label = QLabel("未加载图片")
        self.source_label.setWordWrap(True)
        row.addWidget(self.source_label, 1)
        self.inspection_combo = QComboBox()
        self.inspection_combo.setObjectName("inspection_result")
        self.inspection_combo.setMinimumWidth(100)
        self.inspection_combo.currentIndexChanged.connect(self._inspection_selected)
        self.inspection_combo.hide()
        row.addWidget(self.inspection_combo)
        self.display_row = QWidget()
        self.display_row.setLayout(row)
        outer.addWidget(self.display_row)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.stack = QStackedWidget()
        self.image_split = QSplitter(Qt.Orientation.Horizontal)
        self.image_view = ImageView()
        self.image_view.set_rotation_enabled(True)
        self.image_view.angle_changed.connect(self._angle_changed)
        self.result_view = ImageView()
        self.image_view.pixel_hover.connect(self._pixel_hover)
        self.image_view.window_selected.connect(self._select_window)
        self.image_view.roi_changed.connect(self._roi_changed)
        self.image_view.geometry_changed.connect(self._geometry_changed)
        self.image_view.roi_tool_changed.connect(self._roi_tool_changed)
        self.image_split.addWidget(self.image_view)
        self.image_split.addWidget(self.result_view)
        self.result_view.hide()
        self.stack.addWidget(self.image_split)
        self.overview_widget = QWidget()
        self.overview_layout = QGridLayout(self.overview_widget)
        self.overview_layout.setContentsMargins(0, 0, 0, 0)
        self.stack.addWidget(self.overview_widget)
        split.addWidget(self.stack)
        side = QWidget()
        self.production_sidebar = side
        side.setMinimumWidth(290)
        side.setMaximumWidth(510)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(6, 0, 0, 0)
        self.state_label = QLabel("STOP")
        self.state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.state_label.setMinimumHeight(66)
        self.detail_label = QLabel("未选择程序")
        self.detail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_label.setWordWrap(True)
        side_layout.addWidget(self.state_label)
        side_layout.addWidget(self.detail_label)
        self.progress = QProgressBar()
        self.progress.setMaximum(100)
        self.progress.setValue(0)
        side_layout.addWidget(self.progress)
        self.production_status = QLabel("已停止")
        self.production_status.setWordWrap(True)
        side_layout.addWidget(self.production_status)
        self.operator_panel = QWidget()
        self._build_operator(self.operator_panel)
        self.operator_scroll = QScrollArea()
        self.operator_scroll.setWidgetResizable(True)
        self.operator_scroll.setMinimumHeight(100)
        self.operator_scroll.setWidget(self.operator_panel)
        side_layout.addWidget(self.operator_scroll)
        self.count_label = QLabel()
        self.count_label.setWordWrap(True)
        side_layout.addWidget(self.count_label)
        self.tabs = QTabWidget()
        self.info_table = self._table(["项目", "内容"])
        self.result_table = self._table([
            "组/区域", "算法", "结果", "分数/实测值（范围）", "识别输出", "面积", "判定依据"])
        self.result_table.cellDoubleClicked.connect(self.show_output)
        self.product_result_table = self._table(["相机", "产品条码", "结果"])
        self.product_result_table.setObjectName("product_results")
        self.product_result_table.cellClicked.connect(
            lambda row, _: self._product_result_selected(row))
        self.tabs.addTab(self.info_table, "基板信息")
        self.tabs.addTab(self.result_table, "检测结果")
        self.tabs.addTab(self.product_result_table, "产品结果")
        self.tabs.setTabVisible(self.tabs.indexOf(self.product_result_table), False)
        self.tabs.setCurrentWidget(self.result_table)
        side_layout.addWidget(self.tabs, 3)
        side_layout.addWidget(QLabel("日志"))
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        side_layout.addWidget(self.log, 2)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([1030, 360])
        outer.addWidget(split, 1)
        self.setCentralWidget(body)
        for field in (self.barcode_entry, self.filter_start,
                      self.filter_length, self.expected_length, self.contains_entry):
            field.ensurePolished()
            field.setMinimumHeight(field.sizeHint().height())
        self.operator_panel.layout().setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.editor_dock = QDockWidget("工程属性", self)
        self.editor_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea)
        self.editor_dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.editor_dock.setTitleBarWidget(QWidget())
        self.editor_dock.setMinimumWidth(350)
        self.editor_dock.setMaximumWidth(560)
        editor_body = QSplitter(Qt.Orientation.Vertical)
        component_page = QWidget()
        component_layout = QVBoxLayout(component_page)
        component_layout.setContentsMargins(4, 2, 4, 2)
        component_layout.addWidget(QLabel("元件属性"))
        self.component_table = self._table(["属性", "内容"])
        self.component_table.setMaximumHeight(140)
        self.component_table.verticalHeader().setDefaultSectionSize(24)
        component_layout.addWidget(self.component_table)
        self.window_table = self._table([
            "组/区域", "相机", "检测算法", "结果", "分数/实测值（范围）", "识别输出", "面积", "判定依据"])
        self.window_table.setMinimumHeight(80)
        self.window_table.verticalHeader().setDefaultSectionSize(24)
        self.window_table.cellClicked.connect(lambda row, col: self._select_window(
            self.current_program.windows[row].index) if self.current_program else None)
        self.window_table.cellDoubleClicked.connect(lambda *_: self.edit_window())
        component_layout.addWidget(self.window_table, 1)
        editor_body.addWidget(component_page)
        self.property_host = QWidget()
        self.property_layout = QVBoxLayout(self.property_host)
        self.property_layout.setContentsMargins(0, 0, 0, 0)
        self.property_scroll = QScrollArea()
        self.property_scroll.setWidgetResizable(True)
        self.property_scroll.setWidget(self.property_host)
        self.property_scroll.verticalScrollBar().rangeChanged.connect(
            lambda *_: QTimer.singleShot(0, self._reveal_editor_tab))
        editor_body.addWidget(self.property_scroll)
        editor_body.setCollapsible(0, False)
        editor_body.setCollapsible(1, False)
        editor_body.setSizes([245, 570])
        self.editor_dock.setWidget(editor_body)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.editor_dock)
        self.editor_dock.hide()
        self.engineering_toolbar = self._toolbar("工程编辑工具栏")
        self.engineering_toolbar.setStyleSheet(
            "QToolBar { spacing: 2px; } QToolButton { padding: 4px 5px; }")
        self.editor_save_action = self._action("保存全部", self.save_editor, "save", admin=True)
        self.editor_save_action.setToolTip("一次保存所有已修改的测试项")
        self.editor_save_action.setShortcut(QKeySequence.StandardKey.Save)
        menus["文件"].insertAction(menus["文件"].actions()[0], self.editor_save_action)
        self.add_item_action = self._action("新增测试项", self.add_test_item, "component", admin=True)
        self.add_item_action.setToolTip("添加独立检测窗口")
        menus["工具"].addAction(self.add_item_action)
        self.delete_item_action = self._action("删除框", self.delete_test_item, "delete", admin=True)
        self.delete_item_action.setToolTip("删除选中的检测框及对应测试项（Delete），可撤销恢复")
        menus["工具"].addAction(self.delete_item_action)
        self.add_region_action = self._action(
            "新增检测框", self.begin_new_region, "rectangle", admin=True)
        self.add_region_action.setToolTip("空工程自动创建测试项；已有测试项时新增同组检测框")
        self.rectangle_action = self._action("重画当前框", self.set_rectangle_tool, "rectangle",
                                            checkable=True, admin=True)
        self.rectangle_action.setToolTip("重新框选当前窗口的矩形区域")
        self.select_action = self._action("选择", lambda: self.set_rectangle_tool(False), "select")
        self.select_action.setCheckable(True)
        self.select_action.setChecked(True)
        self.editor_restore_action = self._action("恢复", self.restore_editor, "restore", admin=True)
        self.editor_templates_action = self._action("管理模板", self.show_editor_templates, "templates", admin=True)
        self.editor_live_action = self._action(
            "启动直播", self.start_editor_live, "open-camera", admin=True)
        self.editor_live_action.setToolTip(
            "预览当前测试项对应的相机；已绑定相机会自动连接。停止后可继续编辑，不启动扫码检测。")
        self.editor_capture_action = self._action(
            "截取模板", self.capture_editor_template, "templates", guarded=False, admin=True)
        self.editor_capture_action.setToolTip("从当前图片裁切模板；直播时自动定格后框选")
        self.editor_test_action = self._action(
            "保存并试测", self.save_and_test, "test-all", admin=True)
        self.editor_test_action.setToolTip("保存全部测试项参数并执行一次完整工程测试")
        self.editor_return_action = self._action(
            "返回生产", lambda: self.set_edit(False), "return")
        for action in (
            self.editor_live_action, self.stop_action,
            self._action("打开图片", self.open_image, "import-image"),
            self.editor_capture_action, self.add_item_action, self.add_region_action,
            self.delete_item_action,
            self.editor_save_action, self.editor_test_action, self.editor_return_action,
        ):
            self.engineering_toolbar.addAction(action)
        editor_assets = self._toolbar("模板与区域", compact=True)
        self.editor_focus_action = self._action(
            "放大选中框", self.focus_editor_roi)
        self.editor_focus_action.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogContentsView))
        self.editor_focus_action.setToolTip("放大当前检测区域，滚轮继续缩放，空格拖动平移")
        self.editor_zoom_area_action = self._action(
            "框选放大", self.set_zoom_area_tool, checkable=True, admin=True)
        self.editor_zoom_area_action.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogContentsView))
        self.editor_zoom_area_action.setToolTip("框选要放大的位置；放大后可微调检测框，Esc取消")
        self.copy_roi_action = self._action("复制框", self.copy_editor_roi, "copy", admin=True)
        self.copy_roi_action.setToolTip("复制选中的检测框（Ctrl+C）")
        self.paste_roi_action = self._action("粘贴框", self.paste_editor_roi, "copy", admin=True)
        self.paste_roi_action.setToolTip("在鼠标对应的图像位置粘贴同组新检测框（Ctrl+V）")
        for action in (
            self.template_capture_action, self.editor_templates_action,
            self.rectangle_action, self.editor_restore_action,
            self.copy_roi_action, self.paste_roi_action,
            self._action("另存副本", self.save_working_copy, "copy", admin=True),
            self.select_action, self.editor_zoom_area_action, self.editor_focus_action,
            self._action("居中", self.image_view.fit_image, "center"),
        ):
            editor_assets.addAction(action)
        for action in (self.copy_roi_action, self.paste_roi_action, self.editor_restore_action,
                       self.select_action, self.rectangle_action, self.editor_focus_action,
                       self.editor_zoom_area_action):
            button = editor_assets.widgetForAction(action)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            button.setAccessibleName(action.text())
            button.ensurePolished()
            button.setFixedWidth(max(28, button.minimumSizeHint().width()))
        self.geometry_tool_combo = QComboBox()
        self.geometry_tool_combo.setObjectName("geometry_tool")
        for label, value in (("区域形状", "select"), ("椭圆", "ellipse"),
                             ("圆形", "circle"), ("多边形", "polygon")):
            self.geometry_tool_combo.addItem(label, value)
        self.geometry_tool_combo.setToolTip("多边形逐点单击，双击结束；Esc取消")
        self.geometry_tool_combo.activated.connect(
            lambda _: self.set_geometry_tool(self.geometry_tool_combo.currentData()))
        editor_assets.addWidget(self.geometry_tool_combo)
        editor_commands = self._toolbar("工程工具", compact=True)
        for action in editor_tools:
            editor_commands.addAction(action)
        xml_button = editor_commands.widgetForAction(editor_tools[1])
        xml_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        xml_button.setAccessibleName(editor_tools[1].text())
        xml_button.ensurePolished()
        xml_button.setFixedWidth(max(28, xml_button.minimumSizeHint().width()))
        self.editor_reference_action = self._action(
            "读取参考色", self.read_editor_reference_color, guarded=False, admin=True)
        self.editor_reference_action.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogApplyButton))
        self.editor_reference_action.setToolTip("读取良品当前检测框的参考色；支持直播，只更新草稿")
        editor_commands.addAction(self.editor_reference_action)
        self.engineering_toolbars = (self.engineering_toolbar, editor_assets, editor_commands)
        from qt_edit_history import EditorHistory
        self._edit_history = EditorHistory(self, editor_assets)
        self.editor_undo_action = self._edit_history.undo_action
        self.editor_redo_action = self._edit_history.redo_action
        for toolbar in self.engineering_toolbars:
            toolbar.hide()
        self.pixel_label = QLabel()
        self.role_label = QLabel()
        self.role_label.setObjectName("current_role")
        self.statusBar().addPermanentWidget(self.role_label)
        self.statusBar().addPermanentWidget(self.pixel_label)
        self._set_state("STOP", "未选择程序")
        self._update_counts()

    def _toolbar(self, title, *, compact=False):
        toolbar = QToolBar(title, self)
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setIconSize(QSize(18, 18) if compact else QSize(24, 24))
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon if compact
                                   else Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        if compact:
            toolbar.setStyleSheet("QToolButton { padding: 4px 5px; }")
        self.addToolBarBreak()
        self.addToolBar(toolbar)
        return toolbar

    @staticmethod
    def _table(columns):
        table = QTableWidget(0, len(columns))
        table.setHorizontalHeaderLabels(columns)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        return table

    def _build_operator(self, panel):
        form = QFormLayout(panel)
        form.setContentsMargins(0, 4, 0, 4)
        self.product_mode_label = QLabel("同一产品")
        self.product_mode_label.setObjectName("production_product_mode")
        form.addRow("检测模式", self.product_mode_label)
        self.barcode_entry = QLineEdit()
        self.barcode_entry.returnPressed.connect(self._barcode_submitted)
        form.addRow("条码", self.barcode_entry)
        self._barcode_label = form.labelForField(self.barcode_entry)
        self.product_barcode_entries = {}
        self._product_barcode_labels = {}
        for channel in range(1, 9):
            field = QLineEdit()
            field.setObjectName(f"product_barcode_{channel}")
            field.setMaxLength(4096)
            field.setToolTip(f"相机{channel}对应产品的条码")
            field.returnPressed.connect(lambda c=channel: self._product_barcode_submitted(c))
            form.addRow(f"相机{channel}条码", field)
            self.product_barcode_entries[channel] = field
            self._product_barcode_labels[channel] = form.labelForField(field)
            field.hide()
            self._product_barcode_labels[channel].hide()
        self.rules_toggle = QToolButton()
        self.rules_toggle.setText("条码规则")
        self.rules_toggle.setCheckable(True)
        self.rules_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.rules_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.rules_toggle.setToolTip("展开或收起条码规则，仅管理员可修改")
        self.rules_panel = QWidget()
        form.addRow(self.rules_toggle)
        form.addRow(self.rules_panel)
        self.rules_toggle.toggled.connect(self._toggle_rules)
        form = QFormLayout(self.rules_panel)
        form.setContentsMargins(0, 0, 0, 0)
        self.rules_panel.hide()
        self.disable_enter = QCheckBox("禁用回车测试")
        form.addRow("", self.disable_enter)
        self.filter_barcode = QCheckBox("过滤条码")
        self.filter_start = QSpinBox()
        self.filter_length = QSpinBox()
        for field, value in ((self.filter_start, 1), (self.filter_length, 1000)):
            field.setRange(1, 10000)
            field.setValue(value)
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("起始"))
        filter_row.addWidget(self.filter_start)
        filter_row.addWidget(QLabel("长度"))
        filter_row.addWidget(self.filter_length)
        form.addRow(self.filter_barcode, filter_row)
        self.validate_barcode = QCheckBox("校验码长")
        self.expected_length = QSpinBox()
        self.expected_length.setRange(1, 10000)
        self.expected_length.setValue(16)
        form.addRow(self.validate_barcode, self.expected_length)
        self.contains_entry = QLineEdit()
        form.addRow("条码包含", self.contains_entry)
        self._rule_controls = (
            self.disable_enter, self.filter_barcode, self.filter_start, self.filter_length,
            self.validate_barcode, self.expected_length, self.contains_entry,
        )
        self._restore_rules(self._saved_rules)
        self._rule_values = self._read_rules()
        for widget in self._rule_controls:
            signal = (widget.toggled if isinstance(widget, QCheckBox) else
                      widget.valueChanged if isinstance(widget, QSpinBox) else widget.textChanged)
            signal.connect(self._rules_changed)
        self.save_rules_button = QPushButton(self._icon("save"), "保存条码规则")
        self.save_rules_button.setToolTip("保存本机条码规则，重启后保留")
        self.save_rules_button.clicked.connect(self.save_barcode_rules)
        form.addRow("", self.save_rules_button)

    def _toggle_rules(self, expanded):
        allowed = expanded and self.access.is_admin and self._idle()
        self.rules_panel.setVisible(allowed)
        self.rules_toggle.setArrowType(
            Qt.ArrowType.DownArrow if allowed else Qt.ArrowType.RightArrow)
        if expanded and not allowed:
            self.rules_toggle.setChecked(False)

    def _read_rules(self):
        return tuple(widget.isChecked() if isinstance(widget, QCheckBox) else
                     widget.value() if isinstance(widget, QSpinBox) else widget.text()
                     for widget in self._rule_controls)

    def _rules_changed(self, *_):
        if self.access.is_admin and self._idle():
            self._rule_values = self._read_rules()
            return
        self._restore_rules(self._rule_values)

    def _restore_rules(self, values):
        for widget, value in zip(self._rule_controls, values):
            widget.blockSignals(True)
            if isinstance(widget, QCheckBox):
                widget.setChecked(value)
            elif isinstance(widget, QSpinBox):
                widget.setValue(value)
            else:
                widget.setText(value)
            widget.blockSignals(False)

    def save_barcode_rules(self):
        if not self._idle() or not self._require_admin():
            return
        generation = self.access.generation
        try:
            rules = self._read_rules()
            self.rule_store.save(rules, before_commit=lambda: self.access.require_admin(generation))
            self._saved_rules = rules
            self._rules_error = None
            self.statusBar().showMessage("条码规则已保存", 6000)
            self._log("本机条码规则已保存。")
        except (OSError, ValueError) as exc:
            self._rule_values = self._saved_rules
            self._restore_rules(self._saved_rules)
            self._error(f"条码规则保存失败：{exc}")

    def _operator(self, raw=None):
        if self._rules_error:
            raise ValueError(self._rules_error)
        try:
            self.rule_store.check_unchanged()
        except (OSError, ValueError) as exc:
            raise ValueError(f"条码规则已更改或无法读取，请停止并重新打开软件：{exc}") from exc
        raw = self.barcode_entry.text() if raw is None else raw
        workflow = validate_workflow(self.current_program.extensions.get("workflow", {})) if self.current_program else {}
        if workflow.get("barcode_filter", {}).get("enabled"):
            return {"barcode": raw, "raw_barcode": raw, "task": "",
                    "deferred_filter": True}
        barcode = raw
        if self.filter_barcode.isChecked():
            start = self.filter_start.value() - 1
            barcode = barcode[start:start + self.filter_length.value()]
        else:
            barcode = barcode.replace(" ", "")
        if self.validate_barcode.isChecked() and len(barcode) != self.expected_length.value():
            raise ValueError(f"条码长度应为{self.expected_length.value()}，实际为{len(barcode)}。")
        contains = self.contains_entry.text()
        if contains and contains not in barcode:
            raise ValueError(f"条码未包含指定内容：{contains}")
        return {"barcode": barcode, "raw_barcode": raw, "task": ""}

    def _independent_products(self):
        return bool(self.current_program and product_mode(self.current_program) == "per_camera")

    def _sync_product_inputs(self):
        independent = self._independent_products()
        channels = product_channels(self.current_program) if (
            independent and any(w.enabled for w in self.current_program.windows)) else []
        self.product_mode_label.setText("各相机独立产品" if independent else "多相机检测同一产品")
        self.barcode_entry.setVisible(not independent)
        self._barcode_label.setVisible(not independent)
        self.barcode_entry.clear()
        for channel, field in self.product_barcode_entries.items():
            field.clear()
            field.setVisible(channel in channels)
            self._product_barcode_labels[channel].setVisible(channel in channels)
        self.tabs.setTabVisible(self.tabs.indexOf(self.product_result_table), independent)

    def _clear_product_barcodes(self):
        for field in self.product_barcode_entries.values():
            field.clear()

    def _product_operators(self):
        operators = {}
        for channel in product_channels(self.current_program):
            operator = self._operator(self.product_barcode_entries[channel].text())
            if not operator["barcode"].strip():
                raise ValueError(f"请扫描相机{channel}对应产品的条码。")
            operators[channel] = operator
        return operators

    def _product_barcode_submitted(self, channel):
        if (not self._independent_products() or self.disable_enter.isChecked()
                or self._closing or self._scan_active):
            return
        if not self._monitoring or not self._live:
            self.production_status.setText("未启动，条码未测试")
            return
        channels = product_channels(self.current_program)
        if channel not in channels:
            return
        try:
            operator = self._operator(self.product_barcode_entries[channel].text())
            if not operator["barcode"].strip():
                raise ValueError(f"相机{channel}的条码不能为空。")
        except ValueError as exc:
            self.production_status.setText(str(exc))
            self.product_barcode_entries[channel].setFocus()
            self.product_barcode_entries[channel].selectAll()
            return
        pending = [c for c in channels if not self.product_barcode_entries[c].text().strip()]
        if pending:
            self.production_status.setText(f"已扫码 {len(channels) - len(pending)}/{len(channels)}")
            self.operator_scroll.ensureWidgetVisible(self.product_barcode_entries[pending[0]])
            self.product_barcode_entries[pending[0]].setFocus()
            return
        try:
            operators = self._product_operators()
        except ValueError as exc:
            self.production_status.setText(str(exc))
            return
        self._pending_operator = {"product_operators": operators}
        self._scan_active = True
        self.production_status.setText(f"等待取图 | {len(operators)}件独立产品")
        self._live_timer.stop()
        self._sync_controls()
        self._live_next()

    def _sync_controls(self, *_):
        idle = self._idle()
        waiting = self._monitoring and self._live and not self._scan_active and not self._closing
        previewing = self._live and not self._scan_active and not self._closing
        administrator = self.access.is_admin
        for action in self._guarded:
            action.setEnabled(idle)
        for action in self._admin_actions:
            action.setEnabled(idle and administrator)
        self.unlock_action.setEnabled(idle and not administrator)
        self.role_action.setText("切到操作员" if administrator else "管理员登录")
        self.role_action.setEnabled(not self._closing and (idle or administrator))
        self.edit_action.setVisible(administrator)
        self.lock_action.setEnabled(not self._closing and administrator)
        self.role_label.setText("权限：管理员" if administrator else "权限：操作员")
        self.inspection_combo.setEnabled(idle)
        self.operator_panel.setEnabled(idle or waiting)
        self.barcode_action.setEnabled(idle or (waiting and self._camera_barcode is None))
        self.barcode_entry.setEnabled(idle or (waiting and self._camera_barcode is None))
        for action in (self.split_action, self.overview_action):
            action.setEnabled(idle or previewing)
        self.editor_dock.setEnabled(idle and administrator)
        for widget in self._rule_controls:
            widget.setEnabled(idle and administrator)
        self.save_rules_button.setEnabled(idle and administrator)
        self.rules_toggle.setVisible(administrator)
        self.rules_toggle.setEnabled(idle and administrator)
        if not administrator:
            self.rules_toggle.setChecked(False)
            self.rules_panel.hide()
        self.stop_action.setEnabled(not self._closing and (self.jobs.cancellable or self._live or self._monitoring))
        self.export_action.setEnabled(idle and (self.current_run is not None or self.batch_result is not None))
        if self.camera_dialog:
            self.camera_dialog.set_busy(not idle)
        self.image_view.setInteractive(idle)
        writable = bool(self.property_editor and self.property_editor._writable)
        program_writable = bool(self.current_program and is_working_copy(self.current_program.path))
        for action in (self.editor_save_action, self.rectangle_action, self.editor_templates_action):
            action.setEnabled(idle and administrator and writable)
        self.copy_roi_action.setEnabled(
            idle and administrator and writable and self.property_editor is not None)
        self.paste_roi_action.setEnabled(
            idle and administrator and writable and self.property_editor is not None
            and self._copied_roi is not None)
        can_edit_region = bool(
            idle and administrator and writable and self.current_image is not None
            and self._selected_index in self.image_view._windows)
        can_freeze_region = self._can_freeze_editor_region()
        self.rectangle_action.setEnabled(can_edit_region or can_freeze_region)
        has_test_items = bool(self.current_program and self.current_program.windows)
        can_create_first_item = idle and administrator and program_writable and not has_test_items
        self.add_region_action.setEnabled(
            can_create_first_item or (has_test_items and (can_edit_region or can_freeze_region)))
        for action in (self.add_subwindow_action, self.add_blank_subwindow_action):
            if action is not None:
                action.setEnabled(idle and administrator and (writable or can_create_first_item))
        self.editor_zoom_area_action.setEnabled(can_edit_region or can_freeze_region)
        self.geometry_tool_combo.setEnabled(can_edit_region)
        self.add_item_action.setEnabled(idle and administrator and program_writable)
        self.delete_item_action.setEnabled(
            self.add_item_action.isEnabled() and self._selected_index is not None
            and any(w.index == self._selected_index for w in self.current_program.windows))
        self.template_capture_action.setEnabled(self._can_freeze_template())
        self.editor_live_action.setEnabled(
            idle and administrator and self._edit and self.current_program is not None)
        self.editor_test_action.setEnabled(idle and administrator and self._edit and writable)
        template_source = self._editor_template_image()
        selected_camera = self.property_editor._spec.camera if self.property_editor else None
        can_acquire_template = (
            self.capture_context is None or selected_camera == self.channel
            or selected_camera in self.session.bindings)
        self.editor_capture_action.setEnabled(
            self._edit and ((self._can_freeze_template() and template_source is not None)
                            or (idle and administrator and writable and can_acquire_template)))
        self.editor_capture_action.setText("定格选模板" if self._live else "截取模板")
        reference_operator = (self.property_editor._selected_operator().upper()
                              if self.property_editor is not None else "")
        self.editor_reference_action.setText(
            "读取良品参数" if reference_operator == "COLORANALYSISHSV" else "读取参考色")
        self.editor_reference_action.setToolTip(
            "读取良品当前检测框的 HSV 范围和初始面积范围；支持直播，只更新草稿"
            if reference_operator == "COLORANALYSISHSV" else
            "读取良品当前检测框的参考色；支持直播，只更新草稿")
        self.editor_reference_action.setEnabled(bool(
            self._edit and administrator and writable and template_source is not None
            and reference_operator in {"COLOR_DIFF", "COLOR_DIFFERENCE", "COLORANALYSISHSV"}
            and self.property_editor._can_sample_color()))

    def toggle_access(self):
        if self.access.is_admin:
            self.lock_access()
        else:
            self.unlock_access()

    def _require_admin(self, generation=None):
        try:
            self.access.require_admin(generation)
        except AccessError as exc:
            self.statusBar().showMessage(str(exc), 8000)
            self._log(str(exc))
            self._sync_controls()
            return False
        return True

    def _access_changed(self):
        self._copied_roi = None
        if not self.access.is_admin:
            self._template_capture = None
            self._clear_property_editor()
            self._apply_edit_layout(False)
        for dialog in self.findChildren(WindowEditorDialog):
            dialog.revoke_access()
        for dialog in self.findChildren(ProgramDialog):
            dialog.sync_access()
        if self.camera_dialog:
            self.camera_dialog.sync_access()
        from qt_communication_dialog import CommunicationDialog
        from qt_workflow_dialog import WorkflowDialog
        for dialog in self.findChildren(CommunicationDialog):
            dialog.sync_access()
        if not self.access.is_admin:
            for dialog in self.findChildren(WorkflowDialog):
                dialog.reject()
        self._render()
        self._sync_controls()
        self._log("权限已切换：管理员" if self.access.is_admin else "权限已切换：操作员")

    def unlock_access(self):
        if not self._idle():
            return
        if self.access.configuration_error:
            QMessageBox.warning(self, "权限配置异常", self.access.configuration_error)
            return
        mode = "setup" if self.access.needs_setup else "unlock"
        PasswordDialog(self.access, mode, self).exec()
        self.access_controller.check()

    def lock_access(self):
        self.access.lock()
        self.access_controller.check()

    def change_password(self):
        if self._idle() and self._require_admin():
            PasswordDialog(self.access, "change", self).exec()
            self.access_controller.check()

    def _idle(self):
        return (not self.jobs.busy and not self._closing and not self._live
                and not self._monitoring and not self.session.live_active)

    def _catalog_programs(self):
        programs = []
        try:
            for entry in self.program_catalog.entries():
                try:
                    programs.append(self.program_catalog.load(entry.path))
                except Exception as exc:
                    self._log(f"程序无法读取：{entry.name}，{exc}")
            if self.program_catalog.configuration_error:
                raise ValueError(self.program_catalog.configuration_error)
        except Exception as exc:
            self._log(f"程序目录无法读取：{exc}")
            self.statusBar().showMessage(str(exc))
        return programs

    def _update_window_title(self):
        name = self.current_program.name if self.current_program else "未选择项目"
        self.setWindowTitle(f"项目：{name} | {APP_NAME} {BUILD_VERSION}")

    def load_program(self, program, *, keep_image=False):
        if not self._idle():
            return False
        if not self._property_update and not self._confirm_editor_change():
            return False
        # Complete filesystem work before committing the active recipe and results.
        product_mode(program)
        image_path, image = self.current_image_path, self.current_image
        if not keep_image:
            image_path = scene_image_path(program, self.channel)
            image = read_image(image_path) if image_path else None
            if image_path is not None and image is None:
                raise ValueError(f"无法读取程序图片：{image_path}")
        editing_status = "工作副本" if is_working_copy(program.path) else "只读工程"
        if (keep_image and self.current_program is not None
                and program.path == self.current_program.path
                and self.current_program.runtime_root is not None):
            program.runtime_root = self.current_program.runtime_root
        if not self._property_update:
            self._copied_roi = None
            self._clear_property_editor()
        self._clear_camera_barcode()
        self.current_program = program
        self._edit_history.program_loaded(program)
        self._invalidate()
        self._sync_product_inputs()
        self._update_window_title()
        if not keep_image:
            self.current_image_path, self.current_image = image_path, image
            self.capture_context = None
        self.info_table.setRowCount(0)
        enabled_windows = sum(window.enabled for window in program.windows)
        for key, value in (("程序名称", program.name), ("元件数量", len(program.components)),
                           ("窗口数量", len(program.windows)),
                           ("已启用窗口", f"{enabled_windows} / {len(program.windows)}"),
                           ("工程相机数", program.camera_count), ("编辑状态", editing_status)):
            self._append_row(self.info_table, [key, value])
        self.window_table.setRowCount(0)
        numbers = region_numbers(program)
        for window in program.windows:
            self._append_row(self.window_table, [
                region_label(window.index, numbers), window.camera, window.match_operator, ""])
        self._set_state("STOP", "离线预览" if not self.capture_context else f"相机{self.channel}")
        self._sync_channels()
        self._render()
        if self._edit and not self._property_update:
            index = self._selected_index
            self._select_window(index if any(w.index == index for w in program.windows)
                                else program.windows[0].index if program.windows else None)
        if not keep_image:
            self.image_view.fit_image()
        self._log(f"工程已加载：{program.name}，窗口{len(program.windows)}个。")
        self._sync_controls()
        return True

    def refresh_programs(self):
        if not self._idle():
            return
        self.programs = self._catalog_programs()

    def load_image(self, path):
        if not self._idle():
            return False
        if not self._confirm_editor_change():
            return False
        image = read_image(Path(path))
        if image is None:
            self._error("无法读取图像。")
            return False
        self._invalidate()
        self.current_image, self.current_image_path = image, Path(path)
        self.capture_context = None
        self._set_state("READY", "离线图片已加载")
        self._render()
        if self.property_editor:
            self.property_editor._image_size = image.shape[:2][::-1]
        self.image_view.fit_image()
        self._sync_controls()
        return True

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开图片", str(application_root()),
                                             "图像 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if path:
            self.load_image(path)

    def open_program(self):
        if not self._idle() or not self._confirm_editor_change():
            return
        dialog = ProgramDialog(
            self.program_catalog, call_program=self.load_program, parent=self,
            is_idle=self._idle,
            current_path=self.current_program.path if self.current_program else None)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        edit_after_call = accepted and getattr(dialog, "edit_requested", False) is True
        production_after_call = accepted and getattr(dialog, "production_requested", False) is True
        dialog.deleteLater()
        self.refresh_programs()
        if edit_after_call and self.current_program:
            self.set_edit(True)
            if self.current_program.windows:
                self._select_window(self.current_program.windows[0].index)
        elif production_after_call and self.current_program:
            self.start_monitor()
        if accepted and not production_after_call and self.current_program:
            self._restore_camera_connections()

    def _invalidate(self):
        self._preview_notice = ""
        self._paused_live_preview = False
        self.current_run = self.group_result = self.result_program = self.result_image = None
        self.sequence_result = None
        self.batch_result = None
        self.product_result_table.setRowCount(0)
        self.communication_report = {}
        self.inspection_combo.blockSignals(True)
        self.inspection_combo.clear()
        self.inspection_combo.hide()
        self.inspection_combo.blockSignals(False)
        self.result_table.setRowCount(0)
        self.result_view.set_image(None)
        self.progress.setValue(0)

    def _submit(self, kind, work, accepted=None, *, cancellable=True):
        if self.jobs.busy:
            return False
        self._callback = accepted
        def serialized(cancel, progress):
            if kind not in {"live", "close", "disconnect", "rollback"}:
                self.session.stop_live()
            return work(cancel, progress)
        if kind == "detect":
            return self.jobs.start(
                kind, serialized, cancellable=cancellable,
                accept_on_cancel=lambda payload: isinstance(payload, ProductBatch)
                and payload.acquisition.get("commit_started") is True)
        return self.jobs.start(kind, serialized, cancellable=cancellable)

    def run_once(self, *, internal=False, offline=False, operator=None):
        if self.jobs.busy or self._closing or ((self._live or self._monitoring) and not internal):
            return
        if not internal and not self._confirm_editor_change():
            return
        if self.current_program is None:
            self._end_live()
            self._error("请先选择并调用检测程序。")
            self._sync_controls()
            return
        try:
            independent = self._independent_products()
            operator = copy.deepcopy(operator) if operator is not None else (
                {"product_operators": self._product_operators()} if independent else self._operator())
            program = copy.deepcopy(self.current_program)
            if operator.get("trigger_step") is not None:
                step = operator["trigger_step"]
                if type(step) is not int or step not in sequence_steps(program):
                    raise ValueError("触发命令指定的检测步骤不存在。")
                program.windows = [w for w in program.windows if w.inspection == step]
                program.components = tuple(c for c in program.components if c.inspection == step)
            if not any(window.enabled for window in program.windows):
                raise ValueError("当前程序没有启用的测试项。")
            saved_rules = tuple(self._read_rules())
            communication_config = self.communication_store.load()
            connected = not offline and any(manager.connected for manager in self.session.managers.values())
            if independent and not connected:
                raise ValueError("独立产品模式需要各相机的新图，不能把一张离线图片用于多个产品。")
            if not connected:
                communication_config = {**communication_config, "enabled": False}
            if self._monitoring and not connected:
                raise ValueError("相机已断开，请重新连接后启动。")
            if not connected and self.capture_context is not None:
                raise ValueError("请先打开离线图片；相机画面请使用手动测试获取完整的新一轮图像。")
            routes = sequence_steps(program) if connected else {}
            required = sorted({c for channels in routes.values() for c in channels}) if connected else None
            if required and any(c not in self.session.managers or not self.session.managers[c].connected
                                for c in required):
                raise ValueError("工程所需相机尚未全部连接。")
            if not connected and self.current_image is None:
                raise ValueError("请打开图片或连接相机。")
        except ValueError as exc:
            self._end_live()
            if self.current_program and not any(window.enabled for window in self.current_program.windows):
                self._report_no_enabled_windows()
            else:
                self._error(str(exc))
            self._sync_controls()
            return
        image = self.current_image.copy() if self.current_image is not None else None
        source, context = self.current_image_path, copy.deepcopy(self.capture_context)
        self._invalidate()
        if connected:
            self._live_times.clear()
            self.frames.clear()
            self.current_image = self.capture_context = None
            self._render()
        self._set_state("CAPTURE" if connected else "RUNNING", "正在检测")
        if self._monitoring:
            self.production_status.setText(
                f"正在检测 | {len(required)}件独立产品" if independent
                else f"正在检测 | 条码 {operator['barcode']}")

        def detect(cancel, progress):
            if independent:
                managers = {channel: self.session._manager(channel) for channel in required}
                return run_product_batch(
                    managers, program, operator["product_operators"], saved_rules,
                    communication_config, cancel, root=application_root(), progress=progress)
            prepared = prepare_operator(operator, program, saved_rules, cancel)
            if required:
                settings = acquisition_settings(program)
                if len(routes) > 1 or settings["mode"] != "sequential":
                    payload = self.session.capture_sequence(program, cancel=cancel, progress=progress)
                else:
                    frames = self.session.capture(required, cancel, preview=False)
                    payload = run_camera_group(program, frames, cancel_event=cancel, operator=prepared)
            else:
                run = run_program(program, image, source_path=source, cancel_event=cancel,
                                  progress=progress, operator=prepared, apply_hooks=False)
                run.acquisition = context or {}
                payload = program, image, run
            self._finish_detection_payload(payload, program, prepared, communication_config, cancel)
            return payload

        self._submit("detect", detect, self._accept_detection)

    def run_image_sequence(self):
        if not self._idle() or self.current_program is None or not self._confirm_editor_change():
            return
        if self._independent_products():
            self._error("独立产品模式请连接各相机进行测试，不能合并为一份离线产品结果。")
            return
        try:
            from qt_sequence_images import SequenceImagesDialog
            from image_sequence import run_image_sequence
            from production_io import default_config
            dialog = SequenceImagesDialog(self.current_program, self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                dialog.deleteLater()
                return
            sources = dialog.sources()
            dialog.deleteLater()
            program = copy.deepcopy(self.current_program)
            operator, rules = self._operator(), tuple(self._read_rules())
        except (OSError, ValueError) as exc:
            self._error(str(exc))
            return
        self._invalidate()
        self._set_state("RUNNING", "正在执行分步骤图片测试")

        def detect(cancel, progress):
            prepared = prepare_operator(operator, program, rules, cancel)
            result = run_image_sequence(program, sources, cancel, progress)
            return self._finish_detection_payload(result, program, prepared, default_config(), cancel)

        self._submit("detect", detect, self._accept_detection)

    def _accept_detection(self, payload):
        if isinstance(payload, ProductBatch):
            self._accept_product_batch(payload)
            return
        completed_payload = payload
        if isinstance(payload, SequenceRun):
            self.sequence_result = payload
            self.inspection_combo.blockSignals(True)
            self.inspection_combo.clear()
            for step, group in payload.steps.items():
                self.inspection_combo.addItem(f"步骤{step} · {group.overall}", step)
            self.inspection_combo.setCurrentIndex(len(payload.steps) - 1)
            self.inspection_combo.setVisible(len(payload.steps) > 1)
            self.inspection_combo.blockSignals(False)
            payload = payload.steps[self.inspection_combo.currentData()]
        if isinstance(payload, tuple):
            self.result_program, self.result_image, self.current_run = payload
        else:
            self.group_result = payload
            self.frames = dict(self.session.frames)
            if self.channel not in payload.channels:
                self.channel = next(iter(payload.channels))
            item = payload.channels[self.channel]
            self.result_program, self.result_image, self.current_run = item.program, item.image, item.run
            self.current_image = item.image
            self.current_image_path = None
            self.capture_context = item.run.acquisition
        overall = self._overall_result()
        acquisition = self.sequence_result.acquisition if self.sequence_result else (
            self.group_result.acquisition if self.group_result else self.current_run.acquisition)
        self.communication_report = acquisition.get("communication", {})
        archive = acquisition.get("local_archive", {})
        if archive.get("status") == "saved":
            self._log(f"检测记录已保存：{Path(archive['log_path']).with_suffix('.log')}")
        elif archive.get("status") == "error":
            self._log(f"检测记录保存失败（不影响检测判定）：{archive.get('message', '')}")
        self._log("\n".join(cycle_log_lines(completed_payload, field_limit=512)))
        self._complete_external_trigger(overall)
        if overall in self.counts:
            self.counts[overall] += 1
        self._show_result()
        self._update_counts()
        if self._monitoring:
            self._scan_active = False
            self._pending_operator = None
            self.barcode_entry.clear()
            self.production_status.setText("直播中 | 等待扫码")
            self._sync_controls()
            self.focus_barcode()
            self._live_timer.start(0)

    @staticmethod
    def _finish_detection_payload(payload, program, operator, config, cancel):
        return finish_detection_payload(
            payload, program, operator, config, cancel, root=application_root())

    @staticmethod
    def _product_last_group(product):
        payload = product.payload
        if isinstance(payload, SequenceRun):
            return payload.steps[next(reversed(payload.steps))] if payload.steps else None
        return payload

    def _accept_product_batch(self, batch):
        self.batch_result = batch
        self.frames = {}
        self.product_result_table.setRowCount(0)
        for channel, product in batch.products.items():
            self._append_row(self.product_result_table, [
                channel, product.operator.get("barcode", ""), product.overall])
            if product.overall in self.counts:
                self.counts[product.overall] += 1
            self._log(
                f"相机{channel} | 产品条码 {log_value(product.operator.get('barcode', ''), 512)} | {product.overall}")
            if product.error:
                self._log(product.error)
            elif product.payload is not None:
                self._log("\n".join(cycle_log_lines(product.payload, field_limit=512)))
                group = self._product_last_group(product)
                item = group.channels[channel]
                self.frames[channel] = CameraFrame(item.image, copy.deepcopy(item.run.acquisition), item.inputs)
            archive = product.acquisition.get("local_archive", {})
            if archive.get("status") == "saved":
                self._log(f"检测记录已保存：{archive.get('log_path', '')}")
            elif archive.get("status") == "error":
                self._log(f"检测记录保存失败：{archive.get('message', '')}")
        self.session.frames = dict(self.frames)
        self.channel = self.channel if self.channel in batch.products else next(iter(batch.products))
        self._select_product_result(self.channel)
        self.tabs.setCurrentWidget(self.product_result_table)
        self._update_counts()
        if self._monitoring:
            self._scan_active = False
            self._pending_operator = None
            self._clear_product_barcodes()
            self.production_status.setText("直播中 | 等待下一批产品扫码")
            self._sync_controls()
            self.focus_barcode()
            self._live_timer.start(0)

    def _product_result_selected(self, row):
        if self.batch_result is None or not self._idle() or row < 0:
            return
        item = self.product_result_table.item(row, 0)
        if item is not None:
            self._select_product_result(int(item.text()))
            self.tabs.setCurrentWidget(self.product_result_table)

    def _select_product_result(self, channel):
        product = self.batch_result.products.get(channel) if self.batch_result else None
        if product is None:
            return False
        self._paused_live_preview = False
        self._preview_notice = ""
        self.channel = channel
        self.current_run = self.result_image = self.result_program = self.current_image = None
        self.current_image_path = self.capture_context = None
        self.sequence_result = self.group_result = None
        self.result_view.set_image(None)
        self.result_table.setRowCount(0)
        self.inspection_combo.blockSignals(True)
        self.inspection_combo.clear()
        payload = product.payload
        if isinstance(payload, SequenceRun):
            self.sequence_result = payload
            for step, group in payload.steps.items():
                self.inspection_combo.addItem(f"步骤{step} · {group.overall}", step)
            self.inspection_combo.setCurrentIndex(len(payload.steps) - 1)
        self.inspection_combo.setVisible(self.inspection_combo.count() > 1)
        self.inspection_combo.blockSignals(False)
        self.communication_report = product.acquisition.get("communication", {})
        if payload is None:
            self._set_state("ERROR", f"相机{channel} | 条码 {product.operator.get('barcode', '')}\n{product.error}")
            self.progress.setValue(100)
            self._render()
        else:
            self.group_result = self._product_last_group(product)
            item = self.group_result.channels[channel]
            self.result_program, self.result_image, self.current_run = item.program, item.image, item.run
            self.current_image, self.capture_context = item.image, item.run.acquisition
            self._show_result()
        self._sync_controls()
        return True

    def _overall_result(self):
        if self.batch_result is not None:
            product = self.batch_result.products.get(self.channel)
            return product.overall if product else "PREVIEW"
        if self.sequence_result is not None:
            return self.sequence_result.overall
        if self.group_result is not None:
            return self.group_result.overall
        return self.current_run.overall if self.current_run else "PREVIEW"

    def _inspection_selected(self, index):
        if not self._idle() or self.sequence_result is None or index < 0:
            return
        group = self.sequence_result.steps.get(self.inspection_combo.itemData(index))
        if group is None:
            return
        self.group_result = group
        if self.channel not in group.channels:
            self.channel = next(iter(group.channels))
        item = group.channels[self.channel]
        self.result_program, self.result_image, self.current_run = item.program, item.image, item.run
        self.current_image, self.capture_context = item.image, item.run.acquisition
        self.current_image_path = None
        self._show_result()
        self._sync_controls()

    def _show_result(self):
        run = self.current_run
        self.result_table.setRowCount(0)
        numbers = region_numbers(self.result_program or self.current_program)
        for record in run.records:
            self._append_row(self.result_table, [region_label(record.index, numbers), record.match_operator, record.result,
                                                result_metric_text(record), result_output_text(record),
                                                "" if record.defect_area is None else f"{record.defect_area:.3f}",
                                                record.message])
            row = self.result_table.rowCount() - 1
            self.result_table.item(row, 4).setToolTip(result_output_text(record, field_limit=None))
            for column in (3, 6):
                self.result_table.item(self.result_table.rowCount() - 1, column).setToolTip(record.message)
        overall = self._overall_result()
        detail = (f"累计检测 {sum(self.counts.values())}件" if self.batch_result is not None
                  else f"第{sum(self.counts.values())}次检测")
        if self.group_result:
            detail += f" | 相机{self.channel}"
        if self.sequence_result:
            detail += f" | 步骤{self.inspection_combo.currentData()}"
        communication = self.communication_report.get("communicationStatus")
        if communication and communication != "disabled":
            labels = {"acknowledged": "已确认", "written_local": "已写入文件",
                      "sent_unconfirmed": "已发送，未确认", "device_confirmed": "设备已回执",
                      "pending": "待重试", "uncertain": "接收状态待确认", "partial": "部分确认",
                      "failed": "失败", "error": "异常", "skipped": "未发送"}
            detail += f"\n通信：{labels.get(communication, '待确认')}"
        if run.operator.get("barcode"):
            detail += f"\n条码 {run.operator['barcode']}"
        self._set_state(overall, detail)
        self.tabs.setCurrentWidget(self.result_table)
        self.progress.setValue(100)
        results = {record.index: record for record in run.records}
        if self.current_program:
            for row, window in enumerate(self.current_program.windows):
                record = results.get(window.index)
                values = (
                    record.result if record else "",
                    result_metric_text(record) if record else "",
                    result_output_text(record) if record else "",
                    "" if record is None or record.defect_area is None else f"{record.defect_area:.3f}",
                    record.message if record else "",
                )
                for offset, value in enumerate(values, 3):
                    self.window_table.setItem(row, offset, QTableWidgetItem(value))
                if record:
                    self.window_table.item(row, 5).setToolTip(result_output_text(record, field_limit=None))
                    self.window_table.item(row, 7).setToolTip(record.message)
        self.statusBar().showMessage(f"检测结果：{overall}", 15000)
        self._sync_channels()
        self._render()

    def start_monitor(self):
        if not self._idle() or not self._confirm_editor_change():
            return
        try:
            if self.current_program is None:
                raise ValueError("请先选择并调用检测程序。")
            camera_barcode = validate_camera_barcode_program(self.current_program)
            config = self.communication_store.load()
            product_communication_config(self.current_program, config)
            if self._independent_products() and config.get("trigger", {}).get("enabled"):
                raise ValueError("独立产品模式请使用各相机条码栏；现有单条码外部触发协议不能区分多个产品。")
            routes = sequence_steps(self.current_program)
            channels = sorted({c for group in routes.values() for c in group})
            if any(channel > self.session.count for channel in channels):
                raise ValueError("工程所需相机超过已配置数量，请先完成相机绑定。")
            disconnected = [channel for channel in channels
                            if channel not in self.session.managers
                            or not self.session.managers[channel].connected]
            if any(channel not in self.session.bindings for channel in disconnected):
                raise ValueError("工程所需相机尚未绑定，请先打开相机设置。")
            if camera_barcode["enabled"]:
                selected = next(w for w in self.current_program.windows
                                if w.identifier == camera_barcode["window_id"])
                if selected.camera not in channels or not self.session.bindings.get(selected.camera):
                    raise ValueError("扫码窗口所属相机尚未配置绑定。")
                if selected.camera not in disconnected:
                    self.session._manager(selected.camera)
        except (ValueError, CameraError) as exc:
            if self.current_program and not any(window.enabled for window in self.current_program.windows):
                self._report_no_enabled_windows()
            else:
                self._error(str(exc))
            return
        if self._edit:
            self._clear_property_editor()
            self._apply_edit_layout(False)
        self._invalidate()
        self._clear_camera_barcode()
        if camera_barcode["enabled"]:
            self._camera_barcode = CameraBarcodeTrigger(camera_barcode)
            self._camera_barcode_program = copy.deepcopy(self.current_program)
            self._camera_barcode_program.runtime_root = (
                self.current_program.runtime_root or self.runtime or self.current_program.path.parent)
        self._monitoring = True
        self._live_timeouts = 0
        self._preview_notice = ""
        self._live_channels = sorted(set(channels) | {
            channel for channel, manager in self.session.managers.items() if manager.connected})
        self._pending_operator = None
        self._scan_active = False
        self.barcode_entry.clear()
        self._clear_product_barcodes()
        self.production_status.setText("正在连接相机" if disconnected else "直播中 | 等待扫码")
        if len(self._live_channels) > 1:
            self.set_overview(True)
        if disconnected:
            self._set_state("CONNECTING", "正在连接工程所需相机")

            def connect(cancel, progress):
                self.session.scan()
                return self.session.connect(channels, cancel)

            self._submit("connect", connect, self._production_connected)
        else:
            self._live = True
            if not self._start_external_trigger():
                return
            self._set_state("LIVE", "相机直播")
            self._live_next()
            self._sync_controls()
            self.focus_barcode()

    def _production_connected(self, frames):
        self._live = True
        if not self._start_external_trigger():
            return
        self.production_status.setText("直播中 | 等待扫码")
        self._accept_frames(frames)
        self._sync_controls()
        self.focus_barcode()

    def _barcode_submitted(self):
        if self._monitoring and self._camera_barcode is not None:
            return
        if self._independent_products():
            return
        if self.disable_enter.isChecked() or self._closing or self._scan_active:
            return
        if not self._monitoring or not self._live:
            self.production_status.setText("未启动，条码未测试")
            return
        try:
            operator = self._operator()
            if not operator["barcode"].strip():
                raise ValueError("条码不能为空。")
        except ValueError as exc:
            self.production_status.setText(str(exc))
            self._log(str(exc))
            self.focus_barcode()
            return
        # Freeze the scan before the in-flight preview returns; SDK calls stay serialized.
        self._pending_operator = operator
        self._scan_active = True
        self.production_status.setText(f"等待取图 | 条码 {operator['barcode']}")
        self._live_timer.stop()
        self._sync_controls()
        self._live_next()

    def _clear_camera_barcode(self):
        self._camera_barcode_generation += 1
        self._camera_barcode = None
        self._camera_barcode_program = None
        self._camera_barcode_error = ""

    def _accept_camera_barcode(self, generation, gate, observation):
        if (generation != self._camera_barcode_generation or gate is not self._camera_barcode
                or gate is None or not self._monitoring or not self._live or self._closing):
            return
        if self._scan_active or self._pending_operator is not None or self.jobs.busy:
            gate.interrupt()
            return
        message = observation.get("message") if observation else None
        if message and message != self._camera_barcode_error:
            self._camera_barcode_error = message
            spec = next(w for w in self._camera_barcode_program.windows
                        if w.identifier == gate.config["window_id"])
            self._log(f"摄像头扫码失败 camera={spec.camera} window={log_value(spec.identifier, 512)}"
                      f" | {log_value(message, 1024)}")
        raw = gate.observe(observation)
        if raw is None:
            return
        spec = next(w for w in self._camera_barcode_program.windows
                    if w.identifier == gate.config["window_id"])
        self._log(f"扫码来源 camera={spec.camera} window={log_value(spec.identifier, 512)}"
                  f" | 条码 {log_value(raw, 512)}")
        self.barcode_entry.setText(raw)
        self._pending_operator = {
            "barcode": raw, "raw_barcode": raw, "task": "",
            "barcode_source": "camera", "barcode_camera": spec.camera,
            "barcode_window_id": spec.identifier,
        }
        self._scan_active = True
        self.production_status.setText(f"相机扫码 | 等待取图 | 条码 {log_value(raw, 512)}")
        self._live_timer.stop()
        self._sync_controls()
        self._live_next()

    def _start_external_trigger(self):
        if self._camera_barcode is not None:
            return True
        from production_triggers import TriggerService
        try:
            self._trigger_retired = [service for service in self._trigger_retired if service.running]
            if self._trigger_retired:
                raise ValueError("外部触发正在停止，请稍后重新启动。")
            config = self.communication_store.load()
            self._trigger_generation += 1
            generation = self._trigger_generation
            service = TriggerService(
                config, on_trigger=lambda event: self.external_trigger.emit((generation, event)),
                on_error=lambda message: self.external_trigger_error.emit((generation, message)))
            if service.start():
                self._trigger_service = service
                self._log("外部触发已启动。")
            return True
        except (OSError, ValueError) as exc:
            self._end_live()
            self._error(str(exc))
            self._sync_controls()
            return False

    def _external_trigger_received(self, value):
        generation, event = value
        if generation != self._trigger_generation or self._trigger_service is None:
            return
        if (self._closing or not self._monitoring or not self._live or self._scan_active
                or self._camera_barcode is not None):
            self._trigger_service.complete(event["triggerId"], {
                "result": "ERROR", "barcode": event.get("barcode", "")})
            return
        self._trigger_event = event
        try:
            if self._independent_products():
                raise ValueError("独立产品模式不接受未指定各相机条码的外部触发。")
            if event.get("barcode"):
                self.barcode_entry.setText(event["barcode"])
            operator = self._operator()
            if not operator["barcode"].strip():
                raise ValueError("外部触发前必须有有效条码。")
            if event.get("scope") == "step":
                operator["trigger_step"] = event["step"]
                if event["step"] not in sequence_steps(self.current_program):
                    raise ValueError("外部触发指定的步骤不存在。")
            operator["trigger_id"] = event["triggerId"]
            operator["trigger_source"] = event["source"]
            self._pending_operator = operator
            self._scan_active = True
            self._live_timer.stop()
            self.production_status.setText(f"外部触发 | 条码 {operator['barcode']}")
            self._sync_controls()
            self._live_next()
        except (ValueError, OSError) as exc:
            self._complete_external_trigger("ERROR")
            self.production_status.setText(str(exc))
            self._log(str(exc))

    def _external_trigger_failed(self, value):
        generation, message = value
        if generation == self._trigger_generation and self._trigger_service is not None:
            self.stop()
            self._error(message)

    def _complete_external_trigger(self, result):
        event, self._trigger_event = self._trigger_event, None
        if event is None or self._trigger_service is None:
            return
        run = self.current_run
        barcode = event.get("barcode", "")
        try:
            completed = self._trigger_service.complete(event["triggerId"], {
                "runId": self.sequence_result.cycle_id if self.sequence_result else (
                    self.group_result.cycle_id if self.group_result else run.run_id if run else ""),
                "barcode": barcode, "project": self.current_program.name if self.current_program else "",
                "result": result, "time": datetime.now(timezone.utc).isoformat()})
            if not completed:
                self._log("外部触发回执未接受，连接可能已超时。")
        except (ValueError, OSError) as exc:
            self._log(f"外部触发回执失败：{exc}")

    def _end_live(self):
        self._clear_camera_barcode()
        self._template_capture = None
        self._live_timer.stop()
        self._complete_external_trigger("ERROR")
        if self._trigger_service is not None:
            self._trigger_service.stop(timeout=0)
            self._trigger_retired.append(self._trigger_service)
            self._trigger_service = None
        self._trigger_generation += 1
        self._live = self._monitoring = False
        self._pending_operator = None
        self._scan_active = False
        self._live_times.clear()
        self.production_status.setText("已停止")
        QTimer.singleShot(0, self._release_live)

    def _release_live(self):
        if (not self._live and not self._closing and not self.jobs.busy
                and self.session.live_active):
            self._submit("live-stop", lambda cancel, progress: None, cancellable=False)

    def stop(self):
        if self.jobs.busy and not self.jobs.cancellable:
            return
        if self._live and self.current_image is not None and not self._scan_active:
            self._preview_notice = "直播已暂停 | 保留最后一帧（非实时）"
            self._paused_live_preview = True
        self._end_live()
        if self.jobs.busy:
            self.jobs.cancel()
            self._set_state("STOPPING", "正在停止")
        else:
            self._set_state("STOP", "已停止")
            self._release_live()
        self._render(preview=self._paused_live_preview)
        self._sync_controls()

    def reset(self):
        if self._idle():
            self._clear_camera_barcode()
            self._invalidate()
            self.counts = dict.fromkeys(self.counts, 0)
            self._update_counts()
            self._set_state("STOP", "已复位")
            self._render()
            self._sync_controls()

    def _sync_channels(self):
        count = max(self.session.count,
                    max((w.camera for w in self.current_program.windows), default=1)
                    if self.current_program else 1,
                    max(self.group_result.channels, default=1)
                    if self.group_result else 1)
        self.channel = min(self.channel, count)

    def _channel_selected(self, index):
        if not self._idle() or index < 0:
            return False
        if not self._confirm_editor_change():
            return False
        if self.batch_result is not None:
            return self._select_product_result(index + 1)
        if self.group_result and index + 1 not in self.group_result.channels:
            self._sync_channels()
            self.statusBar().showMessage("当前步骤没有该相机的检测结果。", 5000)
            return False
        self.channel = index + 1
        if self.group_result and self.channel in self.group_result.channels:
            item = self.group_result.channels[self.channel]
            self.result_program, self.result_image, self.current_run = item.program, item.image, item.run
            self.current_image, self.capture_context = item.image, item.run.acquisition
            self._show_result()
        else:
            self._invalidate()
            frame = self.frames.get(self.channel)
            path = scene_image_path(self.current_program, self.channel) if (
                frame is None and self.current_program is not None) else None
            self.current_image = frame.image if frame else read_image(path) if path else None
            self.capture_context = frame.metadata if frame else None
            self.current_image_path = path
            self._set_state("READY" if frame else "STOP", f"相机{self.channel}")
            self._render()
        self._sync_controls()
        if self._edit:
            self._clear_property_editor()
            candidate = next((w for w in self.current_program.windows if w.camera == self.channel), None) if self.current_program else None
            self._select_window(candidate.index if candidate else None)
        return True

    def _overview_channel_selected(self, channel):
        if self._live and not self._scan_active and not self._closing:
            frame = self.frames.get(channel)
            if frame is not None:
                if self.batch_result is not None:
                    self._select_product_result(channel)
                self.channel = channel
                self.current_image, self.capture_context = frame.image, frame.metadata
                self.current_image_path = None
                self.set_overview(False)
                self._render(preview=True)
                self._sync_controls()
            return
        if not self._idle():
            return
        if self._channel_selected(channel - 1):
            self.set_overview(False)

    def show_workflow(self):
        if not self._idle() or not self.current_program or not self._require_admin():
            return
        if not self._confirm_editor_change():
            return
        try:
            from qt_workflow_dialog import WorkflowDialog
            dialog = WorkflowDialog(
                self.current_program, access=self.access, is_idle=self._idle, parent=self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.load_program(dialog.program, keep_image=True)
                self._log("工程流程已保存。")
            dialog.deleteLater()
        except (OSError, ValueError) as exc:
            self._error(str(exc))

    def show_recognition_tools(self):
        from qt_recognition_tools import RecognitionToolsDialog
        dialog = RecognitionToolsDialog(parent=self)
        dialog.exec()
        dialog.deleteLater()

    def show_training(self):
        if not self._idle() or not self._require_admin():
            return
        from qt_training_dialog import TrainingDialog
        root = application_root() if getattr(sys, "frozen", False) else project_root()
        dialog = TrainingDialog(root, access=self.access, is_idle=self._idle, parent=self)
        dialog.artifacts_ready.connect(lambda result: self._log(f"模型准备完成：{result.onnx_path}"))
        dialog.exec()
        dialog.deleteLater()

    def show_communication(self):
        if not self._idle() or not self._require_admin():
            return
        from qt_communication_dialog import CommunicationDialog
        dialog = CommunicationDialog(
            self.communication_store, access=self.access, is_idle=self._idle, parent=self)
        dialog.saved.connect(lambda _: self._log("生产通信设置已保存。"))
        dialog.exec()
        dialog.deleteLater()

    def retry_communication(self):
        if not self._idle() or not self._require_admin():
            return
        try:
            config = self.communication_store.load()
        except (OSError, ValueError) as exc:
            self._error(str(exc))
            return

        def accepted(reports):
            self._text_dialog("通信重试结果", "\n".join(
                f"{item['runId']} | {item['communicationStatus']}" for item in reports)
                or "没有可重试记录。")

        self._submit("communication", lambda cancel, progress: ProductionIO(
            config, root=application_root()).retry_pending(cancel), accepted)

    def show_camera_dialog(self, *, scan_if_needed=True):
        if self.camera_dialog is None:
            self.camera_dialog = CameraDialog(self.session, self, access=self.access)
            self.camera_dialog.request.connect(self._camera_request)
            self.camera_dialog.gain_changed.connect(self.set_gain)
            self.camera_dialog.admin_login_requested.connect(self.unlock_access)
            self.camera_dialog.finished.connect(self._camera_settings_closed)
            self.set_gain(self._gain)
        self.camera_dialog.refresh()
        self.camera_dialog.show()
        self.camera_dialog.raise_()
        self._sync_controls()
        if scan_if_needed and not self.session.devices and self._idle():
            self._camera_request("scan", {})

    def _camera_settings_closed(self, *_):
        if not self.jobs.busy:
            self._sync_channels()
            if self._overview:
                self.set_overview(True)

    def open_cameras(self):
        self.show_camera_dialog(scan_if_needed=False)
        if self.session.bindings:
            self._camera_request("connect", {"channels": sorted(self.session.bindings)})
        else:
            self._camera_request("scan", {})

    def _camera_request(self, command, payload):
        payload = payload or {}
        if command == "stop":
            self.stop()
            return
        if not self._idle():
            return
        if command == "apply" and not self._require_admin():
            return
        channels = payload.get("channels", [payload.get("channel", self.channel)])
        if command == "live":
            self.start_live(channels)
            return
        if command in {"capture", "detect"}:
            if payload.get("detect") or command == "detect":
                self.run_once()
            else:
                self.capture(channels)
            return
        if command == "scan":
            if self.camera_dialog:
                self.camera_dialog.set_scan_status("正在搜索可用相机…")
            self._submit("scan", lambda cancel, progress: self.session.scan())
        elif command == "connect":
            self._invalidate()
            def connect(cancel, progress):
                self.session.scan()
                return self.session.connect(channels, cancel)
            self._submit("connect", connect, self._accept_frames)
        elif command == "disconnect":
            self.disconnect_cameras(channels)
        elif command == "read":
            self._submit("parameters", lambda cancel, progress: self.session.parameters(payload["channel"]))
        elif command == "apply":
            generation = self.access.generation
            channel = payload["channel"]
            identity = payload["expected_identifier"]
            values = payload.get("parameters", payload.get("values", {}))
            self._invalidate()
            self.frames.pop(channel, None)
            self.session.frames.pop(channel, None)
            if self.capture_context and self.channel == channel:
                self.current_image = self.capture_context = self.current_image_path = None
            self._render()
            self._set_state("PARAMETERS", "正在更新相机参数")
            def apply_parameters(cancel, progress):
                self.access.require_admin(generation)
                return self.session.apply_parameters(channel, identity, **values)

            self._submit("parameters", apply_parameters,
                lambda values: self._set_state("STOP", "相机参数已应用并保存，请重新取图检测"
                    if values.get("parameters_saved") else "相机参数已更新，请重新取图检测"))
        self._sync_controls()

    def capture(self, channels=None, *, preview=True):
        if not self._idle():
            return
        channels = channels or list(range(1, self.session.count + 1))
        self._invalidate()
        self.frames.clear()
        self.current_image = self.capture_context = None
        self._render()
        self._set_state("CAPTURE", "正在取图")
        self._submit("capture", lambda cancel, progress: self.session.capture(channels, cancel, preview=preview),
                     self._accept_frames)

    def _accept_frames(self, frames):
        if not frames or self._template_capture is not None:
            return
        if self._live_timeouts:
            self._log("相机直播已恢复新帧。")
            self.production_status.setText("直播中 | 等待扫码" if self._monitoring else "相机预览")
            if self.camera_dialog:
                self.camera_dialog.status_label.setText("相机直播已恢复")
        self._live_timeouts = 0
        self._preview_notice = ""
        self._paused_live_preview = False
        previous_channel = self.channel
        self.frames.update(frames)
        if self.channel not in frames:
            self.channel = next(iter(frames))
        frame = frames[self.channel]
        self.current_image, self.capture_context = frame.image, frame.metadata
        self.current_image_path = None
        if not self._live or (self.current_run is None and self.batch_result is None and not self._scan_active):
            self._set_state("LIVE" if self._live else "READY", "相机直播" if self._live else "相机图片已就绪")
        if not self._live or previous_channel != self.channel:
            self._sync_channels()
        if self._live:
            self._live_times.append(time.monotonic())
        self._render(preview=self._live)
        if self._live:
            elapsed = time.monotonic() - self._live_started
            delay = max(0, math.ceil((1 / 30 - elapsed) * 1000))
            self._live_timer.start(0 if self._pending_operator is not None else delay)

    def start_editor_live(self):
        if (not self._idle() or not self._edit or self.current_program is None
                or not self._require_admin()):
            return
        generation = self.access.generation
        if not self._confirm_editor_change() or not self._require_admin(generation):
            return
        program = self.current_program
        selected = next((w for w in program.windows if w.index == self._selected_index), None)
        channel = selected.camera if selected is not None else self.channel
        if channel > self.session.count or channel not in self.session.bindings:
            self._error(f"相机{channel}尚未绑定，请先在“系统 → 相机设置”中完成绑定。")
            return
        self.channel = channel
        self.set_overview(False)
        manager = self.session.managers.get(channel)
        if manager is not None and manager.connected:
            self.start_live([channel])
            return
        self.production_status.setText(f"正在连接相机{channel}")
        self._set_state("CONNECTING", f"正在连接相机{channel}")

        def connect(cancel, progress):
            self.access.require_admin(generation)
            self.session.scan()
            self.access.require_admin(generation)
            return self.session.connect([channel], cancel)

        def connected(frames):
            if (not self._edit or self.current_program is not program
                    or not self._require_admin(generation)):
                return
            self._accept_frames(frames)
            self.start_live([channel])

        self._submit("connect", connect, connected)

    def start_live(self, channels=None):
        if not self._idle() or not self._confirm_editor_change():
            return
        self._invalidate()
        self._live = True
        self._live_timeouts = 0
        self._preview_notice = ""
        self._live_times.clear()
        self.production_status.setText("相机预览")
        self._live_channels = channels or list(range(1, self.session.count + 1))
        if len(self._live_channels) > 1:
            self.set_overview(True)
        self._live_next()

    def _live_next(self):
        if self._live and not self._closing and not self.jobs.busy:
            if self._pending_operator is not None:
                operator, self._pending_operator = self._pending_operator, None
                self.run_once(internal=True, operator=operator)
                return
            if self._scan_active:
                return
            channels = list(self._live_channels)
            self._live_started = time.monotonic()
            generation = self._camera_barcode_generation
            gate = self._camera_barcode if self._monitoring else None
            program = self._camera_barcode_program

            def capture_live(cancel, progress):
                frames = self.session.capture_live(channels, cancel)
                observation = None
                if gate is not None:
                    spec = next(w for w in program.windows if w.identifier == gate.config["window_id"])
                    observation = gate.sample(frames.get(spec.camera), program, cancel)
                return frames, observation

            def accepted(payload):
                if generation != self._camera_barcode_generation or not self._live or self._closing:
                    return
                frames, observation = payload
                self._accept_frames(frames)
                self._accept_camera_barcode(generation, gate, observation)

            self._submit("live", capture_live, accepted)

    def disconnect_cameras(self, channels=None):
        if self.jobs.busy:
            return
        self._invalidate()
        self.frames.clear()
        self.current_image = self.capture_context = self.current_image_path = None
        self._render()
        self._submit("disconnect", lambda cancel, progress: self.session.disconnect(channels), cancellable=False)

    def _restore_camera_connections(self):
        if not self._idle():
            return

        def accepted(frames, targets):
            self._accept_frames(frames)
            if self.current_program is not None and self._idle():
                self.start_live(targets)

        channels = []
        for channel in self.session.auto_connect_channels:
            manager = self.session.managers.get(channel)
            if (channel not in self._auto_connect_attempted
                    and (manager is None or not manager.connected)):
                channels.append(channel)
        if not channels:
            connected = [channel for channel in self.session.auto_connect_channels
                         if (self.session.managers.get(channel) is not None
                             and self.session.managers[channel].connected)]
            current = self.frames.get(self.channel)
            if (connected and self.capture_context is None
                    and (current is None or self.current_image is not current.image)):
                self._set_state("CAPTURE", "正在刷新已连接相机的画面")
                callback = (self._accept_frames if self.current_program is None
                            else lambda frames: accepted(frames, connected))
                self._submit(
                    "capture",
                    lambda cancel, progress: self.session.capture(connected, cancel, preview=True),
                    callback)
            return
        self._auto_connect_attempted.update(channels)
        self._set_state("CONNECTING", "正在恢复上次打开的相机")

        def connect(cancel, progress):
            self.session.scan()
            return self.session.connect(channels, cancel)

        callback = (self._accept_frames if self.current_program is None
                    else lambda frames: accepted(frames, channels))
        self._submit("connect", connect, callback)

    def build_camera_test_program(self):
        if not self._idle() or not self._require_admin():
            return
        windows = [WindowSpec(f"camera-{i}", "", i, "AVERAGE", "PRIMAL", (0, 0, 128, 128), camera=i)
                   for i in range(1, self.session.count + 1)]
        if self.load_program(ProgramSpec("多相机取图验证", application_root() / "camera-test" / "Prog.xml",
                                        windows, camera_count=self.session.count,
                                        limitations=("设备取图验证工程，不作产品合格判定。",))):
            self._restore_camera_connections()

    def _job_finished(self, kind, payload):
        callback, self._callback = self._callback, None
        if self._closing and kind != "close":
            try:
                if (callback and isinstance(payload, ProductBatch)
                        and payload.acquisition.get("commit_started") is True):
                    callback(payload)
            except Exception as exc:
                self._log(f"已保存的产品结果显示失败：{type(exc).__name__}: {exc}")
            finally:
                self._begin_close()
            return
        if kind == "close":
            self._allow_close = True
            self.close()
            return
        if callback:
            try:
                callback(payload)
            except Exception as exc:
                self._job_failed(kind, f"{type(exc).__name__}: {exc}")
                return
        if kind in {"disconnect", "rollback"}:
            self._set_state("STOP", "相机已关闭" if kind == "disconnect" else "连接已取消")
        if kind != "live":
            self._sync_channels()
        if self.camera_dialog:
            if kind == "scan":
                self.camera_dialog.set_scan_status("")
            if kind == "live":
                self.camera_dialog.refresh_preview()
            else:
                self.camera_dialog.refresh()
        self._release_live()
        self._finish_template_capture()
        self._sync_controls()

    def _job_failed(self, kind, message):
        self._callback = None
        if kind == "live" and self._camera_barcode is not None:
            self._camera_barcode.interrupt()
        if (kind == "live" and self._live and not self._closing
                and isinstance(self.jobs.last_error, PreviewFramePending)
                and not self.jobs.last_error.cleanup_errors):
            self._live_timeouts += 1
            if self._live_timeouts < 3:
                self._live_times.clear()
                for frame in self.frames.values():
                    frame.metadata["preview_waiting"] = True
                self._preview_notice = (
                    f"等待新帧（{self._live_timeouts}/3） | 保留画面非实时")
                self.production_status.setText(self._preview_notice)
                self._log(f"直播短暂无数据，正在重试：{message}")
                self._render(preview=True)
                if self.camera_dialog:
                    self.camera_dialog.status_label.setText(self._preview_notice)
                self._live_timer.start(150)
                self._sync_controls()
                return
            message = f"直播连续3次未收到完整新帧，已停止。请检查相机、曝光和连接。\n{message}"
        self._end_live()
        if self._closing and kind != "close":
            self._begin_close()
            return
        if kind == "close":
            self._closing = False
        if kind not in {"live", "live-stop"}:
            self._invalidate()
        if kind in {"capture", "connect", "live", "live-stop", "detect", "disconnect", "rollback"}:
            self.frames.clear()
            self.current_image = self.capture_context = None
            self._preview_notice = ("直播已中断，请查看错误信息后重新打开相机"
                                    if kind in {"live", "live-stop"} else "")
            self._render()
        self._error(message)
        if self.camera_dialog:
            if kind == "scan":
                self.camera_dialog.set_scan_status(f"相机搜索失败：{message}")
            self.camera_dialog.refresh()
        self._release_live()
        self._sync_controls()

    def _job_cancelled(self, kind):
        self._callback = None
        if kind == "scan" and self.camera_dialog:
            self.camera_dialog.set_scan_status("相机搜索已取消。")
        self._end_live()
        keep_offline = kind == "detect" and self.capture_context is None and self.current_image is not None
        keep_preview = kind == "live" and self.current_image is not None
        if kind != "live":
            self._invalidate()
        if not keep_preview:
            self.frames.clear()
        self.session.frames.clear()
        if not keep_offline and not keep_preview:
            self.current_image = self.capture_context = self.current_image_path = None
        if keep_preview:
            self._preview_notice = "直播已暂停 | 保留最后一帧（非实时）"
            self._paused_live_preview = True
        self._render()
        if self._closing:
            self._begin_close()
        elif kind == "connect":
            self._submit("rollback", lambda cancel, progress: self.session.rollback_connect(), cancellable=False)
        else:
            self._set_state("CANCELLED", "采集或检测已停止")
            if self.camera_dialog:
                self.camera_dialog.refresh()
            self._release_live()
            self._sync_controls()

    def _progress(self, completed, total):
        self.progress.setValue(round(100 * completed / max(total, 1)))

    def set_overview(self, enabled):
        self._overview = enabled
        self.overview_action.setChecked(enabled)
        if enabled:
            if len(self.overview_views) != self.session.count:
                while self.overview_layout.count():
                    item = self.overview_layout.takeAt(0)
                    if item.widget():
                        item.widget().hide()
                        item.widget().deleteLater()
                for row in range(8):
                    self.overview_layout.setRowStretch(row, 0)
                    self.overview_layout.setColumnStretch(row, 0)
                self.overview_views, self.overview_labels = {}, {}
                columns = 1 if self.session.count == 1 else 2 if self.session.count <= 4 else 3 if self.session.count <= 6 else 4
                for channel in range(1, self.session.count + 1):
                    panel = QWidget()
                    layout = QVBoxLayout(panel)
                    layout.setContentsMargins(3, 3, 3, 3)
                    label = QLabel(f"相机{channel} | 未取图")
                    label.setWordWrap(True)
                    view = ImageView()
                    view.setMinimumSize(120, 100)
                    view.clicked.connect(
                        lambda selected=channel: self._overview_channel_selected(selected))
                    layout.addWidget(label)
                    layout.addWidget(view, 1)
                    row, col = divmod(channel - 1, columns)
                    self.overview_layout.addWidget(panel, row, col)
                    self.overview_layout.setColumnStretch(col, 1)
                    self.overview_layout.setRowStretch(row, 1)
                    self.overview_views[channel], self.overview_labels[channel] = view, label
            self.stack.setCurrentWidget(self.overview_widget)
        else:
            self.stack.setCurrentWidget(self.image_split)
        if enabled:
            self._render_overview()
        else:
            self._render(preview=self._live)

    def set_split(self, enabled):
        self._split = enabled
        self.result_view.setVisible(enabled)
        if enabled:
            self.set_overview(False)
            self.image_split.setSizes([600, 600])
        self._render()

    def set_gain(self, value):
        self._gain = max(1, min(8, float(value)))
        if self.camera_dialog:
            combo = self.camera_dialog.display_gain_combo
            combo.blockSignals(True)
            combo.setCurrentIndex(combo.findData(self._gain))
            combo.blockSignals(False)
            self.camera_dialog._render_preview()
        self._render()

    def _render(self, *, preview=False):
        preview = preview or self._paused_live_preview
        self.image_view.set_display_gain(self._gain)
        self.image_view.set_image(self.current_image, preview=preview,
                                  render=not (preview and self._overview),
                                  shared=bool(preview and self.current_image is not None
                                              and not self.current_image.flags.writeable
                                              and self.current_image.flags.c_contiguous),
                                  stream_key=(id(self.current_program), self.channel,
                                              (self.capture_context or {}).get("serial")))
        displayed_image, displayed_context = self.current_image, self.capture_context
        displayed_source = self.current_image_path
        showing_result = False
        windows = self.current_program.windows if self.current_program else []
        if self.capture_context:
            windows = [w for w in windows if w.camera == self.channel]
        if self.sequence_result and not self._live and not self._edit:
            windows = [w for w in windows if w.inspection == self.inspection_combo.currentData()]
        editable = (self._edit and self.access.is_admin and self.current_program is not None
                    and is_working_copy(self.current_program.path))
        numbers = region_numbers(self.current_program)
        self.image_view.set_window_labels({
            w.index: region_label(w.index, numbers, overlay=True) for w in windows})
        self.image_view.set_windows(windows, editable=editable, preserve_interaction=preview)
        if self.current_run and self.result_image is not None and not preview:
            overlay = build_overlay(self.result_image, self.result_program, self.current_run)
            self.result_view.set_display_gain(self._gain)
            self.result_view.set_image(overlay)
            if not self._edit and not self._split and not self._live and self.current_image is not None:
                self.image_view.set_image(overlay)
                self.image_view.set_windows([], editable=False)
                displayed_image, displayed_context = self.result_image, self.current_run.acquisition
                displayed_source = self.current_run.source_path
                showing_result = True
        if displayed_image is None:
            self.source_label.setText("未加载图片")
        else:
            height, width = displayed_image.shape[:2]
            prefix = "检测图 | " if showing_result else ""
            if displayed_context:
                if displayed_context.get("mode") == "offline":
                    self.source_label.setText(
                        f"离线图片 | 相机{self.channel} | 步骤{displayed_context.get('inspection')} | "
                        f"{width} × {height}")
                else:
                    mean = float(displayed_image[::8, ::8].mean())
                    self.source_label.setText(
                        f"{prefix}相机{self.channel} | {displayed_context.get('serial', '')} | "
                        f"{width} × {height} | 帧 {displayed_context.get('frame_number', '-')} | "
                        f"亮度 {mean:.2f}" + (" | 图像偏暗" if mean < 20 else ""))
                    if self._live and len(self._live_times) >= 2:
                        seconds = self._live_times[-1] - self._live_times[0]
                        fps = (len(self._live_times) - 1) / max(seconds, 1e-6)
                        self.source_label.setText(self.source_label.text() + f" | 直播 {fps:.1f} 帧/秒")
            else:
                self.source_label.setText(f"{prefix}离线图片 | {displayed_source.name if displayed_source else ''} | {width} × {height}")
        if self._preview_notice:
            self.source_label.setText(self._preview_notice + (
                " | " + self.source_label.text() if displayed_image is not None else ""))
        self._render_overview()
        if self._edit:
            for editor in self._property_editors.values():
                shape = self._editor_image_size(editor._spec.camera)
                if shape is not None:
                    editor._image_size = shape
                editor.refresh_live_template_source()
            self._preview_editor_roi()

    def _render_overview(self):
        if not self._overview:
            return
        for channel, view in self.overview_views.items():
            frame = self.frames.get(channel)
            image = frame.image if frame else None
            metadata = frame.metadata if frame else {}
            product = self.batch_result.products.get(channel) if self.batch_result else None
            if product is not None and not self._live and not self._paused_live_preview:
                if isinstance(product.payload, SequenceRun):
                    selected_step = self.inspection_combo.currentData()
                    group = (self._product_last_group(product) if selected_step is None
                             else product.payload.steps.get(selected_step))
                else:
                    group = product.payload
                item = group.channels[channel] if group else None
                image = build_overlay(item.image, item.program, item.run) if item else None
                metadata = item.run.acquisition if item else {}
            elif (not self._live and not self._paused_live_preview
                    and self.group_result and channel in self.group_result.channels):
                item = self.group_result.channels[channel]
                image = build_overlay(item.image, item.program, item.run)
                metadata = item.run.acquisition
            view.set_display_gain(self._gain)
            view.set_image(image, preview=self._live,
                           shared=bool(self._live and image is not None and not image.flags.writeable
                                       and image.flags.c_contiguous),
                           stream_key=(id(self.current_program), channel, metadata.get("serial")))
            view.setToolTip("单击查看此相机原图，滚轮缩放")
            self.overview_labels[channel].setText(
                f"相机{channel} | {metadata.get('serial', '未取图')} | 帧 {metadata.get('frame_number', '-')}"
                + (f" | {image.shape[1]} × {image.shape[0]}" if image is not None else "")
                + (f"\n{log_value(product.operator.get('barcode', ''), 80)} | {product.overall}" if product else "")
                + (" | 非实时" if self._preview_notice else ""))

    def set_edit(self, enabled):
        if not self._idle():
            self.edit_action.setChecked(self._edit)
            return
        if enabled and not self._require_admin():
            self.edit_action.setChecked(False)
            return
        if not enabled and not self._confirm_editor_change():
            self.edit_action.setChecked(self._edit)
            return
        self._apply_edit_layout(enabled)
        if enabled:
            self.set_overview(False)
            self.set_split(False)
            self.resizeDocks([self.editor_dock], [390], Qt.Orientation.Horizontal)
            if self.current_program and self.current_program.windows:
                index = self._selected_index
                self._select_window(index if any(w.index == index for w in self.current_program.windows)
                                    else self.current_program.windows[0].index)
            else:
                self._clear_property_editor()
        else:
            self._clear_property_editor()
        self._render()
        self._sync_controls()

    def _apply_edit_layout(self, enabled):
        self._edit = bool(enabled)
        self.edit_action.setChecked(enabled)
        self.editor_dock.setVisible(enabled)
        for toolbar in self.engineering_toolbars:
            toolbar.setVisible(enabled)
        for toolbar in self.production_toolbars:
            toolbar.setVisible(not enabled)
        self.production_sidebar.setVisible(not enabled)
        self.image_view.set_rulers(enabled)
        self.set_rectangle_tool(False)

    def _clear_property_editor(self):
        editors = list(self._property_editors.values())
        if self.property_editor is not None and self.property_editor not in editors:
            editors.append(self.property_editor)
        self.property_editor = None
        self._property_editors.clear()
        for old in editors:
            old.revoke_access()
            old.hide()
            self.property_layout.removeWidget(old)
            old.deleteLater()
        self.component_table.setRowCount(0)

    def _dirty_editors(self):
        return [editor for editor in self._property_editors.values() if editor.is_dirty()]

    def _confirm_editor_change(self):
        dirty = self._dirty_editors()
        if not dirty:
            return True
        if not self.access.is_admin:
            self._clear_property_editor()
            return True
        choice = QMessageBox.question(
            self, "未保存的工程修改", f"有 {len(dirty)} 个测试项尚未保存，是否统一保存？",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Save)
        if choice == QMessageBox.StandardButton.Cancel:
            return False
        if choice == QMessageBox.StandardButton.Save:
            return self.save_editor()
        self.restore_editor()
        return True

    def _select_window(self, index):
        if not self.current_program:
            return
        for ordinal, window in enumerate(self.current_program.windows):
            if window.index == index:
                self._selected_index = index
                self.window_table.selectRow(ordinal)
                self.image_view.set_selected(index)
                if self._edit and (self.property_editor is None or self.property_editor._ordinal != index):
                    self._show_property_editor(window)
                break

    def _show_property_editor(self, window):
        if self.property_editor is not None:
            self.property_editor.hide()
            self.property_layout.removeWidget(self.property_editor)
        self.property_editor = None
        self.component_table.setRowCount(0)
        component = next((c for c in self.current_program.components
                          if window.index in c.window_indices), None)
        values = [("元件", component.identifier if component else window.component_id or "-"),
                  ("类型", {"0": "普通元件", "1": "Mark", "2": "Badmark"}.get(component.kind, component.kind) if component else "-"),
                  ("相机 / 检测序号", f"{window.camera} / {window.inspection}"),
                  ("组合判定", {"0": "AND", "1": "OR"}.get(component.mode, component.mode) if component else "-")]
        for name, value in values:
            self._append_row(self.component_table, [name, value])
        shape = self._editor_image_size(window.camera)
        editor = self._property_editors.get(window.index)
        if editor is None:
            try:
                editor = WindowEditorDialog(
                    self.current_program, window.index, image_size=shape, parent=self.property_host,
                    access=self.access, runtime_root=self.runtime, embedded=True, is_idle=self._idle,
                    live_image_provider=lambda: self._editor_source_image(window.camera),
                    can_sample_color=lambda: self._idle() or (
                        self._live and not self._closing and not self._scan_active
                        and self._pending_operator is None and self._template_capture is None
                        and (not self.jobs.busy or self.jobs._kind == "live")))
            except (OSError, ValueError) as exc:
                self.statusBar().showMessage(str(exc), 10000)
                return
            self._property_editors[window.index] = editor
            editor.save_delegate = self.save_editor
            editor.has_other_drafts = lambda current=editor: any(
                cached is not current and cached.is_dirty()
                for cached in self._property_editors.values())
            editor.tabs.currentChanged.connect(
                lambda *_: QTimer.singleShot(0, self._reveal_editor_tab))
            editor.program_changed.connect(self._editor_changed)
            editor.history_committed.connect(self._edit_history.record)
            editor.draft_changed.connect(self._editor_draft_changed)
            for field in editor._roi_fields:
                field.editingFinished.connect(self._preview_editor_roi)
        if shape is not None:
            editor._image_size = shape
        self.property_editor = editor
        self.property_layout.addWidget(editor)
        self.property_scroll.verticalScrollBar().setValue(0)
        editor.show()
        self._preview_editor_roi()
        self._sync_controls()
        self._edit_history.refresh()

    def _reveal_editor_tab(self):
        editor = self.property_editor
        if self._edit and editor is not None and editor.tabs.currentIndex() == 2:
            self.property_scroll.ensureWidgetVisible(editor.tabs, 0, 4)

    def _editor_changed(self, program):
        self._property_update = True
        try:
            identities = {window.index: window.identifier for window in program.windows}
            for index, editor in list(self._property_editors.items()):
                editor.rebase_saved(program)
                if identities.get(index) != editor._spec.identifier:
                    self._property_editors.pop(index)
                    if self.property_editor is editor:
                        self.property_editor = None
                    editor.hide()
                    self.property_layout.removeWidget(editor)
                    editor.deleteLater()
            self.load_program(program, keep_image=True)
            self._select_window(self._selected_index)
            self.statusBar().showMessage("工程已保存", 6000)
        finally:
            self._property_update = False

    def _editor_draft_changed(self):
        self._edit_history.draft_changed()
        count = len(self._dirty_editors())
        self.editor_save_action.setText(f"保存全部（{count}）" if count else "保存全部")
        self._sync_controls()

    def _preview_editor_roi(self):
        if not self.property_editor or not self._idle() or not self.access.is_admin:
            return
        for editor in self._property_editors.values():
            self._preview_form_roi(editor)

    def _preview_form_roi(self, editor):
        try:
            rectangle = tuple(float(field.text()) for field in editor._roi_fields)
            if (all(math.isfinite(v) and v == int(v) for v in rectangle)
                    and 0 <= rectangle[0] < rectangle[2] and 0 <= rectangle[1] < rectangle[3]):
                if rectangle != tuple(editor._spec.rect):
                    self.image_view.reveal_window_overlay(editor._ordinal)
                self.image_view.preview_rectangle(editor._ordinal, rectangle)
                geometry = editor._geometry_config()
                if geometry is None:
                    geometry = editor._spec.extensions.get("geometry", {})
                self.image_view._geometries[editor._ordinal] = copy.deepcopy(geometry)
                if hasattr(editor, "_roi_angle"):
                    self.image_view.preview_angle(editor._ordinal, editor._roi_angle.value())
                self.image_view.viewport().update()
        except ValueError:
            pass

    def focus_editor_roi(self):
        self._preview_editor_roi()
        self.image_view.fit_selected()

    def copy_editor_roi(self):
        editor = self.property_editor
        if (not self._idle() or not self._require_admin() or editor is None
                or not editor._writable):
            return False
        try:
            rectangle = tuple(float(field.text()) for field in editor._roi_fields)
            editor._editor._set_rect(editor._raw_fields.copy(), rectangle, editor._image_size)
            geometry = editor._geometry_config()
            if geometry is None:
                geometry = copy.deepcopy(editor._spec.extensions.get("geometry", {"kind": "rectangle"}))
                geometry.pop("native", None)
            self._copied_roi = {
                "rect": rectangle,
                "geometry": copy.deepcopy(geometry or {"kind": "rectangle"}),
                "angle": editor._roi_angle.value(),
                "camera": editor._spec.camera,
                "image_size": editor._image_size,
            }
            self.statusBar().showMessage("检测框已复制，请将鼠标移到目标图像位置并按 Ctrl+V", 5000)
            self._sync_controls()
            return True
        except (AttributeError, ValueError) as exc:
            self._error(str(exc))
            return False

    def paste_editor_roi(self):
        editor = self.property_editor
        copied = self._copied_roi
        if (not self._idle() or not self._require_admin() or editor is None
                or not editor._writable or copied is None):
            return False
        position = self.image_view.mouse_image_position()
        if position is None:
            self.statusBar().showMessage("请先将鼠标移动到图像中的目标位置，再粘贴检测框", 8000)
            return False
        try:
            source_rect = copied["rect"]
            dx = round(position.x() - (source_rect[0] + source_rect[2]) / 2)
            dy = round(position.y() - (source_rect[1] + source_rect[3]) / 2)
            rectangle = tuple(int(value + (dx if index % 2 == 0 else dy))
                              for index, value in enumerate(source_rect))
            geometry = copy.deepcopy(copied["geometry"])
            if "points" in geometry:
                geometry["points"] = [[point[0] + dx, point[1] + dy]
                                      for point in geometry["points"]]
            editor._editor._set_rect(editor._raw_fields.copy(), rectangle, editor._image_size)
            validate_rotated_roi(rectangle, copied["angle"], editor._image_size)
        except (AttributeError, ValueError) as exc:
            editor._report_error(exc)
            return False
        source = editor._ordinal
        self.add_subwindow()
        editor = self.property_editor
        if editor is None or editor._ordinal == source or self._copied_roi is None:
            return False
        self.set_rectangle_tool(False)
        try:
            with editor._history.transaction():
                changed = (editor.set_rect(rectangle) if geometry.get("kind") == "mask"
                           else editor.set_geometry(geometry, rectangle))
                if not changed:
                    raise ValueError(editor._error.text() or "粘贴检测框失败。")
                editor._roi_angle.setValue(copied["angle"])
            self._preview_editor_roi()
            self.statusBar().showMessage(
                f"已在鼠标位置粘贴新检测框{editor._ordinal}，点击“保存全部”应用", 6000)
            return True
        except (AttributeError, ValueError) as exc:
            editor._report_error(exc)
            return False

    def undo_editor(self):
        return self._edit_history.undo()

    def redo_editor(self):
        return self._edit_history.redo()

    def save_editor(self):
        if not self._idle() or not self._require_admin() or self.property_editor is None:
            return False
        current = self.current_program
        generation = self.access.generation
        form = self.property_editor
        dirty = self._dirty_editors()
        forms = dirty or [form]

        def authorized():
            self.access.require_admin(generation)
            if not self._idle() or self.current_program is not current:
                raise ValueError("工程或采集状态已变化，请重新保存。")

        try:
            updates = []
            for form in forms:
                form._editor._check_write_target()
                updates.append(form.build_update())
            editor = RecipeEditor(current.path, before_commit=authorized)
            if editor.program.windows != current.windows or editor.program.components != current.components:
                raise ValueError("工程已在其他位置修改，请重新加载后保存。")
            before = editor._original_bytes
            reference_images = {}
            for cached in forms:
                camera, inspection = cached._spec.camera, cached._inspection.value()
                image = (self.current_image if camera == self.channel else
                         self.frames[camera].image if camera in self.frames else None)
                if image is not None:
                    reference_images[(camera, inspection)] = image
            program = editor.update_windows(updates, reference_images=reference_images)
            self._edit_history.record(before, program)
            for cached in self._property_editors.values():
                cached.accept_saved(program)
            self._editor_changed(program)
            self._editor_draft_changed()
            self.statusBar().showMessage(f"已统一保存 {len(forms)} 个测试项", 6000)
            return True
        except (OSError, ValueError) as exc:
            form._report_error(exc)
            self._select_window(form._ordinal)
            self.statusBar().showMessage(f"未保存任何测试项：{exc}", 10000)
            return False

    def save_and_test(self):
        if (not self._edit or not self._idle() or not self._require_admin()
                or self.property_editor is None):
            return
        if self.save_editor():
            self.run_once()

    def restore_editor(self):
        if not self._idle() or not self._require_admin() or not self.current_program:
            return
        index = self._selected_index
        self._clear_property_editor()
        self._render()
        self._select_window(index)
        self.editor_save_action.setText("保存全部")

    def set_rectangle_tool(self, enabled):
        self._set_editor_roi_tool("rectangle" if enabled else "select")

    def begin_new_region(self):
        if not self.current_program:
            return False
        if not self.current_program.windows:
            return self.add_test_item(selection={"camera": self.channel, "preset": "custom"})
        if self._can_freeze_editor_region():
            return self.freeze_template_frame(edit_tool="new_rectangle")
        if (not self._idle() or not self._edit or not self._require_admin()
                or self.property_editor is None or self.current_image is None):
            return False
        form = self.property_editor
        if form._spec.draft and form._ordinal in self.image_view._hidden_overlays:
            self.set_rectangle_tool(True)
            return True
        if self._dirty_editors() and not self.save_editor():
            return False
        previous = self._selected_index
        self.add_subwindow()
        return self._selected_index != previous

    def set_zoom_area_tool(self, enabled):
        self._set_editor_roi_tool("zoom" if enabled else "select")

    def _can_freeze_editor_region(self):
        return bool(self._edit and self._live and not self._monitoring
                    and self.property_editor and self.property_editor._writable
                    and self.property_editor._spec.camera == self.channel
                    and self._can_freeze_template())

    def _set_editor_roi_tool(self, tool):
        if tool != "select" and self._can_freeze_editor_region():
            self.freeze_template_frame(edit_tool=tool)
            self._roi_tool_changed(self.image_view._roi_tool)
            return
        enabled = tool != "select"
        allowed = bool(enabled and self._edit and self._idle() and self.access.is_admin
                       and self.property_editor and self.property_editor._writable
                       and self.current_image is not None
                       and self._selected_index in self.image_view._windows)
        self.image_view.set_roi_tool(tool if allowed else "select")
        self._roi_tool_changed(self.image_view._roi_tool)

    def _roi_tool_changed(self, tool):
        self.rectangle_action.setChecked(tool == "rectangle")
        self.editor_zoom_area_action.setChecked(tool == "zoom")
        self.select_action.setChecked(tool == "select")
        index = self.geometry_tool_combo.findData(tool)
        self.geometry_tool_combo.setCurrentIndex(max(0, index))

    def set_geometry_tool(self, kind):
        if (not self._idle() or not self._edit or not self._require_admin()
                or not self.property_editor or not self.property_editor._writable
                or self.current_image is None):
            self.geometry_tool_combo.setCurrentIndex(0)
            return
        self.image_view.set_roi_tool(kind)
        self._roi_tool_changed(self.image_view._roi_tool)

    def _geometry_changed(self, index, geometry, rect):
        if (not self._idle() or not self._edit or not self._require_admin()
                or not self.property_editor or self.property_editor._ordinal != index):
            return
        try:
            if not self.property_editor.set_geometry(geometry, rect):
                self._preview_editor_roi()
                return
            self.image_view._geometries[index] = copy.deepcopy(geometry)
            self._preview_editor_roi()
            self.set_rectangle_tool(False)
        except (ValueError, OSError) as exc:
            self._error(str(exc))

    def _template_image(self, channel):
        context = self.capture_context or {}
        if (self.current_image is not None and self.channel == channel
                and context.get("preview") is True
                and not context.get("preview_waiting")
                and context.get("mode") != "offline"
                and context.get("channel", channel) == channel):
            return self.current_image
        return None

    def _can_freeze_template(self):
        return bool(
            self.access.is_admin and not self._closing and not self._scan_active
            and self._pending_operator is None and self._template_capture is None
            and self.current_program and is_working_copy(self.current_program.path)
            and any(w.camera == self.channel for w in self.current_program.windows)
            and self._template_image(self.channel) is not None
            and (self._idle() or (self._live and
                 (not self.jobs.busy or self.jobs._kind == "live"))))

    def freeze_template_frame(self, *, crop=False, edit_tool=None):
        if edit_tool is not None and (
                edit_tool not in {"rectangle", "zoom", "new_rectangle"}
                or not self._can_freeze_editor_region()):
            return False
        if not self._can_freeze_template():
            self.statusBar().showMessage("请由管理员选择工作副本并取得对应相机画面；检测中不能设模板。", 8000)
            return False
        generation = self.access.generation
        if not self._confirm_editor_change() or not self._require_admin(generation):
            return False
        from camera_backend import CameraFrame
        snapshot = CameraFrame(self.current_image.copy(), copy.deepcopy(self.capture_context))
        pending = (self.current_program, self.channel, snapshot, generation, crop, edit_tool,
                   self.property_editor._spec.identifier if edit_tool else None)
        # Let the in-flight preview finish, then restore SDK modes before editing.
        self._end_live()
        self._template_capture = pending
        self.production_status.setText("正在定格相机画面")
        self._release_live()
        self._finish_template_capture()
        self._sync_controls()
        return True

    def _finish_template_capture(self):
        if self._template_capture is None or not self._idle():
            return
        program, channel, frame, generation, crop, edit_tool, identifier = self._template_capture
        self._template_capture = None
        if self.current_program is not program or not self._require_admin(generation):
            return
        candidates = [w for w in program.windows if w.camera == channel]
        if edit_tool:
            candidates = [w for w in candidates if w.identifier == identifier]
        if not candidates:
            return
        self._invalidate()
        self.channel = channel
        self.frames[channel] = frame
        self.current_image, self.capture_context = frame.image, frame.metadata
        self.current_image_path = None
        self._selected_index = next((w.index for w in candidates if w.index == self._selected_index),
                                    candidates[0].index)
        self.set_edit(True)
        if self.property_editor and not edit_tool:
            self.property_editor.tabs.setCurrentIndex(2)
        self._set_state("READY", f"相机{channel}已定格")
        self.production_status.setText("画面已定格")
        self.statusBar().showMessage("画面已定格；完成编辑后可点击启动直播。", 8000)
        if edit_tool == "new_rectangle":
            self.begin_new_region()
        elif edit_tool:
            self._set_editor_roi_tool(edit_tool)
        if crop and self.property_editor:
            self.property_editor._capture_live_template()

    def _editor_image_size(self, channel):
        if self.current_image is not None and (
                self.capture_context is None or channel == self.channel):
            return self.current_image.shape[:2][::-1]
        frame = self.frames.get(channel)
        return frame.image.shape[:2][::-1] if frame is not None else None

    def _editor_template_image(self):
        if not self.property_editor:
            return None
        return self._editor_source_image(self.property_editor._spec.camera)

    def _editor_source_image(self, channel):
        live = self._template_image(channel)
        if live is not None:
            return live
        if self.capture_context is None and self.current_image_path is not None:
            return self.current_image
        return None

    def read_editor_reference_color(self):
        if not self._edit or not self.property_editor or not self._require_admin():
            return False
        form = self.property_editor
        result = (form.read_hsv_parameters()
                  if form._selected_operator().upper() == "COLORANALYSISHSV"
                  else form.read_reference_color())
        if result:
            form.tabs.setCurrentIndex(4)
        self.statusBar().showMessage(
            form._reference_status.text() if result else form._error.text(), 10000)
        return result

    def capture_editor_template(self):
        if not self._edit or not self._require_admin() or not self.property_editor:
            return
        if self._editor_template_image() is not None and self._can_freeze_template():
            self.freeze_template_frame(crop=True)
            return
        if not self._idle() or not self.property_editor._writable:
            return
        if self._editor_template_image() is None:
            if self.property_editor._spec.camera in self.session.bindings:
                self._capture_template_frame()
            elif (self.capture_context is not None
                  and self.property_editor._spec.camera != self.channel):
                self.statusBar().showMessage("当前画面不属于选中测试项，请先绑定或切换到对应相机。", 8000)
            else:
                generation, program = self.access.generation, self.current_program
                self.open_image()
                if (self.current_program is program and self._require_admin(generation)
                        and self._editor_template_image() is not None):
                    self.capture_editor_template()
            return
        self.property_editor.tabs.setCurrentIndex(2)
        self.property_editor.capture_image_template(self._editor_template_image)

    def _capture_template_frame(self):
        if not self._idle() or not self._require_admin() or not self.property_editor:
            return
        generation, program = self.access.generation, self.current_program
        form = self.property_editor
        channel = form._spec.camera
        if channel > self.session.count or channel not in self.session.bindings:
            self._error(f"相机{channel}尚未绑定。")
            return
        self.channel = channel
        self._invalidate()
        self.frames.pop(channel, None)
        self.current_image = self.capture_context = self.current_image_path = None
        self._render()
        self._set_state("CAPTURE", f"相机{channel}正在取模板原图")
        manager = self.session.managers.get(channel)
        needs_connect = manager is None or not manager.connected

        def capture(cancel, progress):
            self.access.require_admin(generation)
            manager = self.session.managers.get(channel)
            if manager is not None and manager.connected:
                return self.session.capture([channel], cancel, preview=True)
            self.session.scan()
            self.access.require_admin(generation)
            return self.session.connect([channel], cancel)

        def captured(frames):
            if (self.current_program is not program or self.property_editor is not form
                    or not self._edit or not self._require_admin(generation)):
                return
            self._accept_frames(frames)
            # Open the crop dialog after the worker releases its busy state.
            QTimer.singleShot(0, lambda: self._finish_template_frame(
                program, form, generation))

        self._submit("connect" if needs_connect else "capture", capture, captured)

    def _finish_template_frame(self, program, form, generation):
        if (self.current_program is program and self.property_editor is form and self._edit
                and self._idle() and self._require_admin(generation)):
            form.tabs.setCurrentIndex(2)
            form.capture_image_template(self._editor_template_image)

    def show_editor_templates(self):
        self.edit_window()
        if self.property_editor:
            self.property_editor.tabs.setCurrentIndex(2)

    def edit_window(self):
        if not self._require_admin():
            return
        if not self.current_program or not self.current_program.windows or not self._idle():
            return
        if not self._edit:
            self.set_edit(True)
        row = self.window_table.currentRow()
        if row < 0:
            self.window_table.selectRow(0)
            row = 0
        self._select_window(self.current_program.windows[row].index)
        if self.property_editor:
            self.property_editor._match.setFocus()

    def add_test_item(self, *, selection=None):
        if not self._idle() or not self.current_program or not self._require_admin():
            return False
        generation = self.access.generation
        if not self._confirm_editor_change() or not self._require_admin(generation):
            return False
        try:
            current = self.current_program
            editor = RecipeEditor(
                current.path, before_commit=lambda: self.access.require_admin(generation))
            if not editor.is_working_copy:
                raise ValueError("原工程只读，请先另存为工作副本。")
            if editor.program.windows != current.windows or editor.program.components != current.components:
                raise ValueError("工程已在其他位置修改，请重新调用后添加。")
            if selection is None:
                selection = NewTestItemDialog.get_selection(self, camera=self.channel)
            if (selection is None or not self._idle() or not self._require_admin(generation)
                    or self.current_program is not current):
                return False
            channel = selection["camera"]
            shape = None
            if self.current_image is not None and (not self.capture_context or self.channel == channel):
                shape = self.current_image.shape[:2][::-1]
            rect = (0, 0, 1, 1) if shape is None else (
                shape[0] // 4, shape[1] // 4,
                max(shape[0] // 4 + 1, 3 * shape[0] // 4),
                max(shape[1] // 4 + 1, 3 * shape[1] // 4))
            before = editor._original_bytes
            program = editor.add_test_item(**selection, rect=rect, image_size=shape)
            self._edit_history.record(before, program)
            self.load_program(program, keep_image=True)
            if self.capture_context and self.channel != channel and channel <= self.session.count:
                self._channel_selected(channel - 1)
            self.set_edit(True)
            self._select_window(program.windows[-1].index)
            self.set_rectangle_tool(True)
            if self.property_editor and selection["preset"] in {
                    "ocr_exact", "ocr_contains", "code128", "qr_code", "data_matrix"}:
                self.property_editor.tabs.setCurrentIndex(4)
            self.statusBar().showMessage(
                f"测试项{program.windows[-1].index}已添加（默认启用，请先框选检测区域并配置后保存）", 10000)
            return True
        except (OSError, ValueError) as exc:
            self._error(str(exc))
            return False

    def _structural_editor(self):
        if not self._idle() or not self.current_program or not self._require_admin():
            return None
        if not self._confirm_editor_change():
            return None
        if not self._edit:
            self.set_edit(True)
        if self.property_editor is None:
            self.edit_window()
        return self.property_editor

    def add_subwindow(self):
        if self.current_program and not self.current_program.windows:
            return self.add_test_item(selection={"camera": self.channel, "preset": "custom"})
        editor = self._structural_editor()
        if editor is not None:
            old_ids = {window.identifier for window in self.current_program.windows}
            program = editor.add_region_from_window()
            if program:
                created = next(w for w in program.windows if w.identifier not in old_ids)
                self._select_window(created.index)
                self.set_rectangle_tool(True)
                self.statusBar().showMessage("已继承当前区域配置，请框选新区域并保存。", 8000)

    def add_blank_subwindow(self):
        if self.current_program and not self.current_program.windows:
            return self.add_test_item(selection={"camera": self.channel, "preset": "custom"})
        editor = self._structural_editor()
        if editor is not None:
            old_ids = {window.identifier for window in self.current_program.windows}
            program = editor.add_subwindow()
            if program:
                created = next(w for w in program.windows if w.identifier not in old_ids)
                self._select_window(created.index)
                self.set_rectangle_tool(True)

    def duplicate_test_item(self):
        editor = self._structural_editor()
        if editor is not None:
            old_ids = {window.identifier for window in self.current_program.windows}
            program = editor.duplicate_test_item()
            if program:
                created = next(w for w in program.windows if w.identifier not in old_ids)
                self._select_window(created.index)

    def copy_test_parameters(self):
        editor = self._structural_editor()
        if editor is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("复制参数到其他窗口")
        layout = QVBoxLayout(dialog)
        targets = QListWidget()
        for spec in self.current_program.windows:
            if spec.index == editor._ordinal or spec.match_operator.upper() != editor._spec.match_operator.upper():
                continue
            item = QListWidgetItem(f"窗口{spec.index} | 相机{spec.camera} | {spec.match_operator}")
            item.setData(Qt.ItemDataRole.UserRole, spec.index)
            item.setCheckState(Qt.CheckState.Unchecked)
            targets.addItem(item)
        layout.addWidget(targets)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted and self.property_editor is editor:
            chosen = [targets.item(i).data(Qt.ItemDataRole.UserRole) for i in range(targets.count())
                      if targets.item(i).checkState() == Qt.CheckState.Checked]
            editor.copy_parameters(chosen)
        dialog.deleteLater()

    def array_test_items(self):
        editor = self._structural_editor()
        if editor is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("阵列复制")
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        layout.addLayout(form)
        scope = QComboBox()
        scope.addItem("当前测试项", "window")
        scope.addItem("当前子板（含定位）", "subboard")
        scope.addItem("当前相机和步骤的全部窗口", "group")
        form.addRow("范围", scope)
        fields = []
        for label, lower, upper, initial in (
                ("行数", 1, 64, 1), ("列数", 1, 64, 2),
                ("水平间距（像素）", -100000, 100000, editor._spec.rect[2] - editor._spec.rect[0]),
                ("垂直间距（像素）", -100000, 100000, editor._spec.rect[3] - editor._spec.rect[1])):
            field = QSpinBox()
            field.setRange(lower, upper)
            field.setValue(initial)
            form.addRow(label, field)
            fields.append(field)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted and self.property_editor is editor:
            values = [field.value() for field in fields]
            if scope.currentData() == "subboard":
                owner = next((c for c in self.current_program.components
                              if c.identifier == editor._spec.component_id), None)
                if owner is not None:
                    editor.array_copy_subboards([owner.subboard], *values)
            elif scope.currentData() == "group":
                indices = [w.index for w in self.current_program.windows
                           if w.camera == editor._spec.camera and w.inspection == editor._spec.inspection]
                editor.array_copy_windows(indices, *values)
            else:
                editor.array_copy(*values)
        dialog.deleteLater()

    def delete_test_item(self):
        if not self._idle() or not self.current_program or not self._require_admin():
            return
        generation = self.access.generation
        if not self._confirm_editor_change() or not self._require_admin(generation):
            return
        current = self.current_program
        selected = next((w for w in current.windows if w.index == self._selected_index), None)
        if selected is None:
            return
        try:
            editor = RecipeEditor(
                current.path, before_commit=lambda: self.access.require_admin(generation))
            if not editor.is_working_copy:
                raise ValueError("原工程只读，请先另存为工作副本。")
            if editor.program.windows != current.windows or editor.program.components != current.components:
                raise ValueError("工程已在其他位置修改，请重新调用后删除。")
            answer = QMessageBox.question(
                self, "删除检测框", f"确定删除检测框 {selected.index}（{selected.match_operator}）及对应测试项？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if (answer != QMessageBox.StandardButton.Yes or not self._idle()
                    or not self._require_admin(generation) or self.current_program is not current
                    or self._selected_index != selected.index):
                return
            before = editor._original_bytes
            program = editor.delete_test_item(selected.index, expected_identifier=selected.identifier)
            self._edit_history.record(before, program)
            self.load_program(program, keep_image=True)
            self.statusBar().showMessage(f"检测框 {selected.index} 及对应测试项已删除", 6000)
        except (OSError, ValueError) as exc:
            self._error(str(exc))

    def _angle_changed(self, index, angle):
        form = self.property_editor
        if (not self._idle() or not self._edit or self.current_program is None
                or form is None or self._selected_index != index or form._ordinal != index):
            return
        try:
            form._require_writable()
            spec = next((w for w in self.current_program.windows if w.index == index), None)
            if spec is None or spec.identifier != form._spec.identifier:
                return
            angle = form._validated_angle(angle)
            with form._history.transaction():
                form._roi_angle.setValue(angle)
            self._preview_editor_roi()
        except (AccessError, ValueError, OSError) as exc:
            self._preview_editor_roi()
            self.statusBar().showMessage(str(exc), 6000)

    def _roi_changed(self, index, rect):
        if not self._idle() or not self.current_program or not self._require_admin():
            return
        if self._edit and self.property_editor and self.property_editor._ordinal == index:
            changed = (self.property_editor.set_geometry({"kind": "rectangle"}, rect)
                       if self.image_view._roi_tool == "rectangle"
                       else self.property_editor.set_rect(rect))
            if not changed:
                return
            self._preview_editor_roi()
            self.set_rectangle_tool(False)
            return
        try:
            window = next(w for w in self.current_program.windows if w.index == index)
            generation = self.access.generation
            editor = RecipeEditor(
                self.current_program.path, before_commit=lambda: self.access.require_admin(generation))
            saved = next((w for w in editor.program.windows if w.index == index), None)
            if saved != window:
                raise ValueError("工程窗口已在其他位置修改，请重新加载后编辑。")
            shape = self.current_image.shape[:2][::-1] if self.current_image is not None else None
            program = editor.update_window(window.index, expected_identifier=window.identifier,
                                           rect=rect, image_size=shape)
            self.load_program(program, keep_image=True)
            self._select_window(index)
        except Exception as exc:
            self._error(str(exc))
            self._render()

    def save_working_copy(self):
        if not self._idle() or not self.current_program or not self._require_admin():
            return
        if not self._confirm_editor_change():
            return
        generation = self.access.generation
        default = self.program_catalog.root / f"{self.current_program.name}-{datetime.now():%Y%m%d-%H%M%S}"
        destination, _ = QFileDialog.getSaveFileName(self, "新建工作副本目录", str(default), "目录 (*)")
        if destination and self._require_admin(generation):
            try:
                destination = Path(destination)
                if destination.parent.resolve() != self.program_catalog.root.resolve():
                    raise ValueError("请将工作副本保存在当前程序目录内，或先在“选择程序”中更换目录。")
                program = self.program_catalog.create(
                    destination.name, source=self.current_program, generation=generation)
                self.load_program(program, keep_image=True)
                self.edit_action.setChecked(True)
                self.set_edit(True)
            except Exception as exc:
                self._error(str(exc))

    def export_result(self, destination=None):
        if not self._idle() or (self.current_run is None and self.batch_result is None):
            raise ValueError("请先完成一次检测。")
        destination = Path(destination) if destination else application_root() / "测试与验证" / "检测输出"
        if self.batch_result is not None:
            return export_product_batch(destination, self.batch_result)
        if self.sequence_result is not None:
            return export_camera_sequence(destination, self.sequence_result)
        if self.group_result is not None:
            return export_camera_group(destination, self.group_result)
        return export_run(destination, self.result_program, self.current_run, self.result_image)[1]

    def export_clicked(self):
        if not self._idle() or (self.current_run is None and self.batch_result is None):
            self._error("请先完成一次检测。")
            return
        destination = application_root() / "测试与验证" / "检测输出"
        sequence = self.sequence_result
        batch = self.batch_result
        group, program, run, image = self.group_result, self.result_program, self.current_run, self.result_image

        def export(cancel, progress):
            if batch is not None:
                return export_product_batch(destination, batch)
            if sequence is not None:
                return export_camera_sequence(destination, sequence)
            return export_camera_group(destination, group) if group else export_run(destination, program, run, image)[1]

        def accepted(path):
            self._log(f"结果已导出：{path.parent}")
            QMessageBox.information(self, "导出完成", str(path.parent))

        self._submit("export", export, accepted, cancellable=False)

    def show_output(self, row, column):
        if not self.current_run or not 0 <= row < len(self.current_run.records):
            return
        record = self.current_run.records[row]
        if record.output is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(f"窗口{record.index} | {record.preprocess_operator} | {record.result}")
        dialog.resize(750, 580)
        layout = QVBoxLayout(dialog)
        view = ImageView()
        view.set_image(record.output)
        layout.addWidget(view)
        dialog.exec()

    def _text_dialog(self, title, text):
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(800, 580)
        layout = QVBoxLayout(dialog)
        editor = QPlainTextEdit(text)
        editor.setReadOnly(True)
        layout.addWidget(editor)
        dialog.exec()

    def show_xml(self):
        if self.current_program and self.current_program.path.is_file():
            self._text_dialog("工程XML", self.current_program.path.read_text(encoding="utf-8-sig"))

    def show_models(self):
        models = sorted((self.runtime / "models").rglob("*.onnx")) if self.runtime else []
        self._text_dialog("模型列表", "\n".join(str(p.relative_to(self.runtime)) for p in models) or "未发现模型。")

    def show_about(self):
        QMessageBox.information(self, "关于", f"{APP_NAME}\n版本 {BUILD_VERSION}\nQt / PySide6\n"
                                "多相机顺序采集；产品判定与现场联动需按工程验证。")

    def focus_barcode(self):
        if self._monitoring and self._camera_barcode is not None:
            return
        if self._independent_products():
            channels = product_channels(self.current_program)
            channel = next((c for c in channels if not self.product_barcode_entries[c].text()), channels[0])
            field = self.product_barcode_entries[channel]
            self.operator_scroll.ensureWidgetVisible(field)
            field.setFocus()
            field.selectAll()
            return
        self.operator_scroll.ensureWidgetVisible(self.barcode_entry)
        self.barcode_entry.setFocus()
        self.barcode_entry.selectAll()

    def _pixel_hover(self, x, y, value):
        self.pixel_label.setText(f"X {x}  Y {y}  BGR {value}")

    def _set_state(self, state, detail):
        color = {"OK": "#55d69e", "NG": "#f47778", "ERROR": "#f47778",
                 "PREVIEW": "#ecc66c", "STOP": "#a8afb4"}.get(state, "#7abfd8")
        if self.state_label.text() != state:
            self.state_label.setText(state)
        style = f"font-size: {32 if len(state) > 7 else 40}px; font-weight: 600; color: {color};"
        if self.state_label.styleSheet() != style:
            self.state_label.setStyleSheet(style)
        if self.detail_label.text() != detail:
            self.detail_label.setText(detail)

    def _report_no_enabled_windows(self):
        program = self.current_program
        if program is None:
            return
        enabled = sum(window.enabled for window in program.windows)
        total = len(program.windows)
        message = f"当前程序没有可执行的测试项（已启用 {enabled} / {total} 个窗口）。检测未启动。"
        if not self.access.is_admin:
            message += "请联系管理员在“工程编辑”中启用需要的窗口并保存。"
            self._error(message)
            return
        if not is_working_copy(program.path):
            message += "请先另存为工作副本，再由管理员启用并保存测试项。"
            self._error(message)
            return
        self._error(message)
        choice = QMessageBox.question(
            self, "没有启用的测试项",
            message + "\n是否打开工程编辑？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes)
        if choice == QMessageBox.StandardButton.Yes:
            self.set_edit(True)
            if self._edit and program.windows:
                self._select_window(program.windows[0].index)

    def _update_counts(self):
        self.count_label.setText(f"总数 {sum(self.counts.values())}    OK {self.counts['OK']}    "
                                 f"NG {self.counts['NG']}    待确认 {self.counts['PREVIEW']}    "
                                 f"异常 {self.counts['ERROR']}")

    def _error(self, message):
        self._set_state("ERROR", message)
        self._log(message)
        self.statusBar().showMessage(message)

    def _log(self, message):
        self.log.appendPlainText(message)

    @staticmethod
    def _append_row(table, values):
        row = table.rowCount()
        table.insertRow(row)
        for column, value in enumerate(values):
            table.setItem(row, column, QTableWidgetItem(str(value)))

    def closeEvent(self, event):
        if self._allow_close:
            self.access_controller.stop()
            self.access.lock()
            if self.camera_dialog:
                self.camera_dialog.set_busy(False)
                self.camera_dialog.close()
            event.accept()
            return
        if not self._closing and not self._confirm_editor_change():
            event.ignore()
            return
        event.ignore()
        self._closing = True
        self._end_live()
        self._sync_controls()
        self._set_state("STOPPING", "正在释放相机")
        if self.jobs.busy:
            self.jobs.cancel()
        else:
            self._begin_close()

    def _begin_close(self):
        def close(cancel, progress):
            for service in self._trigger_retired:
                if not service.stop(timeout=2):
                    raise ValueError("外部触发尚未停止，请重试关闭。")
            self.session.disconnect(remember=False)
        self._submit("close", close, cancellable=False)


def launch(runtime=None):
    application = QApplication.instance() or QApplication(sys.argv[:1])
    application.setApplicationName(APP_NAME)
    application.setApplicationVersion(BUILD_VERSION)
    application.setStyle("Fusion")
    window = MainWindow(runtime)
    if window.access.needs_setup:
        setup = PasswordDialog(window.access, "setup", window)
        if setup.exec() != QDialog.DialogCode.Accepted:
            window.access_controller.stop()
            return 0
        window.access_controller.check()
    window.show()
    if window.access.configuration_error:
        QMessageBox.warning(window, "权限配置异常", window.access.configuration_error)
    else:
        QTimer.singleShot(0, window.open_program)
        QTimer.singleShot(0, window._restore_camera_connections)
    return application.exec()
