"""Native Qt forms over the existing lossless working-copy recipe editor."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPen
from shiboken6 import isValid
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton,
    QScrollArea, QSizePolicy, QSplitter, QStyle, QTabWidget, QVBoxLayout, QWidget,
    QTableWidget, QTableWidgetItem, QHeaderView, QSpinBox, QDoubleSpinBox,
    QToolButton, QButtonGroup, QMessageBox,
)

from engine import ProgramSpec, WindowSpec
from qt_image_view import ImageView
from algorithm_registry import (
    ALGORITHM_REGISTRY, TEMPLATE_VALIDATION_PARAMETERS, default_extensions, validate_geometry,
)
from extended_algorithms import TEMPLATE_VALIDATION_OPERATORS, template_validation_settings
from recognition import recognition_config_schema
from ui_algorithm_labels import ALGORITHMS, choice_label, field_hint, field_label, color_algorithm_help
from recipe_editor import RecipeEditor, parameter_labels
from item_presets import preset_configuration
from qt_item_presets import NewTestItemDialog
from viscore.preprocess import list_operators
from ui_preprocess_labels import (
    preprocess_label, preprocess_description, preprocess_help, preprocess_parameters, color_filling_help,
)
from yolo_inference import (
    available_model_files, model_class_count, yolo_app_data_defaults,
)


ALGORITHM_CHOICES = (
    ("AVERAGE  |  \u7070\u5ea6\u5747\u503c", "AVERAGE"),
    ("TemplateMatch  |  \u6a21\u677f\u5339\u914d", "TemplateMatch"),
    ("TemplateMatchShift  |  \u4f4d\u79fb\u6a21\u677f\u5339\u914d", "TemplateMatchShift"),
    ("CONTRAST_ANGLE  |  \u89d2\u5ea6\u5bf9\u6bd4", "CONTRAST_ANGLE"),
    ("CONTRAST_SIFT  |  模板匹配（SIFT 旋正）", "CONTRAST_SIFT"),
    ("YOLO_EX  |  AI\u76ee\u6807\u68c0\u6d4b", "YOLO_EX"),
) + tuple((f"{spec.identifier}  |  {ALGORITHMS.get(spec.identifier.upper(), spec.label)}", spec.identifier)
          for spec in ALGORITHM_REGISTRY.values())


RECOMMENDED_PARAMETERS = {
    "TEMPLATEMATCH": {0: 100.01, 1: 80.0, 2: 0.0, 3: 0.0, 4: 0.0},
    "TEMPLATEMATCHSHIFT": {0: -20.0, 1: 20.0, 2: -20.0, 3: 20.0,
                           4: 100.01, 5: 80.0, 6: 0.0},
    "CONTRAST_ANGLE": {0: 5.0, 1: 1.0, 2: -20.0, 3: 20.0, 4: -20.0, 5: 20.0,
                       6: -5.0, 7: 5.0, 8: 100.01, 9: 80.0,
                       34: 30.0, 35: 1.0, 36: 1000.0, 37: 0.0},
    "CONTRAST_SIFT": {0: -180.0, 1: 180.0, 2: 100.01, 3: 80.0, 4: 30.0, 5: 1.0, 6: 1000.0},
}


class TemplateCaptureDialog(QDialog):
    """Select template bounds on a frozen raw frame without changing search ROI."""

    def __init__(self, image, search_rect, operator, parent=None, window_index=None):
        super().__init__(parent)
        self.setObjectName("template_capture_dialog")
        self.window_index = window_index
        prefix = f"\u6d4b\u8bd5\u9879/\u7a97\u53e3 {window_index} - " if window_index else ""
        self.setWindowTitle(prefix + "\u6a21\u677f\u6846\u9009")
        self.resize(900, 680)
        self.search_rect = tuple(search_rect)
        self.operator = operator
        height, width = image.shape[:2]
        self.validate_rectangle(self.search_rect, (0, 0, width, height), "",
                                require_smaller=False)
        self.search_rect = tuple(int(value) for value in self.search_rect)
        if self.search_rect[2] - self.search_rect[0] < 2 or (
                self.search_rect[3] - self.search_rect[1] < 2):
            raise ValueError("\u539f\u59cb\u533a\u57df\u592a\u5c0f\uff0c\u65e0\u6cd5\u622a\u53d6\u66f4\u5c0f\u7684\u6a21\u677f\u3002")
        layout = QVBoxLayout(self)
        self._context_prefix = f"测试项/窗口 {window_index}" if window_index else "模板选区"
        self._context = QLabel()
        layout.addWidget(self._context)
        self.view = ImageView()
        self.view.set_image(image)
        self.view.set_roi_bounds(self.search_rect, strict_smaller=True)
        self.view.set_windows([WindowSpec("capture", "", 1, operator, "PRIMAL", self.search_rect)],
                              editable=True)
        x1, y1, x2, y2 = self.search_rect
        boundary = self.view.scene().addRect(
            QRectF(x1, y1, x2 - x1, y2 - y1),
            QPen(QColor("#50c7dd"), 0, Qt.PenStyle.DashLine))
        boundary.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.view.set_selected(1)
        self.view.set_roi_tool("rectangle")
        self.view.setToolTip("拖动框选模板区域；模板匹配时应小于原检测搜索框")
        self.view.roi_changed.connect(self._selection_changed)
        layout.addWidget(self.view, 1)
        modes = QHBoxLayout()
        self._selection_modes = QButtonGroup(self)
        for name, text, icon, tool in (
            ("_draw_button", "重新框选", QStyle.StandardPixmap.SP_FileDialogNewFolder, "rectangle"),
            ("_adjust_button", "移动/微调", QStyle.StandardPixmap.SP_ArrowUp, "select"),
        ):
            button = QToolButton()
            button.setObjectName(name[1:])
            button.setText(text)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setIcon(self.style().standardIcon(icon))
            button.setCheckable(True)
            button.setToolTip(text)
            button.setAccessibleName(text)
            button.clicked.connect(lambda _, mode=tool: self._set_selection_mode(mode))
            self._selection_modes.addButton(button)
            setattr(self, name, button)
            modes.addWidget(button)
        self._draw_button.setChecked(True)
        self._set_selection_mode("rectangle")
        modes.addStretch()
        for name, text, icon, callback in (
            ("_zoom_selection_button", "放大选区", QStyle.StandardPixmap.SP_FileDialogContentsView,
             self.view.fit_selected),
            ("_fit_search_button", "完整搜索区域", QStyle.StandardPixmap.SP_TitleBarMaxButton,
             self._fit_search),
        ):
            button = QToolButton()
            button.setObjectName(name[1:])
            button.setIcon(self.style().standardIcon(icon))
            button.setToolTip(text)
            button.setAccessibleName(text)
            button.clicked.connect(callback)
            setattr(self, name, button)
            modes.addWidget(button)
        layout.addLayout(modes)
        row = QHBoxLayout()
        self._fields = []
        for label, maximum in zip(("X1", "Y1", "X2", "Y2"), (width, height, width, height)):
            row.addWidget(QLabel(label))
            field = QSpinBox()
            field.setRange(0, maximum)
            field.valueChanged.connect(self._rectangle_changed)
            self._fields.append(field)
            row.addWidget(field)
        layout.addLayout(row)
        self._size = QLabel()
        layout.addWidget(self._size)
        self._error = QLabel()
        self._error.setWordWrap(True)
        layout.addWidget(self._error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                  QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("保存模板")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.set_rectangle(self.default_rectangle(self.search_rect))

    def _set_selection_mode(self, mode):
        self.view.set_roi_tool(mode)
        self._draw_button.setChecked(mode == "rectangle")
        self._adjust_button.setChecked(mode == "select")
        state = "拖动选取模板" if mode == "rectangle" else "移动/微调模板"
        self._context.setText(f"{self._context_prefix} | {state}")

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_search()

    def _fit_search(self):
        x1, y1, x2, y2 = self.search_rect
        margin = max(8, max(x2 - x1, y2 - y1) * 0.15)
        self.view._fit_to_view = False
        self.view.fitInView(QRectF(x1 - margin, y1 - margin,
                                  x2 - x1 + 2 * margin, y2 - y1 + 2 * margin),
                            Qt.AspectRatioMode.KeepAspectRatio)

    @staticmethod
    def validate_rectangle(rect, search, operator, *, require_smaller=True):
        if (len(rect) != 4 or not all(math.isfinite(v) and v == int(v) for v in rect)
                or len(search) != 4 or not all(math.isfinite(v) and v == int(v) for v in search)):
            raise ValueError("模板和搜索区域必须使用有效的整数坐标。")
        x1, y1, x2, y2 = rect
        sx1, sy1, sx2, sy2 = search
        if not (sx1 <= x1 < x2 <= sx2 and sy1 <= y1 < y2 <= sy2):
            raise ValueError("模板区域为空或超出检测搜索框，请重新框选。")
        if require_smaller and (x2 - x1 >= sx2 - sx1 or y2 - y1 >= sy2 - sy1):
            raise ValueError("模板宽、高必须分别小于检测搜索区域，请框选更小的模板。")

    @staticmethod
    def default_rectangle(search):
        sx1, sy1, sx2, sy2 = map(int, search)
        width, height = sx2 - sx1, sy2 - sy1
        crop_width, crop_height = max(1, width // 2), max(1, height // 2)
        x1 = sx1 + (width - crop_width) // 2
        y1 = sy1 + (height - crop_height) // 2
        return x1, y1, x1 + crop_width, y1 + crop_height

    def set_rectangle(self, rect):
        self.validate_rectangle(rect, self.search_rect, self.operator)
        # A new drag replaces all coordinates, so old inter-field limits must
        # not clamp the new rectangle before its other endpoints are assigned.
        sx1, sy1, sx2, sy2 = self.search_rect
        ranges = ((sx1, sx2 - 1), (sy1, sy2 - 1),
                  (sx1 + 1, sx2), (sy1 + 1, sy2))
        for field, limits in zip(self._fields, ranges):
            field.blockSignals(True)
            field.setRange(*limits)
        for field, value in zip(self._fields, rect):
            field.setValue(int(value))
        for field in self._fields:
            field.blockSignals(False)
        self._rectangle_changed()

    def _selection_changed(self, _, rect):
        try:
            self.set_rectangle(rect)
            self._set_selection_mode("select")
        except ValueError as exc:
            self.view.preview_rectangle(1, self.rectangle)
            self._error.setText(str(exc))

    def _sync_coordinate_ranges(self):
        sx1, sy1, sx2, sy2 = self.search_rect
        x1, y1, x2, y2 = self.rectangle
        width, height = sx2 - sx1, sy2 - sy1
        ranges = (
            (max(sx1, x2 - width + 1), min(sx2 - 1, x2 - 1)),
            (max(sy1, y2 - height + 1), min(sy2 - 1, y2 - 1)),
            (max(sx1 + 1, x1 + 1), min(sx2, x1 + width - 1)),
            (max(sy1 + 1, y1 + 1), min(sy2, y1 + height - 1)),
        )
        for field, (minimum, maximum) in zip(self._fields, ranges):
            field.blockSignals(True)
            field.setRange(minimum, maximum)
            field.blockSignals(False)

    def _rectangle_changed(self):
        self.rectangle = tuple(field.value() for field in self._fields)
        x1, y1, x2, y2 = self.rectangle
        if x2 > x1 and y2 > y1:
            self.view.preview_rectangle(1, self.rectangle)
            self._sync_coordinate_ranges()
        self._size.setText(f"模板尺寸：{max(0, x2 - x1)} × {max(0, y2 - y1)} 像素")
        self._error.clear()

    def accept(self):
        try:
            self.validate_rectangle(self.rectangle, self.search_rect, self.operator)
        except ValueError as exc:
            self._error.setText(str(exc))
            return
        super().accept()


class TemplatePreviewDialog(QDialog):
    """An enlarged, read-only view of the selected template's actual pixels."""

    def __init__(self, image, name, parent=None):
        super().__init__(parent)
        self.setObjectName("template_preview_dialog")
        self.setWindowTitle(f"模板查看 - {name}")
        self.resize(900, 680)
        layout = QVBoxLayout(self)
        self.view = ImageView()
        self.view.set_image(image)
        layout.addWidget(self.view, 1)
        row = QHBoxLayout()
        height, width = image.shape[:2]
        row.addWidget(QLabel(f"{width} × {height} 像素"), 1)
        fit = QToolButton()
        fit.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarMaxButton))
        fit.setToolTip("适应窗口")
        fit.setAccessibleName("适应窗口")
        fit.clicked.connect(self.view.fit_image)
        row.addWidget(fit)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("关闭")
        buttons.rejected.connect(self.reject)
        row.addWidget(buttons)
        layout.addLayout(row)


class WindowEditorDialog(QDialog):
    """Edit one original XML ordinal; originals remain available for inspection.

    program_changed emits a fresh ProgramSpec after each successful save or
    template mutation. Template actions persist immediately, while form fields
    remain drafts until Save. image_size is (width, height), in image pixels.
    """

    program_changed = Signal(object)
    history_committed = Signal(object, object)
    draft_changed = Signal()

    def __init__(
        self, program: ProgramSpec, ordinal: int, image_size=None, parent=None, *,
        access=None, runtime_root=None, embedded=False, is_idle=None, live_image=None,
        live_image_provider=None, can_sample_color=None,
    ):
        # Keep this editor for the entire dialog lifetime to detect external writes.
        editor = RecipeEditor(program.path)
        if type(ordinal) is not int or not 1 <= ordinal <= len(editor.program.windows):
            raise ValueError("Window ordinal no longer exists.")
        expected = next((window for window in program.windows if window.index == ordinal), None)
        spec = editor.program.windows[ordinal - 1]
        if (expected is None or expected.identifier != spec.identifier
                or expected.raw_app_data != spec.raw_app_data or expected.enabled != spec.enabled
                or getattr(expected, "extensions", {}) != getattr(spec, "extensions", {})):
            raise ValueError("Window changed; reload the recipe before editing.")
        super().__init__(parent)
        self._embedded = embedded
        self.save_delegate = None
        self.has_other_drafts = None
        self._is_idle = is_idle or (lambda: True)
        self._can_sample_color = can_sample_color or (lambda: self._is_idle())
        self.access = access
        self._generation = access.generation if access is not None else None
        self._runtime_root = Path(runtime_root or program.runtime_root) if (
            runtime_root is not None or program.runtime_root is not None) else None
        self.setModal(not embedded)
        if embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
        self._editor = editor
        editor._before_commit = self._require_writable
        self._ordinal = ordinal
        self._spec = spec
        self._image_size = image_size
        self._live_image = (
            np.array(live_image, copy=True, order="C")
            if live_image is not None else None
        )
        self._live_image_provider = live_image_provider
        self._writable = editor.is_working_copy and access is not None and access.is_admin
        self._raw_fields = spec.raw_app_data.split(",")
        self._raw_parameters = self._raw_fields[15:]
        self._parameter_fields = {}
        self._parameter_drafts = {}
        self._yolo_parameter_drafts = {}
        self._parameter_family = None
        self._extension_drafts = {}
        self._extension_fields = {}
        self._limit_fields = {}
        self._extension_operator = None
        self._preset_pending = False
        self.setWindowTitle(f"\u7a97\u53e3 {ordinal} - "
                            + ("\u5de5\u4f5c\u526f\u672c" if self._writable else "\u53ea\u8bfb"))
        self.resize(660, 690)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        tabs = QTabWidget()
        self.tabs = tabs
        form_page = QWidget()
        form_layout = QVBoxLayout(form_page)
        form_layout.setContentsMargins(4, 4, 4, 4)
        self.window_properties = QWidget()
        window_layout = QVBoxLayout(self.window_properties)
        window_layout.setContentsMargins(0, 0, 0, 0)
        window_layout.addWidget(QLabel("窗口属性"))
        form = QFormLayout()
        form.setVerticalSpacing(3)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        window_layout.addLayout(form)
        if embedded and not self._writable:
            readonly = QLabel("只读工程；编辑前请另存为工作副本。")
            readonly.setWordWrap(True)
            window_layout.addWidget(readonly)
        self.algorithm_properties = QWidget()
        algorithm_layout = QVBoxLayout(self.algorithm_properties)
        algorithm_layout.setContentsMargins(0, 0, 0, 0)
        algorithm_title = QHBoxLayout()
        algorithm_title.addWidget(QLabel("算法属性"), 1)
        self._preset_button = QPushButton("套用常用模板")
        self._preset_button.setObjectName("apply_item_preset")
        self._preset_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogListView))
        self._preset_button.setEnabled(self._writable)
        self._preset_button.setToolTip("替换当前项的算法与判定配置，保留检测区域；保存后生效")
        self._preset_button.clicked.connect(self._apply_item_preset)
        algorithm_title.addWidget(self._preset_button)
        self._recommended_button = QPushButton("填入推荐参数")
        self._recommended_button.setObjectName("fill_recommended_parameters")
        self._recommended_button.setToolTip("填入当前算法的初始调试参数，可继续修改；保存后生效")
        self._recommended_button.clicked.connect(self._fill_recommended_parameters)
        algorithm_title.addWidget(self._recommended_button)
        algorithm_layout.addLayout(algorithm_title)
        algorithm_form = QFormLayout()
        algorithm_form.setVerticalSpacing(3)
        algorithm_layout.addLayout(algorithm_form)
        algorithm_layout.addWidget(tabs, 1)
        if embedded:
            sections = QSplitter(Qt.Orientation.Vertical)
            sections.addWidget(self.window_properties)
            sections.addWidget(self.algorithm_properties)
            sections.setCollapsible(0, False)
            sections.setCollapsible(1, False)
            sections.setSizes([180, 420])
            layout.addWidget(sections, 1)
        else:
            form_layout.addWidget(self.window_properties)
            layout.addWidget(self.algorithm_properties, 1)
        self._roi_fields = []
        coordinates = QGridLayout() if embedded else None
        if coordinates is not None:
            coordinates.setContentsMargins(0, 0, 0, 0)
            coordinates.setSpacing(3)
            coordinates.setColumnStretch(1, 1)
            coordinates.setColumnStretch(3, 1)
        for position, (name, value) in enumerate(zip(("x1", "y1", "x2", "y2"), spec.rect)):
            field = QLineEdit(format(value, ".15g"))
            field.setObjectName(name)
            field.setReadOnly(not self._writable)
            self._roi_fields.append(field)
            if coordinates is None:
                form.addRow(name.upper(), field)
            else:
                row, column = position // 2, (position % 2) * 2
                coordinates.addWidget(QLabel(name.upper()), row, column)
                coordinates.addWidget(field, row, column + 1)
        if coordinates is not None:
            form.addRow(coordinates)
        angle = self._validated_angle(spec.extensions.get("roi_angle", 0))
        self._roi_angle = QDoubleSpinBox()
        self._roi_angle.setObjectName("roi_angle")
        self._roi_angle.setAccessibleName("检测框角度")
        self._roi_angle.setDecimals(2)
        self._roi_angle.setRange(-180, 180)
        self._roi_angle.setSingleStep(1)
        self._roi_angle.setSuffix("°")
        self._roi_angle.setValue(angle)
        self._roi_angle.setEnabled(self._writable)
        self._roi_angle.setToolTip("0° 为水平；正数顺时针，负数逆时针。检测与模板截取使用相同角度。")
        form.addRow("检测框角度", self._roi_angle)
        self._enabled = QCheckBox("\u542f\u7528")
        self._enabled.setObjectName("enabled")
        self._enabled.setChecked(spec.enabled)
        self._enabled.setEnabled(self._writable)
        self._enabled.setMinimumHeight(34)
        self._enabled.setCursor(Qt.CursorShape.PointingHandCursor)
        self._enabled.setStyleSheet(
            "QCheckBox { background: #234d3d; border: 1px solid #55b58a; "
            "border-radius: 3px; padding: 6px 10px; spacing: 9px; "
            "color: #f2fff7; font-weight: 700; }"
            "QCheckBox:hover { background: #2c624d; }"
            "QCheckBox:disabled { color: #9eaaa3; border-color: #53665b; "
            "background: #343b37; }"
        )
        self._enabled.setToolTip("启用后，此检测窗口才会参与检测；修改后请保存工程。")
        form.addRow("\u68c0\u6d4b\u7a97\u53e3", self._enabled)
        self._match = self._operator_combo(
            "match_operator", spec.match_operator, ALGORITHM_CHOICES)
        self._preprocess = self._operator_combo(
            "preprocess_operator", spec.preprocess_operator,
            tuple((preprocess_label(name), name) for name in sorted({"PRIMAL", *list_operators()})))
        for index in range(self._preprocess.count()):
            self._preprocess.setItemData(
                index, preprocess_help(self._preprocess.itemData(index)), Qt.ItemDataRole.ToolTipRole)
        match_row = self._operator_row(
            self._match, "match_operator_help",
            lambda: "检测算子：选择实际执行的检测方法。其算法属性和判定条件在下方对应页面配置。\n"
            + color_algorithm_help(self._selected_operator()))
        preprocess_row = self._operator_row(
            self._preprocess, "preprocess_operator_help",
            lambda: preprocess_help(self._preprocess.currentData()))
        algorithm_form.addRow("\u68c0\u6d4b\u7b97\u5b50", match_row)
        algorithm_form.addRow("\u9884\u5904\u7406\u7b97\u5b50", preprocess_row)
        self._preprocess_description = QLabel(preprocess_description(self._preprocess.currentData()))
        self._preprocess_description.setObjectName("preprocess_description")
        self._preprocess_description.setWordWrap(True)
        self._preprocess_description.setMinimumWidth(0)
        self._preprocess_description.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        algorithm_form.addRow(self._preprocess_description)
        self._parameter_scroll = QScrollArea()
        self._parameter_scroll.setWidgetResizable(True)
        form_layout.addWidget(self._parameter_scroll, 1)
        self._parameter_note = QLabel()
        self._parameter_note.setWordWrap(True)
        self._parameter_note.hide()
        form_layout.addWidget(self._parameter_note)
        self._populate_parameters()
        self._match.currentIndexChanged.connect(self._match_changed)
        self._preprocess.currentIndexChanged.connect(self._preprocess_changed)
        tabs.addTab(form_page, "\u53c2\u6570")

        self._build_ai_configuration(tabs)
        template_page = QWidget()
        template_layout = QVBoxLayout(template_page)
        template_layout.setContentsMargins(4, 4, 4, 4)
        template_layout.setSpacing(4)
        self._templates = QListWidget()
        self._templates.setObjectName("template_list")
        self._templates.setMinimumSize(0, 64)
        self._templates.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self._templates.itemDoubleClicked.connect(lambda _: self._view_template())
        template_images = QHBoxLayout()
        template_images.setSpacing(4)
        template_images.addWidget(self._templates, 1)
        self._template_snapshot = None
        self._template_preview = ImageView()
        self._template_preview.setObjectName("template_preview")
        self._template_preview.setMinimumSize(0, 64)
        self._template_preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self._template_preview.setToolTip("模板原图；双击列表中的图片名称可放大查看")
        template_images.addWidget(self._template_preview, 2)
        template_layout.addLayout(template_images, 1)
        self._template_info = QLabel()
        self._template_info.setObjectName("template_dimensions")
        template_layout.addWidget(self._template_info)
        edit_buttons = QHBoxLayout()
        self._view_template_button = QPushButton("放大查看")
        self._edit_template_button = QPushButton("裁切另存")
        self._copy_template_button = QPushButton("复制模板")
        for button, name, icon, tooltip, callback in (
            (self._view_template_button, "view_template_button", QStyle.StandardPixmap.SP_FileDialogContentsView,
             "放大查看选中模板，滚轮缩放", self._view_template),
            (self._edit_template_button, "edit_template_button", QStyle.StandardPixmap.SP_DialogSaveButton,
             "框选后另存新模板，原图保留；替换时请验证新图后移除旧图", self._edit_template),
            (self._copy_template_button, "copy_template_button", QStyle.StandardPixmap.SP_FileIcon,
             "复制到当前检测窗口，保留原图和配对掩码", self._copy_template),
        ):
            button.setObjectName(name)
            button.setIcon(self.style().standardIcon(icon))
            button.setToolTip(tooltip)
            button.clicked.connect(callback)
            edit_buttons.addWidget(button, 1)
        self._copy_template_button.setIcon(QIcon.fromTheme(
            "edit-copy", self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon)))
        template_layout.addLayout(edit_buttons)
        template_buttons = QHBoxLayout()
        self._add_button = QPushButton("\u6dfb\u52a0\u6a21\u677f")
        self._add_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon))
        self._add_button.setObjectName("add_template_button")
        self._add_button.setEnabled(self._writable)
        self._add_button.clicked.connect(self._add_template)
        self._save_live_button = QPushButton("从当前图截取模板")
        self._save_live_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self._save_live_button.setObjectName("save_live_template_button")
        self._save_live_button.setToolTip(
            "从当前相机原图或已打开图片截取模板；按检测框角度对齐，不含显示增亮或检测标记")
        self.refresh_live_template_source()
        self._save_live_button.clicked.connect(self._capture_live_template)
        self._remove_button = QPushButton("\u79fb\u9664\u6a21\u677f")
        self._remove_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TrashIcon))
        self._remove_button.setObjectName("remove_template_button")
        self._remove_button.clicked.connect(self._remove_template)
        self._templates.currentRowChanged.connect(self._template_selection_changed)
        template_buttons.addWidget(self._add_button)
        template_buttons.addWidget(self._remove_button)
        self._pair_mask_button = QPushButton("配对掩码")
        self._pair_mask_button.setObjectName("pair_mask_button")
        self._pair_mask_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogContentsView))
        self._pair_mask_button.clicked.connect(self._pair_template_mask)
        template_buttons.addWidget(self._pair_mask_button)
        template_buttons.addStretch()
        template_buttons.insertWidget(0, self._save_live_button, 1)
        for button, tooltip in ((self._add_button, "从文件添加模板"),
                                (self._remove_button, "移除选中的模板"),
                                (self._pair_mask_button, "为选中模板配对掩码")):
            button.setText("")
            button.setToolTip(tooltip)
            button.setAccessibleName(tooltip)
            button.setFixedWidth(34)
        template_layout.addLayout(template_buttons)
        self._template_status = QLabel()
        self._template_status.setWordWrap(True)
        template_layout.addWidget(self._template_status)
        tabs.addTab(template_page, "\u6a21\u677f")
        self._refresh_templates()
        self._build_geometry_configuration(tabs)
        self._build_extension_configuration(tabs)
        self._build_sam_configuration(tabs)

        self._error = QLabel()
        self._error.setObjectName("error_label")
        self._error.setWordWrap(True)
        self._error.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self._error)
        buttons = QDialogButtonBox()
        self._save_button = buttons.addButton("\u4fdd\u5b58",
                                              QDialogButtonBox.ButtonRole.AcceptRole)
        self._save_button.setObjectName("save_button")
        self._save_button.setEnabled(self._writable)
        self._save_button.setDefault(True)
        buttons.addButton("\u5173\u95ed", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        buttons.setVisible(not embedded)
        self._sync_ai_configuration()
        for combo in self.findChildren(QComboBox):
            combo.setMinimumContentsLength(10)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._saved_state = self._form_state()
        from qt_edit_history import DraftHistory
        self._history = DraftHistory(self)
        self._roi_angle.valueChanged.connect(self._history.schedule)
        self._history.changed.connect(self.draft_changed)

    def undo_draft(self):
        return self._history.step()

    def redo_draft(self):
        return self._history.step(redo=True)

    def _restore_history_state(self, snapshot):
        state, rectangle, parameters, yolo_parameters, extensions = copy.deepcopy(snapshot)
        (preset, roi, enabled, match, preprocess, parameter_values,
         yolo_source, yolo_model, yolo_classes, labels, yolo_task, geometry_kind,
         yolo_version, profile_enabled, profile_numbers, activation, outputs,
         points, mask, input_slot, output_slot, inspection, depth_source, depth_path,
         extension_values, limits, sam_encoder, sam_decoder, sam_points,
         sam_use_box, sam_box, sam_threshold, roi_angle) = state

        def combo(control, value):
            control.setCurrentIndex(control.findData(value))

        def checked_items(control, values):
            for row in range(control.count()):
                item = control.item(row)
                item.setCheckState(Qt.CheckState.Checked if item.text() in values
                                   else Qt.CheckState.Unchecked)

        combo(self._match, match)
        combo(self._preprocess, preprocess)
        self._parameter_drafts = parameters
        self._yolo_parameter_drafts = yolo_parameters
        self._extension_drafts = extensions
        for index, value in parameter_values:
            self._parameter_fields[index].setText(value)
        for control, value in zip(self._roi_fields, roi):
            control.setText(value)
        self._enabled.setChecked(enabled)
        self._roi_angle.setValue(roi_angle)
        for control, value in (
                (self._yolo_source, yolo_source), (self._yolo_model, yolo_model),
                (self._yolo_classes_file, yolo_classes), (self._yolo_task, yolo_task),
                (self._yolo_version, yolo_version), (self._yolo_activation, activation),
                (self._geometry_kind, geometry_kind), (self._input_slot, input_slot),
                (self._output_slot, output_slot), (self._depth_source, depth_source),
                (self._sam_encoder, sam_encoder), (self._sam_decoder, sam_decoder)):
            combo(control, value)
        checked_items(self._yolo_labels, labels)
        self._yolo_profile_enabled.setChecked(profile_enabled)
        for control, value in zip(self._yolo_profile_numbers.values(), profile_numbers):
            control.setValue(value)
        self._fill_table(self._yolo_outputs, outputs)
        self._fill_table(self._geometry_points, points)
        self._geometry_mask.setText(mask)
        self._inspection.setValue(inspection)
        self._depth_path.setText(depth_path)
        for name, value in extension_values:
            control = self._extension_fields[name]
            if isinstance(control, QComboBox):
                combo(control, value)
            elif isinstance(control, QCheckBox):
                control.setChecked(value)
            elif isinstance(control, QListWidget):
                checked_items(control, value)
            else:
                control.setText(value)
        for name, lower, upper in limits:
            self._limit_fields[name][0].setText(lower)
            self._limit_fields[name][1].setText(upper)
        self._fill_table(self._sam_points, sam_points)
        self._sam_use_box.setChecked(sam_use_box)
        for control, value in zip(self._sam_box, sam_box):
            control.setText(value)
        self._sam_threshold.setText(sam_threshold)
        self._preset_pending = preset
        self._draft_rect = rectangle
        self._history.watch()
        self._error.clear()

    def _form_state(self):
        return (
            self._preset_pending,
            tuple(field.text() for field in self._roi_fields), self._enabled.isChecked(),
            self._selected_operator(), self._preprocess.currentData(),
            tuple((index, field.text()) for index, field in self._parameter_fields.items()),
            self._yolo_source.currentData(), self._yolo_model.currentData(), self._yolo_classes_file.currentData(),
            tuple(self._selected_ai_labels()),
            self._yolo_task.currentData(), self._geometry_kind.currentData(),
            self._yolo_version.currentData(), self._yolo_profile_enabled.isChecked(),
            tuple(field.value() for field in self._yolo_profile_numbers.values()),
            self._yolo_activation.currentData(), self._table_state(self._yolo_outputs),
            self._table_state(self._geometry_points), self._geometry_mask.text(),
            self._input_slot.currentData(), self._output_slot.currentData(), self._inspection.value(),
            self._depth_source.currentData(), self._depth_path.text(),
            tuple((key, self._control_value(field)) for key, field in self._extension_fields.items()),
            tuple((key, lower.text(), upper.text()) for key, (lower, upper) in self._limit_fields.items()),
            self._sam_encoder.currentData(), self._sam_decoder.currentData(),
            self._table_state(self._sam_points), self._sam_use_box.isChecked(),
            tuple(field.text() for field in self._sam_box), self._sam_threshold.text(),
            self._roi_angle.value(),
        )

    @staticmethod
    def _validated_angle(value):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not -180 <= value <= 180):
            raise ValueError("检测框角度必须是 -180 到 180 之间的有限数值。")
        return float(value)

    def _angle_value(self):
        if not self._roi_angle.hasAcceptableInput():
            raise ValueError("检测框角度无效，请输入 -180 到 180 之间的数值。")
        return self._validated_angle(self._roi_angle.value())

    def export_draft(self):
        """Return an isolated draft tied to its recipe bytes and access session."""
        self._require_writable()
        self._editor._check_write_target()
        self._history.capture()
        return copy.deepcopy({
            "path": self._editor.path, "ordinal": self._ordinal,
            "expected_identifier": self._spec.identifier, "generation": self._generation,
            "base": self._editor._original_bytes, "saved_state": self._saved_state,
            "snapshot": self._history.snapshot(),
            "undo": self._history._undo, "redo": self._history._redo,
        })

    def import_draft(self, draft):
        """Restore only a draft from the same unchanged recipe/access session."""
        self._require_writable()
        self._editor._check_write_target()
        if (draft.get("path") != self._editor.path or draft.get("ordinal") != self._ordinal
                or draft.get("expected_identifier") != self._spec.identifier
                or draft.get("generation") != self._generation
                or draft.get("base") != self._editor._original_bytes
                or draft.get("saved_state") != self._saved_state):
            raise ValueError("草稿所属工程、测试项或权限会话已变化，请重新编辑。")
        self._history.restoring = True
        try:
            self._restore_history_state(draft["snapshot"])
            self._history._undo = copy.deepcopy(draft["undo"])
            self._history._redo = copy.deepcopy(draft["redo"])
            self._history._current = self._history.snapshot()
        finally:
            self._history.restoring = False
            self._history._timer.stop()
        self.draft_changed.emit()

    def is_dirty(self):
        return self._writable and self._form_state() != self._saved_state

    def _operator_combo(self, name, current, choices):
        combo = QComboBox()
        combo.setObjectName(name)
        for label, value in choices:
            combo.addItem(label, value)
        if current and combo.findData(current) < 0:
            combo.addItem(current, current)
        index = combo.findData(current)
        combo.setCurrentIndex(index if index >= 0 else 0)
        combo.setEnabled(self._writable)
        return combo

    def _operator_row(self, combo, name, message):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        button = QToolButton()
        button.setObjectName(name)
        button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation))
        button.setCursor(Qt.CursorShape.WhatsThisCursor)
        button.setAutoRaise(True)
        button.setStyleSheet(
            "QToolButton { color: #8fd5bd; border: 1px solid #527b6d; "
            "border-radius: 8px; font-weight: 700; min-width: 16px; "
            "max-width: 16px; min-height: 16px; max-height: 16px; padding: 0; }"
            "QToolButton:hover { color: #ffffff; background: #356d5a; }"
        )
        text = message if callable(message) else lambda: message
        button.setToolTip(text())
        combo.setToolTip(text())
        if callable(message):
            combo.currentIndexChanged.connect(lambda *_: button.setToolTip(text()))
            combo.currentIndexChanged.connect(lambda *_: combo.setToolTip(text()))
        button.clicked.connect(lambda: QMessageBox.information(self, "算子说明", text()))
        layout.addWidget(combo, 1)
        layout.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        return row

    def _selected_operator(self):
        return str(self._match.currentData() or "")

    def _fill_recommended_parameters(self):
        values = RECOMMENDED_PARAMETERS.get(self._selected_operator().upper())
        if values is None:
            return False
        with self._history.transaction():
            self._require_writable()
            for index, value in values.items():
                self._parameter_fields[index].setText(format(value, ".15g"))
            if self._selected_operator().upper() in TEMPLATE_VALIDATION_OPERATORS:
                field = self._extension_fields.get("template_validation:local_window_size")
                if field is not None:
                    field.setText("32")
        self._error.setText("已填入推荐参数，请根据实际良品/不良品复核后点击“保存并试测”。")
        return True

    def _apply_item_preset(self):
        with self._history.transaction():
            return self._apply_item_preset_draft()

    def _apply_item_preset_draft(self):
        try:
            self._require_writable()
            selection = NewTestItemDialog.get_selection(self, camera=self._spec.camera, applying=True)
            if selection is None or not isValid(self):
                return
            self._require_writable()
            preset, parameters, config = preset_configuration(
                selection["preset"], selection.get("preset_values"))
            if preset.kind == "custom":
                self.tabs.setCurrentIndex(0)
                self._match.setFocus()
                return
            self._match.setCurrentIndex(self._match.findData(preset.operator))
            self._preprocess.setCurrentIndex(self._preprocess.findData("PRIMAL"))
            for index, field in self._parameter_fields.items():
                field.setText(str(parameters.get(index, 255 if index == 10 else 0)))
            if preset.kind in {"ocr", "barcode"}:
                for name, rule in recognition_config_schema(preset.operator)["properties"].items():
                    field = self._extension_fields[f"recognition:{name}"]
                    value = config["recognition"].get(name, rule.get("default", ""))
                    if isinstance(field, QComboBox):
                        field.setCurrentIndex(field.findData(value))
                    elif isinstance(field, QCheckBox):
                        field.setChecked(value)
                    elif isinstance(field, QListWidget):
                        for index in range(field.count()):
                            item = field.item(index)
                            item.setCheckState(Qt.CheckState.Checked if item.text() in value
                                               else Qt.CheckState.Unchecked)
                    else:
                        field.setText(str(value))
            self._preset_pending = True
            self.tabs.setCurrentIndex(4 if preset.kind in {"ocr", "barcode"} else 0)
            self._error.clear()
        except (OSError, ValueError) as exc:
            if isValid(self):
                self._report_error(exc)

    def _preprocess_changed(self, *_):
        self._preprocess_description.setText(preprocess_description(self._preprocess.currentData()))
        self._populate_parameters()

    def _match_changed(self, *_):
        self._populate_parameters()
        self._sync_ai_configuration()
        if hasattr(self, "_extension_scroll"):
            self._populate_extended_fields()

    @staticmethod
    def _table_state(table):
        return tuple(tuple(table.item(row, col).text() if table.item(row, col) else ""
                           for col in range(table.columnCount())) for row in range(table.rowCount()))

    @staticmethod
    def _control_value(control):
        if isinstance(control, QComboBox):
            return control.currentData()
        if isinstance(control, QCheckBox):
            return control.isChecked()
        if isinstance(control, QListWidget):
            return [control.item(i).text() for i in range(control.count())
                    if control.item(i).checkState() == Qt.CheckState.Checked]
        return control.text()

    def _table(self, name, headers, points):
        table = QTableWidget(0, len(headers))
        table.setObjectName(name)
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setMinimumHeight(100)
        table.setMaximumHeight(180)
        table.setEnabled(self._writable)
        self._fill_table(table, points)
        return table

    @staticmethod
    def _fill_table(table, points):
        table.setRowCount(len(points))
        for row, point in enumerate(points):
            for col, value in enumerate(point):
                table.setItem(row, col, QTableWidgetItem(str(value)))

    def _table_buttons(self, table, default_row):
        buttons = QHBoxLayout()
        for label, icon, callback in (
            ("添加点", QStyle.StandardPixmap.SP_FileDialogNewFolder,
             lambda: self._fill_table(table, list(self._table_state(table)) + [default_row])),
            ("删除点", QStyle.StandardPixmap.SP_TrashIcon,
             lambda: table.removeRow(table.currentRow()) if table.currentRow() >= 0 else None),
        ):
            button = QPushButton(label)
            button.setIcon(self.style().standardIcon(icon))
            button.setEnabled(self._writable)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        buttons.addStretch()
        return buttons

    def _line(self, name, value=""):
        field = QLineEdit(str(value))
        field.setObjectName(name)
        field.setReadOnly(not self._writable)
        return field

    def _build_geometry_configuration(self, tabs):
        config = self._editor._extensions(self._editor._window(self._ordinal, self._spec.identifier)[0])
        geometry = config.get("geometry", {})
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        layout.addLayout(form)
        self._geometry_kind = self._operator_combo("geometry_kind", geometry.get("kind", "native"), (
            ("保留原区域", "native"), ("矩形", "rectangle"), ("椭圆", "ellipse"),
            ("圆形", "circle"), ("多边形", "polygon"), ("图像掩码", "mask")))
        form.addRow("区域形状", self._geometry_kind)
        self._geometry_points = self._table("geometry_points", ["全图 X", "全图 Y"],
                                            geometry.get("points", []) if geometry.get("kind") == "polygon" else [])
        layout.addWidget(self._geometry_points)
        layout.addLayout(self._table_buttons(self._geometry_points, ("0", "0")))
        self._geometry_mask = self._line("geometry_mask", geometry.get("mask", ""))
        form.addRow("区域掩码", self._path_row(self._geometry_mask, "Images (*.png *.bmp *.tif *.tiff)"))
        self._input_slot = self._operator_combo("input_slot", self._slot_value(47),
                                                (("无", 0),) + tuple((str(i), i) for i in range(1, 9)))
        self._output_slot = self._operator_combo("output_slot", self._slot_value(48),
                                                 (("无", 0),) + tuple((str(i), i) for i in range(1, 9)))
        self._inspection = QSpinBox()
        self._inspection.setObjectName("inspection")
        self._inspection.setRange(1, max(8, self._spec.inspection))
        self._inspection.setValue(self._spec.inspection)
        self._inspection.setEnabled(self._writable)
        form.addRow("输入位置槽", self._input_slot)
        form.addRow("输出位置槽", self._output_slot)
        form.addRow("元件检测序号", self._inspection)
        depth = config.get("depth", {})
        self._depth_source = self._operator_combo(
            "depth_source", "input" if "input" in depth else "path" if "path" in depth else "none",
            (("未配置", "none"), ("16 位深度图", "path"), ("实时深度输入", "input")))
        self._depth_path = self._line("depth_path", depth.get("path", ""))
        form.addRow("深度输入", self._depth_source)
        form.addRow("深度图路径", self._path_row(self._depth_path, "16-bit PNG (*.png)"))
        layout.addStretch()
        self._add_scroll_tab(tabs, page, "区域与输入")
        self._geometry_kind.currentIndexChanged.connect(self._geometry_kind_changed)
        self._geometry_kind_changed()
        self._draft_rect = tuple(self._spec.rect)

    @staticmethod
    def _add_scroll_tab(tabs, page, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        tabs.addTab(scroll, title)

    def _slot_value(self, index):
        if len(self._raw_fields) <= index:
            return 0
        try:
            return int(self._raw_fields[index])
        except ValueError:
            return self._raw_fields[index]

    def _path_row(self, field, file_filter):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(field, 1)
        button = QPushButton()
        button.setToolTip("选择工作副本中的图像")
        button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        button.setEnabled(self._writable)
        def browse():
            try:
                self._require_writable()
                filename, _ = QFileDialog.getOpenFileName(self, "选择图像",
                                                          str(self._editor.path.parent), file_filter)
                if filename:
                    self._require_writable()
                    path = Path(filename).resolve()
                    if not path.is_relative_to(self._editor.path.parent):
                        raise ValueError("图像须位于当前工作副本目录中。")
                    field.setText(path.relative_to(self._editor.path.parent).as_posix())
            except (OSError, ValueError) as exc:
                self._report_error(exc)
        button.clicked.connect(browse)
        layout.addWidget(button)
        return row

    def _geometry_kind_changed(self, *_):
        self._geometry_points.setVisible(self._geometry_kind.currentData() == "polygon")
        self._geometry_mask.setEnabled(self._geometry_kind.currentData() == "mask" and self._writable)

    def set_geometry(self, geometry, rect=None):
        with self._history.transaction():
            return self._set_geometry_draft(geometry, rect)

    def _set_geometry_draft(self, geometry, rect=None):
        """Populate an authorized draft from the image view; Save commits it."""
        try:
            self._require_writable()
            geometry = copy.deepcopy(geometry)
            geometry.pop("native", None)
            if "points" not in geometry and geometry.get("kind") in ("ellipse", "circle", "rectangle"):
                bounds = rect or self._spec.rect
                geometry["points"] = [list(bounds[:2]), list(bounds[2:])]
            validate_geometry(geometry, image_size=self._image_size)
            if rect is None and "points" in geometry:
                xs, ys = zip(*geometry["points"])
                rect = (min(xs), min(ys), max(xs), max(ys))
            if rect is not None:
                fields = self._raw_fields.copy()
                self._editor._set_rect(fields, rect, self._image_size)
                for field, value in zip(self._roi_fields, rect):
                    field.setText(format(value, ".15g"))
                self._draft_rect = tuple(rect)
            self._geometry_kind.setCurrentIndex(self._geometry_kind.findData(geometry["kind"]))
            if geometry["kind"] == "polygon":
                self._fill_table(self._geometry_points, geometry["points"])
            self._geometry_mask.setText(geometry.get("mask", ""))
            return True
        except (ValueError, OSError) as exc:
            self._report_error(exc)
            return False

    def set_rect(self, rect):
        """Resize the current draft; polygon points scale with its old bounds."""
        try:
            self._require_writable()
            geometry = self._geometry_config()
            if geometry is None:
                geometry = copy.deepcopy(self._spec.extensions.get("geometry", {"kind": "rectangle"}))
                geometry.pop("native", None)
            if geometry and geometry.get("kind") == "polygon":
                old = self._draft_rect
                geometry["points"] = [
                    [round(rect[0] + (p[0] - old[0]) * (rect[2] - rect[0]) / (old[2] - old[0])),
                     round(rect[1] + (p[1] - old[1]) * (rect[3] - rect[1]) / (old[3] - old[1]))]
                    for p in geometry["points"]]
            elif geometry.get("kind") != "mask":
                geometry = {"kind": geometry.get("kind", "rectangle"),
                            "points": [list(rect[:2]), list(rect[2:])]}
            return self.set_geometry(geometry, rect)
        except (ValueError, ZeroDivisionError) as exc:
            self._report_error(exc)
            return False

    def _geometry_config(self):
        kind = self._geometry_kind.currentData()
        if kind == "native":
            return None
        if kind == "mask":
            return {"kind": kind, "mask": self._geometry_mask.text().strip()}
        if kind == "polygon":
            return {"kind": kind, "points": [[float(v) for v in row]
                                             for row in self._table_state(self._geometry_points)]}
        rect = [float(field.text()) for field in self._roi_fields]
        return {"kind": kind, "points": [rect[:2], rect[2:]]}

    def _build_extension_configuration(self, tabs):
        page = QWidget()
        layout = QVBoxLayout(page)
        self._extension_scroll = QScrollArea()
        self._extension_scroll.setWidgetResizable(True)
        layout.addWidget(self._extension_scroll)
        tabs.addTab(page, "判定与扩展")
        self._populate_extended_fields()

    def _populate_extended_fields(self):
        if self._extension_operator:
            self._extension_drafts[self._extension_operator] = (
                {key: self._control_value(control) for key, control in self._extension_fields.items()},
                {key: (lower.text(), upper.text()) for key, (lower, upper) in self._limit_fields.items()})
        operator = self._selected_operator().upper()
        self._extension_operator = operator
        spec = ALGORITHM_REGISTRY.get(operator)
        config = self._editor._extensions(self._editor._window(self._ordinal, self._spec.identifier)[0])
        if operator != self._spec.match_operator.upper():
            config = default_extensions(operator)
        parameter_drafts, limit_drafts = self._extension_drafts.get(operator, ({}, {}))
        page = QWidget()
        form = QFormLayout(page)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self._extension_fields, self._limit_fields = {}, {}
        self._reference_swatch = self._reference_status = None
        if operator in TEMPLATE_VALIDATION_OPERATORS:
            content = template_validation_settings(config.get("template_validation"))
            note = QLabel("模板内容校验：定位合格后继续检查遮挡和缺失。占比 0.02 表示 2%，0.05 表示 5%。")
            note.setWordWrap(True)
            note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            form.addRow(note)
            for definition in TEMPLATE_VALIDATION_PARAMETERS:
                key = f"template_validation:{definition.name}"
                value = parameter_drafts.get(key, content[definition.name])
                if definition.kind == "boolean":
                    field = QCheckBox()
                    field.setObjectName(f"template_validation_{definition.name}")
                    field.setChecked(bool(value))
                    field.setEnabled(self._writable)
                else:
                    field = self._line(f"template_validation_{definition.name}", value)
                if operator == "EDGETEMPLATEMATCH" and definition.name in (
                        "difference_threshold", "max_bad_fraction"):
                    field.setEnabled(False)
                self._extension_fields[key] = field
                hint = field_hint(definition.name)
                if operator == "EDGETEMPLATEMATCH" and definition.name in (
                        "difference_threshold", "max_bad_fraction"):
                    hint = "边缘模板匹配仅校验边缘缺失，此灰度差异参数不参与判定。"
                field.setToolTip(hint)
                form.addRow(field_label(definition.name), self._operator_row(
                    field, f"help_template_validation_{definition.name}", hint) if hint else field)
        if operator in {"COLOR_DIFF", "COLOR_DIFFERENCE"}:
            guide = QLabel(color_algorithm_help(operator))
            guide.setObjectName("color_algorithm_guide")
            guide.setWordWrap(True)
            guide.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            form.addRow(guide)
            button = QPushButton("读取良品参考色")
            button.setObjectName("read_reference_color")
            button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogApplyButton))
            button.setEnabled(self._writable)
            button.setToolTip("先放良品并框选均匀颜色区域，再读取参考色。按区域内各通道中位数取色，减少少量反光点影响；混入背景仍会影响结果。直播或离线图均可，只更新草稿，保存后生效。")
            button.clicked.connect(self.read_reference_color)
            self._reference_swatch = QLabel()
            self._reference_swatch.setObjectName("reference_color_swatch")
            self._reference_swatch.setFixedSize(32, 24)
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(button, 1)
            layout.addWidget(self._reference_swatch)
            form.addRow(row)
            self._reference_status = QLabel()
            self._reference_status.setObjectName("reference_color_status")
            self._reference_status.setWordWrap(True)
            self._reference_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            form.addRow(self._reference_status)
        if operator == "COLORANALYSISHSV":
            button = QPushButton("从良品读取参数")
            button.setObjectName("read_hsv_parameters")
            button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogApplyButton))
            button.setEnabled(self._writable)
            button.setToolTip("按当前检测框的原始彩色图读取 HSV 5%～95% 分位数，并生成带余量的初始范围；只更新草稿，保存后生效。")
            button.clicked.connect(self.read_hsv_parameters)
            form.addRow(button)
            self._reference_status = QLabel()
            self._reference_status.setObjectName("hsv_sampling_status")
            self._reference_status.setWordWrap(True)
            self._reference_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            form.addRow(self._reference_status)
        guide = color_algorithm_help(operator)
        if guide and operator not in {"COLOR_DIFF", "COLOR_DIFFERENCE"}:
            note = QLabel(guide)
            note.setWordWrap(True)
            note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            form.addRow(note)
        for definition in spec.parameters if spec else ():
            value = parameter_drafts.get(definition.name,
                                          config.get("parameters", {}).get(definition.name, definition.default))
            if definition.kind == "choice":
                field = self._operator_combo(f"extension_{definition.name}", value,
                                              tuple((choice_label(v), v) for v in definition.choices))
            elif definition.kind == "boolean":
                field = QCheckBox()
                field.setChecked(bool(value))
                field.setEnabled(self._writable)
            else:
                field = self._line(f"extension_{definition.name}", "" if value is None else value)
            self._extension_fields[definition.name] = field
            hint = field_hint(definition.name)
            field.setToolTip(hint)
            if operator in {"COLOR_DIFF", "COLOR_DIFFERENCE"}:
                field.setMinimumWidth(0)
                continue
            form.addRow(field_label(definition.name), self._operator_row(
                field, f"help_{definition.name}", hint) if hint else field)
        if operator in {"COLOR_DIFF", "COLOR_DIFFERENCE"}:
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(3)
            for channel in "rgb":
                layout.addWidget(QLabel(channel.upper()))
                layout.addWidget(self._extension_fields[f"reference_{channel}"], 1)
            form.addRow("参考色", self._operator_row(
                row, "help_reference_rgb", field_hint("reference_r")))
        for metric in spec.metrics + spec.optional_metrics if spec else ():
            values = limit_drafts.get(metric, config.get("limits", {}).get(metric, ("", "")))
            lower = self._line(f"limit_{metric}_lower", values[0])
            upper = self._line(f"limit_{metric}_upper", values[1])
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(lower)
            row_layout.addWidget(QLabel("至"))
            row_layout.addWidget(upper)
            self._limit_fields[metric] = (lower, upper)
            suffix = "合格范围" if metric in spec.metrics else "可选范围"
            hint = field_hint(metric)
            for field in (lower, upper):
                field.setToolTip(hint)
            if metric in {"delta_e", "delta_e_max"}:
                lower.setPlaceholderText("通常0" if metric == "delta_e" else "可留空")
                upper.setPlaceholderText("样品确定" if metric == "delta_e" else "可留空")
            label = {"delta_e": "平均色差", "delta_e_max": "最大色差"}.get(
                metric, field_label(metric))
            form.addRow(f"{label} {suffix}", self._operator_row(
                row, f"help_{metric}", hint) if hint else row)
        if operator in {"BARCODE", "QR_CODE", "DATAMATRIX", "AIOCR_EX"}:
            recognition = config.get("recognition", {})
            for name, rule in recognition_config_schema(operator)["properties"].items():
                key = f"recognition:{name}"
                value = parameter_drafts.get(key, recognition.get(name, rule.get("default", "")))
                if "enum" in rule:
                    field = self._operator_combo(f"recognition_{name}", value,
                                                  tuple((choice_label(v), v) for v in rule["enum"]))
                elif rule["type"] == "boolean":
                    field = QCheckBox()
                    field.setObjectName(f"recognition_{name}")
                    field.setChecked(bool(value))
                    field.setEnabled(self._writable)
                elif rule["type"] == "array":
                    field = QListWidget()
                    field.setObjectName(f"recognition_{name}")
                    field.setMaximumHeight(140)
                    field.setEnabled(self._writable)
                    for choice in rule["items"]["enum"]:
                        item = QListWidgetItem(choice)
                        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                        item.setCheckState(Qt.CheckState.Checked if choice in value else Qt.CheckState.Unchecked)
                        field.addItem(item)
                else:
                    field = self._line(f"recognition_{name}", value)
                if field_hint(name):
                    field.setToolTip(field_hint(name))
                self._extension_fields[key] = field
                form.addRow(field_label(name), field)
        self._extension_scroll.setWidget(page)
        if self._reference_swatch is not None:
            for key in ("reference_r", "reference_g", "reference_b"):
                self._extension_fields[key].textChanged.connect(self._update_reference_swatch)
            self._update_reference_swatch()
        if hasattr(self, "_history"):
            self._history.watch()

    def _update_reference_swatch(self):
        if self._reference_swatch is None:
            return
        self._reference_status.clear()
        try:
            rgb = [float(self._extension_fields[f"reference_{c}"].text()) for c in "rgb"]
            if not all(math.isfinite(value) and 0 <= value <= 255 for value in rgb):
                raise ValueError()
            self._reference_swatch.setStyleSheet(
                "border: 1px solid #888; background: rgb(%d,%d,%d);" % tuple(round(v) for v in rgb))
            self._reference_swatch.setToolTip("参考 RGB：" + ", ".join(f"{v:g}" for v in rgb))
        except ValueError:
            self._reference_swatch.setStyleSheet("border: 1px solid #888;")
            self._reference_swatch.setToolTip("参考色尚未完整配置")

    def _require_color_sampling(self, operators=("COLOR_DIFF", "COLOR_DIFFERENCE")):
        if self.access is None:
            raise ValueError("请先切换到管理员。")
        self.access.require_admin(self._generation)
        if not self._writable or not self._editor.is_working_copy:
            raise ValueError("原工程只读，请先另存为工作副本。")
        if not self._can_sample_color():
            raise ValueError("检测或取图切换中，请在直播稳定或停止后读取颜色参数。")
        if self._selected_operator().upper() not in operators:
            raise ValueError("当前测试项不支持从良品读取颜色参数。")
        self._editor._check_write_target()

    def _color_sampling_spec(self):
        from recipe_geometry import native_geometry, position_slots
        input_slot, output_slot = position_slots(self._spec)
        if input_slot or output_slot:
            raise ValueError("当前测试项依赖位置槽定位，无法按未校正画面读取颜色参数；请改用普通区域，或由定位后的实际产品验证。")
        group = next((component for component in self._editor.program.components
                      if self._ordinal in component.window_indices), None)
        if group is not None and any(
                not component.skipped and component.kind in {"1", "2"}
                and (component.camera, component.inspection, component.subboard)
                == (group.camera, group.inspection, group.subboard)
                for component in self._editor.program.components):
            raise ValueError("当前相机/检测序号使用 Mark 或 Badmark 校正，无法静态吸取校正后区域；请先验证产品定位。")
        source = self._template_source_image()
        if source is None:
            raise ValueError(f"相机{self._spec.camera}没有可用原图，请启动对应相机直播或打开良品图片。")
        spec = copy.deepcopy(self._spec)
        rectangle = tuple(float(field.text()) for field in self._roi_fields)
        height, width = source.shape[:2]
        TemplateCaptureDialog.validate_rectangle(
            rectangle, (0, 0, width, height), "", require_smaller=False)
        spec.rect = tuple(int(v) for v in rectangle)
        spec.extensions["roi_angle"] = self._angle_value()
        geometry = self._geometry_config()
        if geometry is None:
            geometry = native_geometry(spec)
        spec.extensions.pop("geometry", None)
        if geometry is not None and rectangle != self._draft_rect:
            if geometry.get("native") is True and geometry.get("kind") in {
                    "rectangle", "ellipse", "circle"}:
                geometry = copy.deepcopy(geometry)
                geometry.pop("native", None)
                geometry["points"] = [list(rectangle[:2]), list(rectangle[2:])]
            elif geometry.get("kind") == "polygon":
                old = self._draft_rect
                if old[2] <= old[0] or old[3] <= old[1]:
                    raise ValueError("原多边形区域无效，无法按新检测框缩放。")
                geometry = copy.deepcopy(geometry)
                geometry.pop("native", None)
                geometry["points"] = [
                    [round(rectangle[0] + (point[0] - old[0]) * (rectangle[2] - rectangle[0]) / (old[2] - old[0])),
                     round(rectangle[1] + (point[1] - old[1]) * (rectangle[3] - rectangle[1]) / (old[3] - old[1]))]
                    for point in geometry["points"]]
        if geometry is not None:
            validation_geometry = {
                key: value for key, value in geometry.items() if key != "native"
            }
            if validation_geometry.get("kind") in {"rectangle", "ellipse", "circle"} \
                    and "points" not in validation_geometry:
                validation_geometry["points"] = [
                    list(rectangle[:2]), list(rectangle[2:])]
            validate_geometry(validation_geometry, image_size=(width, height))
            spec.extensions["geometry"] = geometry
        return source, spec

    def read_reference_color(self):
        try:
            self._require_color_sampling()
            source, spec = self._color_sampling_spec()
            from color_reference import sample_reference_color
            sample = sample_reference_color(source, spec, self._editor.path.parent)
            self._require_color_sampling()
            with self._history.transaction():
                for channel, value in zip("rgb", sample["rgb"]):
                    self._extension_fields[f"reference_{channel}"].setText(f"{value:g}")
            self._reference_status.setText(
                f"相机{spec.camera} / 项{self._ordinal}，{sample['pixels']}像素；参考色已读。\n"
                f"样品色差：平均 {sample['delta_e']:.3f}，最大 {sample['delta_e_max']:.3f}")
            self._reference_status.setToolTip(
                "这是读取时的样品测量值，不是合格上限。合格范围未更改。"
                "框内含多种颜色、阴影、文字或反光时，良品自身色差也可能较大。")
            self._error.clear()
            return True
        except (OSError, ValueError, ET.ParseError) as exc:
            self._report_error(exc)
            return False

    def read_hsv_parameters(self):
        try:
            self._require_color_sampling(("COLORANALYSISHSV",))
            source, spec = self._color_sampling_spec()
            from color_reference import sample_hsv_parameters
            sample = sample_hsv_parameters(source, spec, self._editor.path.parent)
            self._require_color_sampling(("COLORANALYSISHSV",))
            with self._history.transaction():
                self._preprocess.setCurrentIndex(self._preprocess.findData("PRIMAL"))
                for name, value in sample["parameters"].items():
                    self._extension_fields[name].setText(str(value))
                for field, value in zip(self._limit_fields["area"], sample["area_limits"]):
                    field.setText(str(value))
            self._reference_status.setText(
                f"相机{spec.camera} / 项{self._ordinal}，读取 {sample['pixels']} 像素；"
                f"命中 {sample['area']} 像素（{sample['area_percent']:.2f}%）。\n"
                f"面积合格范围已填为 {sample['area_limits'][0]}～{sample['area_limits'][1]}，"
                "这是单张良品的初始建议，请用多个良品和不良品试测修正。")
            self._reference_status.setToolTip(
                "HSV 使用 5%～95% 分位数，H 余量 5、S/V 余量 20。"
                "读取使用原始彩色图，预处理已切回 PRIMAL。框内混入背景、文字或反光时须人工检查范围。")
            self._error.clear()
            return True
        except (OSError, ValueError, ET.ParseError) as exc:
            self._report_error(exc)
            return False

    def _build_sam_configuration(self, tabs):
        config = self._editor._extensions(self._editor._window(self._ordinal, self._spec.identifier)[0]).get("sam", {})
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        layout.addLayout(form)
        choices = [("未选择", "")]
        if self._runtime_root:
            folder = self._runtime_root / "models" / "sam"
            if folder.is_dir():
                choices += [(p.name, p.name) for p in sorted(folder.glob("*.onnx"))
                            if not p.is_symlink() and p.resolve().parent == folder.resolve()]
        self._sam_encoder = self._operator_combo("sam_encoder", config.get("encoder", ""), choices)
        self._sam_decoder = self._operator_combo("sam_decoder", config.get("decoder", ""), choices)
        self._sam_threshold = self._line("sam_threshold", config.get("threshold", 0))
        form.addRow("SAM 编码器", self._sam_encoder)
        form.addRow("SAM 解码器", self._sam_decoder)
        form.addRow("掩码阈值", self._sam_threshold)
        self._sam_points = self._table("sam_points", ["区域 X", "区域 Y", "前景 1 / 背景 0"],
                                       config.get("points", []))
        layout.addWidget(self._sam_points)
        layout.addLayout(self._table_buttons(self._sam_points, ("0", "0", "1")))
        self._sam_use_box = QCheckBox("框提示")
        self._sam_use_box.setChecked("box" in config)
        self._sam_use_box.setEnabled(self._writable)
        form.addRow(self._sam_use_box)
        self._sam_box = [self._line(f"sam_box_{i}", v) for i, v in enumerate(config.get("box", (0, 0, 1, 1)))]
        for name, field in zip(("X1", "Y1", "X2", "Y2"), self._sam_box):
            form.addRow(f"框 {name}", field)
        layout.addStretch()
        self._add_scroll_tab(tabs, page, "SAM")

    def _collect_extensions(self):
        element = self._editor._window(self._ordinal, self._spec.identifier)[0]
        original = self._editor._extensions(element)
        config = copy.deepcopy(original)
        angle = self._angle_value()
        if angle or "roi_angle" in original:
            config["roi_angle"] = angle
        operator = self._selected_operator().upper()
        spec = ALGORITHM_REGISTRY.get(operator)
        if operator in {"COLOR_DIFF", "COLOR_DIFFERENCE"}:
            for channel in "rgb":
                field = self._extension_fields[f"reference_{channel}"]
                if not field.text().strip():
                    raise ValueError("参考色未完整配置，请先点击“读取良品参考色”。")
            for metric, (lower, upper) in self._limit_fields.items():
                values = (lower.text().strip(), upper.text().strip())
                if metric == "delta_e" or any(values):
                    if not all(values):
                        name = "平均色差" if metric == "delta_e" else "单像素最大色差"
                        raise ValueError(f"请填写{name}合格范围的下限和上限；下限通常为0，上限按良/不良品试测确定。")
        if operator != self._spec.match_operator.upper():
            for key in ("parameters", "limits", "text", "ocr", "yolo", "recognition", "model_source"):
                config.pop(key, None)
        if operator in TEMPLATE_VALIDATION_OPERATORS:
            content = {}
            for definition in TEMPLATE_VALIDATION_PARAMETERS:
                value = self._control_value(self._extension_fields[f"template_validation:{definition.name}"])
                if definition.kind in ("number", "integer"):
                    value = float(value)
                    if definition.kind == "integer" and value.is_integer():
                        value = int(value)
                content[definition.name] = value
            config["template_validation"] = template_validation_settings(content)
        else:
            config.pop("template_validation", None)
        if spec:
            config["parameters"], config["limits"] = {}, {}
            for definition in spec.parameters:
                value = self._control_value(self._extension_fields[definition.name])
                if definition.kind == "optional" and value == "":
                    continue
                if definition.kind in ("number", "integer", "optional"):
                    value = float(value)
                    if definition.kind == "integer" and value.is_integer():
                        value = int(value)
                config["parameters"][definition.name] = value
            for metric, (lower, upper) in self._limit_fields.items():
                if lower.text().strip() or upper.text().strip():
                    config["limits"][metric] = [float(lower.text()), float(upper.text())]
        geometry = self._geometry_config()
        if geometry is not None:
            config["geometry"] = geometry
        else:
            config.pop("geometry", None)
        mode = self._depth_source.currentData()
        if mode == "path":
            config["depth"] = {"path": self._depth_path.text().strip()}
        elif mode == "input":
            config["depth"] = {"input": "depth"}
        else:
            config.pop("depth", None)
        if operator in {"BARCODE", "QR_CODE", "DATAMATRIX", "AIOCR_EX"}:
            recognition = {}
            for name, rule in recognition_config_schema(operator)["properties"].items():
                value = self._control_value(self._extension_fields[f"recognition:{name}"])
                if value == "" and "default" not in rule:
                    continue
                if rule["type"] in ("integer", "number"):
                    value = float(value)
                    if rule["type"] == "integer" and value.is_integer():
                        value = int(value)
                recognition[name] = value
            if not recognition.get("similarity_text"):
                recognition.pop("min_similarity", None)
                recognition.pop("max_similarity", None)
            config["recognition"] = recognition
        if operator == "YOLO_EX":
            if self._yolo_source.currentData() == "recipe":
                config["model_source"] = "recipe"
            else:
                config.pop("model_source", None)
            if self._yolo_profile_enabled.isChecked():
                profile = copy.deepcopy(config.get("yolo", {}))
                values = {name: field.value() for name, field in self._yolo_profile_numbers.items()}
                if values["class_count"]:
                    profile["class_count"] = values["class_count"]
                else:
                    profile.pop("class_count", None)
                for key, names in (("input_size", ("input_width", "input_height")),
                                   ("keypoint_shape", ("keypoint_count", "keypoint_dimensions"))):
                    if any(values[name] for name in names):
                        if not all(values[name] for name in names):
                            raise ValueError(f"{key} 需要完整尺寸。")
                        profile[key] = [values[name] for name in names]
                    else:
                        profile.pop(key, None)
                shapes = []
                for row in self._table_state(self._yolo_outputs):
                    dimensions = list(row)
                    while dimensions and not dimensions[-1].strip():
                        dimensions.pop()
                    if dimensions:
                        shapes.append([int(value) for value in dimensions])
                if shapes:
                    profile["output_shapes"] = shapes
                else:
                    profile.pop("output_shapes", None)
                profile["classification_activation"] = self._yolo_activation.currentData()
                config["yolo"] = profile
            else:
                config.pop("yolo", None)
        if self._preprocess.currentData() == "SAM":
            config["sam"] = {
                "encoder": self._sam_encoder.currentData(), "decoder": self._sam_decoder.currentData(),
                "points": [[float(v) for v in row] for row in self._table_state(self._sam_points)],
                "threshold": float(self._sam_threshold.text()),
            }
            if self._sam_use_box.isChecked():
                config["sam"]["box"] = [float(field.text()) for field in self._sam_box]
        config["version"] = 1
        return config if config != original or element.get("replicaConfig") else None

    def _populate_parameters(self, *_):
        previous_drafts = (self._yolo_parameter_drafts if self._parameter_family == "YOLO_EX"
                           else self._parameter_drafts)
        for index, field in self._parameter_fields.items():
            previous_drafts[index] = field.text()
        is_yolo = self._selected_operator().upper() == "YOLO_EX"
        self._parameter_family = "YOLO_EX" if is_yolo else "STANDARD"
        drafts = self._yolo_parameter_drafts if is_yolo else self._parameter_drafts
        originals = self._raw_parameters
        if is_yolo and self._spec.match_operator.upper() != "YOLO_EX":
            # Numeric defaults are independent of the model selected later in the AI tab.
            originals = yolo_app_data_defaults("6W_V1.1_transposed.onnx", "classes.txt")
        self._parameter_note.hide()
        self._parameter_scroll.show()
        page = QWidget()
        form = QFormLayout(page)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        fields = {}
        guide = color_filling_help(self._preprocess.currentData())
        if not guide:
            guide = color_algorithm_help(self._selected_operator())
        if guide:
            note = QLabel(guide)
            note.setObjectName("color_parameter_guide")
            note.setWordWrap(True)
            note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            form.addRow(note)
        operator = self._selected_operator().upper()
        if operator == "TEMPLATEMATCH" and self._spec.match_operator.upper() != operator:
            try:
                inherited_upper = float(drafts.get(0, originals[0]))
            except (IndexError, ValueError):
                inherited_upper = 255.0
            if inherited_upper > 100.01:
                drafts.update({0: "100.01", 1: "80", 2: "0", 3: "0", 4: "0"})
        score_indices = {
            "TEMPLATEMATCH": (1, 0), "TEMPLATEMATCHSHIFT": (5, 4),
            "CONTRAST_SIFT": (3, 2), "CONTRAST_ANGLE": (9, 8),
        }.get(operator)
        if operator == "AVERAGE":
            note = QLabel("灰度范围 0 至 255：0 为纯黑，255 为纯白。结果显示区域实测均值，并与上下限比较。")
            note.setObjectName("gray_range_guide")
            note.setWordWrap(True)
            note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            form.addRow(note)
        elif score_indices:
            note = QLabel("默认相关性匹配分数为 -100 至 100，越高越相似。其他匹配方法按实际分数填写上下限；平方差方法越低越相似。区域形状不影响阈值设置。")
            note.setWordWrap(True)
            note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            form.addRow(note)
        for index, label in parameter_labels(self._selected_operator()).items():
            if 10 <= index < 20:
                label = preprocess_parameters(self._preprocess.currentData()).get(index, "此预处理算子不使用")
            original = originals[index] if index < len(originals) else ""
            field = QLineEdit(drafts.get(index, original))
            field.setObjectName(f"parameter_{index}")
            field.setReadOnly(not self._writable)
            if 10 <= index < 20:
                field.setToolTip(preprocess_help(self._preprocess.currentData()))
            fields[index] = field
            if score_indices and index in score_indices or operator == "AVERAGE" and index in (0, 1):
                is_score = score_indices is not None
                lower = index == (score_indices[0] if is_score else 1)
                bounds = (-100.0, 100.01) if is_score else (0.0, 255.0)
                try:
                    value = float(field.text())
                except ValueError:
                    value = bounds[int(not lower)]
                if (is_score and operator != self._spec.match_operator.upper()
                        and not bounds[0] <= value <= bounds[1]):
                    value = 100.01 if not lower else 80.0
                    field.setText(format(value, ".15g"))
                control = QDoubleSpinBox()
                control.setObjectName(("score_threshold_" if is_score else "gray_range_")
                                      + ("lower" if lower else "upper"))
                control.setDecimals(3)
                if is_score:
                    control.setRange(-1e15, 1e15)
                else:
                    control.setRange(min(bounds[0], value), max(bounds[1], value))
                control.setValue(value)
                control.setEnabled(self._writable)
                control.setKeyboardTracking(False)
                hint = ("填写当前匹配方法的实际分数范围；默认相关性为 -100 至 100，非归一化方法使用原始分数。" if is_score else
                        "区域灰度均值，范围 0 至 255；0 黑、255 白。")
                control.setToolTip(hint)
                control.valueChanged.connect(
                    lambda value, target=field: target.setText(format(value, ".15g")))
                def sync_numeric(text, target=control):
                    try:
                        value = float(text)
                    except ValueError:
                        return
                    if math.isfinite(value):
                        blocked = target.blockSignals(True)
                        target.setValue(value)
                        target.blockSignals(blocked)
                field.textChanged.connect(sync_numeric)
                field.setParent(page)
                field.hide()
                caption = ("匹配分数" if is_score else "灰度均值") + ("下限" if lower else "上限")
                form.addRow(caption, self._operator_row(control, f"help_parameter_{index}", hint))
            else:
                form.addRow(f"p{index}: {label}", field)
        self._parameter_fields = fields
        self._parameter_scroll.setWidget(page)
        self._recommended_button.setEnabled(
            self._writable and self._selected_operator().upper() in RECOMMENDED_PARAMETERS)
        if hasattr(self, "_history"):
            self._history.watch()

    def _build_ai_configuration(self, tabs):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        config = self._editor._extensions(self._editor._window(self._ordinal, self._spec.identifier)[0])
        self._yolo_source = self._operator_combo(
            "yolo_model_source", config.get("model_source", "runtime"),
            (("运行环境模型", "runtime"), ("工程模型", "recipe")))
        form.addRow("模型来源", self._yolo_source)
        self._yolo_model = QComboBox()
        self._yolo_model.setObjectName("yolo_model")
        self._yolo_classes_file = QComboBox()
        self._yolo_classes_file.setObjectName("yolo_classes_file")
        task = 1
        if self._spec.match_operator.upper() == "YOLO_EX":
            task = int(float(self._raw_fields[16]))
        self._yolo_task = self._operator_combo("yolo_task", task, (
            ("分类", 0), ("目标检测", 1), ("实例分割", 2), ("关键点", 3), ("旋转框", 4)))
        form.addRow("任务类型", self._yolo_task)
        version = int(float(self._raw_fields[17])) if self._spec.match_operator.upper() == "YOLO_EX" else -1
        version_names = {2: "YOLOv5", 4: "YOLOv7", 5: "YOLOv8", 8: "YOLOv11",
                         9: "YOLOv12", 10: "YOLOv13", 11: "YOLOv26"}
        self._yolo_version = self._operator_combo(
            "yolo_version", version, (("模型档案默认版本", -1),) + tuple(
                (version_names.get(i, f"原生版本 {i}"), i) for i in range(12)))
        form.addRow("模型版本", self._yolo_version)
        form.addRow("\u6a21\u578b", self._yolo_model)
        form.addRow("\u7c7b\u522b\u6587\u4ef6", self._yolo_classes_file)
        self._import_yolo_button = QPushButton("导入 ONNX 与类别文件")
        self._import_yolo_button.setObjectName("import_yolo_button")
        self._import_yolo_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton))
        self._import_yolo_button.clicked.connect(self._import_yolo_model)
        form.addRow(self._import_yolo_button)
        layout.addLayout(form)
        layout.addWidget(QLabel("\u7b5b\u9009\u6807\u7b7e\uff08\u7559\u7a7a\u8868\u793a\u4e0d\u7b5b\u9009\uff09"))
        self._yolo_labels = QListWidget()
        self._yolo_labels.setObjectName("label_list")
        layout.addWidget(self._yolo_labels, 1)
        self._ai_status = QLabel()
        self._ai_status.setWordWrap(True)
        layout.addWidget(self._ai_status)
        profile = self._editor._extensions(self._editor._window(self._ordinal, self._spec.identifier)[0]).get("yolo", {})
        self._yolo_profile_enabled = QCheckBox("显式模型规格")
        self._yolo_profile_enabled.setObjectName("yolo_profile_enabled")
        self._yolo_profile_enabled.setChecked(bool(profile))
        layout.addWidget(self._yolo_profile_enabled)
        profile_form = QFormLayout()
        layout.addLayout(profile_form)
        dimensions = profile.get("input_size", [0, 0])
        keypoints = profile.get("keypoint_shape", [0, 0])
        self._yolo_profile_numbers = {}
        for name, label, value, maximum in (
            ("class_count", "类别数", profile.get("class_count", 0), 10000),
            ("input_width", "输入宽度", dimensions[0], 4096),
            ("input_height", "输入高度", dimensions[1], 4096),
            ("keypoint_count", "关键点数", keypoints[0], 256),
            ("keypoint_dimensions", "关键点维度", keypoints[1], 3),
        ):
            field = QSpinBox()
            field.setObjectName(f"yolo_{name}")
            field.setRange(0, maximum)
            field.setSpecialValueText("模型默认")
            field.setValue(value)
            self._yolo_profile_numbers[name] = field
            profile_form.addRow(label, field)
        self._yolo_activation = self._operator_combo(
            "yolo_classification_activation", profile.get("classification_activation", "native"),
            (("原生", "native"), ("Softmax", "softmax"), ("概率", "probabilities")))
        profile_form.addRow("分类输出", self._yolo_activation)
        self._yolo_outputs = self._table("yolo_output_shapes", ["维度 1", "维度 2", "维度 3", "维度 4", "维度 5"],
                                         profile.get("output_shapes", []))
        layout.addWidget(self._yolo_outputs)
        layout.addLayout(self._table_buttons(self._yolo_outputs, ("", "", "", "", "")))
        self._yolo_profile_enabled.toggled.connect(self._sync_ai_configuration)
        self._ai_tab_index = tabs.count()
        self._add_scroll_tab(tabs, page, "AI 模型")

        self._yolo_source.currentIndexChanged.connect(self._refresh_model_files)
        self._yolo_model.currentIndexChanged.connect(self._refresh_class_files)
        self._yolo_classes_file.currentIndexChanged.connect(self._refresh_labels)
        self._refresh_model_files()

    def _yolo_runtime_root(self):
        return self._editor.path.parent if self._yolo_source.currentData() == "recipe" else self._runtime_root

    def _refresh_model_files(self, *_):
        self._yolo_model.blockSignals(True)
        self._yolo_model.clear()
        for filename in available_model_files(self._yolo_runtime_root()):
            self._yolo_model.addItem(filename, filename)
        source = getattr(self._spec, "extensions", {}).get("model_source", "runtime")
        stored_model = self._stored_ai_field(44) if source == self._yolo_source.currentData() else ""
        if stored_model and self._yolo_model.findData(stored_model) < 0:
            self._yolo_model.addItem(stored_model, stored_model)
        index = self._yolo_model.findData(stored_model)
        self._yolo_model.setCurrentIndex(index if index >= 0 else 0)
        self._yolo_model.blockSignals(False)
        self._refresh_class_files()

    def _import_yolo_model(self):
        try:
            self._require_writable()
            model, _ = QFileDialog.getOpenFileName(self, "导入 ONNX 模型", "", "ONNX (*.onnx)")
            if not model or not isValid(self):
                return False
            self._require_writable()
            classes, _ = QFileDialog.getOpenFileName(self, "选择 UTF-8 类别文件", "", "Classes (*.txt)")
            if not classes or not isValid(self):
                return False
            self._require_writable()
            return self._save(model_sources=(Path(model), Path(classes)))
        except (ValueError, OSError, ET.ParseError) as exc:
            if isValid(self):
                self._report_error(exc)
            return False

    def _stored_ai_field(self, index):
        if self._spec.match_operator.upper() == "YOLO_EX" and len(self._raw_fields) > index:
            return self._raw_fields[index]
        return ""

    def _class_file_options(self, model_file):
        runtime = self._yolo_runtime_root()
        if runtime is None or not model_file:
            return []
        try:
            count = model_class_count(model_file, runtime)
        except ValueError:
            # Imported ONNX without names uses the selected explicit class file.
            count = None
        folder = (runtime / "models" / "yolo").resolve()
        if not folder.is_dir():
            return []
        options = []
        for path in sorted(folder.glob("*.txt"), key=lambda item: item.name.casefold()):
            if path.is_symlink() or path.resolve().parent != folder:
                continue
            try:
                names = path.read_text(encoding="utf-8-sig").splitlines()
            except (OSError, UnicodeError):
                continue
            if (names and (count is None or len(names) == count)
                    and all(names) and len(set(names)) == len(names)):
                options.append(path.name)
        return options

    def _refresh_class_files(self, *_):
        model_file = str(self._yolo_model.currentData() or "")
        previous = str(self._yolo_classes_file.currentData() or "")
        choices = self._class_file_options(model_file)
        stored_classes = self._stored_ai_field(43)
        same_original_model = model_file == self._stored_ai_field(44)
        preferred = previous if previous in choices else (
            stored_classes if same_original_model and stored_classes in choices else "")
        self._yolo_classes_file.blockSignals(True)
        self._yolo_classes_file.clear()
        for filename in choices:
            self._yolo_classes_file.addItem(filename, filename)
        if preferred:
            self._yolo_classes_file.setCurrentIndex(
                self._yolo_classes_file.findData(preferred))
        elif choices:
            self._yolo_classes_file.setCurrentIndex(0)
        elif stored_classes and same_original_model:
            self._yolo_classes_file.addItem(stored_classes, stored_classes)
            self._yolo_classes_file.setCurrentIndex(0)
        self._yolo_classes_file.blockSignals(False)
        self._refresh_labels()
        if not choices and not (stored_classes and same_original_model):
            self._ai_status.setText(
                "\u6ca1\u6709\u4e0e\u5f53\u524d\u6a21\u578b\u7c7b\u522b\u6570\u5339\u914d\u7684\u7c7b\u522b\u6587\u4ef6\u3002")

    def _refresh_labels(self, *_):
        filename = str(self._yolo_classes_file.currentData() or "")
        model_file = str(self._yolo_model.currentData() or "")
        names = []
        runtime = self._yolo_runtime_root()
        if runtime is not None and filename:
            folder = (runtime / "models" / "yolo").resolve()
            path = (folder / filename).resolve()
            if path.parent == folder and path.is_file() and not path.is_symlink():
                try:
                    names = path.read_text(encoding="utf-8-sig").splitlines()
                except (OSError, UnicodeError):
                    names = []
        stored_labels = (
            self._stored_ai_field(45).split(";")
            if self._stored_ai_field(45) and filename == self._stored_ai_field(43)
            and model_file == self._stored_ai_field(44)
            else []
        )
        if not names:
            names = stored_labels
        self._yolo_labels.clear()
        for name in names:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if name in stored_labels else Qt.CheckState.Unchecked)
            self._yolo_labels.addItem(item)
        if names:
            self._ai_status.setText("")
        elif filename:
            self._ai_status.setText(
                "\u65e0\u6cd5\u8bfb\u53d6\u7c7b\u522b\u6587\u4ef6\uff1b\u8bf7\u91cd\u9009\u6a21\u578b\u6216\u7c7b\u522b\u6587\u4ef6\u3002")

    def _sync_ai_configuration(self):
        relevant = self._selected_operator().upper() == "YOLO_EX"
        self.tabs.setTabVisible(self._ai_tab_index, relevant)
        enabled = self._writable and relevant
        self._yolo_model.setEnabled(enabled)
        self._yolo_source.setEnabled(enabled)
        self._import_yolo_button.setEnabled(enabled)
        self._yolo_classes_file.setEnabled(enabled)
        self._yolo_labels.setEnabled(enabled)
        self._yolo_task.setEnabled(enabled)
        self._yolo_version.setEnabled(enabled)
        self._yolo_profile_enabled.setEnabled(enabled)
        for field in (*self._yolo_profile_numbers.values(), self._yolo_activation, self._yolo_outputs):
            field.setEnabled(enabled and self._yolo_profile_enabled.isChecked())

    def _selected_ai_labels(self):
        return [
            self._yolo_labels.item(row).text()
            for row in range(self._yolo_labels.count())
            if self._yolo_labels.item(row).checkState() == Qt.CheckState.Checked
        ]

    def _require_writable(self):
        if self.access is None:
            raise ValueError("当前为操作员，请先切换到管理员。")
        self.access.require_admin(self._generation)
        if not self._is_idle():
            raise ValueError("检测或采集中，暂时不能修改工程。")
        if not self._writable or not self._editor.is_working_copy:
            raise ValueError("Original recipe is read-only. Save a working copy first.")

    def revoke_access(self):
        self._writable = False
        self._history.reset()
        self._roi_angle.setEnabled(False)
        self._preset_button.setEnabled(False)
        self._recommended_button.setEnabled(False)
        self._save_button.setEnabled(False)
        self._add_button.setEnabled(False)
        self._save_live_button.setEnabled(False)
        self._remove_button.setEnabled(False)
        self._pair_mask_button.setEnabled(False)
        self._edit_template_button.setEnabled(False)
        self._copy_template_button.setEnabled(False)
        self._import_yolo_button.setEnabled(False)
        self.reject()

    def _report_error(self, error):
        self._error.setText(str(error))

    def build_update(self, *, model_sources=None) -> dict:
        """Validate a draft without publication; return update_windows input."""
        self._require_writable()
        self._editor._check_write_target()
        rectangle = tuple(float(field.text()) for field in self._roi_fields)
        self._editor._set_rect(self._raw_fields.copy(), rectangle, self._image_size)
        if self._geometry_kind.currentData() == "polygon" and rectangle != self._draft_rect:
            if not self.set_rect(rectangle):
                raise ValueError(self._error.text())
        parameters = {}
        converting_to_yolo = (
            self._selected_operator().upper() == "YOLO_EX"
            and self._spec.match_operator.upper() != "YOLO_EX")
        for index, field in self._parameter_fields.items():
            original = self._raw_parameters[index] if index < len(self._raw_parameters) else ""
            if converting_to_yolo or field.text() != original:
                value = float(field.text())
                if not math.isfinite(value):
                    raise ValueError(f"p{index} must be a finite number.")
                parameters[index] = value
        match = self._selected_operator()
        preprocess = str(self._preprocess.currentData() or "")
        element = self._editor._window(self._ordinal, self._spec.identifier)[0]
        confirm_preset = self._preset_pending or bool(
            (element.get("replicaPreset") or element.get("replicaRegionClone") == "1")
            and element.get("replicaDraft") == "1")
        if self._spec.draft and (
                rectangle != self._spec.rect or self._geometry_config() is not None):
            confirm_preset = True
        ai_options = {}
        if match.upper() == "YOLO_EX":
            model_file = str(self._yolo_model.currentData() or "")
            classes_file = str(self._yolo_classes_file.currentData() or "")
            if model_sources is None and (not model_file or not classes_file):
                raise ValueError("Select a supported AI model and class file.")
            ai_options = {
                "yolo_model_file": model_file,
                "yolo_classes_file": classes_file,
                "required_labels": self._selected_ai_labels(),
                "yolo_task": self._yolo_task.currentData(),
                "yolo_version": (self._yolo_version.currentData()
                                 if self._yolo_version.currentData() != -1 else None),
                "runtime_root": self._yolo_runtime_root(),
            }
        options = dict(
            expected_identifier=self._spec.identifier,
            rect=rectangle if rectangle != self._spec.rect else None,
            enabled=self._enabled.isChecked(),
            match_operator=match if match != self._spec.match_operator or confirm_preset else None,
            preprocess_operator=preprocess if preprocess != self._spec.preprocess_operator else None,
            parameters=parameters, image_size=self._image_size, **ai_options,
            geometry=self._geometry_config(), extensions=self._collect_extensions(),
            input_slot=(self._input_slot.currentData()
                        if self._input_slot.currentData() != self._slot_value(47) else None),
            output_slot=(self._output_slot.currentData()
                         if self._output_slot.currentData() != self._slot_value(48) else None),
            inspection=(self._inspection.value()
                        if self._inspection.value() != self._spec.inspection else None),
        )
        if model_sources is None:
            self._editor._update_window_tree(
                copy.deepcopy(self._editor.tree), self._ordinal, **copy.deepcopy(options))
        else:
            # Imported model metadata is validated after its assets are staged
            # by import_yolo_model's guarded transaction.
            from algorithm_registry import validate_extensions
            if options["extensions"] is not None:
                validate_extensions(match, options["extensions"], rectangle, self._image_size)
        return {"ordinal": self._ordinal, **options}

    def _saved_editor(self, program, *, allow_removed=False):
        self._require_writable()
        if Path(program.path).resolve() != self._editor.path:
            raise ValueError("保存结果不属于当前工程。")
        editor = RecipeEditor(program.path, before_commit=self._require_writable)
        if (editor.program.windows != program.windows or editor.program.components != program.components
                or editor.program.extensions != program.extensions
                or editor.program.camera_count != program.camera_count):
            raise ValueError("工程保存结果已变化，请重新加载。")
        if not allow_removed:
            editor._window(self._ordinal, self._spec.identifier)
        editor._check_write_target()
        return editor

    def rebase_saved(self, program) -> None:
        """Refresh an internal asset commit, retaining pending fields/history."""
        editor = self._saved_editor(program, allow_removed=True)
        if not any(window.index == self._ordinal and window.identifier == self._spec.identifier
                   for window in editor.program.windows):
            if self.is_dirty():
                raise ValueError("测试项已移除，但原窗口仍有未保存的草稿。")
            self.revoke_access()
            return
        spec = editor.program.windows[self._ordinal - 1]
        previous = copy.deepcopy(self._spec.extensions)
        current = copy.deepcopy(spec.extensions)
        for config in (previous, current):
            config.pop("template_masks", None)
            # Asset metadata may introduce the otherwise implicit version.
            config.pop("version", None)
        if (spec.raw_app_data != self._spec.raw_app_data
                or spec.enabled != self._spec.enabled or previous != current):
            if not self.is_dirty():
                self.accept_saved(program)
                return
            raise ValueError("测试项参数已变化，不能覆盖尚未保存的草稿。")
        self._editor = editor
        self._spec = spec

    def accept_saved(self, program) -> None:
        """Accept an already committed batch, without closing or emitting commits."""
        self._editor = self._saved_editor(program)
        self._spec = program.windows[self._ordinal - 1]
        self._raw_fields = self._spec.raw_app_data.split(",")
        self._raw_parameters = self._raw_fields[15:]
        self._history.restoring = True
        try:
            self._load_saved_controls()
        finally:
            self._history.restoring = False
        self._preset_pending = False
        self._saved_state = self._form_state()
        self._history.reset()
        self._error.clear()

    def _load_saved_controls(self):
        """Refresh every persisted control, including clean batch-copy targets."""
        config = self._editor._extensions(self._editor._window(self._ordinal, self._spec.identifier)[0])

        def combo(control, value):
            blocked = control.blockSignals(True)
            try:
                index = control.findData(value)
                if index < 0:
                    control.addItem(str(value), value)
                    index = control.count() - 1
                control.setCurrentIndex(index)
            finally:
                control.blockSignals(blocked)

        combo(self._match, self._spec.match_operator)
        combo(self._preprocess, self._spec.preprocess_operator)
        self._parameter_fields = {}
        self._parameter_drafts.clear()
        self._yolo_parameter_drafts.clear()
        self._parameter_family = None
        self._populate_parameters()
        self._preprocess_description.setText(preprocess_description(self._preprocess.currentData()))
        self._extension_operator = None
        self._extension_drafts.clear()
        self._populate_extended_fields()

        self._draft_rect = tuple(self._spec.rect)
        for field, value in zip(self._roi_fields, self._spec.rect):
            field.setText(format(value, ".15g"))
        self._roi_angle.setValue(self._validated_angle(self._spec.extensions.get("roi_angle", 0)))
        self._enabled.setChecked(self._spec.enabled)
        self._inspection.setValue(self._spec.inspection)
        combo(self._input_slot, self._slot_value(47))
        combo(self._output_slot, self._slot_value(48))
        geometry = config.get("geometry", {})
        combo(self._geometry_kind, geometry.get("kind", "native"))
        self._fill_table(self._geometry_points, geometry.get("points", [])
                         if geometry.get("kind") == "polygon" else [])
        self._geometry_mask.setText(geometry.get("mask", ""))
        self._geometry_kind_changed()
        depth = config.get("depth", {})
        combo(self._depth_source, "input" if "input" in depth else "path" if "path" in depth else "none")
        self._depth_path.setText(depth.get("path", ""))

        combo(self._yolo_source, config.get("model_source", "runtime"))
        self._refresh_model_files()
        if self._spec.match_operator.upper() == "YOLO_EX":
            combo(self._yolo_model, self._stored_ai_field(44))
            self._refresh_class_files()
            combo(self._yolo_classes_file, self._stored_ai_field(43))
            self._refresh_labels()
            combo(self._yolo_task, int(float(self._raw_fields[16])))
            combo(self._yolo_version, int(float(self._raw_fields[17])))
        profile = config.get("yolo", {})
        self._yolo_profile_enabled.setChecked(bool(profile))
        dimensions, keypoints = profile.get("input_size", [0, 0]), profile.get("keypoint_shape", [0, 0])
        for name, value in (
                ("class_count", profile.get("class_count", 0)),
                ("input_width", dimensions[0]), ("input_height", dimensions[1]),
                ("keypoint_count", keypoints[0]), ("keypoint_dimensions", keypoints[1])):
            self._yolo_profile_numbers[name].setValue(value)
        combo(self._yolo_activation, profile.get("classification_activation", "native"))
        self._fill_table(self._yolo_outputs, profile.get("output_shapes", []))
        self._sync_ai_configuration()

        sam = config.get("sam", {})
        combo(self._sam_encoder, sam.get("encoder", ""))
        combo(self._sam_decoder, sam.get("decoder", ""))
        self._sam_threshold.setText(str(sam.get("threshold", 0)))
        self._fill_table(self._sam_points, sam.get("points", []))
        self._sam_use_box.setChecked("box" in sam)
        for field, value in zip(self._sam_box, sam.get("box", (0, 0, 1, 1))):
            field.setText(str(value))
        self._refresh_templates()
        self._history.watch()

    def _save(self, *, model_sources=None):
        before = self._editor._original_bytes
        try:
            self._require_writable()
            if self.save_delegate is not None:
                if model_sources is None:
                    return self.save_delegate()
                if self.has_other_drafts is None or self.has_other_drafts():
                    raise ValueError("其他测试项尚有未保存的修改，请先保存全部，再导入模型。")
            options = self.build_update(model_sources=model_sources)
            ordinal = options.pop("ordinal")
            if model_sources is None:
                program = self._editor.update_window(ordinal, **options)
            else:
                program = self._editor.import_yolo_model(ordinal, *model_sources, **options)
            self.accept_saved(program)
        except (OSError, ValueError, ET.ParseError) as exc:
            self._report_error(exc)
            return False
        if not self._embedded:
            self.accept()
        if model_sources is None:
            self.history_committed.emit(before, program)
        self.program_changed.emit(program)
        return True

    def _template_selection_changed(self, *_):
        item = self._templates.currentItem()
        self._template_snapshot = None
        self._template_preview.set_image(None)
        self._template_info.clear()
        self._template_status.setToolTip("")
        self._template_status.setText("暂无模板" if item is None else "")
        if item is not None:
            try:
                self._template_snapshot = self._editor.template_snapshot(
                    self._ordinal, Path(item.data(Qt.ItemDataRole.UserRole)),
                    expected_identifier=self._spec.identifier)
                self._template_preview.set_image(self._template_snapshot.image)
                height, width = self._template_snapshot.image.shape[:2]
                self._template_info.setText(f"{width} × {height} 像素" + (
                    " · 已配对掩码" if self._template_snapshot.mask is not None else ""))
            except (OSError, ValueError, ET.ParseError) as exc:
                self._template_status.setText(str(exc))
        self._template_status.setVisible(bool(self._template_status.text()))
        readable = self._template_snapshot is not None
        self._view_template_button.setEnabled(readable)
        self._edit_template_button.setEnabled(self._writable and readable)
        self._copy_template_button.setEnabled(self._writable and readable)
        self._remove_button.setEnabled(self._writable and item is not None)
        self._pair_mask_button.setEnabled(self._writable and item is not None)

    def _selected_template(self):
        item = self._templates.currentItem()
        if item is None or self._template_snapshot is None:
            raise ValueError("请先选择可读取的模板图片。")
        return Path(item.data(Qt.ItemDataRole.UserRole)), self._template_snapshot

    def _view_template(self):
        dialog = None
        try:
            self._template_selection_changed()
            source, snapshot = self._selected_template()
            dialog = TemplatePreviewDialog(snapshot.image, source.name, self)
            dialog.exec()
            return True
        except (OSError, ValueError, ET.ParseError) as exc:
            if isValid(self):
                self._report_error(exc)
            return False
        finally:
            if dialog is not None and isValid(dialog):
                dialog.deleteLater()

    def _copy_template(self):
        try:
            self._require_writable()
            source, snapshot = self._selected_template()
            destination = self._editor.copy_template(
                self._ordinal, source, expected_identifier=self._spec.identifier,
                expected_fingerprint=snapshot.fingerprint)
            self._template_copy_saved(destination, "模板已复制")
            return True
        except (OSError, ValueError, ET.ParseError) as exc:
            self._report_error(exc)
            return False

    def _edit_template(self):
        dialog = None
        try:
            self._require_writable()
            source, snapshot = self._selected_template()
            height, width = snapshot.image.shape[:2]
            dialog = TemplateCaptureDialog(
                snapshot.image, (0, 0, width, height), "", self, window_index=self._ordinal)
            dialog.setWindowTitle(
                f"测试项/窗口 {self._ordinal} - 裁切另存模板 - {source.name}")
            dialog.view.setToolTip("拖动框选裁切区域，另存为新模板；原图不变")
            dialog.findChild(QDialogButtonBox).button(
                QDialogButtonBox.StandardButton.Save).setText("另存新模板")
            if dialog.exec() != QDialog.DialogCode.Accepted or not isValid(self):
                return False
            self._require_writable()
            destination = self._editor.copy_template(
                self._ordinal, source, expected_identifier=self._spec.identifier,
                rectangle=dialog.rectangle, expected_fingerprint=snapshot.fingerprint)
            self._template_copy_saved(destination, "裁切模板已另存，原图保留")
            return True
        except (OSError, ValueError, ET.ParseError) as exc:
            if isValid(self):
                self._report_error(exc)
            return False
        finally:
            if dialog is not None and isValid(dialog):
                dialog.deleteLater()

    def _template_copy_saved(self, destination, message):
        self._refresh_templates(preferred=destination)
        self._error.clear()
        self._template_status.setText(message + ("；窗口参数尚未保存。" if self.is_dirty() else ""))
        self._template_status.show()
        self._template_status.setToolTip(str(destination))
        self.program_changed.emit(self._editor.program)

    def _pair_template_mask(self):
        try:
            self._require_writable()
            item = self._templates.currentItem()
            if item is None:
                return False
            filename, _ = QFileDialog.getOpenFileName(self, "选择模板掩码", "", "Mask (*.png *.bmp *.tif *.tiff)")
            if not filename:
                return False
            self._require_writable()
            self._editor.pair_template_mask(self._ordinal, Path(item.data(Qt.ItemDataRole.UserRole)),
                                            Path(filename), expected_identifier=self._spec.identifier)
            self._refresh_templates()
            self.program_changed.emit(self._editor.program)
            return True
        except (ValueError, OSError, ET.ParseError) as exc:
            self._report_error(exc)
            return False

    def _structural_action(self, callback):
        try:
            self._require_writable()
            if self.is_dirty():
                raise ValueError("请先保存当前窗口的修改。")
            before = self._editor._original_bytes
            program = callback()
            self._error.clear()
            self.history_committed.emit(before, program)
            self.program_changed.emit(program)
            return program
        except (ValueError, OSError, ET.ParseError) as exc:
            self._report_error(exc)
            return False

    def add_subwindow(self, *, rect=None):
        return self._structural_action(lambda: self._editor.add_subwindow(
            self._spec.component_id, rect=rect or self._spec.rect, image_size=self._image_size))

    def add_region_from_window(self):
        return self._structural_action(lambda: self._editor.add_region_from_window(
            self._ordinal, expected_identifier=self._spec.identifier,
            image_size=self._image_size))

    def copy_parameters(self, target_ordinals):
        identities = {w.index: w.identifier for w in self._editor.program.windows}
        return self._structural_action(lambda: self._editor.copy_parameters(
            self._ordinal, target_ordinals, expected_identifier=self._spec.identifier,
            expected_target_identifiers=identities))

    def duplicate_test_item(self, offset=(0, 0)):
        return self._structural_action(lambda: self._editor.duplicate_test_item(
            self._ordinal, expected_identifier=self._spec.identifier,
            offset=offset, image_size=self._image_size))

    def array_copy(self, rows, columns, dx, dy):
        return self._structural_action(lambda: self._editor.array_copy(
            self._ordinal, expected_identifier=self._spec.identifier, rows=rows, columns=columns,
            dx=dx, dy=dy, image_size=self._image_size))

    def array_copy_windows(self, ordinals, rows, columns, dx, dy):
        identities = {w.index: w.identifier for w in self._editor.program.windows}
        return self._structural_action(lambda: self._editor.array_copy_windows(
            ordinals, expected_identifiers=identities, rows=rows, columns=columns,
            dx=dx, dy=dy, image_size=self._image_size))

    def array_copy_subboards(self, subboard_ids, rows, columns, dx, dy):
        return self._structural_action(lambda: self._editor.array_copy_subboards(
            subboard_ids, rows=rows, columns=columns, dx=dx, dy=dy, image_size=self._image_size))

    def _refresh_templates(self, *, preferred=None):
        current = self._templates.currentItem()
        selected = str(preferred) if preferred is not None else (
            current.data(Qt.ItemDataRole.UserRole) if current is not None else None)
        self._templates.blockSignals(True)
        self._templates.clear()
        spec = self._editor.program.windows[self._ordinal - 1]
        selected_row = 0
        for path in spec.template_paths:
            item = QListWidgetItem(path.name)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(str(path))
            self._templates.addItem(item)
            if str(path) == selected:
                selected_row = self._templates.count() - 1
        if self._templates.count():
            self._templates.setCurrentRow(selected_row)
        self._templates.blockSignals(False)
        self._template_selection_changed()

    def _add_template(self):
        try:
            self._require_writable()
            filename, _ = QFileDialog.getOpenFileName(
                self, "\u6dfb\u52a0\u6a21\u677f", "",
                "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)")
            if not filename:
                return
            self._require_writable()
            destination = self._editor.add_template(self._ordinal, Path(filename),
                                                    expected_identifier=self._spec.identifier)
        except (OSError, ValueError, ET.ParseError) as exc:
            self._report_error(exc)
            return
        self._refresh_templates(preferred=destination)
        self._error.clear()
        self.program_changed.emit(self._editor.program)

    def _template_source_image(self):
        return (self._live_image_provider() if self._live_image_provider is not None
                else self._live_image)

    def refresh_live_template_source(self):
        self._save_live_button.setEnabled(
            self._writable and self._template_source_image() is not None)

    def _capture_live_template(self):
        return self.capture_image_template(self._template_source_image)

    def _template_capture_source(self, image):
        """Freeze raw pixels; rotated templates use aligned ROI-local coordinates."""
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim not in (2, 3) or not image.size
                or image.ndim == 3 and image.shape[2] not in (3, 4)):
            raise ValueError("当前图像格式无效，无法截取模板。")
        search = tuple(float(field.text()) for field in self._roi_fields)
        height, width = image.shape[:2]
        TemplateCaptureDialog.validate_rectangle(
            search, (0, 0, width, height), self._selected_operator(), require_smaller=False)
        angle = self._angle_value()
        snapshot = image.copy()
        if angle:
            from recipe_geometry import sample_roi
            spec = copy.copy(self._spec)
            spec.rect = tuple(int(value) for value in search)
            spec.extensions = {**spec.extensions, "roi_angle": angle}
            snapshot, _, _ = sample_roi(snapshot, spec)
            search = (0, 0, snapshot.shape[1], snapshot.shape[0])
        return snapshot, search

    def capture_image_template(self, source_provider):
        dialog = None
        try:
            self._require_writable()
            self._editor._check_write_target()
            source = source_provider()
            if source is None:
                raise ValueError("当前没有可用图片，请先取图或打开图片。")
            bounds = tuple(field.text() for field in self._roi_fields)
            angle = self._angle_value()
            operator = self._selected_operator()
            snapshot, search = self._template_capture_source(source)
            dialog = TemplateCaptureDialog(
                snapshot, search, operator, self, window_index=self._ordinal)
            if angle:
                dialog._context_prefix += f" · 检测框角度 {angle:g}° · 已对齐"
                dialog._set_selection_mode("rectangle")
            if dialog.exec() != QDialog.DialogCode.Accepted or not isValid(self):
                return False
            self._require_writable()
            if source_provider() is not source:
                raise ValueError("当前相机画面已更换，请重新框选模板。")
            if (bounds != tuple(field.text() for field in self._roi_fields)
                    or angle != self._angle_value() or operator != self._selected_operator()):
                raise ValueError("检测框或算子已变化，请重新框选模板。")
            return self._save_template_image(
                snapshot, rectangle=dialog.rectangle, prepared_search=search)
        except (OSError, ValueError, ET.ParseError) as exc:
            if isValid(self):
                self._report_error(exc)
            return False
        finally:
            if dialog is not None and isValid(dialog):
                dialog.deleteLater()

    def _save_live_template(self, *, rectangle=None, image=None):
        try:
            self._require_writable()
            source = self._template_source_image()
            image = source if image is None else image
            if source is None or image is None:
                raise ValueError("当前没有可用图片，请先取图或打开图片。")
        except (OSError, ValueError) as exc:
            self._report_error(exc)
            return False
        return self._save_template_image(image, rectangle=rectangle)

    def _save_template_image(self, image, *, rectangle=None, prepared_search=None):
        try:
            self._require_writable()
            if prepared_search is None:
                image, search = self._template_capture_source(image)
            else:
                search = prepared_search
            height, width = image.shape[:2]
            TemplateCaptureDialog.validate_rectangle(
                search, (0, 0, width, height), self._selected_operator(),
                require_smaller=False)
            rectangle = (TemplateCaptureDialog.default_rectangle(search)
                         if rectangle is None else rectangle)
            TemplateCaptureDialog.validate_rectangle(rectangle, search, self._selected_operator())
            destination = self._editor.add_template_image(
                self._ordinal, image, rectangle, expected_identifier=self._spec.identifier)
        except (OSError, ValueError, ET.ParseError) as exc:
            self._report_error(exc)
            return False
        self._refresh_templates()
        for row in range(self._templates.count()):
            item = self._templates.item(row)
            if Path(item.data(Qt.ItemDataRole.UserRole)) == destination:
                self._templates.setCurrentRow(row)
                break
        self._error.clear()
        self._template_status.setText(
            "模板已保存" + ("；窗口参数尚未保存。" if self.is_dirty() else ""))
        self._template_status.show()
        self._template_status.setToolTip(str(destination))
        self.program_changed.emit(self._editor.program)
        return True

    def _remove_template(self):
        try:
            self._require_writable()
            item = self._templates.currentItem()
            if item is None:
                return
            self._editor.remove_template(
                self._ordinal, Path(item.data(Qt.ItemDataRole.UserRole)),
                expected_identifier=self._spec.identifier)
        except (OSError, ValueError, ET.ParseError) as exc:
            self._report_error(exc)
            return
        self._refresh_templates()
        self._error.clear()
        self.program_changed.emit(self._editor.program)
