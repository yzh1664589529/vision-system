"""Small native picker for common test-item configurations."""

from PySide6.QtCore import Qt, QSize
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QPushButton, QSpinBox, QStyle, QVBoxLayout, QWidget,
)

from item_presets import ITEM_PRESETS, item_preset, preset_configuration


class NewTestItemDialog(QDialog):
    def __init__(self, parent=None, *, camera=1, applying=False):
        super().__init__(parent)
        self.setObjectName("new_test_item_dialog")
        self.setWindowTitle("套用测试项模板" if applying else "新增测试项")
        self.resize(700, 450)
        self.selection = None
        layout = QVBoxLayout(self)
        content = QHBoxLayout()
        layout.addLayout(content, 1)
        self.presets = QListWidget()
        self.presets.setObjectName("item_presets")
        self.presets.setAccessibleName("常用测试项模板")
        self.presets.setMinimumWidth(240)
        for preset in ITEM_PRESETS:
            item = QListWidgetItem(preset.label)
            item.setData(Qt.ItemDataRole.UserRole, preset.key)
            item.setSizeHint(QSize(240, 40))
            self.presets.addItem(item)
        content.addWidget(self.presets)
        panel = QWidget()
        self.form = QFormLayout(panel)
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        content.addWidget(panel, 1)
        self.camera = QComboBox()
        self.camera.setObjectName("preset_camera")
        for channel in range(1, 9):
            self.camera.addItem(f"相机{channel}", channel)
        self.camera.setCurrentIndex(self.camera.findData(camera))
        self.camera.setEnabled(not applying)
        self.form.addRow("所属相机", self.camera)
        self.mode = QComboBox()
        for title, value in (("内容完全一致", "exact"), ("包含指定内容", "contains"),
                             ("仅检查能否读出", "readable")):
            self.mode.addItem(title, value)
        self.form.addRow("判定方式", self.mode)
        self.text = QLineEdit()
        self.text.setObjectName("preset_expected_text")
        self.text.setMaxLength(65536)
        self.form.addRow("核对内容", self.text)
        self.case_sensitive = QCheckBox("区分大小写")
        self.case_sensitive.setChecked(True)
        self.form.addRow(self.case_sensitive)
        self.remove_spaces = QCheckBox("忽略空白字符")
        self.form.addRow(self.remove_spaces)
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(0, 1)
        self.confidence.setSingleStep(0.05)
        self.confidence.setValue(0.8)
        self.confidence.setToolTip("低于此置信度的识别结果不作为合格文字；范围 0 至 1。")
        self.form.addRow("最低识别置信度", self.confidence)
        self.timeout = QSpinBox()
        self.timeout.setRange(1, 60)
        self.timeout.setValue(30)
        self.timeout.setSuffix(" 秒")
        self.timeout.setToolTip("包含首次模型加载时间；超时为未完成判定，不能作为合格放行。")
        self.form.addRow("识别时限", self.timeout)
        self.lower, self.upper, self.score = QLineEdit(), QLineEdit(), QLineEdit()
        self.lower.setPlaceholderText("0 至 255")
        self.upper.setPlaceholderText("0 至 255")
        self.score.setPlaceholderText("0 至 100")
        self.form.addRow("灰度下限", self.lower)
        self.form.addRow("灰度上限", self.upper)
        self.form.addRow("最低匹配分数", self.score)
        self.score.setToolTip("实际匹配分数需在本值至 100 之间；还须为该项保存对比模板图。")
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #efb17d;")
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        self.create_button = QPushButton("套用配置" if applying else "添加并配置")
        self.create_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogNewFolder))
        self.create_button.setDefault(True)
        buttons.addButton(self.create_button, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.presets.currentRowChanged.connect(self._update_fields)
        self.mode.currentIndexChanged.connect(self._update_fields)
        self.presets.setCurrentRow(0)

    @property
    def preset_id(self):
        return self.presets.currentItem().data(Qt.ItemDataRole.UserRole)

    def _update_fields(self, *_):
        preset = item_preset(self.preset_id)
        self.form.setRowVisible(self.mode, preset.kind == "barcode")
        self.form.setRowVisible(
            self.text, preset.kind == "ocr" or
            (preset.kind == "barcode" and self.mode.currentData() != "readable"))
        for control in (self.case_sensitive, self.remove_spaces, self.confidence, self.timeout):
            self.form.setRowVisible(control, preset.kind == "ocr")
        for control in (self.lower, self.upper):
            self.form.setRowVisible(control, preset.kind == "gray")
        self.form.setRowVisible(self.score, preset.kind == "template")
        self.error.clear()

    def accept(self):
        preset = item_preset(self.preset_id)
        values = {}
        try:
            if preset.kind == "ocr":
                values = {"text": self.text.text(), "case_sensitive": self.case_sensitive.isChecked(),
                          "remove_spaces": self.remove_spaces.isChecked(),
                          "min_confidence": self.confidence.value(),
                          "timeout_ms": self.timeout.value() * 1000}
            elif preset.kind == "barcode":
                values = {"mode": self.mode.currentData()}
                if values["mode"] != "readable":
                    values["text"] = self.text.text()
            elif preset.kind in {"gray", "template"}:
                controls = (("lower", self.lower), ("upper", self.upper)) if preset.kind == "gray" else (
                    ("score", self.score),)
                for key, field in controls:
                    try:
                        values[key] = float(field.text())
                    except ValueError:
                        raise ValueError("请填写有效的判定数值。") from None
            preset_configuration(preset.key, values)
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.selection = {"camera": self.camera.currentData(), "preset": preset.key,
                          "preset_values": values}
        super().accept()

    @staticmethod
    def get_selection(parent=None, *, camera=1, applying=False):
        dialog = NewTestItemDialog(parent, camera=camera, applying=applying)
        try:
            return dialog.selection if dialog.exec() == QDialog.DialogCode.Accepted else None
        finally:
            dialog.deleteLater()
