"""Administrator form for acquisition and per-project barcode/script rules."""

import copy
from dataclasses import replace
from pathlib import Path
import uuid

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
    QSpinBox, QTableWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from camera_group import acquisition_settings
from recipe_editor import RecipeEditor
from ui_algorithm_labels import ALGORITHMS
from workflow_config import product_mode, validate_workflow


class WorkflowDialog(QDialog):
    def __init__(self, program, *, access, is_idle, parent=None):
        super().__init__(parent)
        self.access, self.is_idle = access, is_idle
        self.generation = access.generation
        self.editor = RecipeEditor(program.path, before_commit=self._guard)
        if self.editor.program != program:
            raise ValueError("工程已在外部更改，请重新调用")
        self.program = program
        self.workflow = copy.deepcopy(program.extensions.get("workflow", {}))
        self._sources = {}
        self.setWindowTitle("工程流程")
        self.resize(1000, 590)
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        acquisition = QWidget()
        form = QFormLayout(acquisition)
        settings = acquisition_settings(program)
        self.mode = QComboBox()
        for label, value in (("逐路采集", "sequential"), ("并行读取", "concurrent"),
                             ("外部硬件触发", "external_trigger")):
            self.mode.addItem(label, value)
        self.mode.setCurrentIndex(self.mode.findData(settings["mode"]))
        self.product_mode = QComboBox()
        for label, value in (("单产品（全部相机）", "single_product"),
                             ("独立产品（每相机一件）", "per_camera")):
            self.product_mode.addItem(label, value)
        self.product_mode.setCurrentIndex(self.product_mode.findData(product_mode(program)))
        self.timeout = QSpinBox()
        self.timeout.setRange(1, 60000)
        self.timeout.setValue(settings["timeout_ms"])
        self.skew = QDoubleSpinBox()
        self.skew.setRange(0, 60000)
        self.skew.setDecimals(3)
        self.skew.setValue(settings["max_skew_ms"])
        form.addRow("产品模式", self.product_mode)
        form.addRow("取图方式", self.mode)
        form.addRow("每路等待时间（毫秒）", self.timeout)
        form.addRow("同源时钟允许偏差（毫秒）", self.skew)
        tabs.addTab(acquisition, "采集")
        start = QWidget()
        form = QFormLayout(start)
        trigger = self.workflow.get("camera_barcode", {})
        self.camera_barcode_enabled = QCheckBox("摄像头读码后开始检测")
        self.camera_barcode_enabled.setChecked(trigger.get("enabled", False))
        self.camera_barcode_window = self._source_selector(
            trigger.get("window_id", ""), barcode_only=True)
        self.camera_barcode_fields = {}
        form.addRow(self.camera_barcode_enabled)
        form.addRow("读码测试项", self.camera_barcode_window)
        for key, label, minimum, maximum, default, tip in (
                ("interval_ms", "读码间隔（毫秒）", 100, 5000, 300,
                 "相机等待产品时的读码间隔；数值越小，读码越频繁。"),
                ("stable_frames", "连续一致次数", 1, 10, 2,
                 "连续读取相同条码达到此次数后开始检测。"),
                ("clear_frames", "连续无码次数", 1, 10, 2,
                 "同一条码检测后，连续无码达到此次数才允许再次触发。")):
            field = QSpinBox()
            field.setRange(minimum, maximum)
            field.setValue(trigger.get(key, default))
            field.setToolTip(tip)
            self.camera_barcode_fields[key] = field
            form.addRow(label, field)
        self.camera_barcode_enabled.setToolTip(
            "用于单产品模式。启用后由摄像头读码触发，条码栏只显示读数，"
            "不接收扫码回车或外部触发；结果通信仍按原配置执行。")
        self.camera_barcode_enabled.toggled.connect(self._update_trigger_controls)
        self._update_trigger_controls()
        tabs.addTab(start, "启动方式")
        comparisons = QWidget()
        comparison_layout = QVBoxLayout(comparisons)
        tools = QHBoxLayout()
        add_comparison = QPushButton(
            QIcon(str(Path(__file__).parent / "assets" / "toolbar" / "component.png")),
            "添加比对")
        add_comparison.clicked.connect(lambda: self.add_text_comparison())
        tools.addWidget(add_comparison)
        tools.addStretch()
        comparison_layout.addLayout(tools)
        self.comparison_rows = []
        self.comparison_table = QTableWidget(0, 7)
        self.comparison_table.setHorizontalHeaderLabels(
            ["启用", "名称", "位置 A", "位置 B", "忽略空白", "区分大小写", ""])
        self.comparison_table.verticalHeader().hide()
        self.comparison_table.verticalHeader().setDefaultSectionSize(36)
        header = self.comparison_table.horizontalHeader()
        for column, width in ((0, 48), (1, 120), (4, 78), (5, 92), (6, 38)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self.comparison_table.setColumnWidth(column, width)
        for column in (2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        comparison_layout.addWidget(self.comparison_table)
        for rule in self.workflow.get("text_comparisons", []):
            self.add_text_comparison(rule)
        tabs.addTab(comparisons, "字符比对")
        barcode = QWidget()
        form = QFormLayout(barcode)
        rules = self.workflow.get("barcode_rules", {})
        self.rule_fields = {}
        for key, label, default in (("raw_min", "原始码长下限", 0), ("raw_max", "原始码长上限", 4096)):
            field = QSpinBox()
            field.setRange(0, 4096)
            field.setValue(rules.get(key, default))
            self.rule_fields[key] = field
            form.addRow(label, field)
        for key, label in (("prefix", "开头内容"), ("suffix", "结尾内容"), ("similarity_text", "相似度参照文本")):
            field = QLineEdit(rules.get(key, ""))
            field.setMaxLength(2048)
            self.rule_fields[key] = field
            form.addRow(label, field)
        for key, label, default in (("similarity_min", "相似度下限", 0), ("similarity_max", "相似度上限", 1)):
            field = QDoubleSpinBox()
            field.setRange(0, 1)
            field.setDecimals(4)
            field.setValue(rules.get(key, default))
            self.rule_fields[key] = field
            form.addRow(label, field)
        self.reverse = QCheckBox("反向内容判定")
        self.reverse.setChecked(rules.get("reverse_match", False))
        form.addRow(self.reverse)
        tabs.addTab(barcode, "条码")
        scripts = QWidget()
        form = QFormLayout(scripts)
        self.script_fields = {}
        for key, label in (("barcode_filter", "条码过滤脚本"), ("result_script", "检测结束脚本")):
            settings = self.workflow.get(key, {})
            enabled = QCheckBox("启用")
            enabled.setChecked(settings.get("enabled", False))
            row = QHBoxLayout()
            path = QLineEdit(settings.get("path", ""))
            path.setReadOnly(True)
            choose = QPushButton("选择文件")
            choose.clicked.connect(lambda _=False, k=key: self._choose(k))
            row.addWidget(path, 1)
            row.addWidget(choose)
            timeout = QSpinBox()
            timeout.setRange(50, 10000)
            timeout.setValue(settings.get("timeout_ms", 3000))
            self.script_fields[key] = enabled, path, timeout
            form.addRow(label, enabled)
            form.addRow("脚本文件", row)
            form.addRow("执行时限（毫秒）", timeout)
        tabs.addTab(scripts, "脚本")
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("保存")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        if not self.editor.is_working_copy:
            raise ValueError("工程流程只能在工作副本中修改")
        self._guard()

    def _source_selector(self, selected="", *, barcode_only=False):
        combo = QComboBox()
        combo.setMinimumWidth(180)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(15)
        combo.addItem("请选择测试项", "")
        operators = {"BARCODE", "QR_CODE", "DATAMATRIX"}
        if not barcode_only:
            operators.add("AIOCR_EX")
        for window in self.program.windows:
            operator = window.match_operator.upper()
            operator = {"QRCODE": "QR_CODE", "QR": "QR_CODE", "DATA_MATRIX": "DATAMATRIX",
                        "AIOCR": "AIOCR_EX", "OCR": "AIOCR_EX"}.get(operator, operator)
            if (not window.enabled or window.draft or not window.identifier
                    or operator not in operators):
                continue
            label = (f"相机 {window.camera} / 步骤 {window.inspection} / "
                     f"测试项 {window.index} / {ALGORITHMS.get(operator, operator)}")
            combo.addItem(label, window.identifier)
        index = combo.findData(selected)
        if index < 0:
            combo.addItem(f"测试项已失效：{selected}", selected)
            index = combo.count() - 1
        combo.setCurrentIndex(index)
        combo.setToolTip(combo.currentText())
        combo.currentTextChanged.connect(combo.setToolTip)
        return combo

    def _update_trigger_controls(self):
        enabled = self.camera_barcode_enabled.isChecked()
        self.camera_barcode_window.setEnabled(enabled)
        for field in self.camera_barcode_fields.values():
            field.setEnabled(enabled)

    def add_text_comparison(self, rule=None):
        rule = rule or {}
        name = rule.get("name", f"比对 {len(self.comparison_rows) + 1}")
        row = {
            "enabled": QCheckBox(),
            "name": QLineEdit(),
            "left_id": self._source_selector(rule.get("left_id", "")),
            "right_id": self._source_selector(rule.get("right_id", "")),
            "ignore_spaces": QCheckBox(),
            "case_sensitive": QCheckBox(),
        }
        row["name"].setMaxLength(max(128, len(name)))
        row["name"].setText(name)
        for key, default in (("enabled", True), ("ignore_spaces", False), ("case_sensitive", True)):
            row[key].setChecked(rule.get(key, default))
        row["ignore_spaces"].setToolTip("比较前去除空格、换行等空白字符。")
        row["case_sensitive"].setToolTip("勾选时，英文字母大小写不同判为不一致。")
        position = self.comparison_table.rowCount()
        self.comparison_table.insertRow(position)
        for column, key in enumerate(
                ("enabled", "name", "left_id", "right_id", "ignore_spaces", "case_sensitive")):
            self.comparison_table.setCellWidget(position, column, row[key])
        remove = QToolButton()
        remove.setIcon(QIcon(str(Path(__file__).parent / "assets" / "toolbar" / "delete.png")))
        remove.setToolTip("删除这条比对")
        remove.clicked.connect(lambda: self.remove_text_comparison(row))
        self.comparison_table.setCellWidget(position, 6, remove)
        self.comparison_rows.append(row)
        return row

    def remove_text_comparison(self, row):
        if row in self.comparison_rows:
            position = self.comparison_rows.index(row)
            self.comparison_rows.pop(position)
            self.comparison_table.removeRow(position)

    def _guard(self):
        self.access.require_admin(self.generation)
        if not self.is_idle():
            raise ValueError("请停止检测后修改工程流程")

    def _choose(self, key):
        try:
            self._guard()
            name, _ = QFileDialog.getOpenFileName(self, "选择 Lua 脚本", str(self.program.path.parent), "Lua (*.lua)")
            if name:
                self._guard()
                source = Path(name)
                if source.stat().st_size > 65536:
                    raise ValueError("脚本文件超过64KB")
                source.read_bytes().decode("utf-8-sig")
                self._sources[key] = source
                self.script_fields[key][1].setText(str(source))
        except (ValueError, OSError, UnicodeError) as exc:
            self.error.setText(str(exc))

    def _save(self):
        created = []
        try:
            self._guard()
            workflow = copy.deepcopy(self.workflow)
            workflow["products"] = {"mode": self.product_mode.currentData()}
            workflow["acquisition"] = {
                "mode": self.mode.currentData(), "timeout_ms": self.timeout.value(),
                "max_skew_ms": self.skew.value()}
            workflow["barcode_rules"] = {
                key: field.text() if isinstance(field, QLineEdit) else field.value()
                for key, field in self.rule_fields.items()}
            workflow["barcode_rules"]["reverse_match"] = self.reverse.isChecked()
            workflow["camera_barcode"] = {
                "enabled": self.camera_barcode_enabled.isChecked(),
                "window_id": self.camera_barcode_window.currentData(),
                **{key: field.value() for key, field in self.camera_barcode_fields.items()}}
            workflow["text_comparisons"] = [
                {"name": row["name"].text(), "enabled": row["enabled"].isChecked(),
                 "left_id": row["left_id"].currentData(), "right_id": row["right_id"].currentData(),
                 "ignore_spaces": row["ignore_spaces"].isChecked(),
                 "case_sensitive": row["case_sensitive"].isChecked()}
                for row in self.comparison_rows]
            for key, (enabled, path, timeout) in self.script_fields.items():
                relative = path.text()
                if key in self._sources:
                    payload = self._sources[key].read_bytes()
                    if len(payload) > 65536:
                        raise ValueError("脚本文件超过64KB")
                    payload.decode("utf-8-sig")
                    folder = self.program.path.parent / "scripts"
                    folder.mkdir(exist_ok=True)
                    if folder.is_symlink() or folder.resolve().parent != self.program.path.parent.resolve():
                        raise ValueError("工程脚本目录无效")
                    destination = folder / f"{key}-{uuid.uuid4().hex}.lua"
                    self._guard()
                    with destination.open("xb") as stream:
                        stream.write(payload)
                    created.append(destination)
                    relative = destination.relative_to(self.program.path.parent).as_posix()
                workflow[key] = {"enabled": enabled.isChecked(), "path": relative,
                                 "timeout_ms": timeout.value()}
            workflow = validate_workflow(workflow)
            config = {**self.program.extensions, "version": 1, "workflow": workflow}
            proposed = replace(self.program, extensions=config)
            from camera_barcode_trigger import validate_camera_barcode_program
            from text_comparison import validate_text_comparison_program
            validate_camera_barcode_program(proposed)
            validate_text_comparison_program(proposed)
            self.program = self.editor.update_program_extensions(config)
            created.clear()
            self.accept()
        except (ValueError, OSError, UnicodeError) as exc:
            self.error.setText(str(exc))
        finally:
            for path in created:
                path.unlink(missing_ok=True)
