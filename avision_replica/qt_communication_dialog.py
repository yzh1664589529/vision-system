"""Chinese communication editor; changes are drafts until guarded atomic save."""

import copy
import json

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QPlainTextEdit, QPushButton,
    QScrollArea, QSpinBox, QSplitter, QStyle, QTabWidget, QToolButton,
    QVBoxLayout, QWidget,
)

from production_io import (
    CommunicationError, default_config, parse_json, route_defaults, trigger_defaults,
    validate_config,
)


PROTOCOL_LABELS = (
    ("TCP 行协议", "tcp"), ("UDP 行协议", "udp"), ("串口行协议", "serial"),
    ("HTTP JSON 过站", "http"), ("Modbus TCP 邮箱", "modbus_tcp"),
    ("Modbus RTU 线圈", "modbus_rtu"), ("原生 MES 文件", "native_file"),
    ("原生 MES UDP", "native_udp"),
)


class CommunicationDialog(QDialog):
    saved = Signal(object)

    def __init__(self, store, *, access=None, is_idle=None, parent=None):
        super().__init__(parent)
        self.store, self.access = store, access
        self.is_idle = is_idle or (lambda: True)
        self._generation = access.generation if access is not None else None
        self._revoked = self._closed = self._loading = False
        self._selected = -1
        self._previous_tab = 0
        self._load_error = ""
        try:
            self._draft = store.load()
        except Exception as exc:
            self._draft = default_config()
            self._load_error = str(exc)
        self.setWindowTitle("生产通信设置")
        self.setModal(True)
        self.resize(940, 700)
        self.setMinimumSize(760, 540)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        self.enabled_check = QCheckBox("启用生产通信")
        self.enabled_check.setObjectName("communications_enabled")
        layout.addWidget(self.enabled_check)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("communications_tabs")
        layout.addWidget(self.tabs, 1)
        settings = QWidget()
        settings_layout = QVBoxLayout(settings)
        globals_layout = QHBoxLayout()
        self.max_attempts = self._spin(1, 10)
        self.retry_delay = QDoubleSpinBox()
        self.retry_delay.setRange(0, 3600)
        self.retry_delay.setSuffix(" 秒")
        self.outbox_limit = self._spin(1, 100000)
        for label, field in (("最多尝试", self.max_attempts), ("重试间隔", self.retry_delay),
                             ("待发箱上限", self.outbox_limit)):
            globals_layout.addWidget(QLabel(label))
            globals_layout.addWidget(field)
        globals_layout.addStretch()
        settings_layout.addLayout(globals_layout)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        settings_layout.addWidget(splitter, 1)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        target_header = QHBoxLayout()
        target_header.addWidget(QLabel("通信目标"), 1)
        self.add_button = self._tool("新增通信目标", QStyle.StandardPixmap.SP_FileIcon, self.add_route)
        self.remove_button = self._tool("删除通信目标", QStyle.StandardPixmap.SP_TrashIcon,
                                        self.remove_route)
        target_header.addWidget(self.add_button)
        target_header.addWidget(self.remove_button)
        left_layout.addLayout(target_header)
        self.routes_list = QListWidget()
        self.routes_list.setObjectName("communications_routes")
        left_layout.addWidget(self.routes_list)
        splitter.addWidget(left)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.route_panel = QWidget()
        self.form = QFormLayout(self.route_panel)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(96)
        self.name_edit.setObjectName("route_name")
        self.route_enabled = QCheckBox("启用此目标")
        self.protocol_combo = QComboBox()
        for label, protocol in PROTOCOL_LABELS:
            self.protocol_combo.addItem(label, protocol)
        self.form.addRow("目标名称", self.name_edit)
        self.form.addRow("目标状态", self.route_enabled)
        self.form.addRow("通信协议", self.protocol_combo)
        self.fields = {}
        specifications = (
            ("host", "目标 IP 地址", "text"),
            ("port", "目标端口", (0, 65535)),
            ("serial_port", "串口名称", "text"),
            ("baudrate", "波特率", (300, 4000000)),
            ("bytesize", "数据位", (7, 8)),
            ("parity", "校验方式", (("无校验", "N"), ("偶校验", "E"), ("奇校验", "O"))),
            ("stopbits", "停止位", (1, 2)),
            ("url", "过站地址", "text"),
            ("token_env", "令牌环境变量名", "text"),
            ("line_ending", "报文结束符", (("换行", "LF"), ("回车换行", "CRLF"))),
            ("device_id", "设备站号", (0, 247)),
            ("data_address", "数据区起始地址", (-1, 65535)),
            ("ack_address", "回执区起始地址", (-1, 65535)),
            ("ok_coil", "合格线圈地址", (-1, 65535)),
            ("ng_coil", "不合格线圈地址", (-1, 65535)),
            ("pulse_ms", "输出脉冲（毫秒）", (0, 5000)),
            ("timeout_s", "总超时（秒）", "seconds"),
            ("max_bytes", "报文上限（字节）", (128, 65507)),
        )
        for key, label, kind in specifications:
            if kind == "text":
                control = QLineEdit()
                control.setMaxLength(2048 if key == "url" else 256)
            elif kind == "seconds":
                control = QDoubleSpinBox()
                control.setRange(0.05, 30)
                control.setDecimals(2)
            elif isinstance(kind[0], tuple):
                control = QComboBox()
                for text, value in kind:
                    control.addItem(text, value)
            else:
                control = self._spin(*kind)
                if key in ("port", "device_id", "data_address", "ack_address", "ok_coil", "ng_coil"):
                    control.setSpecialValueText("未设置")
                if key == "pulse_ms":
                    control.setSpecialValueText("保持输出")
            control.setObjectName(f"communication_{key}")
            self.fields[key] = control
            self.form.addRow(label, control)
        self.fields["host"].setToolTip("IPv4 或 IPv6 地址")
        self.fields["token_env"].setToolTip("保存环境变量名称；令牌值不写入配置文件")
        self.fields["serial_port"].setToolTip("本机串口名称或已配置的串口桥地址")
        self.receiver_idempotent = QCheckBox("接收端已按运行号去重")
        self.receiver_idempotent.setToolTip("仅在接收端已确认支持运行号去重时允许重试")
        self.form.addRow("可靠重试", self.receiver_idempotent)
        self.confirmation_label = QLabel()
        self.confirmation_label.setWordWrap(True)
        self.form.addRow("确认类型", self.confirmation_label)
        scroll.setWidget(self.route_panel)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([230, 620])
        self.tabs.addTab(settings, "通信目标")
        self.json_edit = QPlainTextEdit()
        self.json_edit.setObjectName("communications_json")
        self.json_edit.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.tabs.addTab(self.json_edit, "配置文本")
        self._build_trigger_tab()
        self.error_label = QLabel()
        self.error_label.setObjectName("communications_error")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #c94b47;")
        layout.addWidget(self.error_label)
        buttons = QDialogButtonBox()
        self.validate_button = buttons.addButton("校验配置", QDialogButtonBox.ButtonRole.ActionRole)
        self.save_button = buttons.addButton("保存", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        self.save_button.setDefault(True)
        self.validate_button.clicked.connect(self.validate_draft)
        buttons.accepted.connect(self.submit)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.routes_list.currentRowChanged.connect(self._select_route)
        self.protocol_combo.currentIndexChanged.connect(self._protocol_changed)
        self.trigger_protocol.currentIndexChanged.connect(self._trigger_protocol_changed)
        self.name_edit.textChanged.connect(self._name_changed)
        self.tabs.currentChanged.connect(self._tab_changed)
        self._load_draft()
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.sync_access)
        self.timer.start()
        if self._load_error:
            self.error_label.setText(self._load_error)
        self.sync_access()

    @staticmethod
    def _spin(low, high):
        spin = QSpinBox()
        spin.setRange(low, high)
        return spin

    def _tool(self, title, icon, callback):
        button = QToolButton()
        button.setIcon(self.style().standardIcon(icon))
        button.setToolTip(title)
        button.setAccessibleName(title)
        button.setFixedSize(30, 28)
        button.clicked.connect(callback)
        return button

    def _build_trigger_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QWidget()
        form = QFormLayout(panel)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.trigger_form = form
        self.trigger_enabled = QCheckBox("启用外部触发")
        self.trigger_name = QLineEdit()
        self.trigger_name.setMaxLength(96)
        self.trigger_protocol = QComboBox()
        for label, value in (("TCP 服务端", "tcp"), ("UDP 接收", "udp"), ("串口接收", "serial"),
                             ("Modbus TCP 轮询", "modbus_tcp"), ("Modbus RTU 轮询", "modbus_rtu")):
            self.trigger_protocol.addItem(label, value)
        form.addRow("触发状态", self.trigger_enabled)
        form.addRow("触发源名称", self.trigger_name)
        form.addRow("触发协议", self.trigger_protocol)
        self.trigger_fields = {}
        specifications = (
            ("host", "监听或设备 IP 地址", "text"),
            ("port", "监听或设备端口", (0, 65535)),
            ("serial_port", "串口名称", "text"),
            ("baudrate", "波特率", (300, 4000000)),
            ("bytesize", "数据位", (7, 8)),
            ("parity", "校验方式", (("无校验", "N"), ("偶校验", "E"), ("奇校验", "O"))),
            ("stopbits", "停止位", (1, 2)),
            ("device_id", "设备站号", (0, 247)),
            ("function", "触发读取", (("离散输入（功能码 02）", "discrete_inputs"),
                                      ("保持寄存器（功能码 03）", "holding_registers"))),
            ("address", "触发地址", (-1, 65535)),
            ("poll_interval_s", "轮询间隔（秒）", ("decimal", 0.02, 60)),
            ("timeout_s", "报文超时（秒）", ("decimal", 0.05, 30)),
            ("response_timeout_s", "结果等待（秒）", ("decimal", 0.1, 3600)),
            ("max_bytes", "报文上限（字节）", (128, 65507)),
        )
        for key, label, kind in specifications:
            if kind == "text":
                field = QLineEdit()
                field.setMaxLength(256)
            elif kind[0] == "decimal":
                field = QDoubleSpinBox()
                field.setRange(kind[1], kind[2])
                field.setDecimals(2)
            elif isinstance(kind[0], tuple):
                field = QComboBox()
                for text, value in kind:
                    field.addItem(text, value)
            else:
                field = self._spin(*kind)
                if key in ("device_id", "address"):
                    field.setSpecialValueText("未设置")
            field.setObjectName("trigger_" + key)
            self.trigger_fields[key] = field
            form.addRow(label, field)
        self.trigger_fields["port"].setToolTip("TCP/UDP 接收端口为 0 时，由系统分配临时端口")
        self.trigger_fields["host"].setToolTip("TCP/UDP 填写本机监听地址；Modbus 填写设备地址")
        scroll.setWidget(panel)
        self.tabs.addTab(scroll, "外部触发")

    def _load_trigger(self):
        previous_loading = self._loading
        self._loading = True
        trigger = self._draft["trigger"]
        self.trigger_enabled.setChecked(trigger["enabled"])
        self.trigger_name.setText(trigger["name"])
        self.trigger_protocol.setCurrentIndex(self.trigger_protocol.findData(trigger["protocol"]))
        for key, field in self.trigger_fields.items():
            self.trigger_form.setRowVisible(field, key in trigger)
            if key not in trigger:
                continue
            value = trigger[key]
            if isinstance(field, QLineEdit):
                field.setText(value)
            elif isinstance(field, QComboBox):
                field.setCurrentIndex(field.findData(value))
            else:
                field.setValue(field.minimum() if value is None else value)
        self._loading = previous_loading

    def _save_trigger_draft(self):
        if self._loading:
            return
        trigger = self._draft["trigger"]
        trigger.update(enabled=self.trigger_enabled.isChecked(), name=self.trigger_name.text())
        for key, field in self.trigger_fields.items():
            if key not in trigger:
                continue
            if isinstance(field, QLineEdit):
                value = field.text()
            elif isinstance(field, QComboBox):
                value = field.currentData()
            else:
                value = field.value()
                if key in ("device_id", "address") and value == field.minimum():
                    value = None
            trigger[key] = value

    def _trigger_protocol_changed(self):
        if self._loading:
            return
        self._save_trigger_draft()
        previous = self._draft["trigger"]
        current = trigger_defaults(self.trigger_protocol.currentData())
        for key in ("name", "enabled", "timeout_s", "max_bytes", "response_timeout_s"):
            current[key] = previous[key]
        self._draft["trigger"] = current
        self._load_trigger()

    def _guard(self):
        if self._closed or self._revoked or self._load_error:
            raise CommunicationError("配置窗口已失效，请重新打开。")
        if self.access is None:
            raise CommunicationError("请先验证管理员密码。")
        self.access.require_admin(self._generation)
        if not self.is_idle():
            raise CommunicationError("请先停止检测、采集和通信任务。")

    def sync_access(self):
        if self._closed or self._revoked:
            return
        if self.access is not None and self.access.generation != self._generation:
            self.revoke_access()
            return
        try:
            self._guard()
            allowed = True
        except Exception:
            allowed = False
        self.tabs.setEnabled(allowed)
        self.enabled_check.setEnabled(allowed and self.tabs.currentIndex() != 1)
        self.save_button.setEnabled(allowed)
        self.validate_button.setEnabled(allowed)
        self.remove_button.setEnabled(allowed and self._selected >= 0)
        self.add_button.setEnabled(allowed and self.routes_list.count() < 16)

    def revoke_access(self):
        self._revoked = True
        self._clear_draft()
        self.save_button.setEnabled(False)
        self.validate_button.setEnabled(False)
        self.tabs.setEnabled(False)
        self.enabled_check.setEnabled(False)
        self.reject()

    def _clear_draft(self):
        self._loading = True
        self._draft = default_config()
        self._selected = -1
        self.name_edit.clear()
        self.json_edit.clear()
        self.routes_list.clear()
        self._load_trigger()
        for field in (*self.fields.values(), *self.trigger_fields.values()):
            if isinstance(field, QLineEdit):
                field.clear()
        self._loading = False

    def _load_draft(self):
        self._loading = True
        self.enabled_check.setChecked(self._draft["enabled"])
        self.max_attempts.setValue(self._draft["max_attempts"])
        self.retry_delay.setValue(self._draft["retry_delay_s"])
        self.outbox_limit.setValue(self._draft["outbox_limit"])
        self.routes_list.clear()
        self.routes_list.addItems([r["name"] for r in self._draft["routes"]])
        self._selected = 0 if self._draft["routes"] else -1
        self.routes_list.setCurrentRow(self._selected)
        self._load_trigger()
        self._loading = False
        self._load_route()

    def _save_route_draft(self):
        if self._selected < 0 or self._loading:
            return
        route = self._draft["routes"][self._selected]
        route.update(name=self.name_edit.text(), enabled=self.route_enabled.isChecked(),
                     receiver_idempotent=self.receiver_idempotent.isChecked())
        for key, field in self.fields.items():
            if key not in route:
                continue
            if isinstance(field, QLineEdit):
                value = field.text()
            elif isinstance(field, QComboBox):
                value = field.currentData()
            else:
                value = field.value()
                if key in ("device_id", "data_address", "ack_address", "ok_coil", "ng_coil"):
                    if value == field.minimum():
                        value = None
            route[key] = value

    def _load_route(self):
        self._loading = True
        has_route = 0 <= self._selected < len(self._draft["routes"])
        self.route_panel.setEnabled(has_route)
        route = self._draft["routes"][self._selected] if has_route else route_defaults()
        self.name_edit.setText(route["name"])
        self.route_enabled.setChecked(route["enabled"])
        self.protocol_combo.setCurrentIndex(self.protocol_combo.findData(route["protocol"]))
        for key, field in self.fields.items():
            self.form.setRowVisible(field, key in route)
            if key not in route:
                continue
            value = route[key]
            if isinstance(field, QLineEdit):
                field.setText(value)
            elif isinstance(field, QComboBox):
                field.setCurrentIndex(field.findData(value))
            else:
                field.setValue(field.minimum() if value is None else value)
        native = route["protocol"] in ("native_file", "native_udp", "modbus_rtu")
        self.receiver_idempotent.setChecked(route["receiver_idempotent"])
        self.receiver_idempotent.setEnabled(not native)
        self.confirmation_label.setText({
            "native_file": "仅本机文件写入",
            "native_udp": "发送完成，MES 未确认",
            "modbus_rtu": "设备线圈响应，无运行号确认",
        }.get(route["protocol"], "本次运行号成功回执"))
        self._loading = False

    def _select_route(self, row):
        if self._loading:
            return
        self._save_route_draft()
        self._selected = row
        self._load_route()
        self.sync_access()

    def _name_changed(self, text):
        if not self._loading and self._selected >= 0:
            self.routes_list.item(self._selected).setText(text or "未命名目标")

    def _protocol_changed(self):
        if self._loading or self._selected < 0:
            return
        self._save_route_draft()
        old = self._draft["routes"][self._selected]
        new = route_defaults(self.protocol_combo.currentData())
        for key in ("name", "enabled", "timeout_s", "max_bytes"):
            new[key] = old[key]
        self._draft["routes"][self._selected] = new
        self._load_route()

    def _collect(self):
        if self.tabs.currentIndex() == 1:
            if len(self.json_edit.toPlainText().encode("utf-8")) > 131072:
                raise CommunicationError("通信配置文本过大。")
            draft = parse_json(self.json_edit.toPlainText())
        else:
            self._save_route_draft()
            self._save_trigger_draft()
            draft = copy.deepcopy(self._draft)
            draft.update(enabled=self.enabled_check.isChecked(), max_attempts=self.max_attempts.value(),
                         retry_delay_s=self.retry_delay.value(), outbox_limit=self.outbox_limit.value())
        return validate_config(draft)

    def _tab_changed(self, index):
        if self._loading:
            return
        try:
            if index == 1:
                self._save_route_draft()
                self._save_trigger_draft()
                draft = copy.deepcopy(self._draft)
                draft.update(enabled=self.enabled_check.isChecked(),
                             max_attempts=self.max_attempts.value(),
                             retry_delay_s=self.retry_delay.value(),
                             outbox_limit=self.outbox_limit.value())
                self.json_edit.setPlainText(json.dumps(draft, ensure_ascii=False, indent=2))
            elif self._previous_tab == 1:
                data = parse_json(self.json_edit.toPlainText())
                self._draft = validate_config(data)
                self._load_draft()
            self._previous_tab = index
            self.error_label.clear()
        except Exception as exc:
            self._loading = True
            self.tabs.setCurrentIndex(1)
            self._loading = False
            self.error_label.setText(str(exc))
        self.sync_access()

    def add_route(self):
        try:
            self._guard()
            if len(self._draft["routes"]) >= 16:
                raise CommunicationError("最多配置 16 个通信目标。")
            self._save_route_draft()
            route = route_defaults()
            names = {r["name"] for r in self._draft["routes"]}
            number = 1
            while f"通信目标{number}" in names:
                number += 1
            route["name"] = f"通信目标{number}"
            self._draft["routes"].append(route)
            self.routes_list.addItem(route["name"])
            self.routes_list.setCurrentRow(len(self._draft["routes"]) - 1)
        except Exception as exc:
            self.error_label.setText(str(exc))

    def remove_route(self):
        try:
            self._guard()
            if self._selected < 0:
                return
            self._save_trigger_draft()
            self._draft.update(enabled=self.enabled_check.isChecked(),
                               max_attempts=self.max_attempts.value(),
                               retry_delay_s=self.retry_delay.value(),
                               outbox_limit=self.outbox_limit.value())
            self._draft["routes"].pop(self._selected)
            self._load_draft()
            self.sync_access()
        except Exception as exc:
            self.error_label.setText(str(exc))

    def validate_draft(self):
        try:
            self._guard()
            self._collect()
            self.error_label.setText("配置校验通过。")
        except Exception as exc:
            self.error_label.setText(str(exc))

    def submit(self):
        try:
            self._guard()
            data = self._collect()
            self.store.save(data, before_commit=self._guard)
        except Exception as exc:
            self.error_label.setText(str(exc))
            self.sync_access()
            return
        self.saved.emit(copy.deepcopy(data))
        self.accept()

    def done(self, result):
        self._closed = True
        if hasattr(self, "timer"):
            self.timer.stop()
        self._clear_draft()
        super().done(result)
