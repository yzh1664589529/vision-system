"""Camera controls backed exclusively by session snapshots and request signals."""

import copy
import math
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDoubleSpinBox, QFormLayout,
    QHBoxLayout, QHeaderView, QLabel, QSizePolicy, QSpinBox, QSplitter,
    QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)


class CameraDialog(QDialog):
    """Emit work requests; the owner runs SDK calls and then calls refresh().

    request(command, payload): every payload has channels and channel.
    apply also has expected_identifier and parameters (edited fields only).
    capture/live request preview=True. Stop is always available.
    Closing only hides this cached dialog; the owner keeps acquisition running.
    Stop and disconnect are explicit requests, never window-close side effects.
    """

    request = Signal(str, object)
    gain_changed = Signal(float)
    admin_login_requested = Signal()

    def __init__(self, session, parent=None, *, access=None):
        super().__init__(parent)
        self.session = session
        self.access = access
        self._access_generation = access.generation if access is not None else None
        self._busy = False
        self._refreshing = False
        self._selected = 1
        self._scan_status = ""
        self._editor_token = None
        self._editor_snapshot = None
        self._baseline = {}
        self._available = {}
        self._preview_pixels = None
        self._live_preview = False
        self.preview_image = QImage()
        self.binding_boxes = {}
        self.buttons = {}
        self.setWindowTitle("相机设置")
        self.resize(960, 620)
        self.setMinimumSize(720, 530)
        self.setModal(False)
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("相机数量"))
        self.count_spin = QSpinBox()
        self.count_spin.setObjectName("camera_count")
        self.count_spin.setRange(1, 8)
        toolbar.addWidget(self.count_spin)
        toolbar.addStretch()
        for command, title, icon in (
            ("scan", "搜索相机", "refresh"), ("connect", "连接相机", "open-camera"),
            ("disconnect", "断开相机", "close-camera"), ("save", "保存设置", "save"),
        ):
            toolbar.addWidget(self._button(command, title, icon, show_text=True))
        toolbar.addWidget(self._button("admin_login", "管理员登录", "modify", show_text=True))
        layout.addLayout(toolbar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.table = QTableWidget(0, 3)
        self.table.setObjectName("camera_channels")
        self.table.setStyleSheet(
            "QTableWidget#camera_channels { selection-background-color: #365b67;"
            " selection-color: #ffffff; }"
            "QTableWidget#camera_channels::item:selected { color: #ffffff; }")
        self.table.setHorizontalHeaderLabels(["通道", "相机", "状态"])
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumWidth(320)
        splitter.addWidget(self.table)

        right = QWidget()
        panel = QVBoxLayout(right)
        panel.setContentsMargins(8, 0, 0, 0)
        self.identity_label = QLabel()
        self.identity_label.setObjectName("camera_identity")
        self.identity_label.setWordWrap(True)
        panel.addWidget(self.identity_label)
        self.preview_label = QLabel("无图像")
        self.preview_label.setObjectName("camera_preview")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(280, 180)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.preview_label.setStyleSheet("background: #202322; color: #d9dede;")
        self.preview_label.installEventFilter(self)
        panel.addWidget(self.preview_label, 1)
        self.brightness_label = QLabel()
        self.brightness_label.setObjectName("camera_brightness")
        panel.addWidget(self.brightness_label)
        image_actions = QHBoxLayout()
        for command, title, icon in (
            ("capture", "获取图像", "manual"), ("live", "连续预览", "start"),
            ("stop", "停止", "stop"),
        ):
            image_actions.addWidget(self._button(command, title, icon))
        image_actions.addStretch()
        image_actions.addWidget(QLabel("显示增益"))
        self.display_gain_combo = QComboBox()
        self.display_gain_combo.setObjectName("display_gain")
        for gain in (1, 2, 4, 8):
            self.display_gain_combo.addItem(f"{gain} x", float(gain))
        image_actions.addWidget(self.display_gain_combo)
        panel.addLayout(image_actions)

        form = QFormLayout()
        self.exposure_spin = QDoubleSpinBox()
        self.exposure_spin.setObjectName("exposure_us")
        self.exposure_spin.setDecimals(3)
        self.exposure_spin.setSuffix(" us")
        self.gain_spin = QDoubleSpinBox()
        self.gain_spin.setObjectName("camera_gain")
        self.gain_spin.setDecimals(3)
        self.trigger_combo = QComboBox()
        self.trigger_combo.setObjectName("trigger_mode")
        self.trigger_combo.addItem("连续采集", "continuous")
        self.trigger_combo.addItem("软件触发", "software")
        self.trigger_combo.addItem("外部触发", "external")
        form.addRow("曝光", self.exposure_spin)
        form.addRow("相机增益", self.gain_spin)
        form.addRow("触发模式", self.trigger_combo)
        panel.addLayout(form)
        parameter_actions = QHBoxLayout()
        parameter_actions.addStretch()
        parameter_actions.addWidget(self._button("read", "读取参数", "refresh"))
        parameter_actions.addWidget(self._button("apply", "应用参数", "modify"))
        panel.addLayout(parameter_actions)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)
        self.status_label = QLabel()
        self.status_label.setObjectName("camera_status")
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumHeight(38)
        layout.addWidget(self.status_label)
        self.count_spin.valueChanged.connect(self._count_changed)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.exposure_spin.valueChanged.connect(self._edited)
        self.gain_spin.valueChanged.connect(self._edited)
        self.trigger_combo.currentIndexChanged.connect(self._edited)
        self.display_gain_combo.currentIndexChanged.connect(self._display_gain_changed)
        self.refresh()

    def _button(self, command, title, icon, *, show_text=False):
        button = QToolButton()
        button.setObjectName(f"camera_{command}")
        button.setIcon(QIcon(str(Path(__file__).parent / "assets" / "toolbar" / f"{icon}.png")))
        button.setToolTip(title)
        button.setAccessibleName(title)
        if show_text:
            button.setText(title)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setMinimumSize(button.sizeHint())
            button.setFixedHeight(32)
        else:
            button.setFixedSize(34, 32)
        button.clicked.connect(lambda checked=False, name=command: self._command(name))
        self.buttons[command] = button
        return button

    @property
    def selected_channel(self):
        return self._selected

    def _can_edit(self):
        return (self.access is not None and self.access.is_admin
                and self.access.generation == self._access_generation)

    def sync_access(self):
        generation = self.access.generation if self.access is not None else None
        if not self._can_edit() or generation != self._access_generation:
            self._editor_token = None
        self._access_generation = generation
        self._refresh_selected()

    def _command(self, command):
        if self._refreshing or (self._busy and command != "stop"):
            return
        if command == "admin_login":
            self.admin_login_requested.emit()
            return
        if command == "scan":
            self.set_scan_status("正在搜索可用相机…")
        if command in {"save", "apply"} and not self._can_edit():
            self.sync_access()
            self.status_label.setText("当前为操作员，请先切换到管理员。")
            return
        if command == "save":
            try:
                self.session.save()
                self.status_label.setText(
                    "相机绑定、已应用参数和打开状态已保存" if self.session.settings_path else "相机设置未设置保存路径")
            except (OSError, ValueError) as exc:
                self.status_label.setText(str(exc))
            return
        channel = self._selected
        payload = {"channels": list(range(1, self.count_spin.value() + 1)), "channel": channel}
        if command == "connect":
            payload["channels"] = sorted(self.session.bindings)
            if not payload["channels"]:
                self.status_label.setText("请先搜索相机并绑定设备。")
                return
        if command in ("read", "apply"):
            payload["channels"] = [channel]
        if command == "apply":
            changes = self._changes()
            if not changes or not self.buttons["apply"].isEnabled():
                return
            payload.update(expected_identifier=self._baseline.get("identifier"), parameters=changes)
        if command in ("capture", "live"):
            payload["preview"] = True
        self.request.emit(command, payload)

    def _count_changed(self, value):
        if self._refreshing:
            return
        if self._busy or not self._can_edit():
            self.count_spin.blockSignals(True)
            self.count_spin.setValue(self.session.count)
            self.count_spin.blockSignals(False)
            return
        error = None
        try:
            self.session.set_count(value)
        except (OSError, ValueError) as exc:
            error = str(exc)
        self.refresh()
        if error:
            self.status_label.setText(error)
        elif self.session.settings_path:
            self.status_label.setText("相机数量已保存")

    def _binding_changed(self, channel, combo):
        if self._refreshing:
            return
        if self._busy or not self._can_edit():
            combo.blockSignals(True)
            combo.setCurrentIndex(combo.findData(self.session.bindings.get(channel, "")))
            combo.blockSignals(False)
            return
        error = None
        try:
            self.session.bind(channel, combo.currentData() or "")
        except (OSError, ValueError) as exc:
            error = str(exc)
        self._selected = channel
        self.refresh()
        if error:
            self.status_label.setText(error)
        elif self.session.settings_path:
            self.status_label.setText("相机绑定已保存")

    def _selection_changed(self):
        if self._refreshing or self._busy:
            return
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self._selected = rows[0].row() + 1
            self._refresh_selected()

    def _connection_state(self, channel):
        manager = self.session.managers.get(channel)
        if manager is not None and manager.cleanup_pending:
            return "清理待重试"
        return "已连接" if manager is not None and manager.connected else "未连接"

    def refresh(self):
        """Read cached data only, after the caller's serialized job completes."""
        self._refreshing = True
        try:
            self._selected = max(1, min(self._selected, self.session.count))
            self.count_spin.setValue(self.session.count)
            # setCellWidget defers destruction; retired widgets can still paint
            # at (0, 0) when the dialog is first shown before deletion runs.
            for combo in self.binding_boxes.values():
                combo.hide()
            self.table.setRowCount(self.session.count)
            self.binding_boxes = {}
            for channel in range(1, self.session.count + 1):
                row = channel - 1
                self.table.setItem(row, 0, QTableWidgetItem(str(channel)))
                combo = QComboBox()
                combo.setObjectName(f"camera_binding_{channel}")
                combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                combo.setMinimumContentsLength(12)
                combo.addItem("未绑定", "")
                for identifier, device in self.session.devices.items():
                    name = " | ".join(value for value in (device.model, device.serial, device.ip) if value)
                    combo.addItem(name or device.label or identifier, identifier)
                identifier = self.session.bindings.get(channel, "")
                if combo.findData(identifier) < 0:
                    combo.addItem(f"{identifier} (未发现)", identifier)
                combo.setCurrentIndex(combo.findData(identifier))
                combo.setToolTip(combo.currentText())
                combo.currentIndexChanged.connect(
                    lambda index, ch=channel, box=combo: self._binding_changed(ch, box))
                manager = self.session.managers.get(channel)
                combo.setEnabled(not (manager and (manager.connected or manager.cleanup_pending)))
                self.binding_boxes[channel] = combo
                self.table.setCellWidget(row, 1, combo)
                self.table.setItem(row, 2, QTableWidgetItem(self._connection_state(channel)))
                self.table.setRowHeight(row, 38)
            self.table.selectRow(self._selected - 1)
        finally:
            self._refreshing = False
        self._refresh_selected()

    @staticmethod
    def _finite(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    def _set_numeric(self, key, widget, low_key, high_key):
        value = self._baseline.get(key)
        available = self._finite(value) and key not in self._baseline.get("errors", {})
        self._available[key] = available
        low, high = self._baseline.get(low_key), self._baseline.get(high_key)
        low = low if self._finite(low) else min(0.0, value) if available else 0.0
        high = high if self._finite(high) else max(1e9, value) if available else 1e9
        widget.setRange(min(low, high), max(low, high))
        widget.setSpecialValueText("" if available else "--")
        widget.setValue(value if available else widget.minimum())
        widget.setToolTip(self._baseline.get("errors", {}).get(key, ""))

    def _refresh_selected(self):
        channel = self._selected
        snapshot = self.session.parameter_snapshots.get(channel)
        token = (channel, id(snapshot))
        if token != self._editor_token:
            self._editor_token = token
            self._editor_snapshot = snapshot
            self._refreshing = True
            try:
                self._baseline = copy.deepcopy(snapshot or {})
                self._set_numeric("exposure_us", self.exposure_spin, "exposure_min_us", "exposure_max_us")
                self._set_numeric("gain", self.gain_spin, "gain_min", "gain_max")
                index = self.trigger_combo.findData(self._baseline.get("trigger_mode"))
                self.trigger_combo.setCurrentIndex(index)
                self._available["trigger_mode"] = index >= 0 and "trigger_mode" not in self._baseline.get("errors", {})
            finally:
                self._refreshing = False
        identifier = self.session.bindings.get(channel, "")
        device = self.session.devices.get(identifier)
        serial = self._baseline.get("serial") or (device.serial if device else "")
        self.identity_label.setText(f"相机 {channel}  |  {serial or identifier or '未绑定'}")
        manager = self.session.managers.get(channel)
        self._selected_connected = bool(manager and manager.connected
                                        and manager.device and manager.device.identifier == identifier)
        messages = [f"相机 {channel}: {self._connection_state(channel)}"]
        error = self.session.errors.get(channel)
        if error:
            messages.append(error)
        if self._scan_status:
            messages.append(self._scan_status)
        elif not self.session.devices:
            messages.append("尚未发现可绑定相机，请点击“搜索相机”。")
        elif not identifier:
            messages.append(f"已发现 {len(self.session.devices)} 台相机，请选择设备。")
        if not self._can_edit():
            messages.append("当前为操作员，绑定与参数修改仅管理员可操作；请点击本窗口“管理员登录”。")
        if self._baseline.get("readback_error"):
            messages.append(self._baseline["readback_error"])
        if self._baseline.get("parameters_saved"):
            messages.append("相机参数已保存")
        messages.extend(f"{key}: {value}" for key, value in self._baseline.get("errors", {}).items())
        self.status_label.setText("\n".join(messages))
        self.refresh_preview()
        self._update_controls()

    def set_scan_status(self, message=""):
        self._scan_status = message
        self._refresh_selected()

    def refresh_preview(self):
        """On the GUI thread, show the selected cached frame without UI resets.

        Use for live frames; refresh() still handles bindings and parameters.
        Hidden dialogs defer pixel work until showEvent reads the latest frame.
        """
        if not self.isVisible():
            return
        frame = self.session.frames.get(self._selected)
        self._live_preview = bool(frame and frame.metadata.get("preview")
                                  and self.session.live_active)
        self._preview_pixels = (
            None if frame is None else frame.image
            if self._live_preview and not frame.image.flags.writeable else frame.image.copy())
        if self._preview_pixels is None or not self._preview_pixels.size:
            self.brightness_label.setText("亮度 --  |  尺寸 --")
        else:
            pixels = self._preview_pixels
            measured = pixels[::8, ::8] if self._live_preview else pixels
            if pixels.ndim == 3 and pixels.shape[2] >= 3:
                # Linearity preserves full-frame BGR luminance without float images.
                brightness = (float(np.mean(measured[..., 0])) * .114
                              + float(np.mean(measured[..., 1])) * .587
                              + float(np.mean(measured[..., 2])) * .299)
            else:
                brightness = float(np.mean(measured))
            self.brightness_label.setText(
                f"亮度{'约' if self._live_preview else ''} {brightness:.1f} / 255  |  {pixels.shape[1]} x {pixels.shape[0]}")
        self._render_preview()

    def _changes(self):
        values = {
            "exposure_us": self.exposure_spin.value(), "gain": self.gain_spin.value(),
            "trigger_mode": self.trigger_combo.currentData(),
        }
        result = {}
        for key, value in values.items():
            if not self._available.get(key):
                continue
            previous = self._baseline.get(key)
            equal = (math.isclose(value, previous, rel_tol=0, abs_tol=0.00051)
                     if self._finite(value) and self._finite(previous) else value == previous)
            if not equal:
                result[key] = value
        return result

    def _edited(self, value=None):
        if not self._refreshing:
            self._update_controls()

    def _update_controls(self):
        idle = not self._busy
        editable = idle and self._can_edit()
        self.count_spin.setEnabled(editable)
        self.table.setEnabled(idle)
        for channel, combo in self.binding_boxes.items():
            manager = self.session.managers.get(channel)
            combo.setEnabled(editable and not (manager and (manager.connected or manager.cleanup_pending)))
            if not self._can_edit():
                combo.setToolTip("相机绑定仅管理员可修改，请先点击本窗口“管理员登录”。")
            elif manager and (manager.connected or manager.cleanup_pending):
                combo.setToolTip("请先断开此通道的相机，再修改绑定。")
            else:
                combo.setToolTip(combo.currentText() or "选择已搜索到的相机")
        for command, button in self.buttons.items():
            button.setEnabled(idle or command == "stop")
        self.buttons["admin_login"].setVisible(self.access is not None and not self._can_edit())
        self.buttons["save"].setEnabled(editable)
        connected = getattr(self, "_selected_connected", False)
        self.buttons["read"].setEnabled(idle and connected)
        identity_matches = (self._baseline.get("identifier") == self.session.bindings.get(self._selected)
                            and not self._baseline.get("readback_error"))
        self.buttons["apply"].setEnabled(editable and connected and identity_matches and bool(self._changes()))
        for key, widget in (("exposure_us", self.exposure_spin), ("gain", self.gain_spin),
                            ("trigger_mode", self.trigger_combo)):
            widget.setEnabled(editable and connected and self._available.get(key, False) and identity_matches)

    def set_busy(self, busy):
        self._busy = bool(busy)
        self._update_controls()
        if not self._busy:
            self.refresh()

    def _display_gain_changed(self, index):
        self._render_preview()
        self.gain_changed.emit(float(self.display_gain_combo.currentData()))

    def _render_preview(self):
        if not self.isVisible():
            return
        pixels = self._preview_pixels
        self.preview_image = QImage()
        if pixels is not None and pixels.size and pixels.dtype == np.uint8:
            if self._live_preview:
                height, width = pixels.shape[:2]
                scale = min(1.0, max(1, self.preview_label.width()) / width,
                            max(1, self.preview_label.height()) / height)
                if scale < 1:
                    pixels = cv2.resize(pixels, (max(1, int(width * scale)),
                                                max(1, int(height * scale))),
                                        interpolation=cv2.INTER_LINEAR)
            alpha = pixels[..., 3].copy() if pixels.ndim == 3 and pixels.shape[2] == 4 else None
            gain = float(self.display_gain_combo.currentData())
            if gain != 1:
                # Retain float32 truncation without allocating float image buffers.
                lut = np.clip(np.arange(256, dtype=np.float32) * gain, 0, 255).astype(np.uint8)
                pixels = cv2.LUT(pixels, lut).reshape(pixels.shape)
            if pixels.ndim == 2:
                fmt = QImage.Format.Format_Grayscale8
            elif pixels.ndim == 3 and pixels.shape[2] == 3:
                fmt = QImage.Format.Format_BGR888
            elif pixels.ndim == 3 and pixels.shape[2] == 4:
                pixels = pixels[..., [2, 1, 0, 3]]
                pixels[..., 3] = alpha
                fmt = QImage.Format.Format_RGBA8888
            else:
                pixels = None
            if pixels is not None:
                pixels = np.ascontiguousarray(pixels)
                height, width = pixels.shape[:2]
                # QImage must outlive both this numpy buffer and future SDK frames.
                self.preview_image = QImage(pixels.data, width, height, pixels.strides[0], fmt).copy()
        self._fit_preview()

    def _fit_preview(self):
        if not self.isVisible():
            return
        if self.preview_image.isNull():
            self.preview_label.clear()
            self.preview_label.setText("无图像")
        else:
            pixmap = QPixmap.fromImage(self.preview_image).scaled(
                self.preview_label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
            self.preview_label.setPixmap(pixmap)

    def showEvent(self, event):
        super().showEvent(event)
        screen = self.screen()
        if screen is not None:
            area = screen.availableGeometry()
            frame = self.frameGeometry()
            frame_extra_width = max(0, frame.width() - self.width())
            frame_extra_height = max(0, frame.height() - self.height())
            maximum_width = max(1, area.width() - frame_extra_width)
            maximum_height = max(1, area.height() - frame_extra_height)
            minimum_width = min(720, maximum_width)
            minimum_height = min(530, maximum_height)
            self.setMinimumSize(minimum_width, minimum_height)
            self.resize(min(max(self.width(), minimum_width), maximum_width),
                        min(max(self.height(), minimum_height), maximum_height))
            frame = self.frameGeometry()
            x = area.left() + max(0, (area.width() - frame.width()) // 2)
            y = area.top() + max(0, (area.height() - frame.height()) // 2)
            self.move(x, y)
        self.refresh_preview()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "preview_label"):
            self._fit_preview()

    def eventFilter(self, watched, event):
        if watched is self.preview_label and event.type() == QEvent.Type.Resize:
            self._fit_preview()
        return super().eventFilter(watched, event)

