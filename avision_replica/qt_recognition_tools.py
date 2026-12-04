"""DataMatrix and Mitsubishi checksum utilities, with no production I/O."""

from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile, Qt
from PySide6.QtGui import QFontDatabase, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSizePolicy, QSpinBox, QStyle,
    QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from qt_jobs import JobRunner
from recognition import generate_datamatrix, mitsubishi_hex_checksum


class _BarcodePreview(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._image = QImage()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(200, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: #ffffff; color: #555b60; border: 1px solid #777e83;")
        self.setAccessibleName("DataMatrix \u56fe\u50cf\u9884\u89c8")
        self.set_image(QImage())

    def set_image(self, image):
        self._image = image.copy()
        self._refresh()

    def _refresh(self):
        if self._image.isNull():
            self.clear()
            self.setText("\u5c1a\u672a\u751f\u6210")
            return
        available = self.size()
        width, height = max(1, available.width() - 16), max(1, available.height() - 16)
        factor = min(width / self._image.width(), height / self._image.height())
        if factor >= 1:
            factor = max(1, int(factor))
            width, height = self._image.width() * factor, self._image.height() * factor
        self.setPixmap(QPixmap.fromImage(self._image).scaled(
            width, height, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def sizeHint(self):
        from PySide6.QtCore import QSize
        return QSize(300, 240)


class RecognitionToolsDialog(QDialog):
    """Construct with parent=None; exec()/show() follows ordinary QDialog usage.

    Generation is asynchronous. generated_image returns a copy of the current
    uint8 image, or None when inputs changed or generation failed.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._generated = None
        self._export_image = QImage()
        self._revision = 0
        self._requested = None
        self._close_pending = False
        self._last_export = "datamatrix.png"
        self.jobs = JobRunner(self)
        self.setWindowTitle("\u6761\u7801\u4e0e\u6821\u9a8c\u5de5\u5177")
        self.resize(660, 590)
        self.setMinimumSize(480, 500)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        self.tabs = QTabWidget()
        self.tabs.setAccessibleName("\u5de5\u5177\u7c7b\u578b")
        layout.addWidget(self.tabs, 1)
        self._build_datamatrix_tab()
        self._build_checksum_tab()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        self.close_button.setText("\u5173\u95ed")
        self.close_button.setAccessibleName("\u5173\u95ed\u5de5\u5177")
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.jobs.finished.connect(self._generated_ready)
        self.jobs.failed.connect(self._generation_failed)
        self.jobs.cancelled.connect(self._generation_cancelled)
        self.jobs.busy_changed.connect(self._sync_buttons)
        self._sync_buttons()
        self.dm_text.setFocus()

    def _identify(self, widget, name, label):
        widget.setObjectName(name)
        widget.setAccessibleName(label)
        return widget

    def _button(self, title, icon, callback, *, compact=False):
        button = QToolButton() if compact else QPushButton(title)
        button.setIcon(self.style().standardIcon(icon))
        button.setToolTip(title)
        button.setAccessibleName(title)
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        if compact:
            button.setFixedSize(34, 32)
        else:
            button.setAutoDefault(False)
            button.setMinimumHeight(32)
        button.clicked.connect(callback)
        return button

    def _build_datamatrix_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        label = QLabel("\u7f16\u7801\u5185\u5bb9")
        self.dm_text = self._identify(QPlainTextEdit(), "datamatrix_text", "\u7f16\u7801\u5185\u5bb9")
        self.dm_text.setFixedHeight(88)
        self.dm_text.setTabChangesFocus(True)
        self.dm_text.setPlaceholderText("LOT-20261117-001")
        label.setBuddy(self.dm_text)
        layout.addWidget(label)
        layout.addWidget(self.dm_text)
        row = QHBoxLayout()
        scale_label = QLabel("\u6a21\u5757\u50cf\u7d20")
        self.dm_scale = self._identify(QSpinBox(), "datamatrix_scale", "\u6bcf\u4e2a\u6a21\u5757\u7684\u50cf\u7d20\u6570")
        self.dm_scale.setRange(1, 32)
        self.dm_scale.setValue(6)
        self.dm_scale.setMinimumWidth(70)
        scale_label.setBuddy(self.dm_scale)
        row.addWidget(scale_label)
        row.addWidget(self.dm_scale)
        row.addStretch(1)
        self.generate_button = self._button("\u751f\u6210", QStyle.StandardPixmap.SP_BrowserReload, self.generate)
        self.generate_button.setObjectName("datamatrix_generate")
        self.export_button = self._button("\u5bfc\u51fa PNG", QStyle.StandardPixmap.SP_DialogSaveButton, self.export_png)
        self.export_button.setObjectName("datamatrix_export")
        row.addWidget(self.generate_button)
        row.addWidget(self.export_button)
        layout.addLayout(row)
        self.preview_label = _BarcodePreview()
        self.preview_label.setObjectName("datamatrix_preview")
        layout.addWidget(self.preview_label, 1)
        self.dm_status = self._identify(QLabel("\u5c31\u7eea"), "datamatrix_status", "\u751f\u6210\u72b6\u6001")
        self.dm_status.setWordWrap(True)
        self.dm_status.setMinimumHeight(36)
        self.dm_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.dm_status)
        self.tabs.addTab(page, "DataMatrix")
        self.dm_text.textChanged.connect(self._input_changed)
        self.dm_scale.valueChanged.connect(self._input_changed)

    def _build_checksum_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.checksum_input = self._identify(QLineEdit(), "checksum_input", "\u5341\u516d\u8fdb\u5236\u5b57\u8282")
        self.checksum_input.setMaxLength(8192)
        self.checksum_input.setPlaceholderText("01 0A FF")
        self.checksum_input.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.checksum_input.setToolTip("\u5341\u516d\u8fdb\u5236\u5b57\u8282\uff0c\u53ef\u4f7f\u7528\u534a\u89d2\u7a7a\u683c\u5206\u9694")
        form.addRow("\u5341\u516d\u8fdb\u5236\u5b57\u8282", self.checksum_input)
        layout.addLayout(form)
        row = QHBoxLayout()
        row.addStretch()
        self.calculate_button = self._button("\u8ba1\u7b97", QStyle.StandardPixmap.SP_DialogApplyButton, self.calculate_checksum)
        self.calculate_button.setObjectName("checksum_calculate")
        row.addWidget(self.calculate_button)
        layout.addLayout(row)
        result_form = QFormLayout()
        self.checksum_result = self._identify(QLineEdit(), "checksum_result", "\u4e09\u83f1\u5341\u516d\u8fdb\u5236\u6821\u9a8c\u548c")
        self.checksum_result.setReadOnly(True)
        self.checksum_result.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.checksum_result.setMinimumHeight(34)
        result_row = QHBoxLayout()
        result_row.addWidget(self.checksum_result, 1)
        self.copy_checksum_button = self._button("\u590d\u5236\u6821\u9a8c\u548c",
            QStyle.StandardPixmap.SP_FileIcon, self.copy_checksum, compact=True)
        self.copy_checksum_button.setIcon(QIcon.fromTheme("edit-copy", self.copy_checksum_button.icon()))
        self.copy_checksum_button.setObjectName("checksum_copy")
        self.copy_checksum_button.setEnabled(False)
        result_row.addWidget(self.copy_checksum_button)
        result_form.addRow("\u6821\u9a8c\u548c", result_row)
        layout.addLayout(result_form)
        self.checksum_status = self._identify(QLabel("\u5c31\u7eea"), "checksum_status", "\u6821\u9a8c\u72b6\u6001")
        self.checksum_status.setWordWrap(True)
        layout.addWidget(self.checksum_status)
        layout.addStretch(1)
        self.tabs.addTab(page, "\u4e09\u83f1\u6821\u9a8c\u548c")
        self.checksum_input.textChanged.connect(self._checksum_changed)
        self.checksum_input.returnPressed.connect(self.calculate_checksum)

    @property
    def generated_image(self):
        return None if self._generated is None else self._generated.copy()

    def _clear_image(self):
        self._revision += 1
        self._generated = None
        self._export_image = QImage()
        self.preview_label.set_image(QImage())
        self.preview_label.setAccessibleDescription("")
        self.export_button.setEnabled(False)

    def _input_changed(self, *_):
        self._clear_image()
        if self.jobs.busy:
            self.jobs.cancel()
        self.dm_status.setText("\u5185\u5bb9\u5df2\u53d8\u66f4\uff0c\u5f85\u751f\u6210")

    def _sync_buttons(self, *_):
        self.generate_button.setEnabled(not self.jobs.busy and not self._close_pending)
        self.export_button.setEnabled(self._generated is not None and not self.jobs.busy and not self._close_pending)

    def generate(self):
        if self.jobs.busy or self._close_pending:
            return
        self._clear_image()
        text, scale = self.dm_text.toPlainText(), self.dm_scale.value()
        try:
            valid = 1 <= len(text.encode("utf-8")) <= 3000
        except UnicodeError:
            valid = False
        if not valid:
            self.dm_status.setText("\u7f16\u7801\u5185\u5bb9\u4e0d\u80fd\u4e3a\u7a7a\uff0cUTF-8 \u957f\u5ea6\u4e0d\u80fd\u8d85\u8fc7 3000 \u5b57\u8282")
            return
        self._requested = text, scale
        self.dm_status.setText("\u6b63\u5728\u751f\u6210\u2026")
        self.jobs.start("datamatrix", lambda cancel, progress: generate_datamatrix(text, scale=scale))

    def _generated_ready(self, kind, image):
        if self._close_pending:
            super().reject()
            return
        if self._requested != (self.dm_text.toPlainText(), self.dm_scale.value()):
            return
        self._generated = image.copy()
        height, width = image.shape[:2]
        self._export_image = QImage(image.tobytes(), width, height, width, QImage.Format.Format_Grayscale8).copy()
        self.preview_label.set_image(self._export_image)
        self.preview_label.setAccessibleDescription(self.dm_text.toPlainText())
        self.dm_status.setText(f"\u5df2\u751f\u6210\uff1a{width} \u00d7 {height} \u50cf\u7d20")
        self._sync_buttons()

    def _generation_failed(self, kind, message):
        self._clear_image()
        self.dm_status.setText(f"\u751f\u6210\u5931\u8d25\uff1a{message}")
        if self._close_pending:
            super().reject()

    def _generation_cancelled(self, kind):
        self._clear_image()
        self.dm_status.setText("\u751f\u6210\u5df2\u53d6\u6d88")
        if self._close_pending:
            super().reject()

    def export_png(self):
        if self._generated is None or self.jobs.busy or self._close_pending:
            return
        revision, image = self._revision, self._export_image.copy()
        name, _ = QFileDialog.getSaveFileName(self, "\u5bfc\u51fa DataMatrix", self._last_export, "PNG (*.png)")
        if not name:
            return
        if revision != self._revision or self._generated is None:
            self.dm_status.setText("\u5185\u5bb9\u5df2\u53d8\u66f4\uff0c\u8bf7\u91cd\u65b0\u751f\u6210")
            return
        destination = Path(name)
        if destination.suffix.lower() != ".png":
            destination = destination.with_suffix(".png")
        writer = QSaveFile(str(destination))
        writer.setDirectWriteFallback(False)
        if not writer.open(QIODevice.OpenModeFlag.WriteOnly):
            self.dm_status.setText(f"\u5bfc\u51fa\u5931\u8d25\uff1a{writer.errorString()}")
            return
        if not image.save(writer, "PNG"):
            writer.cancelWriting()
            self.dm_status.setText("\u5bfc\u51fa\u5931\u8d25\uff1aPNG \u5199\u5165\u5931\u8d25")
            return
        if not writer.commit():
            self.dm_status.setText(f"\u5bfc\u51fa\u5931\u8d25\uff1a{writer.errorString()}")
            return
        self._last_export = str(destination)
        self.dm_status.setText(f"\u5df2\u5bfc\u51fa\uff1a{destination.name}")

    def _checksum_changed(self, *_):
        self.checksum_result.clear()
        self.copy_checksum_button.setEnabled(False)
        self.checksum_status.setText("\u5f85\u8ba1\u7b97")

    def calculate_checksum(self):
        value = mitsubishi_hex_checksum(self.checksum_input.text())
        if value == "INVALID":
            self.checksum_result.clear()
            self.copy_checksum_button.setEnabled(False)
            self.checksum_status.setText("\u8f93\u5165\u65e0\u6548\uff1a\u9700\u8981\u5b8c\u6574\u7684\u5341\u516d\u8fdb\u5236\u5b57\u8282\uff0c\u4ec5\u5141\u8bb8\u534a\u89d2\u7a7a\u683c")
            return
        self.checksum_result.setText(value)
        self.copy_checksum_button.setEnabled(True)
        self.checksum_status.setText("\u8ba1\u7b97\u5b8c\u6210")

    def copy_checksum(self):
        if self.copy_checksum_button.isEnabled() and self.checksum_result.text():
            QApplication.clipboard().setText(self.checksum_result.text())
            self.checksum_status.setText("\u5df2\u590d\u5236")

    def reject(self):
        if self.jobs.busy:
            self._close_pending = True
            self.jobs.cancel()
            self.dm_status.setText("\u6b63\u5728\u505c\u6b62\u751f\u6210\u2026")
            self._sync_buttons()
            return
        super().reject()

    def closeEvent(self, event):
        if self.jobs.busy:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)
