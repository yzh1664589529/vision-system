"""Guarded model preparation dialog backed by a separate Python process."""

from datetime import datetime
from pathlib import Path
from queue import Empty, Full, Queue
import sys
import uuid

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
    QSpinBox, QStyle, QToolButton, QVBoxLayout, QWidget,
)

from qt_jobs import JobRunner
from training_jobs import ARCHITECTURES, TrainingRequest, TrainingRunner, local_path, validate_request


class TrainingDialog(QDialog):
    artifacts_ready = Signal(object)

    def __init__(self, project_root, *, access=None, is_idle=None, parent=None,
                 python_path=None, dependency_dirs=None):
        super().__init__(parent)
        self.project_root = Path(project_root).resolve()
        self.access = access
        self.is_idle = is_idle or (lambda: True)
        self._generation = access.generation if access is not None else None
        self._revoked = False
        self._closing = False
        self._output = None
        self.last_result = None
        self.runner = TrainingRunner()
        self.jobs = JobRunner(self)
        self.events = Queue(maxsize=1024)
        self._dependency_dirs = tuple(dependency_dirs) if dependency_dirs is not None else tuple(
            str(folder) for folder in (
                self.project_root / "tools" / "training-deps",
                self.project_root / "工具" / "training-deps",
                self.project_root / "工具" / "python-deps",
            ) if folder.is_dir())
        self.setWindowTitle("YOLO 训练与模型准备")
        self.setModal(True)
        self.resize(880, 760)
        self.setMinimumSize(650, 520)
        layout = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.form_panel = QWidget()
        form = QFormLayout(self.form_panel)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll.setWidget(self.form_panel)
        layout.addWidget(scroll, 3)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("训练并导出 ONNX", "train")
        self.mode_combo.addItem("本地权重导出 ONNX", "export")
        form.addRow("操作", self.mode_combo)
        self.task_combo = QComboBox()
        for label, value in (("目标检测", "detect"), ("实例分割", "segment"),
                             ("关键点", "pose"), ("旋转框", "obb"), ("图像分类", "classify")):
            self.task_combo.addItem(label, value)
        form.addRow("任务类型", self.task_combo)
        self.architecture_combo = QComboBox()
        for value in ARCHITECTURES:
            self.architecture_combo.addItem(value)
        form.addRow("模型结构", self.architecture_combo)

        local_python = self.project_root / "工具" / "training-deps" / "Scripts" / "python.exe"
        self.python_edit = QLineEdit(python_path or (
            str(local_python) if local_python.is_file()
            else "" if getattr(sys, "frozen", False) else sys.executable))
        self.python_edit.setObjectName("training_python")
        form.addRow("Python 解释器", self._path_row(self.python_edit, self.choose_python))
        self.dependencies_edit = QLineEdit(
            str(self._dependency_dirs[0]) if self._dependency_dirs
            and "training-deps" in str(self._dependency_dirs[0]) else "")
        self.dependencies_edit.setObjectName("training_dependencies")
        form.addRow("训练依赖目录（可选）", self._path_row(self.dependencies_edit, self.choose_dependencies))
        self.dataset_edit = QLineEdit()
        self.dataset_edit.setObjectName("training_dataset")
        form.addRow("数据集 YAML", self._path_row(self.dataset_edit, self.choose_dataset))
        self.weights_edit = QLineEdit()
        self.weights_edit.setObjectName("training_weights")
        self.weights_edit.setPlaceholderText("留空则从零训练")
        self.weights_edit.setToolTip("仅选择可信来源的本地 .pt 文件")
        form.addRow("本地初始权重（可选）", self._path_row(self.weights_edit, self.choose_weights))
        self.output_edit = QLineEdit(str(self.project_root / "training-runs"))
        self.output_edit.setObjectName("training_output")
        form.addRow("结果保存目录", self._path_row(self.output_edit, self.choose_output))

        self.epochs_spin = self._spin(1, 10000, 100)
        self.image_size_spin = self._spin(32, 4096, 640)
        self.image_size_spin.setSingleStep(32)
        self.batch_spin = self._spin(1, 256, 8)
        self.patience_spin = self._spin(0, 10000, 20)
        self.timeout_spin = self._spin(1, 10080, 1440)
        self.timeout_spin.setSuffix(" 分钟")
        self.learning_rate_spin = QDoubleSpinBox()
        self.learning_rate_spin.setDecimals(6)
        self.learning_rate_spin.setRange(.000001, 1)
        self.learning_rate_spin.setValue(.001)
        self.device_combo = QComboBox()
        self.device_combo.addItem("CPU", "cpu")
        for index in range(8):
            self.device_combo.addItem(f"GPU {index}", str(index))
        for label, field in (
            ("训练轮数", self.epochs_spin), ("图像尺寸", self.image_size_spin),
            ("每批图像数", self.batch_spin), ("学习率", self.learning_rate_spin),
            ("早停耐心轮数", self.patience_spin), ("训练设备", self.device_combo),
            ("任务时限", self.timeout_spin),
        ):
            form.addRow(label, field)
        self.status_label = QLabel("就绪")
        self.status_label.setWordWrap(True)
        self.status_label.setObjectName("training_status")
        layout.addWidget(self.status_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)
        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("training_log")
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        layout.addWidget(self.log_view, 2)
        self.artifact_label = QLabel()
        self.artifact_label.setWordWrap(True)
        self.artifact_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.artifact_label)
        buttons = QHBoxLayout()
        self.validate_button = QPushButton("检查数据集")
        self.validate_button.clicked.connect(self.validate_data)
        buttons.addWidget(self.validate_button)
        self.open_button = QToolButton()
        self.open_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        self.open_button.setToolTip("打开本次结果目录")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self.open_output)
        buttons.addWidget(self.open_button)
        buttons.addStretch()
        self.start_button = QPushButton("开始训练")
        self.start_button.clicked.connect(self.start_training)
        self.cancel_button = QPushButton("取消任务")
        self.cancel_button.clicked.connect(self.cancel_training)
        self.close_button = QPushButton("关闭")
        self.close_button.clicked.connect(self.reject)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)
        self.mode_combo.currentIndexChanged.connect(self._sync)
        self.jobs.busy_changed.connect(self._sync)
        self.jobs.finished.connect(self._finished)
        self.jobs.failed.connect(self._failed)
        self.jobs.cancelled.connect(self._cancelled)
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self._sync()

    @staticmethod
    def _spin(lower, upper, value):
        field = QSpinBox()
        field.setRange(lower, upper)
        field.setValue(value)
        return field

    def _path_row(self, edit, callback):
        panel = QWidget()
        row = QHBoxLayout(panel)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        button = QToolButton()
        button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        button.setToolTip("选择本地路径")
        button.clicked.connect(callback)
        row.addWidget(button)
        return panel

    def _require_authorized(self):
        if self._revoked or self.access is None:
            raise PermissionError("请先验证管理员密码，并重新打开训练窗口")
        self.access.require_admin(self._generation)

    def _require_start(self):
        self._require_authorized()
        if not self.is_idle():
            raise PermissionError("请先结束当前检测或相机任务")

    def _choose(self, field, title, filter_text=None, directory=False, external=False):
        try:
            self._require_start()
            if self.jobs.busy:
                return
            if directory:
                selected = QFileDialog.getExistingDirectory(self, title, str(self.project_root))
            else:
                selected, _ = QFileDialog.getOpenFileName(
                    self, title, str(self.project_root), filter_text or "")
            self._require_start()
            if selected:
                if not external:
                    local_path(selected, (self.project_root,), directory=directory)
                field.setText(selected)
        except Exception as exc:
            self.status_label.setText(str(exc))
            self._sync()

    def choose_python(self):
        self._choose(self.python_edit, "选择训练 Python", "Python (python*.exe);;所有文件 (*)", external=True)

    def choose_dependencies(self):
        self._choose(self.dependencies_edit, "选择训练依赖目录", directory=True)

    def choose_dataset(self):
        self._choose(self.dataset_edit, "选择数据集", "YAML (*.yaml *.yml)")

    def choose_weights(self):
        self._choose(self.weights_edit, "选择可信本地模型", "PyTorch 模型 (*.pt)")

    def choose_output(self):
        self._choose(self.output_edit, "选择结果目录", directory=True)

    def _request(self, mode):
        output_base = local_path(self.output_edit.text().strip(), (self.project_root,), exists=False)
        run_name = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        directories = list(self._dependency_dirs)
        selected = self.dependencies_edit.text().strip()
        if selected:
            directories.insert(0, selected)
        directories = list(dict.fromkeys(directories))
        return TrainingRequest(
            python_path=self.python_edit.text().strip(),
            dataset_yaml=self.dataset_edit.text().strip(),
            weights_path=self.weights_edit.text().strip(),
            output_dir=str(output_base / run_name), approved_roots=(str(self.project_root),),
            dependency_dirs=tuple(directories), task=self.task_combo.currentData(),
            architecture=self.architecture_combo.currentText(), mode=mode,
            epochs=self.epochs_spin.value(), image_size=self.image_size_spin.value(),
            batch=self.batch_spin.value(), patience=self.patience_spin.value(),
            learning_rate=self.learning_rate_spin.value(), device=self.device_combo.currentData(),
            timeout_s=self.timeout_spin.value() * 60,
        )

    def _enqueue(self, kind, value):
        try:
            self.events.put_nowait((kind, value))
        except Full:
            try:
                self.events.get_nowait()
            except Empty:
                pass
            try:
                self.events.put_nowait((kind, value))
            except Full:
                pass

    def start_training(self):
        self._start(self.mode_combo.currentData())

    def validate_data(self):
        self._start("validate")

    def _start(self, mode):
        try:
            self._require_start()
            if self.jobs.busy or self._closing:
                return
            request = self._request(mode)
            validate_request(request)
            self._require_start()
        except Exception as exc:
            self.status_label.setText(str(exc))
            self._sync()
            return
        self.last_result = None
        self._output = Path(request.output_dir)
        self.artifact_label.clear()
        self.log_view.clear()
        self.progress_bar.setRange(0, 0)
        self.status_label.setText("正在启动训练 Python")
        self.jobs.start(
            "training",
            lambda cancel, _progress: self.runner.run(
                request, cancel_event=cancel, log=lambda line: self._enqueue("log", line),
                progress=lambda event: self._enqueue("event", event),
                before_start=self._require_start),
        )
        self._sync()

    def cancel_training(self):
        if self.jobs.busy:
            self.jobs.cancel()
            self.status_label.setText("正在取消并释放训练进程")
            self.cancel_button.setEnabled(False)

    def _sync(self, *_):
        authorized = True
        try:
            self._require_authorized()
        except Exception:
            authorized = False
        editable = authorized and not self.jobs.busy and not self._closing
        self.form_panel.setEnabled(editable)
        self.start_button.setEnabled(editable and self.is_idle())
        self.validate_button.setEnabled(editable and self.is_idle()
                                        and self.mode_combo.currentData() == "train")
        self.cancel_button.setEnabled(self.jobs.busy and not self.jobs._stop.is_set())
        self.open_button.setEnabled(bool(self._output and self._output.is_dir()))
        training = self.mode_combo.currentData() == "train"
        for widget in (self.dataset_edit, self.architecture_combo, self.epochs_spin,
                       self.batch_spin, self.learning_rate_spin, self.patience_spin,
                       self.device_combo):
            widget.setEnabled(training)
        self.start_button.setText("开始训练" if training else "导出 ONNX")

    def _poll(self):
        if not self._revoked:
            try:
                self._require_authorized()
            except Exception:
                self._revoked = True
                self.jobs.cancel()
                self.status_label.setText("管理员授权已失效，训练任务已请求取消")
        for _ in range(100):
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind == "log":
                self.log_view.appendPlainText(value)
            elif value.get("kind") == "epoch":
                self.progress_bar.setRange(0, value["total"])
                self.progress_bar.setValue(value["done"])
                self.status_label.setText(f"训练进度：{value['done']} / {value['total']}")
            elif value.get("kind") == "export":
                self.status_label.setText("正在导出并校验 ONNX")
            elif value.get("kind") == "validated":
                self.status_label.setText("数据集检查通过：" + str(value.get("counts", {})))
        self._sync()

    def _finished(self, _kind, result):
        try:
            self._require_authorized()
        except Exception:
            self._cancelled(_kind)
            return
        self.last_result = result
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if result.status in ("completed", "validated") else 0)
        if result.status == "completed":
            self.status_label.setText("模型导出完成")
            self.artifact_label.setText(
                f"ONNX：{result.onnx_path}\n类别：{result.classes_path}\n权重：{result.weights_path}")
            self.artifacts_ready.emit(result)
        elif result.status == "validated":
            self.status_label.setText("数据集检查通过")
        elif result.status == "cancelled":
            self.status_label.setText("任务已取消，日志和中间文件已保留")
        else:
            self.status_label.setText("任务失败：" + result.message)
        self._settled()

    def _failed(self, _kind, message):
        self.status_label.setText("任务失败：" + message)
        self._settled()

    def _cancelled(self, _kind):
        self.last_result = None
        self.status_label.setText("任务已取消，日志和中间文件已保留")
        self._settled()

    def _settled(self):
        self.progress_bar.setRange(0, 100)
        self._sync()
        if self._closing:
            self._timer.stop()
            super().reject()

    def open_output(self):
        if self._output is not None:
            path = local_path(self._output, (self.project_root,), directory=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def reject(self):
        if self.jobs.busy:
            self._closing = True
            self.cancel_training()
            self._sync()
            return
        self._timer.stop()
        super().reject()

    def closeEvent(self, event):
        if self.jobs.busy:
            self._closing = True
            self.cancel_training()
            event.ignore()
        else:
            self._timer.stop()
            event.accept()
