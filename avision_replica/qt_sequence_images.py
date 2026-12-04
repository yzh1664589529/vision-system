"""Choose explicit offline inputs for each camera and inspection step."""

from pathlib import Path

from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from camera_group import sequence_steps


class SequenceImagesDialog(QDialog):
    def __init__(self, program, parent=None):
        super().__init__(parent)
        self.setWindowTitle("分步骤图片测试")
        self.resize(740, 520)
        self.root = program.path.parent
        self.fields = {}
        layout = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        rows = QVBoxLayout(body)
        for step, channels in sequence_steps(program).items():
            for channel in channels:
                rows.addWidget(QLabel(f"步骤{step} | 相机{channel}"))
                fields = {}
                for key, label in (("image", "检测图片"), ("depth", "深度图片（可选）")):
                    row = QHBoxLayout()
                    row.addWidget(QLabel(label))
                    field = QLineEdit()
                    fields[key] = field
                    button = QPushButton("选择")
                    button.clicked.connect(lambda checked=False, target=field: self._choose(target))
                    row.addWidget(field, 1)
                    row.addWidget(button)
                    rows.addLayout(row)
                self.fields[(step, channel)] = fields
        rows.addStretch()
        scroll.setWidget(body)
        layout.addWidget(scroll)
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _choose(self, field):
        filename, _ = QFileDialog.getOpenFileName(
            self, "选择图片", str(self.root), "图像 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if filename:
            field.setText(filename)

    def sources(self):
        return {route: {key: field.text().strip() for key, field in fields.items()}
                for route, fields in self.fields.items()}

    def _accept(self):
        for route, source in self.sources().items():
            if not source["image"] or not Path(source["image"]).is_file():
                self.error.setText(f"步骤{route[0]}、相机{route[1]}尚未选择有效图片")
                return
            if source["depth"] and not Path(source["depth"]).is_file():
                self.error.setText("深度图片不存在")
                return
        self.accept()
