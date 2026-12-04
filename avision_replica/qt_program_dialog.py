"""Program selection and explicit invocation for the operator workstation."""

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QPushButton, QStyle, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)

from recipe_editor import is_working_copy


class ProgramComboBox(QComboBox):
    requested = Signal()

    def showPopup(self):
        self.requested.emit()

    def wheelEvent(self, event):
        event.ignore()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space,
                           Qt.Key.Key_F4):
            self.requested.emit()
        elif event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            super().keyPressEvent(event)
        else:
            event.ignore()


class ProgramDialog(QDialog):
    def __init__(self, catalog, *, call_program, parent=None, is_idle=None, current_path=None):
        super().__init__(parent)
        self.catalog = catalog
        self.call_program = call_program
        self.is_idle = is_idle or (lambda: True)
        self.current_path = Path(current_path).resolve() if current_path else None
        self._generation = catalog.access.generation if catalog.access else None
        self.edit_requested = False
        self.production_requested = False
        self.setWindowTitle("选择程序")
        self.setWindowIcon(self._icon("program"))
        self.setModal(True)
        self.resize(780, 480)
        self.setMinimumSize(640, 400)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        top = QHBoxLayout()
        top.addWidget(QLabel("运行程序路径"))
        self.path_edit = QLineEdit()
        self.path_edit.setObjectName("program_path")
        self.path_edit.setReadOnly(True)
        top.addWidget(self.path_edit, 1)
        self.browse_button = self._button("", self.browse)
        self.browse_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        self.browse_button.setToolTip("选择运行程序目录")
        self.browse_button.setAccessibleName("选择运行程序目录")
        self.browse_button.setFixedWidth(38)
        self.folder_button = self._button("打开程序文件夹", self.open_folder)
        top.addWidget(self.browse_button)
        top.addWidget(self.folder_button)
        layout.addLayout(top)

        self.table = QTableWidget(0, 3)
        self.table.setObjectName("program_table")
        self.table.setHorizontalHeaderLabels(["程序名称", "修改时间", "创建时间"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2):
            self.table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSortingEnabled(True)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.cellDoubleClicked.connect(lambda *_: self.enter_production_selected())
        layout.addWidget(self.table, 1)
        self.error_label = QLabel()
        self.error_label.setObjectName("program_error")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #f0b18e;")
        self.error_label.hide()
        layout.addWidget(self.error_label)

        bottom = QHBoxLayout()
        self.delete_button = self._button("删除程序", self.delete_program, "delete")
        bottom.addWidget(self.delete_button)
        self.name_label = QLabel("程序名称")
        bottom.addWidget(self.name_label)
        self.name_edit = QLineEdit()
        self.name_edit.setObjectName("program_name")
        self.name_edit.setMaxLength(100)
        bottom.addWidget(self.name_edit, 1)
        commands = QVBoxLayout()
        self.new_button = self._button("新建并编辑", lambda: self.create_program(edit=True), "program")
        self.new_button.setToolTip("新建时自动保存到当前程序目录，并进入工程编辑")
        self.refresh_button = self._button("刷新程序", self.refresh, "refresh")
        self.load_button = self._button("仅加载", self.call_selected, "program")
        self.call_button = self._button("进入生产", self.enter_production_selected, "start")
        self.call_button.setToolTip("加载选中项目，自动连接已绑定相机并进入直播，等待扫码")
        self.call_button.setStyleSheet(
            "QPushButton { background: #286448; border: 1px solid #69bd8f; "
            "font-weight: bold; padding: 9px 18px; }")
        self.edit_button = self._button(
            "\u8c03\u7528\u5e76\u7f16\u8f91", self.call_and_edit_selected, "modify")
        self.call_button.setDefault(True)
        for button in (self.call_button, self.edit_button, self.load_button,
                       self.new_button, self.refresh_button):
            commands.addWidget(button)
        bottom.addLayout(commands)
        layout.addLayout(bottom)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.sync_access)
        self.timer.start()
        self.refresh(select_path=self.current_path)

    @staticmethod
    def _icon(name):
        return QIcon(str(Path(__file__).parent / "assets" / "toolbar" / f"{name}.png"))

    def _button(self, text, callback, icon=None):
        button = QPushButton(text)
        button.setAutoDefault(False)
        if icon:
            button.setIcon(self._icon(icon))
        button.clicked.connect(lambda checked=False: callback())
        return button

    def _error(self, message=""):
        self.error_label.setText(str(message))
        self.error_label.setVisible(bool(message))

    def _require_admin(self, generation=None):
        if not self.is_idle():
            raise ValueError("请先停止检测或采集，再操作程序。")
        if self.catalog.access is None:
            raise ValueError("请先验证管理员密码。")
        self.catalog.access.require_admin(self._generation if generation is None else generation)

    def selected_path(self):
        row = self.table.currentRow()
        item = self.table.item(row, 0)
        if item is None or not item.isSelected():
            return None
        return Path(item.data(Qt.ItemDataRole.UserRole))

    def _selection_changed(self):
        path = self.selected_path()
        self.name_edit.setText(path.parent.name if path else "")
        self.sync_access()

    def sync_access(self):
        access = self.catalog.access
        administrator = access is not None and access.is_admin
        generation = access.generation if access else None
        if generation != self._generation:
            self.name_edit.clear()
            self._generation = generation
        idle = self.is_idle()
        path = self.selected_path()
        self.table.setEnabled(idle)
        self.call_button.setEnabled(idle and path is not None)
        self.load_button.setEnabled(idle and path is not None)
        self.edit_button.setEnabled(idle and administrator and path is not None)
        self.edit_button.setVisible(administrator)
        self.name_label.setVisible(administrator)
        self.refresh_button.setEnabled(idle)
        for control in (self.new_button, self.browse_button, self.folder_button, self.name_edit):
            control.setEnabled(idle and administrator)
            control.setVisible(administrator)
        try:
            deletable = (path is not None and path.resolve() != self.current_path
                         and is_working_copy(path))
        except (OSError, ValueError, TypeError, AttributeError):
            deletable = False
        self.delete_button.setEnabled(idle and administrator and deletable)
        self.delete_button.setVisible(administrator)
        self.delete_button.setToolTip("删除工作副本（保留可恢复文件）" if deletable
                                     else "原始工程及当前调用的程序不能删除")

    def refresh(self, *, select_path=None):
        if not self.is_idle():
            return
        selected = select_path or self.selected_path()
        self.path_edit.setText(str(self.catalog.root))
        self.path_edit.setToolTip(str(self.catalog.root))
        self.path_edit.setCursorPosition(0)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self._error()
        try:
            entries = self.catalog.entries()
            for entry in entries:
                row = self.table.rowCount()
                self.table.insertRow(row)
                for column, text in enumerate((
                    entry.name, datetime.fromtimestamp(entry.modified).strftime("%Y-%m-%d %H:%M:%S"),
                    datetime.fromtimestamp(entry.created).strftime("%Y-%m-%d %H:%M:%S"),
                )):
                    item = QTableWidgetItem(text)
                    item.setToolTip(str(entry.path) if column == 0 else text)
                    if column == 0:
                        item.setData(Qt.ItemDataRole.UserRole, str(entry.path))
                    self.table.setItem(row, column, item)
            if self.catalog.configuration_error:
                self._error(self.catalog.configuration_error)
        except Exception as exc:
            self.table.setRowCount(0)
            self._error(exc)
        self.table.setSortingEnabled(True)
        self.table.sortItems(0, Qt.SortOrder.AscendingOrder)
        if selected:
            for row in range(self.table.rowCount()):
                if Path(self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)) == Path(selected):
                    self.table.selectRow(row)
                    break
        self.sync_access()

    def call_selected(self, *, edit=False, production=False):
        path = self.selected_path()
        if path is None:
            self._error("请先选择程序。")
            return
        if not self.is_idle():
            self._error("请先停止检测或采集，再调用程序。")
            return
        try:
            program = self.catalog.load(path)
            if self.call_program(program):
                self.edit_requested = edit
                self.production_requested = production and not edit
                self.accept()
            else:
                self._error("程序未调用，请确认检测与采集已停止。")
        except Exception as exc:
            self._error(f"程序调用失败：{exc}")

    def call_and_edit_selected(self):
        try:
            self._require_admin()
        except Exception as exc:
            self._error(exc)
            return
        self.call_selected(edit=True)

    def enter_production_selected(self):
        self.call_selected(production=True)

    def browse(self):
        try:
            self._require_admin()
            generation = self.catalog.access.generation
            folder = QFileDialog.getExistingDirectory(self, "选择运行程序目录", str(self.catalog.root))
            if not folder:
                return
            self._require_admin(generation)
            root = Path(folder)
            if (root / "prog").is_dir() and not (root / "Prog.xml").is_file():
                root = root / "prog"
            self.catalog.set_root(root, generation=generation)
            self.refresh()
        except Exception as exc:
            self._error(exc)
        self.sync_access()

    def open_folder(self):
        try:
            self._require_admin()
            if not self.catalog.root.is_dir():
                raise ValueError("程序目录不存在。")
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.catalog.root))):
                raise OSError("无法打开程序文件夹。")
        except Exception as exc:
            self._error(exc)

    def create_program(self, *, edit=False):
        try:
            self._require_admin()
            generation = self.catalog.access.generation
            name = self.name_edit.text().strip()
            if not name:
                raise ValueError("请输入新程序名称。")
            source = self.selected_path()
            if source:
                choice = QMessageBox.question(
                    self, "新建程序", f"以“{source.parent.name}”为模板新建“{name}”？\n"
                    "选择“否”创建空白程序。",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                    | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
                if choice == QMessageBox.StandardButton.Cancel:
                    return
                if choice == QMessageBox.StandardButton.No:
                    source = None
            self._require_admin(generation)
            program = self.catalog.create(name, source=source, generation=generation)
            self.refresh(select_path=program.path)
            if edit:
                self.call_and_edit_selected()
        except Exception as exc:
            self._error(exc)
        self.sync_access()

    def delete_program(self):
        try:
            self._require_admin()
            generation = self.catalog.access.generation
            path = self.selected_path()
            if path is None:
                raise ValueError("请先选择程序。")
            if path.resolve() == self.current_path or not is_working_copy(path):
                raise ValueError("原始工程及当前调用的程序不能删除。")
            result = QMessageBox.question(
                self, "删除程序", f"将“{path.parent.name}”移入程序回收目录？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if result != QMessageBox.StandardButton.Yes:
                return
            self._require_admin(generation)
            self.catalog.delete(path, current_path=self.current_path, generation=generation)
            self.refresh()
        except Exception as exc:
            self._error(exc)
        self.sync_access()

    def done(self, result):
        self.timer.stop()
        super().done(result)
