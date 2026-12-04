"""Password forms and application-input tracking for the shared access session."""

from PySide6.QtCore import QEvent, QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit,
    QVBoxLayout, QWidget,
)

from access_control import AccessError


class PasswordDialog(QDialog):
    def __init__(self, access, mode="unlock", parent=None):
        super().__init__(parent)
        if mode not in ("setup", "unlock", "change"):
            raise ValueError("Unknown password operation.")
        self.access, self.mode = access, mode
        self.setWindowTitle({"setup": "首次设置管理员密码", "unlock": "切换到管理员",
                             "change": "修改管理员密码"}[mode])
        self.setModal(True)
        self.setMinimumWidth(400)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.current_password = self._field("current_password")
        if mode == "change":
            form.addRow("当前密码", self.current_password)
        else:
            self.current_password.hide()
        self.password = self._field("password")
        form.addRow("管理员密码" if mode == "unlock" else "新密码（8至128位）", self.password)
        self.confirmation = self._field("confirmation")
        if mode != "unlock":
            form.addRow("确认密码", self.confirmation)
        else:
            self.confirmation.hide()
        self.error_label = QLabel()
        self.error_label.setObjectName("password_error")
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)
        buttons = QDialogButtonBox()
        self.submit_button = buttons.addButton(
            "登录" if mode == "unlock" else "保存", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        self.submit_button.setDefault(True)
        buttons.accepted.connect(self.submit)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        (self.current_password if mode == "change" else self.password).setFocus()

    def _field(self, name):
        field = QLineEdit(self)
        field.setObjectName(name)
        field.setEchoMode(QLineEdit.EchoMode.Password)
        field.setMaxLength(128)
        return field

    def submit(self):
        self.submit_button.setEnabled(False)
        try:
            if self.mode == "setup":
                self.access.initialize(self.password.text(), self.confirmation.text())
            elif self.mode == "change":
                self.access.change_password(
                    self.current_password.text(), self.password.text(), self.confirmation.text())
            else:
                self.access.unlock(self.password.text())
        except AccessError as exc:
            self.error_label.setText(str(exc))
            self.current_password.clear()
            if self.mode == "unlock":
                self.password.clear()
                self.password.setFocus()
        else:
            self.accept()
        finally:
            self.submit_button.setEnabled(True)

    def done(self, result):
        for field in (self.current_password, self.password, self.confirmation):
            field.clear()
        super().done(result)


class AccessController(QObject):
    changed = Signal()
    INPUT_EVENTS = frozenset((
        QEvent.Type.KeyPress, QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove,
        QEvent.Type.Wheel, QEvent.Type.TouchBegin,
    ))

    def __init__(self, access, window):
        super().__init__(window)
        self.access, self.window = access, window
        self._state = (access.is_admin, access.generation)
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.check)
        self.timer.start()
        QApplication.instance().installEventFilter(self)

    def check(self):
        state = (self.access.is_admin, self.access.generation)
        if state != self._state:
            self._state = state
            self.changed.emit()

    def eventFilter(self, watched, event):
        if event.type() in self.INPUT_EVENTS and isinstance(watched, QWidget):
            if watched is self.window or self.window.isAncestorOf(watched):
                self.access.touch()
                self.check()
        return False

    def stop(self):
        self.timer.stop()
        QApplication.instance().removeEventFilter(self)
