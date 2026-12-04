"""Bounded editor history and focus-scoped commands, independent of production."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QLineEdit, QListWidget, QMenu,
    QPlainTextEdit, QSpinBox, QStyle, QTableWidget, QTextEdit, QToolButton,
)

from recipe_editor import COPY_MARKER, RecipeEditor, is_working_copy


class DraftHistory(QObject):
    changed = Signal()
    LIMIT = 80

    def __init__(self, form):
        super().__init__(form)
        self.form = form
        self.restoring = False
        self._depth = 0
        self._undo = []
        self._redo = []
        self._current = self.snapshot()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.capture)
        self.watch()

    def snapshot(self):
        return copy.deepcopy((
            self.form._form_state(), self.form._draft_rect,
            self.form._parameter_drafts, self.form._yolo_parameter_drafts,
            self.form._extension_drafts,
        ))

    def watch(self):
        for control in self.form.findChildren(QObject):
            if control.property("_draft_history_wired"):
                continue
            signal = None
            if isinstance(control, QLineEdit):
                signal = control.textChanged
            elif isinstance(control, QComboBox):
                signal = control.currentIndexChanged
            elif isinstance(control, QCheckBox):
                signal = control.toggled
            elif isinstance(control, (QSpinBox, QDoubleSpinBox)):
                signal = control.valueChanged
            elif isinstance(control, (QListWidget, QTableWidget)):
                signal = control.itemChanged
                control.model().rowsRemoved.connect(self.schedule)
                control.model().rowsInserted.connect(self.schedule)
            if signal is not None:
                control.setProperty("_draft_history_wired", True)
                signal.connect(self.schedule)

    def schedule(self, *_):
        if not self.restoring and not self._depth:
            self._timer.start(0)

    def capture(self):
        self._timer.stop()
        if self.restoring or self._depth:
            return
        self.watch()
        state = self.snapshot()
        # Cached drafts can change during a control rebuild without a user edit.
        if state[:2] != self._current[:2]:
            self._undo.append(self._current)
            del self._undo[:-self.LIMIT]
            self._redo.clear()
            self._current = state
            self.changed.emit()

    @contextmanager
    def transaction(self):
        self.capture()
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
            self.capture()

    @property
    def can_undo(self):
        return bool(self._undo or self.snapshot()[:2] != self._current[:2])

    @property
    def can_redo(self):
        return bool(self._redo and self.snapshot()[:2] == self._current[:2])

    def reset(self):
        self._timer.stop()
        self._undo.clear()
        self._redo.clear()
        self._current = self.snapshot()
        self.changed.emit()

    def step(self, redo=False):
        self.form._require_writable()
        self.form._editor._check_write_target()
        self.capture()
        source, target = (self._redo, self._undo) if redo else (self._undo, self._redo)
        if not source:
            return False
        state = copy.deepcopy(source[-1])
        self.restoring = True
        try:
            self.form._restore_history_state(state)
            target.append(self._current)
            source.pop()
            self._current = self.snapshot()
            self.changed.emit()
        finally:
            self.restoring = False
            self._timer.stop()
        return True


@dataclass(frozen=True)
class SavedEdit:
    before: bytes
    after: bytes
    selected_before: str | None
    selected_after: str | None


class EditorHistory(QObject):
    LIMIT = 80
    BYTE_LIMIT = 8 * 1024 * 1024

    def __init__(self, window, toolbar):
        super().__init__(window)
        self.window = window
        self._program = None
        self._pending = None
        self._generation = window.access.generation
        self._expected = None
        self._assets = None
        self._undo = []
        self._redo = []
        self.undo_action = self._action(
            toolbar, "editor_undo", "\u64a4\u9500 (Ctrl+Z)",
            QStyle.StandardPixmap.SP_ArrowBack, self.undo)
        self.redo_action = self._action(
            toolbar, "editor_redo", "\u91cd\u505a (Ctrl+Y)",
            QStyle.StandardPixmap.SP_ArrowForward, self.redo)
        for widget in (window.image_view, window.window_table):
            widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            widget.customContextMenuRequested.connect(
                lambda pos, source=widget: self.context_menu(source, pos))
        QApplication.instance().installEventFilter(self)
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()

    def _action(self, toolbar, name, text, icon, callback):
        action = QAction(self.window.style().standardIcon(icon), text, self)
        action.setObjectName(name)
        action.setToolTip(text)
        action.triggered.connect(callback)
        action.setEnabled(False)
        button = QToolButton(toolbar)
        button.setObjectName(name + "_button")
        button.setDefaultAction(action)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setAccessibleName(text)
        toolbar.addWidget(button)
        return action

    def clear(self, *_):
        self._undo.clear()
        self._redo.clear()
        self._expected = None
        self._assets = None
        self._pending = None
        self._generation = self.window.access.generation
        self.undo_action.setEnabled(False)
        self.redo_action.setEnabled(False)

    def program_loaded(self, program):
        if program is not self._pending:
            self.clear()
        self._program = program
        self._pending = None

    def selected_identity(self):
        program = self.window.current_program
        return next((w.identifier for w in program.windows
                     if w.index == self.window._selected_index), None) if program else None

    def _asset_state(self, path):
        # Metadata only; model files can be huge. History never deletes any assets.
        root = Path(path).parent
        return tuple(sorted(
            (p.relative_to(root).as_posix(), s.st_size, s.st_mtime_ns, s.st_ino)
            for p in root.rglob("*") if p.is_file() and p != path
            and p.name != COPY_MARKER and not p.name.startswith(".")
            for s in (p.stat(),)
        ))

    def record(self, before, program):
        if self._generation != self.window.access.generation or (
                self._expected is not None and before != self._expected):
            self.clear()
        current = self.window.current_program
        if current is None or Path(current.path).resolve() != Path(program.path).resolve():
            self.clear()
            return
        after = Path(program.path).read_bytes()
        selected = self.selected_identity()
        old_ids = {w.identifier for w in current.windows}
        added = [w.identifier for w in program.windows if w.identifier not in old_ids]
        selected_after = (added[-1] if added else selected if any(
            w.identifier == selected for w in program.windows) else
            next((w.identifier for w in program.windows), None))
        if before != after:
            self._undo.append(SavedEdit(before, after, selected, selected_after))
            self._redo.clear()
            while len(self._undo) > self.LIMIT or sum(
                    len(s.before) + len(s.after) for s in self._undo) > self.BYTE_LIMIT:
                self._undo.pop(0)
        self._expected = after
        self._assets = self._asset_state(program.path)
        self._pending = program

    def _allowed(self):
        window = self.window
        return bool(window._edit and window._idle() and window.access.is_admin
                    and window.access.generation == self._generation
                    and window.current_program is not None
                    and window.current_program is self._program
                    and is_working_copy(window.current_program.path))

    def refresh(self):
        if self._generation != self.window.access.generation:
            self.clear()
        form = self.window.property_editor
        history = getattr(form, "_history", None)
        allowed = self._allowed()
        self.undo_action.setEnabled(allowed and bool(
            self._undo or (history and history.can_undo)))
        self.redo_action.setEnabled(allowed and bool(
            self._redo or (history and history.can_redo)))

    def draft_changed(self):
        form = self.window.property_editor
        if form and not form._history.restoring:
            self._redo.clear()
        self.window._preview_editor_roi()
        self.refresh()

    def undo(self):
        return self._step(False)

    def redo(self):
        return self._step(True)

    def _step(self, redo):
        if not self._allowed():
            self.refresh()
            return False
        window = self.window
        form = window.property_editor
        try:
            if form and (form.redo_draft() if redo else form.undo_draft()):
                return True
            source, target = (self._redo, self._undo) if redo else (self._undo, self._redo)
            if not source or window._dirty_editors():
                return False
            current = window.current_program
            generation = self._generation
            entry = source[-1]
            expected = entry.before if redo else entry.after
            data = entry.after if redo else entry.before
            selection = entry.selected_after if redo else entry.selected_before

            def authorized():
                window.access.require_admin(generation)
                if not self._allowed() or window.current_program is not current:
                    raise ValueError("Editor context changed; history cannot be applied.")
                if self._asset_state(current.path) != self._assets:
                    raise ValueError("Recipe assets changed; reload before using history.")

            authorized()
            editor = RecipeEditor(current.path, before_commit=authorized)
            program = editor.restore_history(data, expected=expected)
            self._expected = data
            self._pending = program
            target.append(source.pop())
            window.load_program(program, keep_image=True)
            selected = next((w.index for w in program.windows if w.identifier == selection), None)
            if selected is not None:
                window._select_window(selected)
            window.statusBar().showMessage(
                "\u5df2\u91cd\u505a" if redo else "\u5df2\u64a4\u9500", 5000)
            return True
        except (OSError, ValueError, ET.ParseError) as exc:
            self.clear()
            window.statusBar().showMessage(str(exc), 10000)
            return False
        finally:
            self.refresh()

    @staticmethod
    def _text_input(widget):
        while widget is not None:
            if isinstance(widget, (QLineEdit, QTextEdit, QPlainTextEdit)):
                return True
            widget = widget.parentWidget()
        return False

    def _surface(self, widget):
        window = self.window
        for surface in (window.image_view, window.window_table):
            if widget is surface or widget is surface.viewport():
                return surface
        return None

    def delete_selected(self, surface):
        if not self._allowed():
            return False
        window = self.window
        if surface is window.image_view:
            if not surface._editable or surface._selected is None:
                return False
            if (surface._drag is not None or surface._polygon
                    or surface._zoom_start is not None):
                surface._cancel_interaction()
                return True
            index = surface._selected
        else:
            row = surface.currentRow()
            if not 0 <= row < len(window.current_program.windows):
                return False
            index = window.current_program.windows[row].index
        window._select_window(index)
        if window._selected_index != index:
            return False
        window.delete_test_item()
        self.refresh()
        return True

    def context_menu(self, surface, position):
        if not self._allowed():
            return
        window = self.window
        if surface is window.image_view:
            index, _ = surface._hit(surface.mapToScene(position))
            if index is None or not surface._editable:
                return
        else:
            row = surface.indexAt(position).row()
            if not 0 <= row < len(window.current_program.windows):
                return
            index = window.current_program.windows[row].index
        window._select_window(index)
        if window._selected_index != index:
            return
        surface.setFocus()
        menu = QMenu(surface)
        menu.setObjectName("editor_roi_context_menu")
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.addAction(window.copy_roi_action)
        menu.addAction(window.paste_roi_action)
        action = menu.addAction(window.delete_item_action.icon(),
                                "删除检测框 (Delete)")
        program, generation = window.current_program, self._generation

        def delete_captured():
            if (window.current_program is program and window.access.generation == generation
                    and window._selected_index == index):
                self.delete_selected(surface)

        action.triggered.connect(delete_captured)
        menu.popup(surface.viewport().mapToGlobal(position))

    def eventFilter(self, watched, event):
        if event.type() != QEvent.Type.KeyPress or not self.window._edit:
            return False
        focus = QApplication.focusWidget()
        if focus is None or not self.window.isAncestorOf(focus) or self._text_input(focus):
            return False
        modal = QApplication.activeModalWidget()
        if modal is not None and modal is not self.window:
            return False
        surface = self._surface(watched)
        if event.key() == Qt.Key.Key_Delete and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if surface is not None:
                self.delete_selected(surface)
                return True
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier and event.key() in (
                Qt.Key.Key_C, Qt.Key.Key_V) and (
                    surface is not None or self.window.property_editor is not None):
            if event.key() == Qt.Key.Key_C:
                self.window.copy_editor_roi()
            else:
                self.window.paste_editor_roi()
            return True
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier and event.key() in (
                Qt.Key.Key_Z, Qt.Key.Key_Y):
            form = self.window.property_editor
            if surface is not None or (form is not None and (
                    watched is form or (hasattr(watched, "parentWidget") and form.isAncestorOf(watched)))):
                if surface is self.window.image_view and (
                        surface._drag is not None or surface._polygon
                        or surface._zoom_start is not None):
                    surface._cancel_interaction()
                    return True
                if event.key() == Qt.Key.Key_Z:
                    self.undo()
                else:
                    self.redo()
                return True
        return False
