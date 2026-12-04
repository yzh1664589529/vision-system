"""Serialized background work with cancellation checked again on the UI thread."""

from queue import Empty, Queue
import threading

from PySide6.QtCore import QObject, Qt, QTimer, Signal


class JobRunner(QObject):
    finished = Signal(str, object)
    failed = Signal(str, str)
    cancelled = Signal(str)
    progress = Signal(int, int)
    busy_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._thread = None
        self._stop = threading.Event()
        self._queue = Queue()
        self._kind = ""
        self._cancellable = True
        self._accept_on_cancel = None
        self._result = None
        self.last_error = None
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self._poll)

    @property
    def busy(self):
        return self._thread is not None

    @property
    def cancellable(self):
        return self.busy and self._cancellable

    def start(self, kind, work, *, cancellable=True, accept_on_cancel=None):
        if self.busy:
            return False
        self._kind, self._cancellable = kind, cancellable
        self._accept_on_cancel = accept_on_cancel
        self._stop = threading.Event()
        self._queue = Queue()
        self._result = None
        self.last_error = None
        queue, cancel = self._queue, self._stop

        def execute():
            try:
                value = work(cancel, lambda done, total: queue.put(("progress", (done, total))))
                queue.put(("result", value))
            except Exception as exc:
                notes = "\n".join(getattr(exc, "__notes__", ()))
                queue.put(("error", (exc, f"{type(exc).__name__}: {exc}" + (f"\n{notes}" if notes else ""))))

        self._thread = threading.Thread(target=execute, name=f"vision-{kind}", daemon=False)
        self._thread.start()
        self._timer.setInterval(5 if kind == "live" else 20)
        self._timer.start()
        self.busy_changed.emit(True)
        return True

    def cancel(self):
        if self.busy and self._cancellable:
            self._stop.set()

    def _poll(self):
        while True:
            try:
                event, payload = self._queue.get_nowait()
            except Empty:
                break
            if event == "progress":
                if not self._stop.is_set():
                    self.progress.emit(*payload)
            else:
                self._result = event, payload
        if self._thread is None or self._thread.is_alive() or self._result is None:
            return
        self._thread.join()
        kind, outcome, cancelled = self._kind, self._result, self._stop.is_set()
        # A committed result has external evidence that cannot be rolled back.
        if cancelled and outcome[0] == "result" and self._accept_on_cancel is not None:
            cancelled = not self._accept_on_cancel(outcome[1])
        self._thread = None
        self._result = None
        self._accept_on_cancel = None
        self._timer.stop()
        self.busy_changed.emit(False)
        if cancelled:
            self.cancelled.emit(kind)
        elif outcome[0] == "error":
            self.last_error, message = outcome[1]
            self.failed.emit(kind, message)
        else:
            self.finished.emit(kind, outcome[1])
