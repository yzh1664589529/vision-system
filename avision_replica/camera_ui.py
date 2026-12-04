"""Camera acquisition jobs and their Tk controls; SDK calls stay off Tk's thread."""

from __future__ import annotations

import copy
from queue import Empty, Full, Queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from engine import InspectionCancelled


class CameraUi:
    def _init_camera(self):
        self._camera_manager = None
        self._camera_connected = False
        self._camera_busy = False
        self._camera_previewing = False
        self._camera_thread = None
        self._camera_stop_event = threading.Event()
        self._camera_events = Queue()
        self._camera_callbacks = {}
        self._camera_closing_event = threading.Event()
        self._camera_frames = Queue(maxsize=1)
        self._camera_token = 0
        self._camera_after_id = None
        self._camera_dialog = None
        self._camera_devices = []
        self._capture_context = None
        self._result_acquisition = None
        self._camera_channel = 1
        self._monitoring = False
        self._monitor_after_id = None
        self._camera_status_var = tk.StringVar(self, value="相机未连接")
        self._init_camera_channels()

    def _manager(self):
        if self._camera_manager is None:
            from camera_backend import CameraManager
            self._camera_manager = CameraManager(self.runtime)
        return self._camera_manager

    def _camera_job(self, kind, action, completed=None):
        if self._closing or self._busy or self._camera_busy:
            return False
        if self._monitoring and kind not in {"capture", "disconnect"}:
            return False
        self._camera_busy = True
        self._camera_token += 1
        token = self._camera_token
        stop = self._camera_stop_event = threading.Event()
        self._camera_status_var.set({
            "enumerate": "正在搜索相机…", "connect": "正在连接相机…",
            "disconnect": "正在关闭相机…", "capture": "正在取图…",
            "preview": "实时预览", "parameters": "正在读取参数…",
            "apply": "正在设置参数…",
        }.get(kind, kind))
        self._sync_controls()
        self._camera_callbacks[token] = completed
        events = self._camera_events
        closing = self._camera_closing_event
        managers = tuple(self._all_camera_managers().values())
        current_manager = self._camera_manager

        def work():
            outcome, payload = "done", None
            try:
                payload = action(stop)
                if stop.is_set():
                    outcome = "cancelled"
                    if kind == "connect" and current_manager:
                        current_manager.disconnect()
            except Exception as exc:
                outcome = "cancelled" if stop.is_set() and isinstance(exc, InspectionCancelled) else "error"
                details = [f"{type(exc).__name__}: {exc}", *getattr(exc, "cleanup_errors", [])]
                payload = {"message": "; ".join(details),
                           "parameters": getattr(exc, "parameters", None)}
                if outcome == "error" and kind in {"connect", "capture", "preview"}:
                    cleanup_managers = (current_manager,) if kind == "connect" else managers
                    for manager in cleanup_managers:
                        if manager is None:
                            continue
                        try:
                            manager.disconnect()
                        except Exception as cleanup:
                            payload["message"] += f"; {cleanup}"
            finally:
                if closing.is_set():
                    for manager in managers:
                        try:
                            manager.disconnect()
                        except Exception:
                            pass
                else:
                    events.put((token, kind, outcome, payload))

        self._camera_thread = threading.Thread(target=work, name=f"camera-{kind}", daemon=True)
        self._camera_thread.start()
        self._camera_after_id = self.after(40, self._poll_camera)
        return True

    def _poll_camera(self):
        self._camera_after_id = None
        if self._closing:
            return
        try:
            token, frame = self._camera_frames.get_nowait()
            if token == self._camera_token and not self._camera_stop_event.is_set():
                self._accept_camera_frame(frame, preview=True)
        except Empty:
            pass
        try:
            token, kind, outcome, payload = self._camera_events.get_nowait()
        except Empty:
            if self._camera_busy:
                self._camera_after_id = self.after(60, self._poll_camera)
            return
        completed = self._camera_callbacks.pop(token, None)
        if token != self._camera_token:
            self._camera_after_id = self.after(40, self._poll_camera)
            return
        self._camera_busy = self._camera_previewing = False
        self._camera_connected = bool(self._camera_manager and self._camera_manager.connected)
        # A click on Stop wins even when a successful frame is already queued.
        if self._camera_stop_event.is_set() and outcome == "done":
            outcome = "cancelled"
        if outcome == "error":
            self._end_monitoring()
            if kind in {"capture", "preview", "connect", "disconnect"}:
                self._invalidate_camera_views()
            self.state_label.configure(text="ERROR", fg="#ff5c5c")
            self.step_label.configure(text="相机操作失败")
            if payload["parameters"] is not None and completed:
                completed(payload["parameters"])
            message = payload["message"]
            self._camera_status_var.set(message)
            self.status.configure(text=message)
            self._append_log(f"相机操作失败：{message}")
        elif outcome == "cancelled":
            self._end_monitoring()
            if kind == "connect" and self._camera_connected:
                self._disconnect_camera()
                return
            if kind == "connect-all":
                self._rollback_opened_cameras()
                return
            if kind == "disconnect" and completed:
                completed(None)
            if kind in {"parameters", "apply"} and completed and payload is not None:
                completed(payload)
            if kind in {"capture", "preview"}:
                self._invalidate_camera_views()
                self.state_label.configure(text="CANCELLED", fg="#a7aaad", font=("Segoe UI", 27, "bold"))
                self.step_label.configure(text="采集已停止")
            self._camera_status_var.set("采集已停止" if self._camera_connected else "相机未连接")
        else:
            self._camera_status_var.set("相机已连接" if self._camera_connected else "相机未连接")
            if completed:
                try:
                    completed(payload)
                except Exception as exc:
                    self._camera_status_var.set(str(exc))
                    self._append_log(f"相机结果处理失败：{exc}")
        self._sync_controls()
        self._sync_camera_dialog()

    def _scan_cameras(self):
        backend = "mvs"

        def accept(devices):
            self._camera_devices = devices
            self._sync_device_combo()
            if (self._camera_dialog and self._camera_dialog.winfo_exists()
                    and not self._camera_combo.get() and devices):
                self._camera_combo.current(0)
            self._camera_status_var.set(f"找到 {len(devices)} 台相机" if devices else "未发现相机")
            self._append_log(f"相机搜索完成：{len(devices)} 台。")

        manager = self._manager()
        self._camera_job("enumerate", lambda _stop: manager.enumerate_devices(backend), accept)

    def _connect_camera(self, device=None, auto_capture=True):
        if not self._guard_idle():
            return
        if self._camera_connected:
            self._camera_status_var.set("相机已连接，请先关闭再选择其他设备。")
            return
        if device is None:
            index = self._camera_combo.current()
            if not 0 <= index < len(self._camera_devices):
                self._camera_status_var.set("请先搜索并选择相机。")
                return
            device = self._camera_devices[index]
        if not self._bind_camera(device):
            return
        self._invalidate_camera_views(channels=[self._camera_channel])
        manager = self._manager()

        def connect(_stop):
            manager.connect(device)
            return manager.get_parameters()

        def accepted(parameters):
            self._camera_connected = True
            self._append_log(f"相机已连接：{device.label}")
            self._sync_device_combo()
            self._display_camera_parameters(parameters)
            if auto_capture:
                self._capture_camera(preview=True)

        self._camera_job("connect", connect, accepted)

    def _disconnect_camera(self):
        if self._camera_busy:
            self._stop_camera()
            self._camera_status_var.set("正在停止采集；结束后可关闭相机。")
            return
        pending = bool(getattr(self._camera_manager, "cleanup_pending", False))
        if self._busy or not (self._camera_connected or pending):
            return
        self._clear_camera_parameters()

        def closed(_result):
            self._camera_connected = False
            self._invalidate_camera_views(channels=[self._camera_channel])
            self._append_log("相机已关闭。")

        manager = self._manager()
        self._camera_job("disconnect", lambda _stop: manager.disconnect(), closed)

    def _capture_camera(self, detect=False, internal=False, preview=False):
        if not self._guard_idle(internal=internal):
            return
        if not self._camera_connected:
            self._show_camera_dialog()
            return
        if detect and not self._camera_recipe_supported():
            return
        self._invalidate_camera_views(channels=[self._camera_channel])
        self.state_label.configure(text="CAPTURE", fg="#5fa8d3", font=("Segoe UI", 27, "bold"))
        self.step_label.configure(text="等待相机图片")

        def accepted(frame):
            self._accept_camera_frame(frame)
            if detect:
                self._run_once(internal=True)

        manager = self._manager()
        def capture(_stop):
            operation = getattr(manager, "capture_preview", manager.capture) if preview else manager.capture
            return operation(timeout_ms=2000)

        self._camera_job("capture", capture, accepted)

    def _camera_recipe_supported(self):
        if self.current_program is None:
            messagebox.showinfo("无法检测", "请先选择检测工程。", parent=self)
            return False
        channels = {window.camera for window in self.current_program.windows if window.enabled}
        inspections = {window.inspection for window in self.current_program.windows if window.enabled}
        if channels - {self._camera_channel} or len(inspections) > 1:
            self._invalidate_result()
            messagebox.showinfo("无法检测", "当前支持单相机、单检测步骤。该工程包含其他相机或多个步骤。", parent=self)
            return False
        return True

    def _accept_camera_frame(self, frame, preview=False):
        self.current_image = frame.image.copy()
        self.current_image_path = None
        self._capture_context = copy.deepcopy(frame.metadata)
        self._capture_context["channel"] = self._camera_channel
        self._invalidate_result()
        height, width = self.current_image.shape[:2]
        self._redraw_canvas()
        self.state_label.configure(text="LIVE" if preview else "READY", fg="#5fa8d3")
        self.step_label.configure(text="实时预览" if preview else "相机图片已就绪")
        self.status.configure(text=f"相机{self._camera_channel} | {width} x {height} | 帧 {frame.metadata.get('frame_number', '')}")
        self._camera_status_var.set(f"相机{self._camera_channel} | {frame.metadata.get('serial', '')}")
        if not preview:
            self._append_log(f"相机取图：{width} x {height}，序列号 {frame.metadata.get('serial', '')}")

    def _preview_camera(self):
        if not self._guard_idle() or not self._camera_connected:
            return
        self._invalidate_result()
        self._camera_previewing = True
        token = self._camera_token + 1
        manager = self._manager()
        frames = self._camera_frames

        def preview(stop):
            while not stop.is_set():
                frame = getattr(manager, "capture_preview", manager.capture)(timeout_ms=2000)
                if stop.is_set():
                    break
                try:
                    frames.put_nowait((token, frame))
                except Full:
                    try:
                        frames.get_nowait()
                    except Empty:
                        pass
                    frames.put_nowait((token, frame))
                stop.wait(0.08)

        if not self._camera_job("preview", preview):
            self._camera_previewing = False

    def _stop_camera(self):
        self._end_monitoring()
        if self._camera_busy:
            self._camera_stop_event.set()
            self._camera_status_var.set("正在停止采集…")
            self.status.configure(text="等待当前相机操作结束")
        else:
            self._camera_status_var.set("监控已停止" if self._camera_connected else "相机未连接")
        self._sync_controls()

    def _close_camera(self):
        self._end_monitoring()
        self._camera_stop_event.set()
        self._camera_closing_event.set()
        self._camera_callbacks.clear()
        for queue in (self._camera_events, self._camera_frames):
            while True:
                try:
                    queue.get_nowait()
                except Empty:
                    break
        if self._camera_after_id:
            self.after_cancel(self._camera_after_id)
            self._camera_after_id = None
        active = self._camera_thread
        managers = tuple(self._all_camera_managers().values())

        def close():
            # Own cleanup until completion, including a worker just about to
            # publish its result. No Tk operation occurs in this thread.
            if active is not None:
                active.join()
            for manager in managers:
                try:
                    manager.disconnect()
                except Exception:
                    pass

        self._camera_thread = threading.Thread(target=close, name="camera-close", daemon=False)
        self._camera_thread.start()

    def _end_monitoring(self):
        self._monitoring = False
        if self._monitor_after_id:
            self.after_cancel(self._monitor_after_id)
            self._monitor_after_id = None

    def _next_camera_inspection(self):
        self._monitor_after_id = None
        if not self._closing and self._monitoring:
            if self._camera_busy or self._busy:
                self._monitor_after_id = self.after(100, self._next_camera_inspection)
                return
            self._capture_camera(detect=True, internal=True)

    def _display_camera_parameters(self, parameters):
        if not self._camera_dialog or not self._camera_dialog.winfo_exists():
            return
        self._camera_parameter_channel = self._camera_channel
        manager = self._camera_manager
        self._camera_parameter_device = manager.device.identifier if manager and manager.connected else None
        for key, variable in self._camera_param_vars.items():
            value = parameters.get(key)
            if key == "trigger_mode":
                value = {"continuous": "连续采集", "software": "软件触发",
                         "external": "外部触发"}.get(value, "")
            variable.set("" if value is None else str(value))
        limits = []
        for lower, upper, label in (("exposure_min_us", "exposure_max_us", "曝光"),
                                     ("gain_min", "gain_max", "增益")):
            if parameters.get(lower) is not None and parameters.get(upper) is not None:
                limits.append(f"{label} {parameters[lower]:g}～{parameters[upper]:g}")
        if hasattr(self, "_camera_range_var"):
            self._camera_range_var.set("    ".join(limits))
        errors = parameters.get("errors", {})
        self._camera_status_var.set(
            "；".join(f"{name}: {message}" for name, message in errors.items())
            if errors else "相机已连接；参数已读取")

    def _read_camera_parameters(self):
        manager = self._manager()
        self._camera_job("parameters", lambda _stop: manager.get_parameters(),
                         self._display_camera_parameters)

    def _apply_camera_parameters(self):
        if not self._camera_parameters_current():
            self._camera_status_var.set("请先读取当前相机参数。")
            return
        try:
            import math
            values = {}
            for name in ("exposure_us", "gain"):
                text = self._camera_param_vars[name].get().strip()
                if text:
                    value = float(text)
                    if not math.isfinite(value):
                        raise ValueError("参数必须是有限数值。")
                    values[name] = value
            mode = self._camera_param_vars["trigger_mode"].get()
            if mode:
                values["trigger_mode"] = {"连续采集": "continuous", "软件触发": "software",
                                          "外部触发": "external"}[mode]
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc), parent=self._camera_dialog)
            return
        manager = self._manager()
        self._camera_job("apply", lambda _stop: manager.set_parameters(**values),
                         self._display_camera_parameters)

    def _sync_camera_dialog(self):
        if not self._camera_dialog or not self._camera_dialog.winfo_exists():
            return
        idle = not self._busy and not self._camera_busy and not self._monitoring and not self._closing
        connected = self._camera_connected
        pending = bool(getattr(self._camera_manager, "cleanup_pending", False))
        for name, widget in self._camera_controls.items():
            enabled = idle
            if name == "connect" or name == "bind":
                enabled = idle and not connected and not pending
            elif name == "stop":
                enabled = self._camera_busy or self._monitoring
            elif name == "disconnect":
                enabled = idle and (connected or pending)
            elif name == "apply":
                enabled = idle and connected and self._camera_parameters_current()
            elif name in {"device", "backend"}:
                enabled = idle and not connected and not pending
            elif name not in {"scan", "count", "channel", "openall", "save", "overview", "closeall"}:
                enabled = idle and connected
            widget.configure(state=("readonly" if name in {"backend", "device", "count", "channel"} else "normal") if enabled else "disabled")
        for widget in self._camera_parameter_controls:
            widget.configure(state=("readonly" if isinstance(widget, ttk.Combobox) else "normal")
                             if idle and connected and self._camera_parameters_current()
                             else "disabled")

    def _show_camera_dialog(self):
        if self._camera_dialog and self._camera_dialog.winfo_exists():
            self._camera_dialog.lift()
            return
        dialog = self._camera_dialog = tk.Toplevel(self)
        dialog.title("相机设置")
        dialog.geometry("1040x610")
        dialog.minsize(980, 570)
        dialog.transient(self)
        dialog.configure(bg="#292b2d")
        panel = ttk.Frame(dialog, padding=14, style="Dark.TFrame")
        panel.pack(side="left", fill="both", expand=True)
        panel.columnconfigure(1, weight=1)
        self._camera_controls = {}
        channel_bar = ttk.Frame(panel, style="Dark.TFrame")
        channel_bar.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        ttk.Label(channel_bar, text="相机数量", style="Dark.TLabel").pack(side="left")
        count = ttk.Combobox(channel_bar, width=3, values=tuple(range(1, 9)),
                             textvariable=self._camera_count_var, state="readonly", style="Dark.TCombobox")
        count.pack(side="left", padx=8)
        count.bind("<<ComboboxSelected>>", lambda _event: self._set_camera_count())
        channel = self._camera_channel_combo = ttk.Combobox(
            channel_bar, width=8, textvariable=self._camera_channel_var, state="readonly", style="Dark.TCombobox")
        channel.pack(side="left", padx=(0, 8))
        channel.bind("<<ComboboxSelected>>", lambda _event:
                     self._select_camera_channel(channel.current() + 1))
        self._camera_controls.update(count=count, channel=channel)
        for name, label, command in (("save", "保存绑定", self._save_camera_bindings),
                                     ("overview", "多相机画面", self._show_camera_overview)):
            control = ttk.Button(channel_bar, text=label, command=command, style="Dark.TButton")
            control.pack(side="left", padx=4)
            self._camera_controls[name] = control
        # Keep the existing parameter table intact below the channel row.
        settings = ttk.Frame(panel, style="Dark.TFrame")
        settings.grid(row=1, column=0, columnspan=3, sticky="nsew")
        panel.rowconfigure(1, weight=1)
        panel = settings
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text="设备类型", style="Dark.TLabel").grid(row=0, column=0, sticky="w", pady=6)
        self._camera_backend_var = tk.StringVar(dialog, value="海康工业相机 (GigE / USB3)")
        backend = ttk.Combobox(panel, textvariable=self._camera_backend_var,
                               values=("海康工业相机 (GigE / USB3)",), state="readonly", width=18,
                               style="Dark.TCombobox")
        backend.grid(row=0, column=1, sticky="ew", padx=10)
        self._camera_controls["backend"] = backend
        scan = ttk.Button(panel, text="搜索设备", command=self._scan_cameras, style="Dark.TButton")
        scan.grid(row=0, column=2, sticky="ew")
        self._camera_controls["scan"] = scan
        ttk.Label(panel, text="相机", style="Dark.TLabel").grid(row=1, column=0, sticky="w", pady=6)
        self._camera_combo = ttk.Combobox(panel, state="readonly", values=[d.label for d in self._camera_devices],
                                         style="Dark.TCombobox")
        self._camera_combo.grid(row=1, column=1, sticky="ew", padx=10)
        self._camera_controls["device"] = self._camera_combo
        connect = ttk.Button(panel, text="打开相机", command=self._connect_camera, style="Dark.TButton")
        connect.grid(row=1, column=2, sticky="ew")
        self._camera_controls["connect"] = connect
        bind = ttk.Button(panel, text="绑定设备", command=self._bind_camera, style="Dark.TButton")
        bind.grid(row=2, column=1, sticky="w", padx=10, pady=5)
        self._camera_controls["bind"] = bind
        self._camera_param_vars = {name: tk.StringVar(dialog) for name in ("exposure_us", "gain", "trigger_mode")}
        self._camera_parameter_controls = []
        for row, name, label in ((3, "exposure_us", "曝光时间 (μs)"), (4, "gain", "增益 (dB)"),
                                 (5, "trigger_mode", "触发方式")):
            ttk.Label(panel, text=label, style="Dark.TLabel").grid(row=row, column=0, sticky="w", pady=6)
            if name == "trigger_mode":
                control = ttk.Combobox(panel, textvariable=self._camera_param_vars[name],
                                       values=("连续采集", "软件触发", "外部触发"), state="readonly",
                                       style="Dark.TCombobox")
            else:
                control = ttk.Entry(panel, textvariable=self._camera_param_vars[name], style="Dark.TEntry")
            control.grid(row=row, column=1, sticky="ew", padx=10)
            self._camera_parameter_controls.append(control)
        for row, name, label, command in (
            (3, "read", "读取参数", self._read_camera_parameters),
            (4, "apply", "应用参数", self._apply_camera_parameters),
            (5, "disconnect", "关闭相机", self._disconnect_camera),
        ):
            control = ttk.Button(panel, text=label, command=command, style="Dark.TButton")
            control.grid(row=row, column=2, sticky="ew")
            self._camera_controls[name] = control
        ttk.Separator(panel).grid(row=6, column=0, columnspan=3, sticky="ew", pady=12)
        actions = ttk.Frame(panel, style="Dark.TFrame")
        actions.grid(row=7, column=0, columnspan=3, sticky="ew")
        for name, label, command in (
            ("preview", "连续取图", self._preview_camera),
            ("stop", "停止取图", self._stop_camera),
            ("capture", "单次取图", self._capture_camera),
            ("detect", "取图并检测", lambda: self._capture_camera(detect=True)),
        ):
            button = ttk.Button(actions, text=label, command=command, style="Dark.TButton")
            button.pack(side="left", padx=(0, 8))
            self._camera_controls[name] = button
        self._camera_range_var = tk.StringVar(dialog)
        ttk.Label(panel, textvariable=self._camera_range_var, style="Muted.TLabel",
                  wraplength=580).grid(row=8, column=0, columnspan=3, sticky="w", pady=(10, 0))
        status = ttk.Label(panel, textvariable=self._camera_status_var, wraplength=580, style="Dark.TLabel")
        status.grid(row=9, column=0, columnspan=3, sticky="nw", pady=10)
        panel.rowconfigure(9, weight=1)
        all_actions = ttk.Frame(panel, style="Dark.TFrame")
        all_actions.grid(row=10, column=0, columnspan=2, sticky="w")
        for name, label, command in (("openall", "打开已绑定相机", self._open_cameras),
                                     ("closeall", "关闭全部", self._disconnect_all_cameras)):
            button = ttk.Button(all_actions, text=label, command=command, style="Dark.TButton")
            button.pack(side="left", padx=(0, 8))
            self._camera_controls[name] = button
        ttk.Button(panel, text="关闭窗口", command=dialog.destroy,
                   style="Dark.TButton").grid(row=10, column=2, sticky="e")
        preview_panel = ttk.Frame(dialog, width=360, padding=(8, 14), style="Dark.TFrame")
        preview_panel.pack(side="right", fill="both")
        preview_panel.pack_propagate(False)
        self._camera_preview_canvas = tk.Canvas(preview_panel, background="#050505",
                                                highlightthickness=1, height=300, width=340)
        self._camera_preview_canvas.pack(fill="both", expand=True)
        self._camera_preview_canvas.bind("<Configure>", lambda _event: self._refresh_camera_preview())
        ttk.Label(preview_panel, textvariable=self._camera_frame_var, style="Dark.TLabel",
                  wraplength=330).pack(fill="x", pady=10)
        gain_row = ttk.Frame(preview_panel, style="Dark.TFrame")
        gain_row.pack(fill="x")
        ttk.Label(gain_row, text="显示增亮", style="Dark.TLabel").pack(side="left")
        gain = ttk.Combobox(gain_row, width=4, textvariable=self._display_gain_var,
                            values=("1", "2", "4", "8"), state="readonly", style="Dark.TCombobox")
        gain.pack(side="left", padx=8)
        gain.bind("<<ComboboxSelected>>", lambda _event: (
            self._redraw_canvas(), self._refresh_camera_preview(), self._refresh_camera_overview()))
        self._sync_channel_controls()
        self._sync_device_combo()
        self._refresh_camera_preview()
        self._sync_camera_dialog()
        if self._camera_connected and not self._camera_busy and not self._busy and not self._monitoring:
            self._read_camera_parameters()
