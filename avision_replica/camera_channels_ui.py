"""Logical camera bindings, isolated views and multi-camera inspection jobs."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from camera_backend import CameraManager
from engine import application_root


class CameraChannelsUi:
    def _init_camera_channels(self):
        self._camera_count = 1
        self._camera_managers = {}
        self._camera_bindings = {}
        self._camera_views = {}
        self._camera_group_result = None
        self._camera_opened_this_job = []
        self._camera_parameter_channel = None
        self._camera_parameter_device = None
        self._camera_preview_photo = None
        self._camera_overview = None
        self._display_gain_var = tk.StringVar(self, value="1")
        self._camera_count_var = tk.StringVar(self, value="1")
        self._camera_channel_var = tk.StringVar(self, value="相机1")
        self._camera_frame_var = tk.StringVar(self, value="尚未取图")
        path = application_root() / "camera-settings.json"
        if path.is_file():
            try:
                settings = json.loads(path.read_text(encoding="utf-8"))
                count = settings["count"]
                bindings = settings["bindings"]
                if type(count) is not int or not 1 <= count <= 8 or not isinstance(bindings, dict):
                    raise ValueError("Invalid camera settings")
                parsed = {int(key): value for key, value in bindings.items()}
                if any(not 1 <= key <= count or not isinstance(value, str) or not value
                       for key, value in parsed.items()) or len(set(parsed.values())) != len(parsed):
                    raise ValueError("Invalid camera bindings")
                self._camera_count, self._camera_bindings = count, parsed
                self._camera_count_var.set(str(count))
            except (OSError, ValueError, TypeError, KeyError):
                self._camera_status_var.set("相机绑定文件无效，请重新设置。")

    def _manager(self):
        if self._camera_manager is None:
            self._camera_manager = self._camera_managers.get(self._camera_channel)
        if self._camera_manager is None:
            self._camera_manager = CameraManager(self.runtime)
        self._camera_managers[self._camera_channel] = self._camera_manager
        return self._camera_manager

    def _all_camera_managers(self):
        if self._camera_manager is not None:
            self._camera_managers[self._camera_channel] = self._camera_manager
        return dict(self._camera_managers)

    def _set_camera_count(self, count=None):
        if not self._guard_idle():
            self._camera_count_var.set(str(self._camera_count))
            return False
        try:
            count = int(count if count is not None else self._camera_count_var.get())
            if not 1 <= count <= 8:
                raise ValueError()
        except (ValueError, TypeError):
            self._camera_count_var.set(str(self._camera_count))
            return False
        if any(channel > count and (manager.connected or getattr(manager, "cleanup_pending", False))
               for channel, manager in self._all_camera_managers().items()):
            self._camera_status_var.set("请先关闭将要移除的相机。")
            self._camera_count_var.set(str(self._camera_count))
            return False
        if self._camera_channel > count:
            self._select_camera_channel(1)
        if self._camera_overview and self._camera_overview.winfo_exists():
            self._camera_overview.destroy()
        self._camera_count = count
        self._camera_count_var.set(str(count))
        self._camera_bindings = {c: b for c, b in self._camera_bindings.items() if c <= count}
        self._camera_views = {c: v for c, v in self._camera_views.items() if c <= count}
        self._camera_group_result = None
        self._sync_channel_controls()
        return True

    def _sync_channel_controls(self):
        values = [f"相机{n}" for n in range(1, self._camera_count + 1)]
        if hasattr(self, "_camera_channel_combo") and self._camera_dialog and self._camera_dialog.winfo_exists():
            self._camera_channel_combo.configure(values=values)
        if hasattr(self, "_camera_switch_button"):
            self._camera_switch_button.configure(text=f"相机{self._camera_channel}")
        self._camera_channel_var.set(f"相机{self._camera_channel}")

    def _show_camera_selector(self):
        menu = tk.Menu(self, tearoff=False)
        for channel in range(1, self._camera_count + 1):
            manager = self._all_camera_managers().get(channel)
            device = manager.device if manager and manager.connected else None
            label = f"相机{channel}  {device.serial if device else '未连接'}"
            menu.add_command(label=label, command=lambda c=channel: self._select_camera_channel(c))
        menu.add_separator()
        menu.add_command(label="多相机画面", command=self._show_camera_overview)
        menu.add_command(label="相机设置", command=self._show_camera_dialog)
        menu.tk_popup(self._camera_switch_button.winfo_rootx(),
                      self._camera_switch_button.winfo_rooty() + self._camera_switch_button.winfo_height())

    def _select_camera_channel(self, channel):
        if not self._guard_idle() or not 1 <= channel <= self._camera_count:
            self._sync_channel_controls()
            return
        if self._capture_context and self.current_image is not None:
            self._camera_views[self._camera_channel] = (
                self.current_image.copy(), copy.deepcopy(self._capture_context))
        self._all_camera_managers()
        group = self._camera_group_result
        self._camera_channel = channel
        self._camera_manager = self._camera_managers.get(channel)
        self._camera_connected = bool(self._camera_manager and self._camera_manager.connected)
        self._clear_camera_parameters()
        self._invalidate_result()
        self.current_image = self.current_image_path = self._capture_context = None
        if group is not None and channel in group.channels:
            self._camera_group_result = group
            self._display_group_channel(group, channel, count=False)
        elif channel in self._camera_views and self._camera_connected:
            self.current_image, self._capture_context = copy.deepcopy(self._camera_views[channel])
            self.state_label.configure(text="READY", fg="#5fa8d3")
        self._camera_status_var.set(f"相机{channel}已连接" if self._camera_connected else f"相机{channel}未连接")
        self._sync_channel_controls()
        self._sync_device_combo()
        self._redraw_canvas()
        self._refresh_camera_preview()
        self._sync_controls()
        if self._camera_connected and self._camera_dialog and self._camera_dialog.winfo_exists():
            self._read_camera_parameters()

    def _sync_device_combo(self):
        if not self._camera_dialog or not self._camera_dialog.winfo_exists():
            return
        identity = self._camera_bindings.get(self._camera_channel)
        if self._camera_manager and self._camera_manager.connected:
            identity = self._camera_manager.device.identifier
        labels = [device.label for device in self._camera_devices]
        self._camera_combo.configure(values=labels)
        for index, device in enumerate(self._camera_devices):
            if device.identifier == identity:
                self._camera_combo.current(index)
                break
        else:
            self._camera_combo.set(identity or "")
        for variable in getattr(self, "_camera_param_vars", {}).values():
            if not self._camera_connected:
                variable.set("")

    def _clear_camera_parameters(self):
        self._camera_parameter_channel = None
        self._camera_parameter_device = None
        for variable in getattr(self, "_camera_param_vars", {}).values():
            variable.set("")
        if hasattr(self, "_camera_range_var"):
            self._camera_range_var.set("")

    def _camera_parameters_current(self):
        manager = self._camera_manager
        return bool(manager and manager.connected and manager.device
                    and self._camera_parameter_channel == self._camera_channel
                    and self._camera_parameter_device == manager.device.identifier)

    def _bind_camera(self, device=None):
        if not self._guard_idle():
            return False
        if device is None:
            index = self._camera_combo.current()
            if not 0 <= index < len(self._camera_devices):
                self._camera_status_var.set("请先搜索并选择设备。")
                return False
            device = self._camera_devices[index]
        for channel, identity in self._camera_bindings.items():
            if channel != self._camera_channel and identity == device.identifier:
                self._camera_status_var.set(f"该设备已绑定相机{channel}，请为每个通道选择不同设备。")
                return False
        self._clear_camera_parameters()
        self._camera_bindings[self._camera_channel] = device.identifier
        self._camera_status_var.set(f"相机{self._camera_channel}绑定：{device.serial or device.identifier}")
        return True

    def _save_camera_bindings(self):
        if not self._guard_idle():
            return
        destination = application_root() / "camera-settings.json"
        temporary = destination.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps({"count": self._camera_count,
                                            "bindings": self._camera_bindings}, indent=2), encoding="utf-8")
            temporary.replace(destination)
            self._camera_status_var.set("相机数量与绑定已保存。")
        except OSError as exc:
            self._camera_status_var.set(f"绑定保存失败：{exc}")

    def _open_cameras(self):
        self._show_camera_dialog()
        if not self._guard_idle():
            return
        if not self._camera_bindings:
            self._scan_cameras()
            return
        managers = self._all_camera_managers()
        bindings = dict(self._camera_bindings)
        channels = list(range(1, self._camera_count + 1))
        missing = [c for c in channels if c not in bindings]
        if missing:
            self._camera_status_var.set("尚未绑定：" + "、".join(f"相机{c}" for c in missing))
            return
        for channel in channels:
            managers.setdefault(channel, CameraManager(self.runtime))
        self._camera_managers = managers
        self._camera_manager = managers[self._camera_channel]
        self._clear_camera_parameters()
        scanner = self._camera_manager
        opened = self._camera_opened_this_job = []

        def connect_all(stop):
            devices = {d.identifier: d for d in scanner.enumerate_devices()}
            errors = []
            for channel in channels:
                if stop.is_set():
                    break
                manager = managers[channel]
                if manager.connected:
                    continue
                try:
                    if bindings[channel] not in devices:
                        raise ValueError("绑定设备未发现")
                    manager.connect(devices[bindings[channel]])
                    opened.append(channel)
                except Exception as exc:
                    errors.append(f"相机{channel}：{exc}")
            return devices, errors

        def accepted(payload):
            devices, errors = payload
            self._camera_devices = list(devices.values())
            self._sync_device_combo()
            if errors:
                self._camera_status_var.set("；".join(errors))
                self._append_log("；".join(errors))
            connected = [c for c, manager in managers.items() if manager.connected]
            if connected:
                self._capture_camera_group(connected, preview=True, detect=False)

        self._camera_job("connect-all", connect_all, accepted)

    def _rollback_opened_cameras(self):
        managers = self._all_camera_managers()
        opened = tuple(self._camera_opened_this_job)
        self._invalidate_camera_views()

        def rollback(_stop):
            errors = []
            for channel in opened:
                try:
                    managers[channel].disconnect()
                except Exception as exc:
                    errors.append(f"相机{channel}：{exc}")
            if errors:
                raise RuntimeError("；".join(errors))

        self._camera_job("disconnect", rollback)

    def _disconnect_all_cameras(self):
        if not self._guard_idle():
            return
        managers = self._all_camera_managers()
        self._clear_camera_parameters()

        def close_all(_stop):
            errors = []
            for channel, manager in managers.items():
                try:
                    manager.disconnect()
                except Exception as exc:
                    errors.append(f"相机{channel}：{exc}")
            if errors:
                raise RuntimeError("；".join(errors))

        self._invalidate_camera_views()
        self._camera_job("disconnect", close_all)

    def _invalidate_camera_views(self, channels=None):
        if channels is None:
            self._camera_views.clear()
        else:
            for channel in channels:
                self._camera_views.pop(channel, None)
        self._camera_group_result = None
        self.current_image = self.current_image_path = self._capture_context = None
        self._invalidate_result()
        self._redraw_canvas()
        self._refresh_camera_preview()
        self._refresh_camera_overview()

    def _any_camera_connected(self):
        return any(manager.connected for manager in self._all_camera_managers().values())

    def _camera_recipe_supported(self):
        from camera_group import camera_channels
        try:
            if self.current_program is None:
                raise ValueError("请先选择检测工程。")
            channels = camera_channels(self.current_program)
            managers = self._all_camera_managers()
            missing = [c for c in channels if c not in managers or not managers[c].connected]
            if missing:
                raise ValueError("未连接：" + "、".join(f"相机{c}" for c in missing))
            return True
        except (ValueError, AttributeError) as exc:
            self._camera_group_result = None
            self._invalidate_result()
            self._camera_status_var.set(str(exc))
            messagebox.showinfo("无法检测", str(exc), parent=self)
            return False

    def _capture_camera(self, detect=False, internal=False, preview=False):
        if detect:
            from camera_group import camera_channels
            if not self._guard_idle(internal=internal) or not self._camera_recipe_supported():
                return
            channels = camera_channels(self.current_program)
            if len(channels) > 1 or channels != [self._camera_channel]:
                return self._capture_camera_group(channels, detect=True)
        return super()._capture_camera(detect=detect, internal=internal, preview=preview)

    def _capture_camera_group(self, channels=None, preview=False, detect=False):
        from camera_group import capture_group, run_camera_group
        if self._camera_busy or self._busy or self._closing:
            return
        managers = self._all_camera_managers()
        if channels is None:
            channels = list(range(1, self._camera_count + 1))
        if detect:
            try:
                operator = {"barcode": self._validated_barcode(), "task": self.task_var.get(),
                            "raw_barcode": self.barcode_var.get()}
            except ValueError as exc:
                self._end_monitoring()
                messagebox.showerror("条码校验失败", str(exc), parent=self)
                return
        else:
            operator = {}
        program = copy.deepcopy(self.current_program)
        self._invalidate_camera_views()
        self.state_label.configure(text="CAPTURE", fg="#5fa8d3", font=("Segoe UI", 27, "bold"))
        self.step_label.configure(text="多相机取图")

        def work(stop):
            frames = capture_group(managers, channels, stop, preview=preview)
            return run_camera_group(program, frames, cancel_event=stop, operator=operator) if detect else frames

        def accepted(payload):
            if detect:
                self._camera_group_result = payload
                for channel, item in payload.channels.items():
                    self._camera_views[channel] = (item.image.copy(), copy.deepcopy(item.run.acquisition))
                self._display_group_channel(payload, self._camera_channel, count=True)
                if self._monitoring:
                    self._monitor_after_id = self.after(100, self._next_camera_inspection)
            else:
                self._accept_camera_frame(payload, preview=True)

        self._camera_job("capture", work, accepted)

    def _display_group_channel(self, group, channel, count=False):
        if channel not in group.channels:
            channel = next(iter(group.channels))
            self._camera_channel = channel
            self._camera_manager = self._camera_managers.get(channel)
            self._camera_connected = bool(self._camera_manager and self._camera_manager.connected)
            self._clear_camera_parameters()
            self._sync_channel_controls()
            self._sync_device_combo()
        item = group.channels[channel]
        self._clear_results()
        self.current_image = item.image.copy()
        self.current_image_path = None
        self._capture_context = copy.deepcopy(item.run.acquisition)
        self.current_run = item.run
        self._result_program, self._result_image = item.program, item.image
        self._result_source_path = None
        self.run_state = group.overall
        self._show_run_result(count=False)
        if count:
            channel_result = self.current_run
            from types import SimpleNamespace
            self.current_run = SimpleNamespace(overall=group.overall)
            self._count_result()
            self.current_run = channel_result
        self.state_label.configure(text=group.overall, fg={
            "OK": "#25d366", "NG": "#ff5c5c", "PREVIEW": "#f1c75b",
            "ERROR": "#ff5c5c",
        }.get(group.overall, "#a7aaad"))
        self.step_label.configure(text=f"第{self._inspection_count}次检测 | 相机{channel} {item.run.overall}")
        self._camera_status_var.set(" | ".join(f"相机{c} {result.run.overall}" for c, result in group.channels.items()))
        self._refresh_camera_preview()
        self._refresh_camera_overview()

    def _build_camera_test_program(self):
        if not self._guard_idle():
            return
        from engine import ProgramSpec, WindowSpec
        windows = [
            WindowSpec(f"camera-{channel}", "", channel, "AVERAGE", "PRIMAL",
                       (0, 0, 128, 128), camera=channel)
            for channel in range(1, self._camera_count + 1)
        ]
        program = ProgramSpec(
            "多相机取图验证", application_root() / "camera-test" / "Prog.xml", windows,
            camera_count=self._camera_count, limitations=("设备取图验证工程，不作产品合格判定。",))
        self._load_program(program)
        self.program_var.set(program.name)
        self._append_log("已调用多相机取图验证工程。")

    def _accept_camera_frame(self, frame, preview=False):
        if isinstance(frame, dict):
            for channel, value in frame.items():
                metadata = copy.deepcopy(value.metadata)
                metadata["channel"] = channel
                self._camera_views[channel] = (value.image.copy(), metadata)
            if self._camera_channel in frame:
                super()._accept_camera_frame(frame[self._camera_channel], preview=preview)
            self._refresh_camera_preview()
            self._refresh_camera_overview()
            return
        super()._accept_camera_frame(frame, preview=preview)
        self._camera_views[self._camera_channel] = (
            self.current_image.copy(), copy.deepcopy(self._capture_context))
        self._refresh_camera_preview()
        self._refresh_camera_overview()

    def _preview_all_cameras(self):
        if not self._guard_idle():
            return
        from camera_group import capture_group
        from queue import Empty, Full
        channels = list(range(1, self._camera_count + 1))
        managers = self._all_camera_managers()
        self._invalidate_camera_views()
        self._show_camera_overview()
        token = self._camera_token + 1
        queue = self._camera_frames

        def preview(stop):
            while not stop.is_set():
                frames = capture_group(managers, channels, stop, preview=True)
                if stop.is_set():
                    break
                try:
                    queue.put_nowait((token, frames))
                except Full:
                    try:
                        queue.get_nowait()
                    except Empty:
                        pass
                    queue.put_nowait((token, frames))
                stop.wait(0.08)

        self._camera_previewing = True
        if not self._camera_job("preview", preview):
            self._camera_previewing = False

    def _display_camera_image(self, image):
        # View gain never mutates the image used by detection/export.
        gain = max(1.0, min(8.0, float(self._display_gain_var.get())))
        return cv2.convertScaleAbs(image, alpha=gain) if gain != 1 else image

    def _draw_camera_thumbnail(self, canvas, image):
        canvas.delete("all")
        if image is None:
            canvas.create_text(max(20, canvas.winfo_width() // 2), max(20, canvas.winfo_height() // 2),
                               text="尚未取图", fill="#a7aaad", tags="empty")
            return None
        display = self._display_camera_image(image)
        pil = Image.fromarray(cv2.cvtColor(display, cv2.COLOR_BGR2RGB))
        pil.thumbnail((max(1, canvas.winfo_width() - 8), max(1, canvas.winfo_height() - 8)),
                      Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil)
        canvas.create_image(canvas.winfo_width() // 2, canvas.winfo_height() // 2,
                            image=photo, tags="frame")
        return photo

    def _refresh_camera_preview(self):
        if not self._camera_dialog or not self._camera_dialog.winfo_exists():
            return
        canvas = getattr(self, "_camera_preview_canvas", None)
        if canvas is None:
            return
        image = self.current_image if self._capture_context else None
        self._camera_preview_photo = self._draw_camera_thumbnail(canvas, image)
        if image is None:
            text = f"相机{self._camera_channel} | 尚未取图"
        else:
            context = self._capture_context
            h, w = image.shape[:2]
            level = float(image[::8, ::8].mean())
            text = (f"相机{self._camera_channel} | {context.get('serial', '')}\n"
                    f"{w} x {h} | 帧 {context.get('frame_number', '')} | 均值 {level:.1f}")
            if level < 20:
                text += "\n图像偏暗"
        self._camera_frame_var.set(text)

    def _show_camera_overview(self):
        if self._camera_overview and self._camera_overview.winfo_exists():
            self._camera_overview.lift()
            return
        dialog = self._camera_overview = tk.Toplevel(self)
        dialog.title("多相机画面")
        dialog.geometry("940x650")
        dialog.minsize(640, 420)
        dialog.configure(bg="#292b2d")
        self._overview_tiles = {}
        controls = ttk.Frame(dialog, style="Dark.TFrame")
        controls.pack(fill="x", padx=8, pady=8)
        for text, command in (("全部取图", self._capture_camera_group),
                              ("全部直播", self._preview_all_cameras),
                              ("取图验证工程", self._build_camera_test_program),
                              ("取图并检测", lambda: self._capture_camera(detect=True)),
                              ("停止", self._stop_camera)):
            ttk.Button(controls, text=text, command=command, style="Dark.TButton").pack(side="left", padx=4)
        grid = ttk.Frame(dialog, style="Dark.TFrame")
        grid.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        for channel in range(1, self._camera_count + 1):
            row, column = divmod(channel - 1, 2)
            grid.rowconfigure(row, weight=1, uniform="rows")
            grid.columnconfigure(column, weight=1, uniform="columns")
            panel = ttk.Frame(grid, style="Dark.TFrame")
            panel.grid(row=row, column=column, sticky="nsew", padx=4, pady=4)
            label = ttk.Label(panel, text=f"相机{channel} | 尚未取图", style="Dark.TLabel")
            label.pack(fill="x")
            canvas = tk.Canvas(panel, bg="#050505", highlightthickness=1, height=120, width=200)
            canvas.pack(fill="both", expand=True)
            canvas.bind("<Configure>", lambda _event: self._refresh_camera_overview())
            self._overview_tiles[channel] = [canvas, label, None]
        self._refresh_camera_overview()

    def _refresh_camera_overview(self):
        if not self._camera_overview or not self._camera_overview.winfo_exists():
            return
        for channel, tile in self._overview_tiles.items():
            image, metadata = self._camera_views.get(channel, (None, {}))
            tile[2] = self._draw_camera_thumbnail(tile[0], image)
            tile[1].configure(text=f"相机{channel} | {metadata.get('serial', '尚未取图')} | "
                                   f"帧 {metadata.get('frame_number', '-')}")
