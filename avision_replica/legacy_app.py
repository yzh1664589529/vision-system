"""Preserved Tk interface for historical regression checks; use app.py for Qt."""

from __future__ import annotations

import argparse
import copy
import json
import math
from queue import Empty, Queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import xml.etree.ElementTree as ET

import cv2
from PIL import Image, ImageTk

from engine import (
    APP_NAME,
    BUILD_VERSION,
    DetectionRun,
    ProgramSpec,
    WindowSpec,
    application_root,
    export_run,
    find_install_root,
    load_program,
    load_programs,
    read_image,
    run_program,
)
from recipe_editor import RecipeEditor, create_working_copy, is_working_copy, parameter_labels
from camera_ui import CameraUi
from camera_channels_ui import CameraChannelsUi
from operator_ui import OperatorUi


COLORS = {
    "bg": "#202124",
    "toolbar": "#2d2f31",
    "panel": "#292b2d",
    "panel_alt": "#171819",
    "border": "#4c4e50",
    "text": "#e6e6e6",
    "muted": "#a7aaad",
    "accent": "#5fa8d3",
    "ok": "#25d366",
    "ng": "#ff5c5c",
    "preview": "#f1c75b",
}


def _detection_worker(events, token, program, image, source_path, cancel_event):
    """Only plain data crosses the worker boundary; Tk stays on the main thread."""
    try:
        result = run_program(
            program, image, source_path=source_path, cancel_event=cancel_event,
            progress=lambda completed, total: events.put((token, "progress", (completed, total))),
        )
        events.put((token, "result", result))
    except Exception as exc:
        events.put((token, "error", f"{type(exc).__name__}: {exc}"))


class ReplicaApp(CameraChannelsUi, CameraUi, OperatorUi, tk.Tk):
    def __init__(self, runtime: Path | None = None):
        super().__init__()
        self.title(f"{APP_NAME} {BUILD_VERSION}")
        self.geometry("1500x900")
        self.minsize(1100, 700)
        self.configure(bg=COLORS["bg"])

        self.runtime = runtime or find_install_root()
        self.programs: list[ProgramSpec] = load_programs(self.runtime)
        self.current_program: ProgramSpec | None = None
        self.current_image = None
        self.current_image_path: Path | None = None
        self.current_run: DetectionRun | None = None
        self.photo = None
        self.edit_mode = False
        self.selected_window: WindowSpec | None = None
        self.run_state = "IDLE"
        self._closing = False
        self._worker = None
        self._cancel_event = threading.Event()
        self._events = Queue()
        self._run_token = 0
        self._input_revision = 0
        self._active_input_revision = 0
        self._poll_after_id = None
        self._redraw_after_id = None
        self._result_program = None
        self._result_image = None
        self._result_source_path = None
        self._extra_program_paths: set[Path] = set()
        self._guarded_menus = []
        self._guarded_buttons = []
        self._editor_buttons = []
        self._init_camera()
        self._init_operator()

        self._build_style()
        self._build_menu()
        self._build_toolbar()
        self._build_body()
        self._build_statusbar()
        self._populate_programs()
        self._select_initial_program()
        self._redraw_after_id = self.after(150, self._initial_redraw)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self._sync_controls()

    @property
    def _busy(self):
        return self.run_state in {"RUNNING", "CANCELLING"}

    def _initial_redraw(self):
        self._redraw_after_id = None
        if not self._closing:
            self._redraw_canvas()

    def _guard_idle(self, internal=False):
        if self._closing:
            return False
        if self._busy or self._camera_busy or (self._monitoring and not internal):
            self.status.config(text="采集或检测进行中，请等待完成或停止后再操作。")
            return False
        return True

    def _sync_controls(self):
        idle = not self._busy and not self._camera_busy and not self._monitoring and not self._closing
        for button in self._guarded_buttons:
            button.configure(state="normal" if idle else "disabled")
        for menu, index in self._guarded_menus:
            menu.entryconfigure(index, state="normal" if idle else "disabled")
        self.program_combo.configure(state="readonly" if idle else "disabled")
        self.stop_button.configure(state="normal" if self.run_state == "RUNNING" or self._camera_busy or self._monitoring else "disabled")
        editable = idle and self.current_program is not None and is_working_copy(self.current_program.path)
        for button in self._editor_buttons:
            button.configure(state="normal" if editable else "disabled")
        for control in self._operator_controls:
            control.configure(state="normal" if idle else "disabled")
        self._sync_camera_dialog()

    def _invalidate_result(self):
        self._camera_group_result = None
        self._input_revision += 1
        self.current_run = None
        self._result_program = self._result_image = self._result_source_path = None
        self.run_state = "IDLE"
        self._clear_results()

    def _build_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Dark.TCheckbutton", background=COLORS["panel"], foreground=COLORS["text"])
        style.configure("Compact.TButton", padding=(3, 2), background=COLORS["toolbar"],
                        foreground=COLORS["text"])
        style.configure("Dark.TNotebook", background=COLORS["panel"], borderwidth=0)
        style.configure("Dark.TNotebook.Tab", background=COLORS["toolbar"], foreground=COLORS["text"])
        style.map("Dark.TNotebook.Tab", background=[("selected", "#42464a")])
        style.configure("Compact.Horizontal.TProgressbar", thickness=8)
        style.configure(
            "Dark.TFrame",
            background=COLORS["panel"],
        )
        style.configure(
            "Dark.TLabel",
            background=COLORS["panel"],
            foreground=COLORS["text"],
        )
        style.configure(
            "Muted.TLabel",
            background=COLORS["panel"],
            foreground=COLORS["muted"],
        )
        style.configure(
            "Dark.TButton",
            background=COLORS["toolbar"],
            foreground=COLORS["text"],
            bordercolor=COLORS["border"],
            padding=(10, 6),
        )
        style.map("Dark.TButton", background=[("active", "#414447")])
        style.configure(
            "Dark.TCombobox",
            fieldbackground=COLORS["panel_alt"],
            background=COLORS["toolbar"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["text"],
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("disabled", COLORS["toolbar"]), ("readonly", COLORS["panel_alt"])],
            foreground=[("disabled", COLORS["muted"]), ("readonly", COLORS["text"])],
        )
        style.configure(
            "Dark.Treeview",
            background=COLORS["panel_alt"],
            fieldbackground=COLORS["panel_alt"],
            foreground=COLORS["text"],
            bordercolor=COLORS["border"],
            rowheight=26,
        )
        style.map("Dark.Treeview", background=[("selected", "#42657a")])
        style.configure(
            "Dark.TEntry",
            fieldbackground=COLORS["panel_alt"],
            foreground=COLORS["text"],
            insertcolor=COLORS["text"],
        )

    def _build_menu(self):
        menu = tk.Menu(self, bg=COLORS["toolbar"], fg=COLORS["text"], tearoff=False)
        file_menu = tk.Menu(menu, bg=COLORS["toolbar"], fg=COLORS["text"], tearoff=False)
        file_menu.add_command(label="打开图片", command=self._open_image)
        file_menu.add_command(label="打开工程目录", command=self._open_program_directory)
        file_menu.add_command(label="导出本次结果", command=self._export_result)
        file_menu.add_command(label="另存为工作副本", command=self._save_working_copy)
        file_menu.add_command(label="打开工作副本", command=self._open_working_copy)
        self._guarded_menus.extend((file_menu, i) for i in (0, 2, 3, 4))
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.destroy)
        menu.add_cascade(label="文件", menu=file_menu)

        system_menu = tk.Menu(menu, bg=COLORS["toolbar"], fg=COLORS["text"], tearoff=False)
        system_menu.add_command(label="运行配置", command=self._show_runtime_info)
        system_menu.add_command(label="刷新工程", command=self._refresh_programs)
        system_menu.add_command(label="相机设置", command=self._show_camera_dialog)
        self._guarded_menus.append((system_menu, 1))
        menu.add_cascade(label="系统", menu=system_menu)

        program_menu = tk.Menu(menu, bg=COLORS["toolbar"], fg=COLORS["text"], tearoff=False)
        program_menu.add_command(label="加载当前工程", command=self._load_selected_program)
        program_menu.add_command(label="执行离线检测", command=self._run_once)
        self._guarded_menus.extend((program_menu, i) for i in (0, 1))
        menu.add_cascade(label="程序", menu=program_menu)

        tools_menu = tk.Menu(menu, bg=COLORS["toolbar"], fg=COLORS["text"], tearoff=False)
        tools_menu.add_command(label="切换编辑视图", command=self._toggle_edit)
        tools_menu.add_command(label="查看原始 XML", command=self._show_xml)
        tools_menu.add_command(label="原图 / 结果分屏", command=self._toggle_split)
        tools_menu.add_command(label="相机取图", command=self._capture_camera)
        self._guarded_menus.append((tools_menu, 0))
        menu.add_cascade(label="工具", menu=tools_menu)

        ai_menu = tk.Menu(menu, bg=COLORS["toolbar"], fg=COLORS["text"], tearoff=False)
        ai_menu.add_command(label="模型列表", command=self._show_models)
        menu.add_cascade(label="人工智能", menu=ai_menu)
        communications = tk.Menu(menu, bg=COLORS["toolbar"], fg=COLORS["text"], tearoff=False)
        communications.add_command(label="相机列表 / 相机设置", command=self._show_camera_dialog)
        communications.add_command(label="直播模式", command=self._preview_camera)
        communications.add_separator()
        communications.add_command(label="PLC / MES（未接入）", state="disabled")
        menu.add_cascade(label="通信", menu=communications)
        menu.add_command(label="帮助", command=self._show_about)
        self.config(menu=menu)

    def _build_toolbar(self):
        toolbar = tk.Frame(self, bg=COLORS["toolbar"], height=104)
        toolbar.grid(row=1, column=0, sticky="ew")
        toolbar.grid_propagate(False)
        self.toolbar = toolbar
        actions_row = tk.Frame(toolbar, bg=COLORS["toolbar"])
        actions_row.pack(fill="x")
        self._actions_row = actions_row
        self._editor_toolbar = tk.Frame(toolbar, bg=COLORS["toolbar"])
        program_row = tk.Frame(toolbar, bg=COLORS["toolbar"])
        program_row.pack(fill="x")
        actions = [
            ("启动", "start", self._start),
            ("停止", "stop", self._stop),
            ("复位", "reset", self._reset),
            ("打开相机", "open-camera", self._open_cameras),
            ("关闭相机", "close-camera", self._disconnect_all_cameras),
            ("手动测试", "manual", self._manual_test),
            ("条码", "barcode", self._focus_barcode),
            ("分屏", "split", self._toggle_split),
            ("相机1", "camera1", self._show_camera_selector),
            ("编辑", "edit", self._toggle_edit),
        ]
        for label, icon, command in actions:
            image = self._toolbar_icon(icon)
            button = ttk.Button(actions_row, text=label, image=image or "", compound="top",
                                width=7, command=command, style="Dark.TButton")
            button.pack(side="left", padx=(6 if label == "启动" else 1, 1), pady=4)
            if command == self._stop:
                self.stop_button = button
            elif command != self._show_camera_dialog:
                self._guarded_buttons.append(button)
            if command == self._show_camera_selector:
                self._camera_switch_button = button
        for label, icon, command in (
            ("全部测试", "test-all", self._run_once),
            ("打开图片", "import-image", self._open_image),
            ("工作副本", "save", self._save_working_copy),
            ("管理模板", "templates", self._manage_templates),
            ("修改窗口", "modify", self._edit_window),
            ("查看配方", "program", self._show_xml),
            ("分屏", "split", self._toggle_split),
            ("返回", "return", self._toggle_edit),
        ):
            button = ttk.Button(self._editor_toolbar, text=label, image=self._toolbar_icon(icon) or "",
                                compound="top", width=7, command=command, style="Dark.TButton")
            button.pack(side="left", padx=2, pady=4)
            if command in {self._manage_templates, self._edit_window}:
                self._editor_buttons.append(button)
            else:
                self._guarded_buttons.append(button)

        ttk.Label(program_row, text="检测程序", style="Muted.TLabel").pack(side="left", padx=(10, 6))
        self.program_var = tk.StringVar()
        self.program_combo = ttk.Combobox(
            program_row,
            textvariable=self.program_var,
            state="readonly",
            width=52,
            style="Dark.TCombobox",
        )
        self.program_combo.pack(side="left", fill="x", expand=True, padx=(0, 12), pady=(0, 8))
        self.program_combo.bind("<<ComboboxSelected>>", lambda _event: self._load_selected_program())
        ttk.Label(program_row, textvariable=self._camera_status_var, style="Muted.TLabel",
                  width=20, anchor="e").pack(side="right", padx=(0, 10))

    def _build_body(self):
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)
        body = ttk.Frame(self, style="Dark.TFrame")
        body.grid(row=2, column=0, sticky="nsew")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=1)
        self.body = body

        self.left = ttk.Frame(body, style="Dark.TFrame", width=275)
        self.left.grid(row=0, column=0, sticky="nsew")
        self.left.grid_propagate(False)
        self.left.pack_propagate(False)
        self._build_left_panel()

        center = ttk.Frame(body, style="Dark.TFrame")
        self._image_panel = center
        center.grid(row=0, column=1, sticky="nsew")
        center.grid_rowconfigure(0, weight=1)
        center.grid_columnconfigure(0, weight=1, uniform="images")
        self.canvas = tk.Canvas(
            center,
            background="#050505",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.canvas.bind("<Configure>", lambda _event: self._redraw_canvas())
        self.canvas.bind("<Motion>", self._canvas_pixel)
        self._split_canvas = tk.Canvas(center, background="#050505", highlightthickness=1,
                                      highlightbackground=COLORS["border"])
        self._split_canvas.bind("<Configure>", lambda _event: self._redraw_split())

        self.right = ttk.Frame(body, style="Dark.TFrame", width=340)
        self.right.grid(row=0, column=2, sticky="nsew")
        self.right.grid_propagate(False)
        self.right.pack_propagate(False)
        self._build_right_panel()
        self.left.grid_remove()

    def _build_left_panel(self):
        title = tk.Label(
            self.left,
            text="编辑器",
            bg=COLORS["toolbar"],
            fg=COLORS["text"],
            anchor="w",
            padx=10,
            pady=7,
        )
        title.pack(fill="x")
        copy_button = ttk.Button(
            self.left, text="另存为工作副本", command=self._save_working_copy, style="Dark.TButton")
        copy_button.pack(fill="x", padx=6, pady=4)
        self._guarded_buttons.append(copy_button)
        for text, command in (("修改窗口属性", self._edit_window), ("管理模板", self._manage_templates)):
            button = ttk.Button(self.left, text=text, command=command, style="Dark.TButton")
            button.pack(fill="x", padx=6, pady=2)
            self._editor_buttons.append(button)
        self.window_tree = ttk.Treeview(
            self.left,
            columns=("type", "algorithm"),
            show="headings",
            style="Dark.Treeview",
            height=6,
        )
        self.window_tree.heading("type", text="窗口")
        self.window_tree.heading("algorithm", text="算子")
        self.window_tree.column("type", width=70, anchor="center")
        self.window_tree.column("algorithm", width=145, anchor="w")
        self.window_tree.pack(fill="both", expand=False, padx=6, pady=6)
        self.window_tree.bind("<<TreeviewSelect>>", self._on_window_selected)

        prop_title = tk.Label(
            self.left,
            text="窗口属性",
            bg=COLORS["toolbar"],
            fg=COLORS["text"],
            anchor="w",
            padx=10,
            pady=7,
        )
        prop_title.pack(fill="x")
        self.properties = ttk.Treeview(
            self.left,
            columns=("value",),
            show="tree headings",
            style="Dark.Treeview",
        )
        self.properties.heading("#0", text="Property")
        self.properties.heading("value", text="Value")
        self.properties.column("#0", width=115)
        self.properties.column("value", width=108)
        self.properties.pack(fill="both", expand=True, padx=6, pady=6)

    def _build_right_panel(self):
        header = tk.Frame(self.right, bg=COLORS["toolbar"])
        header.pack(fill="x")
        tk.Label(
            header,
            text="基板信息",
            bg=COLORS["toolbar"],
            fg=COLORS["text"],
            anchor="w",
            padx=10,
            pady=7,
        ).pack(fill="x")

        self.state_label = tk.Label(
            self.right,
            text="STOP",
            bg=COLORS["panel"],
            fg=COLORS["ok"],
            font=("Segoe UI", 42, "bold"),
            pady=2,
        )
        self.state_label.pack(fill="x")
        self.step_label = tk.Label(
            self.right,
            text="离线预览",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 16, "bold"),
        )
        self.step_label.pack(fill="x", pady=(0, 4))
        self.progress = ttk.Progressbar(self.right, mode="determinate", maximum=1, value=0,
                                       style="Compact.Horizontal.TProgressbar")
        self.progress.pack(fill="x", padx=10, pady=(0, 4))

        form = tk.Frame(self.right, bg=COLORS["panel"])
        form.pack(fill="x", padx=10)
        self.barcode_var = tk.StringVar()
        self.task_var = tk.StringVar()
        self._form_row(form, "任务号", self.task_var)
        self._form_row(form, "条码", self.barcode_var)
        self._build_barcode_rules(self.right)
        self._build_information_tabs(self.right)

        result_title = tk.Label(
            self.right,
            text="检测结果",
            bg=COLORS["toolbar"],
            fg=COLORS["text"],
            anchor="w",
            padx=10,
            pady=7,
        )
        self.result_tree = ttk.Treeview(
            self.result_frame,
            columns=("algorithm", "result", "metric", "area"),
            show="headings",
            style="Dark.Treeview",
            height=4,
        )
        self.result_tree.heading("algorithm", text="算法")
        self.result_tree.heading("result", text="结果")
        self.result_tree.heading("metric", text="数值")
        self.result_tree.heading("area", text="面积")
        self.result_tree.column("algorithm", width=140)
        self.result_tree.column("result", width=65, anchor="center")
        self.result_tree.column("metric", width=60, anchor="e")
        self.result_tree.column("area", width=60, anchor="e")
        self.result_tree.pack(fill="both", expand=True)
        result_scroll = ttk.Scrollbar(self.result_frame, command=self.result_tree.yview)
        result_scroll.pack(side="right", fill="y")
        self.result_tree.pack_configure(side="left")
        self.result_tree.configure(yscrollcommand=result_scroll.set)
        self.result_tree.bind("<Double-1>", self._show_selected_output)

        log_title = tk.Label(
            self.right,
            text="日志",
            bg=COLORS["toolbar"],
            fg=COLORS["text"],
            anchor="w",
            padx=10,
            pady=7,
        )
        log_title.pack(fill="x", pady=(2, 0))
        self.log = tk.Text(
            self.right,
            height=10,
            bg=COLORS["panel_alt"],
            fg=COLORS["muted"],
            insertbackground=COLORS["text"],
            relief="flat",
            state="disabled",
            wrap="word",
        )
        self.log.pack(fill="both", expand=True, padx=6, pady=6)

    def _form_row(self, parent, label: str, variable):
        row = tk.Frame(parent, bg=COLORS["panel"])
        row.pack(fill="x", pady=1)
        tk.Label(row, text=label, width=8, anchor="w", bg=COLORS["panel"], fg=COLORS["muted"]).pack(side="left")
        field = tk.Entry(row, textvariable=variable, width=12, bg=COLORS["panel_alt"],
                         fg=COLORS["text"], insertbackground=COLORS["text"])
        field.pack(side="left", fill="x", expand=True, padx=(4, 4))
        clear = tk.Button(row, text="清空", command=lambda: field.delete(0, "end"),
                          bg=COLORS["toolbar"], fg=COLORS["text"], relief="flat", pady=1)
        clear.pack(side="right")
        self._operator_controls.extend((field, clear))
        if variable is self.barcode_var:
            self.barcode_entry = field
            field.bind("<Return>", self._barcode_enter)
            disabled = ttk.Checkbutton(row, text="禁用Enter", variable=self._barcode_rules["disable_enter"],
                                       style="Dark.TCheckbutton")
            disabled.pack(side="right")
            self._operator_controls.append(disabled)

    def _build_statusbar(self):
        self.status = tk.Label(
            self,
            text="准备就绪",
            bg=COLORS["toolbar"],
            fg=COLORS["muted"],
            anchor="w",
            padx=8,
            pady=5,
        )
        self.status.grid(row=3, column=0, sticky="ew")

    def _populate_programs(self):
        names = [program.name for program in self.programs]
        self._program_labels = [
            f"{program.name} | {program.path.parent}" if names.count(program.name) > 1 else program.name
            for program in self.programs
        ]
        self.program_combo["values"] = self._program_labels
        if not names:
            self.program_var.set("未找到 Prog.xml")

    def _refresh_programs(self):
        if not self._guard_idle():
            return
        selected = self.current_program.path if self.current_program else None
        self.runtime = self.runtime or find_install_root()
        self.programs = load_programs(self.runtime)
        known = {program.path.resolve() for program in self.programs}
        for path in sorted(self._extra_program_paths):
            if path.resolve() not in known:
                try:
                    self.programs.append(load_program(path))
                except (OSError, ValueError, ET.ParseError) as exc:
                    self._append_log(f"工作副本未能刷新：{path} | {exc}")
        self._populate_programs()
        if not self.programs:
            self.current_program = None
            self.current_image = None
            self.current_image_path = None
            self._invalidate_result()
            self._populate_window_tree()
            self._redraw_canvas()
            self.status.config(text="未找到可加载的 Prog.xml")
            self._append_log("刷新完成：未找到检测工程。")
            return
        preferred = next((item for item in self.programs if item.path == selected), None)
        if preferred is None:
            preferred = next((item for item in self.programs if item.image_path), self.programs[0])
        self.program_var.set(preferred.name)
        self._load_program(preferred)
        self._append_log("检测工程列表已刷新。")

    def _select_initial_program(self):
        if not self.programs:
            self._append_log("未找到可加载的检测工程。")
            return
        preferred = next(
            (p for p in self.programs if p.name == "AP162E" and p.image_path),
            next((p for p in self.programs if p.image_path), self.programs[0]),
        )
        self.program_var.set(preferred.name)
        self._load_program(preferred)

    def _load_selected_program(self):
        if not self._guard_idle():
            if self.current_program:
                self._set_program_selection(self.current_program)
            return
        selected = self.program_var.get()
        program = next((item for item, label in zip(self.programs, self._program_labels)
                        if label == selected), None)
        if program:
            self._load_program(program)

    def _set_program_selection(self, program):
        for index, item in enumerate(self.programs):
            if item.path == program.path:
                self.program_combo.current(index)
                break

    def _load_program(self, program: ProgramSpec):
        if not self._guard_idle():
            return
        self.current_program = program
        self._capture_context = None
        self._refresh_program_info()
        self._set_program_selection(program)
        self._invalidate_result()
        self.current_image_path = program.image_path
        self.current_image = read_image(program.image_path) if program.image_path else None
        self._populate_window_tree()
        self._sync_controls()
        self._redraw_canvas()
        if self.current_image is None:
            self.status.config(text=f"已加载 {program.name}，未找到可读样例图")
            self._append_log(f"工程已加载：{program.name}，没有可读样例图。")
        else:
            height, width = self.current_image.shape[:2]
            self.status.config(text=f"已加载 {program.name} | {width} x {height} | {len(program.windows)} 个窗口")
            self._append_log(f"工程已加载：{program.name}，窗口 {len(program.windows)} 个。")
            self._append_log(f"样例图：{self.current_image_path.name}")

    def _populate_window_tree(self):
        self.selected_window = None
        for item in self.window_tree.get_children():
            self.window_tree.delete(item)
        for item in self.properties.get_children():
            self.properties.delete(item)
        if not self.current_program:
            return
        for spec in self.current_program.windows:
            self.window_tree.insert("", "end", iid=str(spec.index), values=(spec.index, spec.preprocess_operator))

    def _on_window_selected(self, _event=None):
        if not self.current_program:
            return
        selection = self.window_tree.selection()
        if not selection:
            return
        index = int(selection[0])
        self.selected_window = next((item for item in self.current_program.windows if item.index == index), None)
        for item in self.properties.get_children():
            self.properties.delete(item)
        if not self.selected_window:
            return
        spec = self.selected_window
        data = [
            ("编号", spec.index),
            ("定位", spec.match_operator),
            ("预处理", spec.preprocess_operator),
            ("启用", "是" if spec.enabled else "否"),
            ("X1", spec.rect[0]),
            ("Y1", spec.rect[1]),
            ("X2", spec.rect[2]),
            ("Y2", spec.rect[3]),
            ("参数", ", ".join(f"{value:g}" for value in spec.parameters[:3])),
            ("模板", spec.template_path.name if spec.template_path else "无"),
            ("模板数量", len(spec.template_paths) or int(spec.template_path is not None)),
        ]
        for key, value in data:
            self.properties.insert("", "end", text=key, values=(value,))
        self._redraw_canvas()

    def _open_image(self):
        if not self._guard_idle():
            return
        path = filedialog.askopenfilename(
            title="打开检测图片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("所有文件", "*.*")]
        )
        if not path:
            return
        image = read_image(Path(path))
        if image is None:
            messagebox.showerror("打开失败", "无法读取该图片。")
            return
        self.current_image_path = Path(path)
        self.current_image = image
        self._capture_context = None
        self._invalidate_result()
        self._redraw_canvas()
        self._append_log(f"已打开图片：{self.current_image_path.name}")

    def _open_program_directory(self):
        if not self.current_program:
            return
        try:
            import os
            os.startfile(self.current_program.path.parent)
        except OSError as exc:
            messagebox.showerror("打开失败", str(exc))

    def _run_once(self, internal=False):
        if not self._guard_idle(internal=internal):
            return
        if not self.current_program or self.current_image is None:
            self._end_monitoring()
            messagebox.showinfo("无法检测", "请先选择工程并打开图片或从相机取图。")
            return
        if self._capture_context and not self._camera_recipe_supported():
            self._end_monitoring()
            return
        if self._capture_context:
            from camera_group import camera_channels
            if camera_channels(self.current_program) != [self._camera_channel]:
                self._capture_camera(detect=True, internal=internal)
                return
        try:
            barcode = self._validated_barcode()
        except ValueError as exc:
            self._end_monitoring()
            messagebox.showerror("条码校验失败", str(exc), parent=self)
            return
        self._invalidate_result()
        self._result_acquisition = copy.deepcopy(self._capture_context or {})
        self._operator_snapshot = {"task": self.task_var.get(), "barcode": barcode,
                                   "raw_barcode": self.barcode_var.get()}
        self._result_program = copy.deepcopy(self.current_program)
        if self._capture_context:
            from camera_group import program_for_channel
            self._result_program = program_for_channel(self.current_program, self._camera_channel)
        self._result_image = self.current_image.copy()
        self._result_source_path = self.current_image_path
        self._active_input_revision = self._input_revision
        self._cancel_event = threading.Event()
        self._run_token += 1
        self.run_state = "RUNNING"
        self.state_label.config(text="RUNNING", fg=COLORS["accent"], font=("Segoe UI", 27, "bold"))
        self.step_label.config(text="相机图片检测" if self._result_acquisition else "单次离线检测")
        self.status.config(text=f"正在检测：{self._result_source_path or '内存图片'}")
        self.progress.configure(maximum=max(1, sum(w.enabled for w in self.current_program.windows)), value=0)
        self._sync_controls()
        self._worker = threading.Thread(
            target=_detection_worker,
            args=(self._events, self._run_token, self._result_program,
                  self._result_image, self._result_source_path, self._cancel_event),
            name=f"offline-detection-{self._run_token}", daemon=True,
        )
        try:
            self._worker.start()
        except RuntimeError as exc:
            self._finish_error(str(exc))
            return
        self._poll_after_id = self.after(30, self._poll_worker)

    def _poll_worker(self):
        self._poll_after_id = None
        if self._closing:
            return
        for _ in range(100):
            try:
                token, kind, payload = self._events.get_nowait()
            except Empty:
                break
            if token != self._run_token or not self._busy:
                continue
            if self._active_input_revision != self._input_revision:
                self._stop()
                if kind in {"result", "error"}:
                    self._finish_error("输入已改变，已丢弃旧检测结果。")
                continue
            if kind == "progress":
                completed, total = payload
                self.progress.configure(maximum=max(1, total), value=completed)
                self.step_label.config(text=f"{'正在取消' if self.run_state == 'CANCELLING' else '离线检测'} {completed}/{total}")
            elif kind == "error":
                self._finish_error(payload)
            elif kind == "result":
                if self._cancel_event.is_set() or self.run_state == "CANCELLING":
                    if payload.overall != "CANCELLED":
                        payload.overall = "CANCELLED"
                        payload.limitations = [*payload.limitations, "用户取消，本次结果不作为完成检测。"]
                self.current_run = payload
                payload.acquisition = copy.deepcopy(self._result_acquisition or {})
                payload.operator = copy.deepcopy(self._operator_snapshot)
                self.run_state = payload.overall
                self._show_run_result()
                self._sync_controls()
                if self._monitoring:
                    self._monitor_after_id = self.after(100, self._next_camera_inspection)
        if self._busy:
            self._poll_after_id = self.after(30, self._poll_worker)

    def _finish_error(self, message):
        self._end_monitoring()
        self.current_run = None
        self._result_program = self._result_image = self._result_source_path = None
        self.run_state = "ERROR"
        self.state_label.config(text="ERROR", fg=COLORS["ng"])
        self.step_label.config(text="离线检测失败")
        self.status.config(text=message)
        self._append_log(message)
        self._sync_controls()

    def _show_run_result(self, count=True):
        if count:
            self._count_result()
        self.state_label.config(
            text=self.current_run.overall,
            fg={"OK": COLORS["ok"], "NG": COLORS["ng"], "PREVIEW": COLORS["preview"]}.get(self.current_run.overall, COLORS["muted"]),
            font=("Segoe UI", 27 if len(self.current_run.overall) > 7 else 42, "bold"),
        )
        self.step_label.config(text={
            "CANCELLED": "检测已取消", "SKIP": "已跳过（未检测）",
        }.get(self.current_run.overall, f"第{self._inspection_count}次"
              f"{'相机' if self.current_run.acquisition else '离线'}检测"))
        for record in self.current_run.records:
            self.result_tree.insert(
                "",
                "end",
                values=(
                    record.match_operator,
                    record.result,
                    "" if record.metric is None else f"{record.metric:.1f}",
                    "" if record.defect_area is None or record.defect_area < 0 else f"{record.defect_area:.1f}",
                ),
            )
            self._append_log(f"窗口 {record.index}: {record.result} | {record.message}")
            if record.selected_template:
                self._append_log(f"  模板：{record.selected_template.name}，尝试 {len(record.attempts)} 张")
            for check in record.checks:
                state = {True: "通过", False: "未通过", None: "未计算"}[check["passed"]]
                value = "无" if check["value"] is None else f'{check["value"]:.2f}'
                self._append_log(
                    f'  {check["label"]}：{value}，范围 '
                    f'{check["lower"]:g}..{check["upper"]:g}，{state}'
                )
        for limitation in self.current_run.limitations:
            self._append_log(f"检测范围提示：{limitation}")
        self.status.config(text=(
            f"{self._result_program.name} | {self.current_run.overall} | "
            + ("；".join(self.current_run.limitations) if self.current_run.limitations
               else f"{len(self.current_run.records)} 个窗口")
        ))
        self._redraw_canvas()

    def _selected_record(self):
        if not self.current_run:
            return None
        selection = self.result_tree.selection()
        if not selection:
            return None
        position = self.result_tree.index(selection[0])
        if position < 0 or position >= len(self.current_run.records):
            return None
        return self.current_run.records[position]

    def _show_selected_output(self, _event=None):
        record = self._selected_record()
        if record is None or record.output is None:
            messagebox.showinfo("窗口输出", "请先执行离线检测，并选择有输出的窗口。")
            return
        output = record.output
        if output.ndim == 2:
            preview = cv2.cvtColor(output, cv2.COLOR_GRAY2RGB)
        else:
            preview = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(preview)
        pil.thumbnail((1000, 720), Image.Resampling.LANCZOS)
        dialog = tk.Toplevel(self)
        dialog.title(f"窗口 {record.index} 输出 - {record.preprocess_operator}")
        dialog.configure(bg=COLORS["panel_alt"])
        dialog.geometry(f"{max(420, pil.width + 30)}x{max(320, pil.height + 70)}")
        photo = ImageTk.PhotoImage(pil)
        label = tk.Label(dialog, image=photo, bg=COLORS["panel_alt"])
        label.image = photo
        label.pack(expand=True, fill="both", padx=12, pady=(12, 4))
        tk.Label(
            dialog,
            text=f"窗口 {record.index} | {record.preprocess_operator} | 输出尺寸 {output.shape}",
            bg=COLORS["panel_alt"],
            fg=COLORS["muted"],
        ).pack(fill="x", padx=12, pady=(0, 10))

    def _export_result(self):
        if not self._guard_idle():
            return
        if self._camera_group_result is not None:
            from camera_group import export_camera_group
            try:
                path = export_camera_group(application_root() / "测试与验证" / "相机输出",
                                           self._camera_group_result)
            except (OSError, ValueError) as exc:
                messagebox.showerror("导出失败", str(exc), parent=self)
                return
            self._append_log(f"多相机结果已导出：{path}")
            messagebox.showinfo("导出完成", f"多相机原图和检测结果已写入：\n{path.parent}", parent=self)
            return None, path
        if self._result_program is None or self._result_image is None or self.current_run is None:
            messagebox.showinfo("无法导出", "请先执行一次离线检测。")
            return
        if self.current_run.overall == "CANCELLED":
            messagebox.showinfo("无法导出", "本次检测已取消，请重新检测后导出完整结果。")
            return
        default_dir = application_root() / "测试与验证" / "离线输出"
        try:
            image_path, json_path = export_run(
                default_dir,
                self._result_program,
                self.current_run,
                self._result_image,
            )
        except (OSError, ValueError) as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        self._append_log(f"已导出标注图：{image_path.name}")
        self._append_log(f"已导出结果 JSON：{json_path.name}")
        messagebox.showinfo("导出完成", f"文件已写入：\n{json_path.parent}\n\n{image_path.name}\n{json_path.name}")
        return image_path, json_path

    def _clear_results(self):
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)
        self.state_label.config(text="STOP", fg=COLORS["ok"], font=("Segoe UI", 42, "bold"))
        self.step_label.config(text="离线预览")
        self.progress.configure(value=0)

    def _redraw_canvas(self):
        if self._closing or not hasattr(self, "canvas"):
            return
        self.canvas.delete("all")
        self._redraw_split()
        if self.current_image is None:
            self.canvas.create_text(
                max(10, self.canvas.winfo_width() // 2),
                max(10, self.canvas.winfo_height() // 2),
                text="未加载图片",
                fill=COLORS["muted"],
                font=("Segoe UI", 18),
            )
            return
        image = cv2.cvtColor(self._display_camera_image(self.current_image), cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(image)
        max_width = max(100, self.canvas.winfo_width() - 12)
        max_height = max(100, self.canvas.winfo_height() - 12)
        scale = min(max_width / pil.width, max_height / pil.height, 1.0)
        if scale < 1:
            pil = pil.resize((max(1, int(pil.width * scale)), max(1, int(pil.height * scale))), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(pil)
        x = self.canvas.winfo_width() // 2
        y = self.canvas.winfo_height() // 2
        self.canvas.create_image(x, y, image=self.photo, anchor="center")
        origin_x = x - pil.width / 2
        origin_y = y - pil.height / 2
        source_h, source_w = self.current_image.shape[:2]
        sx = pil.width / source_w
        sy = pil.height / source_h
        records = self.current_run.records if self.current_run else []
        record_by_index = {record.index: record for record in records}
        if self.current_program:
            for spec in self.current_program.windows:
                if self._capture_context and spec.camera != self._camera_channel:
                    continue
                record = record_by_index.get(spec.index)
                rectangle = record.rect if record else spec.rect
                if len(rectangle) != 4 or not all(math.isfinite(value) for value in rectangle):
                    continue
                left, top, right, bottom = (int(round(value)) for value in rectangle)
                if left >= source_w or top >= source_h or right <= 0 or bottom <= 0:
                    continue
                x1 = origin_x + left * sx
                y1 = origin_y + top * sy
                x2 = origin_x + right * sx
                y2 = origin_y + bottom * sy
                color = COLORS["accent"]
                if record:
                    color = {"OK": COLORS["ok"], "NG": COLORS["ng"], "PREVIEW": COLORS["preview"],
                             "SKIP": COLORS["muted"]}.get(record.result, color)
                if self.selected_window and self.selected_window.index == spec.index:
                    color = "#ffffff"
                self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=2,
                                             dash=(3, 3) if not spec.enabled or (
                                                 record and record.result == "SKIP") else ())
                if self.edit_mode or record:
                    self.canvas.create_text(x1 + 4, y1 + 4, text=str(spec.index), anchor="nw", fill=color, font=("Segoe UI", 10, "bold"))

    def _toggle_edit(self):
        if not self._guard_idle():
            return
        self.edit_mode = not self.edit_mode
        if self.edit_mode:
            self._actions_row.pack_forget()
            self._editor_toolbar.pack(fill="x", before=self.program_combo.master)
            self.left.grid()
            writable = self.current_program and is_working_copy(self.current_program.path)
            self.status.config(text="工作副本编辑" if writable else "原配方只读；另存为工作副本后可编辑。")
        else:
            self._editor_toolbar.pack_forget()
            self._actions_row.pack(fill="x", before=self.program_combo.master)
            self.left.grid_remove()
            self.status.config(text="运行视图")
        self._redraw_canvas()

    def _register_working_copy(self, program):
        self._extra_program_paths.add(program.path.resolve())
        self.programs = [item for item in self.programs if item.path.resolve() != program.path.resolve()]
        self.programs.append(program)
        self._populate_programs()
        self._load_program(program)

    def _save_working_copy(self):
        if not self._guard_idle() or self.current_program is None:
            return
        try:
            directory = application_root() / "工作副本"
            directory.mkdir(parents=True, exist_ok=True)
            destination = filedialog.asksaveasfilename(
                parent=self, title="另存为工作副本：指定新文件夹名称",
                initialdir=str(directory), initialfile=f"{self.current_program.name}-copy",
            )
            if not destination:
                return
            editor = create_working_copy(self.current_program.path, Path(destination))
        except (OSError, ValueError, ET.ParseError) as exc:
            messagebox.showerror("副本创建失败", str(exc), parent=self)
            return
        # Keep the manually loaded offline image when switching to its recipe copy.
        image, path = self.current_image, self.current_image_path
        acquisition = copy.deepcopy(self._capture_context)
        self._register_working_copy(editor.program)
        if image is not None:
            self.current_image, self.current_image_path = image, path
            self._capture_context = acquisition
        if not self.edit_mode:
            self._toggle_edit()
        self._redraw_canvas()
        self._append_log(f"已创建并选中工作副本：{editor.path}")
        self.status.config(text=f"工作副本：{editor.path.parent}")
        return editor.path

    def _open_working_copy(self):
        if not self._guard_idle():
            return
        path = filedialog.askopenfilename(
            parent=self, title="打开工作副本 Prog.xml",
            initialdir=str(application_root() / "工作副本"),
            filetypes=[("配方", "*.xml")],
        )
        if not path:
            return
        try:
            editor = RecipeEditor(Path(path))
            if not editor.is_working_copy:
                raise ValueError("该配方不是本程序创建的工作副本，请先使用“另存为工作副本”。")
            self._register_working_copy(editor.program)
        except (OSError, ValueError, ET.ParseError) as exc:
            messagebox.showerror("打开副本失败", str(exc), parent=self)

    def _selected_editor(self):
        if not self._guard_idle() or not self.current_program:
            return None
        if not self.selected_window:
            messagebox.showinfo("选择窗口", "请先选择要修改的窗口。", parent=self)
            return None
        try:
            editor = RecipeEditor(self.current_program.path)
            if not editor.is_working_copy:
                raise ValueError("原配方只读，请先另存为工作副本。")
            return editor
        except (OSError, ValueError, ET.ParseError) as exc:
            messagebox.showerror("无法编辑", str(exc), parent=self)
            return None

    def _editor_changed(self, editor, ordinal):
        self.current_program = editor.program
        self.programs = [editor.program if item.path == editor.path else item for item in self.programs]
        self._invalidate_result()
        self._populate_window_tree()
        self.window_tree.selection_set(str(ordinal))
        self._on_window_selected()
        self._sync_controls()
        self._append_log(f"已保存工作副本：窗口 {ordinal} | {editor.path}")
        self.status.config(text="工作副本已保存，请重新检测。")

    def _edit_window(self):
        editor = self._selected_editor()
        if editor is None:
            return
        spec = self.selected_window
        dialog = tk.Toplevel(self)
        dialog.title(f"窗口 {spec.index} - 工作副本")
        dialog.geometry("720x700")
        dialog.minsize(600, 600)
        dialog.configure(bg=COLORS["panel"])
        dialog.transient(self)
        dialog.grab_set()
        form = ttk.Frame(dialog, style="Dark.TFrame", padding=12)
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)
        variables = {}
        for row, (name, value) in enumerate(zip(("X1", "Y1", "X2", "Y2"), spec.rect)):
            ttk.Label(form, text=name, style="Dark.TLabel").grid(row=row, column=0, sticky="w", pady=3)
            variables[name] = tk.StringVar(dialog, value=f"{value:g}")
            ttk.Entry(form, textvariable=variables[name]).grid(row=row, column=1, sticky="ew", padx=8)
        enabled = tk.BooleanVar(dialog, value=spec.enabled)
        ttk.Checkbutton(form, text="复刻版启用此窗口", variable=enabled).grid(row=4, column=1, sticky="w", pady=6)
        match = tk.StringVar(dialog, value=spec.match_operator)
        preprocess = tk.StringVar(dialog, value=spec.preprocess_operator)
        for row, title, variable, choices in (
            (5, "检测算子", match, sorted({spec.match_operator, "AVERAGE", "TemplateMatch",
                                        "TemplateMatchShift", "CONTRAST_ANGLE", "CONTRAST_SIFT"})),
            (6, "预处理算子", preprocess, sorted({w.preprocess_operator for w in self.current_program.windows}
                                               | {"PRIMAL"})),
        ):
            ttk.Label(form, text=title, style="Dark.TLabel").grid(row=row, column=0, sticky="w", pady=4)
            ttk.Combobox(form, textvariable=variable, values=choices).grid(row=row, column=1, sticky="ew", padx=8)
        parameters_frame = ttk.Frame(dialog, style="Dark.TFrame", padding=(12, 0))
        parameters_frame.pack(fill="both", expand=True)
        parameters_frame.columnconfigure(0, weight=1)
        parameters_frame.rowconfigure(0, weight=1)
        table = ttk.Treeview(parameters_frame, columns=("field", "meaning", "value"),
                             show="headings", style="Dark.Treeview", selectmode="browse")
        for key, title, width in (("field", "参数", 65), ("meaning", "含义", 320), ("value", "数值", 140)):
            table.heading(key, text=title)
            table.column(key, width=width)
        table.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(parameters_frame, orient="vertical", command=table.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        table.configure(yscrollcommand=scrollbar.set)
        fields = spec.raw_app_data.split(",")[15:]
        edits = {}

        def populate(_event=None):
            selected = table.selection()
            table.delete(*table.get_children())
            for index, label in parameter_labels(match.get()).items():
                value = edits.get(index, fields[index] if index < len(fields) else "")
                table.insert("", "end", iid=str(index), values=(f"p{index}", label, value))
            if selected and table.exists(selected[0]):
                table.selection_set(selected[0])

        populate()
        entry_row = ttk.Frame(dialog, style="Dark.TFrame", padding=12)
        entry_row.pack(fill="x")
        selected_parameter = tk.StringVar(dialog, value="选择参数")
        parameter_value = tk.StringVar(dialog)
        ttk.Label(entry_row, textvariable=selected_parameter, style="Dark.TLabel", width=14).pack(side="left")
        value_entry = ttk.Entry(entry_row, textvariable=parameter_value)
        value_entry.pack(side="left", fill="x", expand=True, padx=6)

        def select_parameter(_event=None):
            selection = table.selection()
            if selection:
                index = int(selection[0])
                selected_parameter.set(f"p{index}")
                parameter_value.set(str(edits.get(index, fields[index] if index < len(fields) else "")))

        def set_parameter(_event=None):
            selection = table.selection()
            if not selection:
                return
            try:
                value = float(parameter_value.get())
                if not math.isfinite(value):
                    raise ValueError("参数必须为有限数值。")
            except ValueError as exc:
                messagebox.showerror("参数无效", str(exc), parent=dialog)
                return
            index = int(selection[0])
            edits[index] = value
            table.set(selection[0], "value", f"{value:g}")

        table.bind("<<TreeviewSelect>>", select_parameter)
        value_entry.bind("<Return>", set_parameter)
        ttk.Button(entry_row, text="设置数值", command=set_parameter).pack(side="right")
        match.trace_add("write", lambda *_args: populate())
        footer = ttk.Frame(dialog, style="Dark.TFrame", padding=12)
        footer.pack(fill="x")

        def save():
            if not self._guard_idle():
                return
            # Include a value still being typed when Save is pressed.
            selection = table.selection()
            pending = dict(edits)
            try:
                if selection:
                    index = int(selection[0])
                    old = str(edits.get(index, fields[index] if index < len(fields) else ""))
                    if parameter_value.get() != old:
                        pending[index] = float(parameter_value.get())
                image_size = None if self.current_image is None else (
                    self.current_image.shape[1], self.current_image.shape[0])
                rectangle = tuple(float(variables[name].get()) for name in ("X1", "Y1", "X2", "Y2"))
                editor.update_window(
                    spec.index, expected_identifier=spec.identifier,
                    rect=rectangle if rectangle != spec.rect else None,
                    enabled=enabled.get(), match_operator=match.get(), preprocess_operator=preprocess.get(),
                    parameters=pending, image_size=image_size,
                )
            except (OSError, ValueError, ET.ParseError) as exc:
                messagebox.showerror("保存失败", str(exc), parent=dialog)
                return
            self._editor_changed(editor, spec.index)
            dialog.destroy()

        ttk.Button(footer, text="保存到工作副本", command=save).pack(side="right")
        ttk.Button(footer, text="取消", command=dialog.destroy).pack(side="right", padx=8)

    def _manage_templates(self):
        editor = self._selected_editor()
        if editor is None:
            return
        spec = self.selected_window
        dialog = tk.Toplevel(self)
        dialog.title(f"窗口 {spec.index} - 工作副本模板")
        dialog.geometry("650x420")
        dialog.configure(bg=COLORS["panel"])
        dialog.transient(self)
        dialog.grab_set()
        templates = tk.Listbox(dialog, bg=COLORS["panel_alt"], fg=COLORS["text"], exportselection=False)
        templates.pack(fill="both", expand=True, padx=12, pady=12)
        paths = []

        def refresh():
            paths[:] = editor.program.windows[spec.index - 1].template_paths
            templates.delete(0, "end")
            for path in paths:
                templates.insert("end", path.name)

        def add():
            if not self._guard_idle():
                return
            source = filedialog.askopenfilename(
                parent=dialog, title="添加模板图片", filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp")])
            if not source:
                return
            try:
                editor.add_template(spec.index, Path(source), expected_identifier=spec.identifier)
                self._editor_changed(editor, spec.index)
                refresh()
            except (OSError, ValueError, ET.ParseError) as exc:
                messagebox.showerror("模板添加失败", str(exc), parent=dialog)

        def remove():
            if not self._guard_idle():
                return
            selection = templates.curselection()
            if not selection:
                return
            try:
                editor.remove_template(spec.index, paths[selection[0]], expected_identifier=spec.identifier)
                self._editor_changed(editor, spec.index)
                refresh()
            except (OSError, ValueError, ET.ParseError) as exc:
                messagebox.showerror("模板移除失败", str(exc), parent=dialog)

        buttons = ttk.Frame(dialog, style="Dark.TFrame", padding=12)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="添加到副本", command=add).pack(side="left")
        ttk.Button(buttons, text="从副本移除", command=remove).pack(side="left", padx=8)
        ttk.Button(buttons, text="完成", command=dialog.destroy).pack(side="right")
        refresh()

    def _start(self):
        if not self._guard_idle():
            return
        if self._any_camera_connected():
            if not self._camera_recipe_supported():
                return
            try:
                self._validated_barcode()
            except ValueError as exc:
                messagebox.showerror("条码校验失败", str(exc), parent=self)
                return
            self._monitoring = True
            self._capture_camera(detect=True, internal=True)
        else:
            self._run_once()

    def _stop(self):
        monitoring = self._monitoring
        self._end_monitoring()
        if self._camera_busy:
            self._stop_camera()
            return
        if self._closing or self.run_state != "RUNNING":
            if monitoring and not self._closing:
                self.step_label.configure(text="监控已停止")
                self._sync_controls()
            return
        self._cancel_event.set()
        self.run_state = "CANCELLING"
        self.state_label.config(text="CANCELLING", fg=COLORS["preview"], font=("Segoe UI", 27, "bold"))
        self.step_label.config(text="等待当前计算取消")
        self._append_log("已发送取消请求，等待检测线程结束。")
        self._sync_controls()

    def _reset(self):
        if not self._guard_idle():
            return
        self._invalidate_result()
        self._redraw_canvas()
        self._append_log("已复位离线结果。")

    def destroy(self):
        if self._closing:
            return
        self._closing = True
        self._close_camera()
        self._cancel_event.set()
        for identifier in (self._poll_after_id, self._redraw_after_id):
            if identifier is not None:
                self.after_cancel(identifier)
        self._poll_after_id = self._redraw_after_id = None
        super().destroy()

    def _show_camera_info(self):
        self._show_camera_dialog()

    def _show_not_ready(self):
        messagebox.showinfo("功能边界", "该接口属于后续阶段：先完成离线工程和算子验证，再接入外部设备。")

    def _show_runtime_info(self):
        path = str(self.runtime) if self.runtime else "未找到"
        messagebox.showinfo("运行配置", f"资料运行目录：\n{path}\n\n工程来源：Prog.xml\n授权、密码和产线通信未复制到复刻版。")

    def _show_xml(self):
        if not self.current_program:
            return
        try:
            content = self.current_program.path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            messagebox.showerror("读取失败", str(exc))
            return
        window = tk.Toplevel(self)
        window.title(f"工程 XML - {self.current_program.name}")
        window.geometry("900x650")
        text = tk.Text(window, bg=COLORS["panel_alt"], fg=COLORS["text"], wrap="none")
        text.pack(fill="both", expand=True)
        text.insert("1.0", content)
        text.config(state="disabled")

    def _show_about(self):
        messagebox.showinfo(
            "关于",
            f"{APP_NAME} {BUILD_VERSION}\n\n"
            "当前版本：相机采集与图片检测\n"
            "已接入：相机设备选择、取图、参数、预览、条码校验、分屏和结果导出\n"
            "未接入：多相机同步编排、MES、PLC、授权和生产通信",
        )

    def _append_log(self, message: str):
        if not hasattr(self, "log"):
            return
        self.log.config(state="normal")
        self.log.insert("end", message + "\n")
        self.log.see("end")
        self.log.config(state="disabled")


def _verify_samples(programs, destination: Path) -> list[dict]:
    samples = []
    for program in programs:
        sample = {
            "program": program.name, "program_path": str(program.path.resolve()),
            "source": None, "status": "skipped", "overall": None, "reason": None,
            "record_count": 0, "counts": {}, "detection_count": 0, "errors": [], "unresolved": [],
            "limitations": [], "result_json": None, "annotated_image": None,
            "input_image": None, "model_metadata": [], "mark_metadata": None,
        }
        samples.append(sample)
        try:
            source = program.image_path
            sample["source"] = str(source.resolve()) if source else None
            if source is None or not source.is_file():
                sample["reason"] = "Sample image not found."
                continue
            source = source.resolve()
            image = read_image(source)
            if image is None:
                raise ValueError(f"Cannot decode sample image: {source}")
            run = run_program(program, image, source_path=source)
            sample.update(overall=run.overall, record_count=len(run.records),
                          limitations=list(run.limitations))
            for position, record in enumerate(run.records):
                counts = sample["counts"]
                counts[record.result] = counts.get(record.result, 0) + 1
                sample["detection_count"] += len(record.detections)
                if record.result == "ERROR":
                    sample["errors"].append(f"Window {record.index}: {record.message}")
                if record.inference:
                    inference = record.inference
                    sample["model_metadata"].append({
                        "window": record.index, "path": None,
                        "pointer": f"/records/{position}/inference",
                        **{key: inference.get(key) for key in (
                            "model_path", "model_sha256", "inference_status", "reason_code")},
                    })
                    status = inference.get("inference_status")
                    reason = str(inference.get("reason_code") or "")
                    configuration = inference.get("configuration") or {}
                    missing_setting = {"model_missing": "model_file", "classes_missing": "classes_file"}.get(reason)
                    source_issue = reason == "invalid_configuration" or (
                        missing_setting is not None and configuration.get(missing_setting) == ""
                    )
                    # An absent recipe filename differs from a named file missing in the package.
                    if status == "unavailable" and (source_issue or reason.startswith("unsupported_")):
                        sample["unresolved"].append({
                            "window": record.index, "reason_code": reason, "message": record.message,
                            "classification": "source_configuration" if source_issue else "unsupported_inference",
                        })
                    elif status in {"error", "failed", "unavailable"}:
                        sample["errors"].append(f"Window {record.index}: {reason or status}: {record.message}")
            if run.overall == "ERROR":
                sample["errors"].append("Detection returned ERROR.")
            image_path, json_path = export_run(destination, program, run, image)
            json_path, image_path = json_path.resolve(), image_path.resolve()
            sample.update(result_json=str(json_path), annotated_image=str(image_path),
                          input_image=str(json_path.parent / "input.png"))
            for model in sample["model_metadata"]:
                model["path"] = str(json_path)
            sample["mark_metadata"] = {
                "path": str(json_path), "pointer": "/alignment", "group_count": len(run.alignment),
            }
        except Exception as exc:
            sample["errors"].append(f"{type(exc).__name__}: {exc}")
        sample["status"] = "error" if sample["errors"] else "completed"
    return samples


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AIVision camera and offline replica")
    parser.add_argument("--runtime", type=Path, default=None, help="AIVision runtime directory")
    parser.add_argument("--self-test", action="store_true", help="run a non-GUI smoke test")
    parser.add_argument("--self-test-report", type=Path, help="write self-test JSON for windowed builds")
    parser.add_argument("--verify-samples", action="store_true", help="execute all available offline recipe samples")
    parser.add_argument("--sample-output", type=Path, help="destination for sample detection evidence")
    parser.add_argument("--camera-probe", action="store_true", help="enumerate cameras without connecting")
    parser.add_argument("--camera-report", type=Path, help="write camera diagnostic JSON")
    parser.add_argument("--camera-capture", help="explicit serial/identifier to connect and capture one image")
    parser.add_argument("--camera-group-probe", help="explicit comma-separated serials for a multi-camera preview diagnostic")
    args = parser.parse_args(argv)
    if args.camera_group_probe:
        if not args.camera_report or args.camera_probe or args.camera_capture or args.self_test or args.verify_samples:
            parser.error("--camera-group-probe requires --camera-report and cannot combine with other tests")
        from camera_group_probe import probe_camera_group
        report_path = args.camera_report
        if not report_path.is_absolute():
            report_path = application_root() / report_path
        report = probe_camera_group(args.runtime or find_install_root(),
                                    [value.strip() for value in args.camera_group_probe.split(",")],
                                    report_path.parent)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if sys.stdout is not None:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 2
    if (args.camera_report or args.camera_capture) and not args.camera_probe:
        parser.error("--camera-report and --camera-capture require --camera-probe")
    if args.camera_capture and not args.camera_report:
        parser.error("--camera-capture requires --camera-report")
    if args.camera_probe and (args.self_test or args.verify_samples):
        parser.error("--camera-probe cannot be combined with --self-test")
    if args.camera_probe:
        from camera_probe import probe_camera
        report_path = args.camera_report
        if report_path and not report_path.is_absolute():
            report_path = application_root() / report_path
        report = probe_camera(args.runtime or find_install_root(), args.camera_capture,
                              report_path.parent if report_path else None)
        if report_path:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if sys.stdout is not None:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 2
    if args.self_test_report and not args.self_test:
        parser.error("--self-test-report requires --self-test")
    if args.verify_samples and not args.self_test:
        parser.error("--verify-samples requires --self-test")
    if args.verify_samples and args.sample_output is None:
        parser.error("--verify-samples requires --sample-output")
    if args.sample_output is not None and not args.verify_samples:
        parser.error("--sample-output requires --verify-samples")
    if args.self_test:
        report = {"version": BUILD_VERSION, "ok": False, "runtime": None,
                  "program_count": 0, "programs": [], "error": None}
        try:
            runtime = args.runtime or find_install_root()
            report["runtime"] = str(runtime.resolve()) if runtime else None
            programs = load_programs(runtime) if runtime else []
            report["programs"] = [
                {"name": program.name, "window_count": len(program.windows), "path": str(program.path)}
                for program in programs
            ]
            report["program_count"] = len(programs)
            report["ok"] = bool(runtime and programs)
            if not report["ok"]:
                report["error"] = "Runtime or Prog.xml not found."
            if args.verify_samples:
                destination = args.sample_output
                if not destination.is_absolute():
                    destination = application_root() / destination
                destination = destination.resolve()
                report["sample_output"] = str(destination)
                report["samples"] = _verify_samples(programs, destination)
                report["sample_counts"] = {
                    state: sum(sample["status"] == state for sample in report["samples"])
                    for state in ("completed", "skipped", "error")
                }
                if report["sample_counts"]["error"]:
                    report["ok"] = False
                    report["error"] = f'Sample verification failed for {report["sample_counts"]["error"]} program(s).'
        except Exception as exc:
            report["ok"] = False
            report["error"] = f"{type(exc).__name__}: {exc}"
        if args.self_test_report:
            try:
                path = args.self_test_report
                if not path.is_absolute():
                    path = application_root() / path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError as exc:
                if sys.stderr is not None:
                    print(f"Cannot write self-test report: {exc}", file=sys.stderr)
                return 3
        if sys.stdout is not None:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 2
    app = ReplicaApp(args.runtime)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
