"""Original-style operator controls shared by camera and offline detection."""

from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from engine import build_overlay


class OperatorUi:
    def _init_operator(self):
        self.split_view = False
        self._split_photo = None
        self._toolbar_images = []
        self._operator_controls = []
        self._inspection_count = 0
        self._counts = {"OK": 0, "NG": 0, "PREVIEW": 0, "SKIP": 0}
        self._operator_snapshot = {}
        self._barcode_rules = {
            "filter": tk.BooleanVar(self, value=False),
            "start": tk.StringVar(self, value="1"),
            "length": tk.StringVar(self, value="1000"),
            "validate": tk.BooleanVar(self, value=False),
            "expected": tk.StringVar(self, value="16"),
            "contains": tk.StringVar(self),
            "disable_enter": tk.BooleanVar(self, value=False),
        }
        self._counts_var = tk.StringVar(self, value="总数 0    OK 0    NG 0    待确认 0")

    def _toolbar_icon(self, name):
        path = Path(__file__).resolve().parent / "assets" / "toolbar" / f"{name}.png"
        if not path.is_file():
            return None
        with Image.open(path) as source:
            image = ImageTk.PhotoImage(source.convert("RGBA").resize((24, 24), Image.Resampling.LANCZOS))
        self._toolbar_images.append(image)
        return image

    def _build_barcode_rules(self, parent):
        rules = ttk.Frame(parent, style="Dark.TFrame")
        rules.pack(fill="x", padx=8, pady=2)
        for row, flag, labels in (
            (0, "filter", (("起始", "start", 3), ("长度", "length", 5))),
            (1, "validate", (("码长", "expected", 3), ("包含", "contains", 5))),
        ):
            check = ttk.Checkbutton(rules, text="过滤条码" if flag == "filter" else "校验条码",
                                    variable=self._barcode_rules[flag], style="Dark.TCheckbutton")
            check.grid(row=row, column=0, sticky="w", pady=2)
            self._operator_controls.append(check)
            for column, (label, name, width) in enumerate(labels):
                ttk.Label(rules, text=label, style="Dark.TLabel").grid(row=row, column=column * 2 + 1, padx=(4, 2))
                field = ttk.Entry(rules, textvariable=self._barcode_rules[name], width=width, style="Dark.TEntry")
                field.grid(row=row, column=column * 2 + 2, sticky="ew")
                self._operator_controls.append(field)
            button = ttk.Button(rules, text="验证", command=self._check_barcode, width=4, style="Compact.TButton")
            button.grid(row=row, column=5, padx=(4, 0))
            self._operator_controls.append(button)
        rules.columnconfigure(4, weight=1)
        count_row = ttk.Frame(parent, style="Dark.TFrame")
        count_row.pack(fill="x", padx=8, pady=3)
        ttk.Label(count_row, textvariable=self._counts_var, style="Muted.TLabel").pack(side="left")

    def _validated_barcode(self):
        value = self.barcode_var.get().strip()
        if self._barcode_rules["filter"].get():
            start = int(self._barcode_rules["start"].get())
            length = int(self._barcode_rules["length"].get())
            if start < 1 or length < 1 or length > 10000:
                raise ValueError("条码起始位置从 1 开始，截取长度应为 1～10000。")
            value = value[start - 1:start - 1 + length]
        if self._barcode_rules["validate"].get():
            expected = int(self._barcode_rules["expected"].get())
            required = self._barcode_rules["contains"].get()
            if expected < 1 or expected > 10000:
                raise ValueError("条码长度应为 1～10000。")
            if len(value) != expected:
                raise ValueError(f"条码长度应为 {expected}，实际为 {len(value)}。")
            if required and required not in value:
                raise ValueError(f"条码未包含指定内容：{required}")
        return value

    def _check_barcode(self):
        try:
            value = self._validated_barcode()
        except ValueError as exc:
            messagebox.showerror("条码校验失败", str(exc), parent=self)
            return False
        messagebox.showinfo("条码验证", f"条码：{value}\n长度：{len(value)}", parent=self)
        return True

    def _barcode_enter(self, _event=None):
        if not self._barcode_rules["disable_enter"].get():
            self._manual_test()
        return "break"

    def _focus_barcode(self):
        self.barcode_entry.focus_set()
        self.barcode_entry.selection_range(0, "end")

    def _manual_test(self):
        if self._any_camera_connected():
            self._capture_camera(detect=True)
        else:
            self._run_once()

    def _build_information_tabs(self, parent):
        self.information_tabs = ttk.Notebook(parent, style="Dark.TNotebook", height=100)
        self.information_tabs.pack(fill="x", padx=6, pady=(5, 2))
        self.info_frame = ttk.Frame(self.information_tabs, style="Dark.TFrame")
        self.result_frame = ttk.Frame(self.information_tabs, style="Dark.TFrame")
        self.information_tabs.add(self.info_frame, text="基板信息")
        self.information_tabs.add(self.result_frame, text="检测结果")
        self.info_tree = ttk.Treeview(self.info_frame, columns=("name", "value"), show="headings",
                                     style="Dark.Treeview", height=4)
        self.info_tree.heading("name", text="Name")
        self.info_tree.heading("value", text="Describe")
        self.info_tree.column("name", width=145)
        self.info_tree.column("value", width=165)
        info_scroll = ttk.Scrollbar(self.info_frame, command=self.info_tree.yview)
        info_scroll.pack(side="right", fill="y")
        self.info_tree.pack(side="left", fill="both", expand=True)
        self.info_tree.configure(yscrollcommand=info_scroll.set)

    def _refresh_program_info(self):
        if not hasattr(self, "info_tree"):
            return
        self.info_tree.delete(*self.info_tree.get_children())
        program = self.current_program
        for key, value in (
            ("程序名称", program.name if program else ""),
            ("程序元件数量", len(program.components) if program else 0),
            ("程序窗口数量", len(program.windows) if program else 0),
            ("程序相机数量", program.camera_count if program else 0),
        ):
            self.info_tree.insert("", "end", values=(key, value))

    def _count_result(self):
        outcome = self.current_run.overall
        if outcome in self._counts:
            self._inspection_count += 1
            self._counts[outcome] += 1
        self._counts_var.set(
            f"总数 {self._inspection_count}    OK {self._counts['OK']}    "
            f"NG {self._counts['NG']}    待确认 {self._counts['PREVIEW']}")
        self.information_tabs.select(self.result_frame)

    def _toggle_split(self):
        self.split_view = not self.split_view
        if self.split_view:
            self._split_canvas.grid(row=0, column=1, sticky="nsew", padx=(0, 4), pady=4)
            self._image_panel.columnconfigure(1, weight=1, uniform="images")
        else:
            self._split_canvas.grid_remove()
            self._image_panel.columnconfigure(1, weight=0, uniform="")
        self._redraw_canvas()

    def _canvas_pixel(self, event):
        if self.current_image is None:
            return
        height, width = self.current_image.shape[:2]
        scale = min(max(100, self.canvas.winfo_width() - 12) / width,
                    max(100, self.canvas.winfo_height() - 12) / height, 1.0)
        shown_w, shown_h = max(1, int(width * scale)), max(1, int(height * scale))
        x = int((event.x - (self.canvas.winfo_width() - shown_w) / 2) * width / shown_w)
        y = int((event.y - (self.canvas.winfo_height() - shown_h) / 2) * height / shown_h)
        if 0 <= x < width and 0 <= y < height:
            b, g, r = (int(value) for value in self.current_image[y, x])
            self.status.configure(text=f"相机{self._camera_channel} | X {x}  Y {y} | RGB ({r}, {g}, {b})"
                                  f" | 灰度均值 {(r + g + b) / 3:.1f}")

    def _redraw_split(self):
        if not hasattr(self, "_split_canvas") or not self.split_view:
            return
        canvas = self._split_canvas
        canvas.delete("all")
        if self.current_image is None:
            return
        image = (build_overlay(self._result_image, self._result_program, self.current_run)
                 if self.current_run is not None and self._result_image is not None
                 else self.current_image)
        pil = Image.fromarray(cv2.cvtColor(self._display_camera_image(image), cv2.COLOR_BGR2RGB))
        pil.thumbnail((max(1, canvas.winfo_width() - 12), max(1, canvas.winfo_height() - 30)),
                      Image.Resampling.LANCZOS)
        self._split_photo = ImageTk.PhotoImage(pil)
        canvas.create_image(canvas.winfo_width() // 2, canvas.winfo_height() // 2,
                            image=self._split_photo, anchor="center")
        canvas.create_text(8, 8, text="检测结果" if self.current_run else "待检测",
                           fill="#a7aaad", anchor="nw")

    def _show_models(self):
        dialog = tk.Toplevel(self)
        dialog.title("人工智能 - 模型列表")
        dialog.geometry("760x420")
        table = ttk.Treeview(dialog, columns=("name", "size"), show="headings")
        table.heading("name", text="模型文件")
        table.heading("size", text="大小 (MB)")
        table.column("name", width=590)
        table.column("size", width=110, anchor="e")
        table.pack(fill="both", expand=True, padx=12, pady=12)
        if self.runtime:
            for path in sorted((self.runtime / "models" / "yolo").glob("*.onnx")):
                table.insert("", "end", values=(path.name, f"{path.stat().st_size / 1048576:.2f}"))
        ttk.Button(dialog, text="关闭", command=dialog.destroy).pack(anchor="e", padx=12, pady=(0, 12))
