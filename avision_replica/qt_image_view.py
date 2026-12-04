"""Image-coordinate ROI interaction; persistence belongs to the caller."""

from __future__ import annotations

from dataclasses import dataclass
import copy
import math

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor, QImage, QPainter, QPainterPath, QPainterPathStroker, QPen,
    QPixmap, QPolygonF, QTransform,
)
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QToolTip

from engine import WindowSpec


@dataclass
class _Drag:
    index: int
    mode: str
    start: QPointF
    original: tuple
    rectangle: tuple
    original_angle: float = 0.0
    angle: float = 0.0
    rotation_valid: bool = True


class ImageView(QGraphicsView):
    """Accept uint8 gray/BGR/BGRA arrays and own their pixels.

    Signals use original WindowSpec.index values, never list positions.
    pixel_hover reports raw values (BGR/BGRA tuples or a gray integer).
    roi_changed proposes integer (x1, y1, x2, y2) bounds on release; the
    caller validates/persists and calls set_windows with accepted changes.
    angle_changed proposes a clockwise angle in -180..180 on release.
    Mouse rotation is opt-in; angle previews never mutate the saved specs.
    zoom_area_selected reports integer image bounds after a temporary box
    zoom, without editing ROIs. roi_tool_changed keeps toolbar state in sync.
    All methods must run on the GUI thread.
    """

    pixel_hover = Signal(int, int, object)
    window_selected = Signal(int)
    roi_changed = Signal(int, object)
    geometry_changed = Signal(int, object, object)
    angle_changed = Signal(int, float)
    zoom_area_selected = Signal(object)
    roi_tool_changed = Signal(str)
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self._pixmap = QGraphicsPixmapItem()
        self.scene().addItem(self._pixmap)
        self._image = None
        self._preview = False
        self._gain = 1.0
        self._windows = {}
        self._hidden_overlays = set()
        self._revealed_drafts = set()
        self._window_labels = {}
        self._enabled = {}
        self._geometries = {}
        self._angles = {}
        self._window_sources = ()
        self._window_snapshot = ()
        self._stream_key = None
        self._continuous_preview = False
        self._roi_bounds = None
        self._roi_bounds_strict_smaller = False
        self._polygon = []
        self._editable = False
        self._rotation_enabled = False
        self._selected = None
        self._generation = 0
        self._drag = None
        self._zoom_start = None
        self._zoom_rectangle = None
        self._pan = None
        self._space_down = False
        self._mouse_image_position = None
        self._fit_to_view = True
        self._fitting = False
        self._rulers = False
        self._roi_tool = "select"
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setBackgroundBrush(QColor("#202225"))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.NoAnchor)

    def set_rulers(self, enabled):
        self._rulers = bool(enabled)
        self.setBackgroundBrush(QColor("#000000" if enabled else "#202225"))
        if self._fit_to_view:
            self.fit_image()
        self.viewport().update()

    def set_roi_tool(self, tool):
        if tool not in ("select", "rectangle", "ellipse", "circle", "polygon", "zoom"):
            raise ValueError("Unknown ROI tool.")
        changed = tool != self._roi_tool
        self._cancel_interaction()
        self._roi_tool = tool
        self.setCursor(Qt.CursorShape.CrossCursor if tool != "select"
                       else Qt.CursorShape.ArrowCursor)
        if changed:
            self.roi_tool_changed.emit(tool)

    def set_rotation_enabled(self, enabled):
        """Opt in to mouse rotation; axis-aligned crop views leave this disabled."""
        enabled = bool(enabled)
        if enabled != self._rotation_enabled:
            self._cancel_interaction()
            self._rotation_enabled = enabled
            self.viewport().update()

    def set_roi_bounds(self, bounds, *, strict_smaller=False):
        if bounds is None:
            self._roi_bounds = None
            self._roi_bounds_strict_smaller = False
            self._cancel_interaction()
            return
        if (len(bounds) != 4 or not all(math.isfinite(float(value))
                                        and float(value) == int(value) for value in bounds)):
            raise ValueError("ROI bounds must use four integer image coordinates.")
        x1, y1, x2, y2 = map(int, bounds)
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("ROI bounds must have positive image dimensions.")
        if self._image is not None:
            height, width = self._image.shape[:2]
            if x2 > width or y2 > height:
                raise ValueError("ROI bounds exceed the current image.")
        if strict_smaller and (x2 - x1 < 2 or y2 - y1 < 2):
            raise ValueError("ROI bounds are too small to select a smaller region.")
        self._roi_bounds = (x1, y1, x2, y2)
        self._roi_bounds_strict_smaller = bool(strict_smaller)
        self._cancel_interaction()

    @staticmethod
    def window_label(index):
        return f"ROI {index}"

    def set_window_labels(self, labels: dict[int, str]):
        """Override displayed labels by original index, without changing identity."""
        self._window_labels = dict(labels)
        self.viewport().update()

    def preview_rectangle(self, index, rectangle):
        if index not in self._windows or not self._editable:
            return
        rectangle = tuple(rectangle)
        if (self._drag is not None and self._drag.index == index
                and self._drag.mode == "rotate" and rectangle != self._windows[index]):
            self._cancel_interaction()
        self._windows[index] = rectangle
        self.viewport().update()

    def reveal_window_overlay(self, index):
        if index not in self._hidden_overlays:
            return
        identity = next((window.identifier for window in self._window_sources
                         if window.index == index), None)
        if identity is not None:
            self._revealed_drafts.add((index, identity))
        self._hidden_overlays.discard(index)
        self.viewport().update()

    @staticmethod
    def _validated_angle(angle):
        if (isinstance(angle, bool) or not isinstance(angle, (int, float))
                or not math.isfinite(angle) or not -180 <= angle <= 180):
            raise ValueError("ROI angle must be a finite number in -180..180 degrees.")
        return float(angle)

    def preview_angle(self, index, angle):
        """Preview clockwise rotation about the ROI center without saving/emitting."""
        angle = self._validated_angle(angle)
        if index not in self._windows or not self._editable or not self.isInteractive():
            return False
        if self._angles.get(index, 0) != angle:
            self._cancel_interaction()
            self._angles[index] = angle
            self.viewport().update()
        return True

    def set_image(self, image: np.ndarray | None, *, preview=False, render=True, shared=False,
                  stream_key=None):
        """Retain published immutable preview pixels, or detach ordinary inputs.

        Only consecutive same-size preview frames retain interactions. Callers
        may pass a stable (program, camera, session) stream_key to explicitly
        invalidate them when the source changes without a size change.
        """
        owned = None
        if image is not None:
            if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                    or image.ndim not in (2, 3) or min(image.shape[:2]) <= 0
                    or (image.ndim == 3 and image.shape[2] not in (1, 3, 4))):
                raise ValueError("Image must be a nonempty uint8 gray, BGR or BGRA array.")
            if shared and (not preview or image.flags.writeable or not image.flags.c_contiguous):
                raise ValueError("Shared images require a contiguous immutable preview snapshot.")
            owned = image if shared else np.array(image, copy=True, order="C")
            if owned.ndim == 3 and owned.shape[2] == 1:
                owned = owned[:, :, 0]
        old_size = None if self._image is None else self._image.shape[:2]
        new_size = None if owned is None else owned.shape[:2]
        self._continuous_preview = bool(
            preview and self._preview and owned is not None and old_size == new_size
            and self._stream_key == stream_key)
        if not self._continuous_preview:
            self._cancel_interaction()
            self._generation += 1
        self._image = owned
        self._preview = bool(preview)
        self._stream_key = stream_key
        if new_size != old_size:
            if owned is None:
                self.setSceneRect(QRectF())
                self.resetTransform()
                self._fit_to_view = True
            else:
                height, width = new_size
                self.setSceneRect(0, 0, width, height)
                self.fit_image()
        if render:
            self._render_image()
        self.viewport().update()

    def set_windows(self, windows: list[WindowSpec], editable=False, *,
                    preserve_interaction=False):
        """Replace ROI specs; opt in to draft retention only for a live refresh.

        Preservation additionally requires a consecutive same-source preview
        frame, identical saved specs/objects and unchanged edit permission.
        """
        rectangles = {}
        enabled = {}
        angles = {}
        for window in windows:
            rectangle = tuple(float(value) for value in window.rect)
            if (len(rectangle) != 4 or not all(math.isfinite(v) for v in rectangle)
                    or rectangle[2] <= rectangle[0] or rectangle[3] <= rectangle[1]):
                continue
            if window.index in rectangles:
                raise ValueError("Window indices must be unique original ordinals.")
            rectangles[window.index] = rectangle
            enabled[window.index] = window.enabled
            angles[window.index] = self._validated_angle(window.extensions.get("roi_angle", 0))
        # A live refresh of the same objects must not erase pending form edits.
        # New objects mean a recipe reload, even if their coordinates are equal.
        sources = tuple(windows)
        snapshot = tuple((w.index, w.identifier, w.camera, w.inspection, w.raw_app_data,
                          w.rect, w.enabled, w.extensions, w.shape, w.center, w.size,
                          w.match_operator, w.preprocess_operator, w.parameters, w.draft)
                         for w in sources)
        same_windows = (len(sources) == len(self._window_sources)
                        and all(a is b for a, b in zip(sources, self._window_sources))
                        and snapshot == self._window_snapshot
                        and bool(editable) == self._editable)
        continuous = self._continuous_preview
        self._continuous_preview = False
        if preserve_interaction and continuous and same_windows:
            return
        self._cancel_interaction()
        self._generation += 1
        self._window_sources = sources
        self._window_snapshot = copy.deepcopy(snapshot)
        self._windows = rectangles
        draft_identities = {(w.index, w.identifier) for w in windows if w.draft}
        self._revealed_drafts.intersection_update(draft_identities)
        self._hidden_overlays = {
            index for index, identifier in draft_identities
            if (index, identifier) not in self._revealed_drafts
        }
        self._enabled = enabled
        self._angles = angles
        self._geometries = {window.index: copy.deepcopy(window.extensions.get("geometry", {}))
                            for window in windows if window.index in rectangles}
        self._editable = bool(editable)
        if self._selected not in rectangles:
            self._selected = None
        self.viewport().update()

    def set_selected(self, index: int | None):
        selected = index if index in self._windows else None
        if selected != self._selected:
            self._cancel_interaction()
            self._generation += 1
            self._selected = selected
            self.viewport().update()

    def setInteractive(self, allowed: bool):
        if not allowed:
            self._cancel_interaction()
            self._generation += 1
        super().setInteractive(allowed)

    def set_display_gain(self, gain: float):
        gain = float(gain)
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("Display gain must be finite and positive.")
        if gain == self._gain:
            return
        self._gain = gain
        self._render_image()

    def _render_image(self):
        if self._image is None:
            self._pixmap.setPixmap(QPixmap())
            self._pixmap.setTransform(QTransform())
            return
        pixels = self._image
        raw_height, raw_width = pixels.shape[:2]
        if self._preview:
            # Display-sized pixels only; scene/ROI/pixel reads stay in raw units.
            scale = (min(1.0, max(1, self.viewport().width()) / raw_width,
                         max(1, self.viewport().height()) / raw_height)
                     if self._fit_to_view else min(1.0, self.transform().m11()))
            if scale < 1:
                pixels = cv2.resize(pixels, (max(1, int(raw_width * scale)),
                                            max(1, int(raw_height * scale))),
                                    interpolation=cv2.INTER_LINEAR)
        if self._gain != 1:
            # Keep the original clipping/truncation, but only for 256 byte values.
            values = np.arange(256, dtype=np.uint8)
            lut = (np.minimum(values, 255.0 / self._gain) * self._gain).astype(np.uint8)
            alpha = pixels[:, :, 3].copy() if pixels.ndim == 3 and pixels.shape[2] == 4 else None
            pixels = cv2.LUT(pixels, lut)
            if pixels.ndim == 3 and pixels.shape[2] == 4:
                pixels[:, :, 3] = alpha
        if pixels.ndim == 2:
            image_format = QImage.Format.Format_Grayscale8
        elif pixels.shape[2] == 3:
            image_format = QImage.Format.Format_BGR888
        else:
            pixels = np.ascontiguousarray(pixels[:, :, [2, 1, 0, 3]])
            image_format = QImage.Format.Format_RGBA8888
        height, width = pixels.shape[:2]
        # QImage(data, ...) borrows the buffer; detach before locals can die.
        image = QImage(pixels.data, width, height, pixels.strides[0], image_format).copy()
        self._pixmap.setPixmap(QPixmap.fromImage(image))
        self._pixmap.setTransform(QTransform.fromScale(raw_width / width, raw_height / height))

    def fit_image(self):
        self._fit_to_view = True
        if self._image is None or self._fitting:
            return
        self._fitting = True
        try:
            height, width = self._image.shape[:2]
            margin = 76 if self._rulers else 4
            scale = min(max(1, self.viewport().width() - margin) / width,
                        max(1, self.viewport().height() - margin) / height)
            self.resetTransform()
            self.scale(scale, scale)
            self.centerOn(width / 2, height / 2)
        finally:
            self._fitting = False

    def zoom_in(self):
        self._zoom(1.25)

    def zoom_out(self):
        self._zoom(1 / 1.25)

    def focus_selected(self):
        """Fit the selected rotated ROI, with context, in original-image units."""
        rectangle = self._windows.get(self._selected)
        if rectangle is None or self._image is None:
            return False
        self._cancel_interaction()
        area = self._rotated_bounds(self._selected, rectangle)
        margin = max(8, max(area.width(), area.height()) * 0.15)
        area.adjust(-margin, -margin, margin, margin)
        return self._focus_area(area)

    def _focus_area(self, area):
        self._fit_to_view = False
        # Scrollbars can appear after scaling and shrink/offset the viewport.
        width_margin = 12 + 2 * self.verticalScrollBar().sizeHint().width()
        height_margin = 12 + 2 * self.horizontalScrollBar().sizeHint().height()
        scale = min(128.0, max(0.001, min(
            max(1, self.viewport().width() - width_margin) / area.width(),
            max(1, self.viewport().height() - height_margin) / area.height())))
        self.resetTransform()
        self.scale(scale, scale)
        self.centerOn(area.center())
        if self._preview:
            self._render_image()
        self.viewport().update()
        return True

    def fit_selected(self):
        return self.focus_selected()

    def _zoom(self, factor, position=None):
        if self._image is None:
            return
        position = position or self.viewport().rect().center()
        anchor = self.mapToScene(position)
        scale = self.transform().m11()
        target = min(128.0, max(0.001, scale * factor))
        self._fit_to_view = False
        self.scale(target / scale, target / scale)
        delta = self.mapToScene(position) - anchor
        center = self.mapToScene(self.viewport().rect().center())
        self.centerOn(center - delta)
        if self._preview:
            self._render_image()

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta:
            self._zoom(1.25 ** max(-4, min(4, delta / 120)), event.position().toPoint())
        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit_to_view:
            self.fit_image()
        if self._preview and self.isVisible():
            self._render_image()

    @staticmethod
    def _qrect(rectangle):
        x1, y1, x2, y2 = rectangle
        return QRectF(x1, y1, x2 - x1, y2 - y1)

    @staticmethod
    def _handles(rectangle):
        x1, y1, x2, y2 = rectangle
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        return (("lt", x1, y1), ("t", mx, y1), ("rt", x2, y1),
                ("r", x2, my), ("rb", x2, y2), ("b", mx, y2),
                ("lb", x1, y2), ("l", x1, my))

    def _roi_transform(self, index, rectangle, *, angle=None):
        if angle is None:
            drag = self._drag
            angle = (drag.angle if drag is not None and drag.index == index
                     and drag.mode == "rotate" else self._angles.get(index, 0))
        center = self._qrect(rectangle).center()
        transform = QTransform()
        transform.translate(center.x(), center.y())
        transform.rotate(angle)
        transform.translate(-center.x(), -center.y())
        return transform

    def _rotated_bounds(self, index, rectangle, *, angle=None):
        return self._roi_transform(index, rectangle, angle=angle).mapRect(self._qrect(rectangle))

    def _rotation_handle(self, index, rectangle):
        if (not self._rotation_enabled or not self._editable or not self.isInteractive()
                or not self.isEnabled() or self._image is None or self._roi_tool != "select"
                or index != self._selected or index in self._hidden_overlays):
            return None
        x1, y1, x2, _ = rectangle
        point = QPointF((x1 + x2) / 2, y1 - 24 / self.transform().m11())
        return self._roi_transform(index, rectangle).map(point)

    def _shape_path(self, index, rectangle):
        """One local path shared by rendering and inverse-transformed hit tests."""
        geometry = self._geometries.get(index, {})
        geometry = geometry if isinstance(geometry, dict) else {}
        kind = geometry.get("kind", "rectangle")
        if self._drag is not None and self._drag.index == index:
            if self._drag.mode in {"ellipse", "circle", "rectangle"}:
                kind = self._drag.mode
        path = QPainterPath()
        area = self._qrect(rectangle)
        if kind in ("ellipse", "circle"):
            if kind == "circle":
                side = min(area.width(), area.height())
                area = QRectF(area.center().x() - side / 2,
                              area.center().y() - side / 2, side, side)
            path.addEllipse(area)
        elif kind == "polygon":
            try:
                values = geometry["points"]
                if not isinstance(values, list) or not 3 <= len(values) <= 1024:
                    raise ValueError("Invalid polygon")
                if any(len(point) != 2 or any(type(v) not in (int, float)
                       or not math.isfinite(v) for v in point) for point in values):
                    raise ValueError("Invalid polygon point")
                x1, y1, x2, y2 = self._windows[index]
                nx1, ny1, nx2, ny2 = rectangle
                points = [QPointF(nx1 + (x - x1) * (nx2 - nx1) / (x2 - x1),
                                 ny1 + (y - y1) * (ny2 - ny1) / (y2 - y1))
                          for x, y in values]
                path.addPolygon(QPolygonF(points))
                path.closeSubpath()
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                path.addRect(area)
        else:
            path.addRect(area)
        return path

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if self._image is None:
            return
        painter.save()
        handle_size = 6 / self.transform().m11()
        for index, rectangle in self._windows.items():
            if index in self._hidden_overlays and not (
                    self._drag is not None and self._drag.index == index):
                continue
            if self._drag is not None and self._drag.index == index:
                rectangle = self._drag.rectangle
            selected = index == self._selected
            color = QColor("#ffcf4a" if selected else "#38d4a0")
            if not self._enabled[index]:
                color = QColor("#a2a6ad")
            pen = QPen(color, 2 if selected else 1)
            pen.setCosmetic(True)
            if not self._enabled[index]:
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            transform = self._roi_transform(index, rectangle)
            painter.drawPath(transform.map(self._shape_path(index, rectangle)))
            if selected and self._editable:
                painter.setBrush(color)
                for _, x, y in self._handles(rectangle):
                    point = transform.map(QPointF(x, y))
                    x, y = point.x(), point.y()
                    painter.drawRect(QRectF(x - handle_size / 2, y - handle_size / 2,
                                            handle_size, handle_size))
                handle = self._rotation_handle(index, rectangle)
                if handle is not None:
                    top = transform.map(QPointF((rectangle[0] + rectangle[2]) / 2,
                                                rectangle[1]))
                    painter.drawLine(top, handle)
                    radius = 5 / self.transform().m11()
                    painter.drawEllipse(handle, radius, radius)
        if self._polygon:
            pen = QPen(QColor("#ffcf4a"), 2)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in self._polygon]))
        if self._zoom_rectangle is not None:
            pen = QPen(QColor("#58b8ff"), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self._zoom_rectangle)
        painter.restore()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._image is None:
            return
        painter = QPainter(self.viewport())
        try:
            width, height = self.viewport().width(), self.viewport().height()
            scale = self.transform().m11()
            self._draw_window_labels(painter, width, height)
            if not self._rulers:
                return
            origin = self.mapFromScene(QPointF(0, 0))
            image_height, image_width = self._image.shape[:2]
            end = self.mapFromScene(QPointF(image_width, image_height))
            painter.setPen(QPen(QColor("#46d335"), 1, Qt.PenStyle.DotLine))
            painter.drawRect(QRectF(origin, end))
            font = painter.font()
            font.setPixelSize(11)
            painter.setFont(font)
            painter.drawText(max(24, origin.x()), max(36, origin.y() - 6),
                             f"{image_width} pixel")
            painter.drawText(min(width - 80, end.x() + 4), max(48, (origin.y() + end.y()) // 2),
                             f"{image_height} pixel")
            painter.fillRect(0, 0, width, 22, QColor("#000000"))
            painter.fillRect(0, 0, 22, height, QColor("#000000"))
            painter.setPen(QColor("#f1e947"))
            desired = 95 / scale
            base = 10 ** math.floor(math.log10(desired))
            step = next(value * base for value in (1, 2, 5, 10) if value * base >= desired)
            minor = step / 5
            for vertical, extent, offset in ((False, width, origin.x()), (True, height, origin.y())):
                first = math.floor(-offset / scale / minor)
                last = math.ceil((extent - offset) / scale / minor)
                for tick in range(first, last + 1):
                    pixel = round(offset + tick * minor * scale)
                    major = tick % 5 == 0
                    if vertical:
                        painter.drawLine(0, pixel, 8 if major else 4, pixel)
                        if major and pixel > 28:
                            painter.drawText(9, pixel + 4, f"{tick * minor:g}")
                    else:
                        painter.drawLine(pixel, 0, pixel, 8 if major else 4)
                        if major and pixel > 22:
                            painter.drawText(pixel + 2, 19, f"{tick * minor:g}")
        finally:
            painter.end()

    def _draw_window_labels(self, painter, viewport_width, viewport_height):
        for index, rectangle in self._windows.items():
            if index in self._hidden_overlays and not (
                    self._drag is not None and self._drag.index == index):
                continue
            if self._drag is not None and self._drag.index == index:
                rectangle = self._drag.rectangle
            label = self._window_labels.get(index, self.window_label(index))
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            padding = 3
            label_width = text_width + padding * 2
            label_height = text_height + baseline + padding * 2
            badge = np.zeros((label_height, label_width, 4), dtype=np.uint8)
            badge[:, :, :3] = (18, 24, 28)
            badge[:, :, 3] = 220
            cv2.putText(
                badge, label, (padding, padding + text_height),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255, 255), 1, cv2.LINE_AA)
            label_image = QImage(
                badge.data, label_width, label_height, badge.strides[0],
                QImage.Format.Format_RGBA8888).copy()
            anchor = self.mapFromScene(self._roi_transform(index, rectangle).map(
                QPointF(rectangle[0], rectangle[1])))
            x = max(0, min(viewport_width - label_width, anchor.x()))
            y = anchor.y() - label_height
            if y < 0:
                y = min(viewport_height - label_height, anchor.y() + 2)
            painter.drawImage(x, y, label_image)

    def _hit(self, point):
        selected = self._windows.get(self._selected)
        if (selected is not None and self._editable
                and self._selected not in self._hidden_overlays):
            handle = self._rotation_handle(self._selected, selected)
            if handle is not None:
                delta = point - handle
                if math.hypot(delta.x(), delta.y()) <= 8 / self.transform().m11():
                    return self._selected, "rotate"
            tolerance = 7 / self.transform().m11()
            transform = self._roi_transform(self._selected, selected)
            for handle, x, y in self._handles(selected):
                handle_point = transform.map(QPointF(x, y))
                x, y = handle_point.x(), handle_point.y()
                if abs(point.x() - x) <= tolerance and abs(point.y() - y) <= tolerance:
                    return self._selected, handle
        order = list(self._windows)
        if self._selected in order:
            order.remove(self._selected)
            order.append(self._selected)
        for index in reversed(order):
            if index in self._hidden_overlays:
                continue
            rectangle = self._windows[index]
            inverse, _ = self._roi_transform(index, rectangle).inverted()
            local = inverse.map(point)
            path = self._shape_path(index, rectangle)
            outline = QPainterPathStroker()
            outline.setWidth(2 / self.transform().m11())
            if path.contains(local) or outline.createStroke(path).contains(local):
                return index, "move"
        return None, None

    def viewportEvent(self, event):
        if event.type() == QEvent.Type.ToolTip:
            if self._image is not None and self._drag is None:
                _, mode = self._hit(self.mapToScene(event.pos()))
                if mode == "rotate":
                    QToolTip.showText(event.globalPos(), "\u62d6\u52a8\u65cb\u8f6c ROI",
                                      self.viewport())
                    event.accept()
                    return True
            QToolTip.hideText()
        return super().viewportEvent(event)

    def mousePressEvent(self, event):
        position = event.position().toPoint()
        self._mouse_image_position = self.mapToScene(position)
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        if self._image is None or not self.isInteractive():
            super().mousePressEvent(event)
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if (event.button() == Qt.MouseButton.MiddleButton
                or (self._space_down and event.button() == Qt.MouseButton.LeftButton)):
            if self._zoom_start is not None:
                self._cancel_interaction()
            self._pan = (position, event.button())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        point = self.mapToScene(position)
        if self._roi_tool == "zoom":
            height, width = self._image.shape[:2]
            if 0 <= point.x() < width and 0 <= point.y() < height:
                self._zoom_start = point
                self._update_zoom_rectangle(point)
            event.accept()
            return
        if self._roi_tool != "select" and self._editable and self._selected in self._windows:
            height, width = self._image.shape[:2]
            if 0 <= point.x() < width and 0 <= point.y() < height:
                if self._roi_bounds is not None:
                    bx1, by1, bx2, by2 = self._roi_bounds
                    if not (bx1 <= point.x() <= bx2 and by1 <= point.y() <= by2):
                        event.accept()
                        return
                if self._roi_tool == "polygon":
                    xy = [round(point.x()), round(point.y())]
                    if not self._polygon or xy != self._polygon[-1]:
                        self._polygon.append(xy)
                    self.viewport().update()
                else:
                    rectangle = self._windows[self._selected]
                    self._drag = _Drag(self._selected, self._roi_tool, point, rectangle, rectangle)
            event.accept()
            return
        index, mode = self._hit(point)
        if index is None:
            self._pan = (position, event.button())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            if index != self._selected:
                self.set_selected(index)
                generation = self._generation
                self.window_selected.emit(index)
                # Selection may synchronously switch the channel/frame/recipe.
                if generation != self._generation or self._selected != index:
                    event.accept()
                    return
            if self._editable:
                rectangle = self._windows[index]
                height, width = self._image.shape[:2]
                if mode == "rotate":
                    if self._within_bounds(index, rectangle):
                        angle = self._angles.get(index, 0)
                        self._drag = _Drag(index, mode, point, rectangle, rectangle,
                                           original_angle=angle, angle=angle)
                        QToolTip.hideText()
                        self.setCursor(Qt.CursorShape.ClosedHandCursor)
                elif (all(value == int(value) for value in rectangle)
                        and 0 <= rectangle[0] < rectangle[2] <= width
                        and 0 <= rectangle[1] < rectangle[3] <= height):
                    self._drag = _Drag(index, mode, point, rectangle, rectangle)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton and self._roi_tool == "polygon"
                and self._editable and self.isInteractive() and self._selected in self._windows):
            points = list(self._polygon)
            if len(points) >= 3:
                from shapely.geometry import Polygon
                polygon = Polygon(points)
                if polygon.is_valid and polygon.area > 0:
                    index = self._selected
                    xs, ys = zip(*points)
                    rectangle = (min(xs), min(ys), max(xs), max(ys))
                    angle = self._angles.get(index, 0)
                    if angle:
                        inverse = QTransform().rotate(-angle)
                        local = [inverse.map(QPointF(x, y)) for x, y in points]
                        xs, ys = [p.x() for p in local], [p.y() for p in local]
                        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                        center = QTransform().rotate(angle).map(QPointF(cx, cy))
                        rectangle = self._centered_rectangle(
                            center.x(), center.y(), math.ceil(max(xs) - min(xs) - 1e-7),
                            math.ceil(max(ys) - min(ys) - 1e-7))
                        center = self._qrect(rectangle).center()
                        points = [[round(p.x() - cx + center.x()), round(p.y() - cy + center.y())]
                                  for p in local]
                    if self._within_bounds(index, rectangle):
                        from algorithm_registry import validate_geometry
                        geometry = {"kind": "polygon", "points": points}
                        # Pixel quantization can collapse, cross or reverse thin polygons.
                        try:
                            validate_geometry(geometry, rectangle, self._image.shape[1::-1])
                        except ValueError:
                            event.accept()
                            return
                        if Polygon(points).exterior.is_ccw != polygon.exterior.is_ccw:
                            event.accept()
                            return
                        if index in self._hidden_overlays:
                            self.reveal_window_overlay(index)
                        self._cancel_interaction()
                        self.geometry_changed.emit(index, geometry, rectangle)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _edit_bounds(self):
        height, width = self._image.shape[:2]
        if self._roi_bounds is None:
            return 0, 0, width, height
        x1, y1, x2, y2 = self._roi_bounds
        return max(0, x1), max(0, y1), min(width, x2), min(height, y2)

    def _within_bounds(self, index, rectangle, *, allow_empty=False, angle=None):
        x1, y1, x2, y2 = rectangle
        if x2 < x1 or y2 < y1 or (not allow_empty and (x2 == x1 or y2 == y1)):
            return False
        bx1, by1, bx2, by2 = self._edit_bounds()
        # The stored unrotated crop and its rotated footprint must both be valid.
        area = self._rotated_bounds(index, rectangle, angle=angle).united(self._qrect(rectangle))
        epsilon = 1e-7
        if (area.left() < bx1 - epsilon or area.top() < by1 - epsilon
                or area.right() > bx2 + epsilon or area.bottom() > by2 + epsilon):
            return False
        return not self._roi_bounds_strict_smaller or (
            x2 - x1 < bx2 - bx1 and y2 - y1 < by2 - by1)

    def _limit_drag(self, index, candidate, fallback):
        rectangle = candidate(1)
        if self._within_bounds(index, rectangle):
            return rectangle
        # Along the drag segment every corner is affine in the cursor delta.
        # Recheck integer coordinates at each step so rounding cannot cross bounds.
        low, high = 0.0, 1.0
        best = fallback
        for _ in range(32):
            middle = (low + high) / 2
            rectangle = candidate(middle)
            if self._within_bounds(index, rectangle, allow_empty=True):
                low = middle
                if self._within_bounds(index, rectangle):
                    best = rectangle
            else:
                high = middle
        return best

    @staticmethod
    def _centered_rectangle(cx, cy, width, height):
        width, height = max(0, round(width)), max(0, round(height))
        x1, y1 = round(cx - width / 2), round(cy - height / 2)
        return x1, y1, x1 + width, y1 + height

    def _update_drag(self, point):
        drag = self._drag
        if (drag is None or self._image is None or not self._editable
                or not self.isInteractive()):
            return
        if drag.mode == "rotate":
            center = self._qrect(drag.original).center()
            start, end = drag.start - center, point - center
            # The bearing is undefined at the center; never commit that sample.
            if math.hypot(end.x(), end.y()) * self.transform().m11() < 3:
                drag.rotation_valid = False
                return
            delta = math.degrees(math.atan2(end.y(), end.x())
                                 - math.atan2(start.y(), start.x()))
            angle = (drag.original_angle + delta + 180) % 360 - 180
            drag.rotation_valid = self._within_bounds(drag.index, drag.original, angle=angle)
            if drag.rotation_valid:
                drag.angle = angle
                self.viewport().update()
            return
        x1, y1, x2, y2 = map(int, drag.original)
        angle = math.radians(self._angles.get(drag.index, 0))
        cosine, sine = math.cos(angle), math.sin(angle)
        screen_dx = point.x() - drag.start.x()
        screen_dy = point.y() - drag.start.y()
        dx = cosine * screen_dx + sine * screen_dy
        dy = -sine * screen_dx + cosine * screen_dy
        bx1, by1, bx2, by2 = self._edit_bounds()
        if drag.mode in {"rectangle", "ellipse", "circle"}:
            if not angle:
                start_x = max(bx1, min(bx2, round(drag.start.x())))
                start_y = max(by1, min(by2, round(drag.start.y())))
                end_x = max(bx1, min(bx2, round(point.x())))
                end_y = max(by1, min(by2, round(point.y())))
                if self._roi_bounds_strict_smaller:
                    max_width, max_height = bx2 - bx1 - 1, by2 - by1 - 1
                    end_x = max(start_x - max_width, min(end_x, start_x + max_width))
                    end_y = max(start_y - max_height, min(end_y, start_y + max_height))
                rectangle = (min(start_x, end_x), min(start_y, end_y),
                             max(start_x, end_x), max(start_y, end_y))
            else:
                def candidate(fraction):
                    return self._centered_rectangle(
                        drag.start.x() + screen_dx * fraction / 2,
                        drag.start.y() + screen_dy * fraction / 2,
                        abs(dx) * fraction, abs(dy) * fraction)
                rectangle = self._limit_drag(drag.index, candidate, candidate(0))
        elif drag.mode == "move":
            area = self._rotated_bounds(drag.index, drag.original).united(self._qrect(drag.original))
            min_dx, max_dx = math.ceil(bx1 - area.left() - 1e-7), math.floor(bx2 - area.right() + 1e-7)
            min_dy, max_dy = math.ceil(by1 - area.top() - 1e-7), math.floor(by2 - area.bottom() + 1e-7)
            if min_dx > max_dx or min_dy > max_dy:
                return
            dx = max(min_dx, min(round(screen_dx), max_dx))
            dy = max(min_dy, min(round(screen_dy), max_dy))
            rectangle = (x1 + dx, y1 + dy, x2 + dx, y2 + dy)
        else:
            if not angle:
                dx, dy = round(dx), round(dy)
                max_width = bx2 - bx1 - int(self._roi_bounds_strict_smaller)
                max_height = by2 - by1 - int(self._roi_bounds_strict_smaller)
                if "l" in drag.mode:
                    x1 = max(bx1, x2 - max_width, min(x1 + dx, x2 - 1))
                if "r" in drag.mode:
                    x2 = min(bx2, x1 + max_width, max(x1 + 1, x2 + dx))
                if "t" in drag.mode:
                    y1 = max(by1, y2 - max_height, min(y1 + dy, y2 - 1))
                if "b" in drag.mode:
                    y2 = min(by2, y1 + max_height, max(y1 + 1, y2 + dy))
                rectangle = (x1, y1, x2, y2)
            else:
                left = min(dx, x2 - x1 - 1) if "l" in drag.mode else 0
                right = max(dx, 1 - (x2 - x1)) if "r" in drag.mode else 0
                top = min(dy, y2 - y1 - 1) if "t" in drag.mode else 0
                bottom = max(dy, 1 - (y2 - y1)) if "b" in drag.mode else 0
                shift_x, shift_y = (left + right) / 2, (top + bottom) / 2

                def candidate(fraction):
                    return self._centered_rectangle(
                        (x1 + x2) / 2 + (cosine * shift_x - sine * shift_y) * fraction,
                        (y1 + y2) / 2 + (sine * shift_x + cosine * shift_y) * fraction,
                        x2 - x1 + (right - left) * fraction,
                        y2 - y1 + (bottom - top) * fraction)
                rectangle = self._limit_drag(drag.index, candidate, drag.original)
        drag.rectangle = rectangle
        self.viewport().update()

    def _update_zoom_rectangle(self, point):
        if self._zoom_start is None or self._image is None or not self.isInteractive():
            return
        height, width = self._image.shape[:2]
        end = QPointF(max(0, min(width, point.x())), max(0, min(height, point.y())))
        self._zoom_rectangle = QRectF(self._zoom_start, end).normalized()
        self.viewport().update()

    def mouse_image_position(self):
        point = self._mouse_image_position
        if self._image is None or point is None:
            return None
        height, width = self._image.shape[:2]
        if 0 <= point.x() < width and 0 <= point.y() < height:
            return QPointF(point)
        return None

    def mouseMoveEvent(self, event):
        position = event.position().toPoint()
        point = self.mapToScene(position)
        self._mouse_image_position = point
        if self._pan is not None:
            previous, button = self._pan
            delta = position - previous
            self._pan = (position, button)
            self._fit_to_view = False
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
        elif self._drag is not None:
            self._update_drag(point)
        elif self._zoom_start is not None:
            self._update_zoom_rectangle(point)
        else:
            index, mode = self._hit(point) if self._image is not None else (None, None)
            direction = {"l": 0, "r": 0, "t": 90, "b": 90,
                         "lt": 45, "rb": 45, "rt": 135, "lb": 135}
            cursors = (Qt.CursorShape.SizeHorCursor, Qt.CursorShape.SizeFDiagCursor,
                       Qt.CursorShape.SizeVerCursor, Qt.CursorShape.SizeBDiagCursor)
            cursor = (cursors[round((direction[mode] + self._angles.get(index, 0)) / 45) % 4]
                      if mode in direction else Qt.CursorShape.OpenHandCursor if mode == "rotate"
                      else Qt.CursorShape.SizeAllCursor)
            drawing = self.isInteractive() and (
                self._roi_tool == "zoom" or (self._roi_tool != "select" and self._editable))
            self.setCursor(Qt.CursorShape.CrossCursor if drawing
                           else cursor if index is not None and self._editable and self.isInteractive()
                           else Qt.CursorShape.ArrowCursor)
        event.accept()
        if self._image is not None:
            point = self.mapToScene(position)
            x, y = math.floor(point.x()), math.floor(point.y())
            height, width = self._image.shape[:2]
            if 0 <= x < width and 0 <= y < height:
                value = self._image[y, x]
                raw = int(value) if np.ndim(value) == 0 else tuple(map(int, value))
                self.pixel_hover.emit(x, y, raw)

    def mouseReleaseEvent(self, event):
        if self._pan is not None and event.button() == self._pan[1]:
            self._cancel_interaction()
            event.accept()
            return
        if self._zoom_start is not None and event.button() == Qt.MouseButton.LeftButton:
            self._update_zoom_rectangle(self.mapToScene(event.position().toPoint()))
            area = self._zoom_rectangle
            self._cancel_interaction()
            event.accept()
            scale = self.transform().m11()
            if (area is None or min(area.width(), area.height()) * scale < 4
                    or self._image is None or not self.isInteractive()):
                return
            rectangle = tuple(round(value) for value in
                              (area.left(), area.top(), area.right(), area.bottom()))
            if rectangle[2] <= rectangle[0] or rectangle[3] <= rectangle[1]:
                return
            generation = self._generation
            self.set_roi_tool("select")
            # Toolbar callbacks may synchronously replace the frame or revoke access.
            if (generation == self._generation and self._roi_tool == "select"
                    and self._image is not None and self.isInteractive()):
                self._focus_area(self._qrect(rectangle))
                self.zoom_area_selected.emit(rectangle)
            return
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._update_drag(self.mapToScene(event.position().toPoint()))
            drag = self._drag
            self._cancel_interaction()
            event.accept()
            # Clear state before emission: the caller may replace the entire scene.
            if drag.mode == "rotate":
                changed = abs((drag.angle - drag.original_angle + 180) % 360 - 180) > 1e-7
                if (changed and drag.rotation_valid and self._rotation_enabled
                        and self._editable and self.isInteractive() and self.isEnabled()
                        and self._image is not None
                        and self._within_bounds(drag.index, drag.original, angle=drag.angle)):
                    self.angle_changed.emit(drag.index, drag.angle)
                return
            shape_changed = (drag.mode in {"rectangle", "ellipse", "circle"}
                             and self._geometries.get(drag.index, {}).get(
                                 "kind", "rectangle") != drag.mode)
            valid = (self._editable and self.isInteractive()
                     and self._within_bounds(drag.index, drag.rectangle))
            if valid and drag.index in self._hidden_overlays:
                self.reveal_window_overlay(drag.index)
            if ((drag.rectangle != drag.original or shape_changed) and valid):
                if drag.mode in {"ellipse", "circle"} or shape_changed:
                    self.geometry_changed.emit(drag.index, {"kind": drag.mode}, drag.rectangle)
                else:
                    self.roi_changed.emit(drag.index, drag.rectangle)
            return
        super().mouseReleaseEvent(event)

    def _cancel_interaction(self):
        if self._drag is not None and self._drag.mode == "rotate":
            QToolTip.hideText()
        self._drag = None
        self._zoom_start = None
        self._zoom_rectangle = None
        self._pan = None
        self._polygon = []
        self.unsetCursor()
        self.viewport().update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._roi_tool == "zoom":
            self.set_roi_tool("select")
            event.accept()
        elif event.key() == Qt.Key.Key_Escape and (
                self._drag is not None or self._pan is not None or self._polygon):
            self._cancel_interaction()
            event.accept()
        elif event.key() == Qt.Key.Key_Space:
            self._space_down = True
            event.accept()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self._space_down = False
            event.accept()
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self._space_down = False
        self._cancel_interaction()
        super().focusOutEvent(event)

    def closeEvent(self, event):
        self._generation += 1
        self._cancel_interaction()
        super().closeEvent(event)
