"""
Custom native PyQt5 widgets for Metallography Stitcher (Dual-Theme Edition).
Unified 16px / 1.5px stroke vector icons, zero emojis, live dark/light theme sync.
"""
import os
import math
import numpy as np
import cv2
from PyQt5.QtCore import (
    Qt, QRect, QRectF, QPoint, QPointF, QSize,
    pyqtSignal, pyqtProperty, QPropertyAnimation, QEasingCurve
)
from PyQt5.QtGui import (
    QPainter, QPen, QBrush, QColor, QPixmap, QImage, QIcon, QFont, QPainterPath, QPolygonF
)
from PyQt5.QtWidgets import (
    QApplication, QWidget, QFrame, QLabel, QPushButton, QAbstractButton,
    QVBoxLayout, QHBoxLayout, QMenu, QSizePolicy
)

import theme
from stitch_core import (
    imread_unicode, apply_image_adjustments, rotate_image_bound,
    get_rotated_bounds, resolve_scale_bar_um, format_length_um,
    transform_point_on_rotate, normalize_measurement, find_largest_inscribed_rect
)


def _text_width(fm, text):
    return fm.horizontalAdvance(text) if hasattr(fm, "horizontalAdvance") else fm.width(text)


def make_icon(name, color=None, size=16):
    """Draw crisp 1.5px-stroke geometric vector icons (no emojis, consistent stroke)."""
    if color is None:
        color = theme.current["TEXT_SECONDARY"]
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(color), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    s = float(size)
    if name == "reticle":
        c = s / 2.0
        r = s * 0.34
        p.drawEllipse(QPointF(c, c), r, r)
        p.drawLine(QPointF(c, s * 0.08), QPointF(c, c - r * 0.45))
        p.drawLine(QPointF(c, c + r * 0.45), QPointF(c, s * 0.92))
        p.drawLine(QPointF(s * 0.08, c), QPointF(c - r * 0.45, c))
        p.drawLine(QPointF(c + r * 0.45, c), QPointF(s * 0.92, c))
    elif name == "sun":
        c = s / 2.0
        p.drawEllipse(QPointF(c, c), 3.0, 3.0)
        for deg in range(0, 360, 45):
            rad = math.radians(deg)
            p.drawLine(
                QPointF(c + 5.0 * math.cos(rad), c + 5.0 * math.sin(rad)),
                QPointF(c + 6.8 * math.cos(rad), c + 6.8 * math.sin(rad)),
            )
    elif name == "moon":
        path = QPainterPath()
        path.moveTo(12.8, 9.6)
        path.arcTo(QRectF(2.8, 2.8, 10.4, 10.4), -18, -252)
        path.arcTo(QRectF(5.6, 2.2, 8.2, 8.2), 118, 145)
        p.drawPath(path)
    elif name == "folder_plus":
        path = QPainterPath()
        path.moveTo(2.0, 4.5)
        path.lineTo(2.0, 12.5)
        path.lineTo(14.0, 12.5)
        path.lineTo(14.0, 5.5)
        path.lineTo(8.2, 5.5)
        path.lineTo(6.8, 3.8)
        path.lineTo(2.0, 3.8)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(8.0, 7.5), QPointF(8.0, 10.7))
        p.drawLine(QPointF(6.4, 9.1), QPointF(9.6, 9.1))
    elif name == "folder_open":
        path = QPainterPath()
        path.moveTo(2.0, 4.0)
        path.lineTo(2.0, 12.5)
        path.lineTo(14.0, 12.5)
        path.lineTo(14.0, 5.5)
        path.lineTo(8.2, 5.5)
        path.lineTo(6.8, 3.8)
        path.lineTo(2.0, 3.8)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "external":
        p.drawLine(QPointF(9.5, 2.5), QPointF(13.5, 2.5))
        p.drawLine(QPointF(13.5, 2.5), QPointF(13.5, 6.5))
        p.drawLine(QPointF(13.5, 2.5), QPointF(7.5, 8.5))
        path = QPainterPath()
        path.moveTo(7.5, 3.5)
        path.lineTo(3.0, 3.5)
        path.lineTo(3.0, 13.0)
        path.lineTo(12.5, 13.0)
        path.lineTo(12.5, 8.5)
        p.drawPath(path)
    elif name == "zoom_in":
        p.drawEllipse(QPointF(7.0, 7.0), 4.5, 4.5)
        p.drawLine(QPointF(10.3, 10.3), QPointF(13.5, 13.5))
        p.drawLine(QPointF(7.0, 5.0), QPointF(7.0, 9.0))
        p.drawLine(QPointF(5.0, 7.0), QPointF(9.0, 7.0))
    elif name == "zoom_out":
        p.drawEllipse(QPointF(7.0, 7.0), 4.5, 4.5)
        p.drawLine(QPointF(10.3, 10.3), QPointF(13.5, 13.5))
        p.drawLine(QPointF(5.0, 7.0), QPointF(9.0, 7.0))
    elif name == "fit":
        p.drawLine(QPointF(2.5, 5.5), QPointF(2.5, 2.5))
        p.drawLine(QPointF(2.5, 2.5), QPointF(5.5, 2.5))
        p.drawLine(QPointF(10.5, 2.5), QPointF(13.5, 2.5))
        p.drawLine(QPointF(13.5, 2.5), QPointF(13.5, 5.5))
        p.drawLine(QPointF(2.5, 10.5), QPointF(2.5, 13.5))
        p.drawLine(QPointF(2.5, 13.5), QPointF(5.5, 13.5))
        p.drawLine(QPointF(10.5, 13.5), QPointF(13.5, 13.5))
        p.drawLine(QPointF(13.5, 13.5), QPointF(13.5, 10.5))
    elif name == "play":
        p.setBrush(QColor(color))
        path = QPainterPath()
        path.moveTo(4.5, 3.0)
        path.lineTo(13.0, 8.0)
        path.lineTo(4.5, 13.0)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "hand":
        # Clean 4-way pan arrows
        c = s / 2.0
        p.drawLine(QPointF(c, 2.5), QPointF(c, 13.5))
        p.drawLine(QPointF(2.5, c), QPointF(13.5, c))
        p.drawLine(QPointF(c - 2.2, 4.7), QPointF(c, 2.5))
        p.drawLine(QPointF(c + 2.2, 4.7), QPointF(c, 2.5))
        p.drawLine(QPointF(c - 2.2, 11.3), QPointF(c, 13.5))
        p.drawLine(QPointF(c + 2.2, 11.3), QPointF(c, 13.5))
        p.drawLine(QPointF(4.7, c - 2.2), QPointF(2.5, c))
        p.drawLine(QPointF(4.7, c + 2.2), QPointF(2.5, c))
        p.drawLine(QPointF(11.3, c - 2.2), QPointF(13.5, c))
        p.drawLine(QPointF(11.3, c + 2.2), QPointF(13.5, c))
    elif name == "ruler":
        # Diagonal precision caliper / ruler line with ticks
        p.drawLine(QPointF(3.0, 13.0), QPointF(13.0, 3.0))
        p.drawLine(QPointF(2.0, 10.5), QPointF(5.5, 14.0))
        p.drawLine(QPointF(10.5, 2.0), QPointF(14.0, 5.5))
        p.drawLine(QPointF(6.5, 6.5), QPointF(8.5, 8.5))
    elif name == "level":
        # Horizontal leveling reference + angle line
        p.drawLine(QPointF(2.0, 10.5), QPointF(14.0, 10.5))
        p.drawLine(QPointF(3.0, 7.5), QPointF(13.0, 4.5))
        p.drawEllipse(QPointF(8.0, 10.5), 1.4, 1.4)
    elif name == "crop":
        p.drawLine(QPointF(4.5, 2.0), QPointF(4.5, 11.5))
        p.drawLine(QPointF(4.5, 11.5), QPointF(14.0, 11.5))
        p.drawLine(QPointF(2.0, 4.5), QPointF(11.5, 4.5))
        p.drawLine(QPointF(11.5, 4.5), QPointF(11.5, 14.0))
    elif name == "grid":
        p.drawRect(QRectF(2.5, 2.5, 11.0, 11.0))
        p.drawLine(QPointF(8.0, 2.5), QPointF(8.0, 13.5))
        p.drawLine(QPointF(2.5, 8.0), QPointF(13.5, 8.0))
    elif name == "sliders":
        p.drawLine(QPointF(2.5, 4.5), QPointF(13.5, 4.5))
        p.drawLine(QPointF(2.5, 8.0), QPointF(13.5, 8.0))
        p.drawLine(QPointF(2.5, 11.5), QPointF(13.5, 11.5))
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(5.5, 4.5), 1.4, 1.4)
        p.drawEllipse(QPointF(10.5, 8.0), 1.4, 1.4)
        p.drawEllipse(QPointF(7.0, 11.5), 1.4, 1.4)
    elif name == "rotate":
        path = QPainterPath()
        path.arcMoveTo(QRectF(3.0, 3.0, 10.0, 10.0), 40)
        path.arcTo(QRectF(3.0, 3.0, 10.0, 10.0), 40, -280)
        p.drawPath(path)
        p.drawLine(QPointF(11.8, 3.2), QPointF(12.2, 6.4))
        p.drawLine(QPointF(11.8, 3.2), QPointF(8.8, 4.4))

    p.end()
    return QIcon(pm)


class ToggleSwitch(QAbstractButton):
    """Smooth 34x18 precision toggle switch with 150ms cubic-out transition."""

    def __init__(self, checked=False, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(34, 18)
        self.setCursor(Qt.PointingHandCursor)
        self._pos = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"thumbPos", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self.toggled.connect(self._on_toggled)

    def _get_pos(self):
        return self._pos

    def _set_pos(self, val):
        self._pos = val
        self.update()

    thumbPos = pyqtProperty(float, _get_pos, _set_pos)

    def _on_toggled(self, checked):
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def apply_theme(self):
        self.update()

    def paintEvent(self, event):
        t = theme.current
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()

        if self.isEnabled():
            if self.isChecked():
                track_color = QColor(t["ACCENT_AMBER"])
                thumb_color = QColor("#FFFFFF")
            else:
                track_color = QColor(t["BORDER_BUTTON"])
                thumb_color = QColor("#FFFFFF" if not t["is_dark"] else t["TEXT_PRIMARY"])
        else:
            track_color = QColor(t["BORDER_HAIRLINE"])
            thumb_color = QColor(t["TEXT_MUTED"])

        p.setPen(Qt.NoPen)
        p.setBrush(track_color)
        p.drawRoundedRect(QRectF(0, 0, w, h), h / 2.0, h / 2.0)

        margin = 2.5
        d = h - 2 * margin
        x = margin + self._pos * (w - 2 * margin - d)
        p.setBrush(thumb_color)
        p.drawEllipse(QRectF(x, margin, d, d))
        p.end()


class SegmentedControl(QFrame):
    """3-way segmented selector with crisp elevated active pill."""
    changed = pyqtSignal(str)

    def __init__(self, options, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        self._buttons = []
        self._values = []
        self._current = options[0][1]

        for label, val in options:
            btn = QPushButton(label)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFixedHeight(26)
            btn.clicked.connect(lambda _=False, v=val: self.set_value(v))
            layout.addWidget(btn, 1)
            self._buttons.append(btn)
            self._values.append(val)

        self.apply_theme()

    def value(self):
        return self._current

    def set_value(self, val):
        if val != self._current and val in self._values:
            self._current = val
            self.apply_theme()
            self.changed.emit(val)

    def apply_theme(self):
        t = theme.current
        track_bg = t["BG_DEEPEST"] if t["is_dark"] else "#E6E2D8"
        self.setStyleSheet(
            f"SegmentedControl {{ background-color: {track_bg}; "
            f"border: 1px solid {t['BORDER_BUTTON']}; border-radius: 6px; }}"
        )
        for btn, val in zip(self._buttons, self._values):
            if val == self._current:
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: {t['BG_CONTROL']}; color: {t['TEXT_PRIMARY']}; "
                    f"border: 1px solid {t['BORDER_BUTTON']}; border-radius: 4px; font-size: 12px; font-weight: 600; }}"
                )
            else:
                btn.setStyleSheet(
                    f"QPushButton {{ background: transparent; color: {t['TEXT_SECONDARY']}; "
                    f"border: none; border-radius: 4px; font-size: 12px; font-weight: 400; }}"
                    f"QPushButton:hover {{ color: {t['TEXT_PRIMARY']}; }}"
                )


class DropZoneWidget(QFrame):
    """Quiet dashed import zone: click or drag-and-drop folders."""
    clicked = pyqtSignal()
    paths_dropped = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(76)
        self._drag_over = False
        self._hovered = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(4)
        layout.setAlignment(Qt.AlignCenter)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        top_row.setAlignment(Qt.AlignCenter)

        self._icon_lbl = QLabel()
        self._icon_lbl.setStyleSheet("background: transparent; border: none;")

        self._title_lbl = QLabel("拖入试样目录，或点击添加")
        self._sub_lbl = QLabel("支持单个试样文件夹或批量总目录")
        self._sub_lbl.setAlignment(Qt.AlignCenter)

        top_row.addWidget(self._icon_lbl)
        top_row.addWidget(self._title_lbl)
        layout.addLayout(top_row)
        layout.addWidget(self._sub_lbl)

        self.apply_theme()

    def apply_theme(self):
        t = theme.current
        self._icon_lbl.setPixmap(make_icon("folder_plus", t["ACCENT_AMBER"], 16).pixmap(16, 16))
        self._title_lbl.setStyleSheet(
            f"color: {t['TEXT_PRIMARY']}; font-size: 13px; font-weight: 500; background: transparent; border: none;"
        )
        self._sub_lbl.setStyleSheet(
            f"color: {t['TEXT_MUTED']}; font-size: 11px; background: transparent; border: none;"
        )
        self._update_style()

    def _update_style(self):
        t = theme.current
        if self._drag_over:
            border = t["ACCENT_AMBER"]
            bg = t["BG_ACTIVE_ROW"]
        elif self._hovered:
            border = t["BORDER_STRONG"]
            bg = t["BG_RAISED"]
        else:
            border = t["BORDER_BUTTON"]
            bg = t["BG_SURFACE"]
        self.setStyleSheet(
            f"DropZoneWidget {{ background-color: {bg}; border: 1px dashed {border}; border-radius: 8px; }}"
        )

    def enterEvent(self, event):
        self._hovered = True
        self._update_style()

    def leaveEvent(self, event):
        self._hovered = False
        self._update_style()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.isEnabled():
            self.clicked.emit()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and self.isEnabled():
            self._drag_over = True
            self._update_style()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self._drag_over = False
        self._update_style()

    def dropEvent(self, event):
        self._drag_over = False
        self._update_style()
        if event.mimeData().hasUrls() and self.isEnabled():
            paths = [u.toLocalFile() for u in event.mimeData().urls()]
            self.paths_dropped.emit(paths)


class SpecimenRowWidget(QFrame):
    """Quiet flat specimen row with 2px left optical-amber selection bar."""
    selected_signal = pyqtSignal(int)
    stitch_single_requested = pyqtSignal(int)
    remove_requested = pyqtSignal(int)

    def __init__(self, row_idx, name, tile_count, folder_path, parent=None):
        super().__init__(parent)
        self.row_idx = row_idx
        self.name = name
        self.tile_count = tile_count
        self.folder_path = folder_path
        self.state = "pending"
        self.progress_pct = 0
        self.status_text = "待拼接"
        self.meta_text = f"{tile_count} 张"
        self._selected = False
        self._hovered = False

        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(folder_path)
        self.setFixedHeight(52)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 8, 12, 8)
        outer.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(8)
        top.setContentsMargins(0, 0, 0, 0)

        self._dot = QLabel()
        self._dot.setFixedSize(6, 6)
        self._name_lbl = QLabel(name)
        self._status_lbl = QLabel(self.status_text)
        self._status_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        top.addWidget(self._dot)
        top.addWidget(self._name_lbl, 1)
        top.addWidget(self._status_lbl)
        outer.addLayout(top)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(14, 0, 0, 0)
        bottom.setSpacing(8)
        self._meta_lbl = QLabel(self.meta_text)
        bottom.addWidget(self._meta_lbl, 1)
        outer.addLayout(bottom)

        self.apply_theme()

    def set_selected(self, sel):
        if self._selected != sel:
            self._selected = sel
            self.update()

    def set_state(self, state, status_text, meta_text=None, pct=0):
        self.state = state
        self.status_text = status_text
        if meta_text is not None:
            self.meta_text = meta_text
        self.progress_pct = pct
        self.apply_theme()

    def apply_theme(self):
        t = theme.current
        dot_color = {
            "pending": t["TEXT_MUTED"],
            "running": t["ACCENT_AMBER"],
            "done": t["SEMANTIC_OK"],
            "error": t["SEMANTIC_ERR"],
        }.get(self.state, t["TEXT_MUTED"])

        self._dot.setStyleSheet(f"background-color: {dot_color}; border-radius: 3px;")
        self._name_lbl.setStyleSheet(
            f"color: {t['TEXT_PRIMARY']}; font-size: 13px; font-weight: 500; background: transparent;"
        )
        self._status_lbl.setText(self.status_text)
        self._status_lbl.setStyleSheet(
            f"color: {dot_color}; font-family: {theme.FONT_MONO}; font-size: 11px; font-weight: 500; background: transparent;"
        )
        self._meta_lbl.setText(self.meta_text)
        self._meta_lbl.setStyleSheet(
            f"color: {t['TEXT_MUTED']}; font-family: {theme.FONT_MONO}; font-size: 11px; background: transparent;"
        )
        self.update()

    def enterEvent(self, event):
        self._hovered = True
        self.update()

    def leaveEvent(self, event):
        self._hovered = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.selected_signal.emit(self.row_idx)

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        label_stitch = "重新拼接此试样" if self.state == "done" else "仅拼接此试样"
        act_stitch = menu.addAction(label_stitch)
        act_remove = menu.addAction("从队列移除")
        chosen = menu.exec_(event.globalPos())
        if chosen == act_stitch:
            self.stitch_single_requested.emit(self.row_idx)
        elif chosen == act_remove:
            self.remove_requested.emit(self.row_idx)

    def paintEvent(self, event):
        t = theme.current
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()

        if self._selected:
            bg = QColor(t["BG_ACTIVE_ROW"])
        elif self._hovered:
            bg = QColor(t["BG_SURFACE"])
        else:
            bg = QColor(Qt.transparent)

        if bg.alpha() > 0:
            p.setPen(Qt.NoPen)
            p.setBrush(bg)
            p.drawRoundedRect(QRectF(0, 0, w, h), 6.0, 6.0)

        if self._selected:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(t["ACCENT_AMBER"]))
            p.drawRoundedRect(QRectF(0, 8, 2.5, h - 16), 1.2, 1.2)

        if self.state == "running":
            track_x = 14
            track_w = max(0, w - 26)
            track_y = h - 3
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(t["BORDER_BUTTON"]))
            p.drawRoundedRect(QRectF(track_x, track_y, track_w, 2.0), 1.0, 1.0)
            fill_w = track_w * max(0.0, min(1.0, self.progress_pct / 100.0))
            if fill_w > 0:
                p.setBrush(QColor(t["ACCENT_AMBER"]))
                p.drawRoundedRect(QRectF(track_x, track_y, fill_w, 2.0), 1.0, 1.0)

        p.end()


def _snap_45(p1, p2):
    """Snap p2 relative to p1 to nearest 45-degree angle (0/45/90/...)."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return p2
    ang = math.atan2(dy, dx)
    snapped = round(ang / (math.pi / 4.0)) * (math.pi / 4.0)
    return (p1[0] + dist * math.cos(snapped), p1[1] + dist * math.sin(snapped))


def _dist_point_to_seg(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-6:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


class OpticalCanvasWidget(QWidget):
    """
    Pure QPainter optical inspection stage supporting:
    - Pan/Zoom (wheel around cursor, drag, Spacebar temp-pan, double-click fit)
    - Measure mode (click-to-click OR drag, Shift 45-deg snap, endpoint/segment drag editing, show/hide, right-click delete)
    - Straighten mode (auto horizontal/vertical snap, live guide crosshair, preserves measurements on rotation)
    - Crop mode (8 resize handles + drag-inside move)
    - Tile seam overlay (hover/click highlight single tile, cycle overlapping tiles, right-click open original)
    - Live non-destructive Brightness / Contrast / Sharpness + press-and-hold compare original
    - Publication-grade Scale Bar overlay (synced with crop ROI)
    """
    zoom_changed = pyqtSignal(float, bool)
    measurements_changed = pyqtSignal(list)        # list of normalized dicts
    measurement_selected = pyqtSignal(int)         # selected measurement index (-1 if none)
    straighten_requested = pyqtSignal(float)       # delta angle in degrees
    crop_changed = pyqtSignal(object)              # (x1, y1, x2, y2) or None
    open_tile_requested = pyqtSignal(str)          # tile filename

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._base_bgr = None
        self._pixmap = None
        self._base_full_size = None
        self._full_size = None

        self._fit_mode = True
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._mode = "pan"          # pan | measure | straighten | crop
        self._temp_pan = False      # Spacebar temporary pan

        # Non-destructive image parameters
        self._brightness = 0
        self._contrast = 1.0
        self._sharpness = 0.0
        self._compare_original = False
        self._rotation_deg = 0.0
        self._show_level_guide = False

        # Overlays & annotations (stored in current post-rotation full-res coords)
        self._tile_boxes = []
        self._show_tiles = False
        self._selected_tile_idx = -1
        self._hover_tile_idx = -1

        self._show_scale_bar = False
        self._um_per_px = 0.0
        self._scale_bar_um = 0
        self._scale_bar_pos = "br"
        self._scale_bar_style = "card"

        self._measurements = []        # list[dict]
        self._show_measurements = True
        self._selected_meas_idx = -1
        self._meas_counter = 0

        self._crop_rect = None         # (x1, y1, x2, y2) or None
        self._crop_aspect = 0.0

        # Interaction state
        self._dragging = False
        self._drag_start_pos = QPoint()
        self._drag_last = QPoint()
        self._draw_start_full = None
        self._draw_curr_full = None
        self._click_start_full = None  # For 2-click measurement mode
        self._edit_meas_action = None  # (idx, 'p1'|'p2'|'move', orig_dict, start_full)
        self._edit_crop_action = None  # (handle_str, orig_rect, start_full)
        self._hover_img_pt = None

    def apply_theme(self):
        self.update()

    def has_image(self):
        return self._pixmap is not None

    def set_temp_pan(self, active):
        if self._temp_pan == active:
            return
        self._temp_pan = active
        if not active and self._dragging:
            self._dragging = False
        self._update_idle_cursor()

    def _effective_mode(self):
        return "pan" if self._temp_pan else self._mode

    def _update_idle_cursor(self):
        if not self._pixmap:
            self.setCursor(Qt.ArrowCursor)
            return
        em = self._effective_mode()
        self.setCursor(Qt.OpenHandCursor if em == "pan" else Qt.CrossCursor)

    def set_mode(self, mode):
        self._mode = mode
        self._dragging = False
        self._draw_start_full = None
        self._draw_curr_full = None
        self._click_start_full = None
        self._edit_meas_action = None
        self._edit_crop_action = None
        self._update_idle_cursor()
        self.update()

    def cancel_active_draw(self):
        """Cancel pending 2-click measurement or drag without losing existing items. Returns True if cancelled."""
        if self._click_start_full is not None or self._draw_start_full is not None:
            self._click_start_full = None
            self._draw_start_full = None
            self._draw_curr_full = None
            self.update()
            return True
        return False

    def set_image(self, path, full_size=None, tile_boxes=None, saved_state=None):
        if path and os.path.isfile(path):
            bgr = imread_unicode(path)
            if bgr is not None:
                h, w = bgr.shape[:2]
                self._base_full_size = full_size or (w, h)
                max_dim = max(w, h)
                if max_dim > 2400:
                    s = 2400.0 / max_dim
                    bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
                self._base_bgr = bgr
                self._tile_boxes = list(tile_boxes or [])
                self._selected_tile_idx = -1
                self._hover_tile_idx = -1
                self._click_start_full = None
                self._draw_start_full = None
                self._draw_curr_full = None
                self._edit_meas_action = None
                self._edit_crop_action = None

                if saved_state:
                    self._rotation_deg = float(saved_state.get("rotation_deg", 0.0))
                    self._brightness = int(saved_state.get("brightness", 0))
                    self._contrast = float(saved_state.get("contrast", 1.0))
                    self._sharpness = float(saved_state.get("sharpness", 0.0))
                    self._measurements = [normalize_measurement(m, i) for i, m in enumerate(saved_state.get("measurements", []), 1)]
                    self._meas_counter = max(len(self._measurements), int(saved_state.get("meas_counter", len(self._measurements))))
                    self._show_measurements = bool(saved_state.get("show_measurements", True))
                    self._crop_rect = saved_state.get("crop_rect", None)
                else:
                    self._rotation_deg = 0.0
                    self._brightness = 0
                    self._contrast = 1.0
                    self._sharpness = 0.0
                    self._measurements = []
                    self._meas_counter = 0
                    self._show_measurements = True
                    self._crop_rect = None

                self._selected_meas_idx = -1
                self._compare_original = False
                self._rebuild_pixmap(reset_view=True)
                self.measurements_changed.emit(list(self._measurements))
                self.crop_changed.emit(self._crop_rect)
                return
        self.clear_image()

    def export_state(self):
        return {
            "rotation_deg": self._rotation_deg,
            "brightness": self._brightness,
            "contrast": self._contrast,
            "sharpness": self._sharpness,
            "measurements": [dict(m) for m in self._measurements],
            "meas_counter": self._meas_counter,
            "show_measurements": self._show_measurements,
            "crop_rect": self._crop_rect,
        }

    def clear_image(self):
        self._base_bgr = None
        self._pixmap = None
        self._base_full_size = None
        self._full_size = None
        self._tile_boxes = []
        self._selected_tile_idx = -1
        self._hover_tile_idx = -1
        self._measurements = []
        self._selected_meas_idx = -1
        self._crop_rect = None
        self._rotation_deg = 0.0
        self._dragging = False
        self._click_start_full = None
        self._draw_start_full = None
        self._draw_curr_full = None
        self._fit_mode = True
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._hover_img_pt = None
        self.zoom_changed.emit(1.0, True)
        self.measurements_changed.emit([])
        self.crop_changed.emit(None)
        self.update()

    def set_adjustments(self, brightness, contrast, sharpness):
        self._brightness = int(brightness)
        self._contrast = float(contrast)
        self._sharpness = float(sharpness)
        self._rebuild_pixmap(reset_view=False)

    def set_compare_original(self, active):
        if self._compare_original != bool(active):
            self._compare_original = bool(active)
            self._rebuild_pixmap(reset_view=False)

    def set_show_level_guide(self, show):
        self._show_level_guide = bool(show)
        self.update()

    def set_rotation(self, angle_deg):
        old_angle = self._rotation_deg
        new_angle = float(angle_deg) % 360.0
        if new_angle > 180.0:
            new_angle -= 360.0
        delta = new_angle - old_angle
        if abs(delta) < 1e-4:
            return

        # Transform existing measurements cleanly into true target bounds (0.0px cumulative drift!)
        if self._full_size is not None and self._base_full_size is not None and self._measurements:
            old_w, old_h = self._full_size
            dst_size = get_rotated_bounds(self._base_full_size[0], self._base_full_size[1], new_angle)
            rotated_meas = []
            for m in self._measurements:
                nx1, ny1 = transform_point_on_rotate(m["x1"], m["y1"], old_w, old_h, delta, dst_size=dst_size)
                nx2, ny2 = transform_point_on_rotate(m["x2"], m["y2"], old_w, old_h, delta, dst_size=dst_size)
                rotated_meas.append({"x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2, "label": m["label"]})
            self._measurements = rotated_meas

        self._rotation_deg = new_angle
        self._crop_rect = None
        self._click_start_full = None
        self._rebuild_pixmap(reset_view=True)
        self.measurements_changed.emit(list(self._measurements))
        self.crop_changed.emit(None)

    def rotation_deg(self):
        return self._rotation_deg

    def set_show_tiles(self, show):
        self._show_tiles = bool(show)
        if not show:
            self._selected_tile_idx = -1
            self._hover_tile_idx = -1
        self.update()

    def set_scale_bar(self, show, um_per_px, bar_um=0, position="br", style="card"):
        self._show_scale_bar = bool(show)
        self._um_per_px = float(um_per_px)
        self._scale_bar_um = int(bar_um)
        self._scale_bar_pos = str(position or "br")
        self._scale_bar_style = str(style or "card")
        self.update()

    def set_crop_aspect(self, ratio):
        self._crop_aspect = float(ratio)

    def auto_fit_valid_crop(self):
        """Auto-detect largest inscribed valid rectangle by excluding ONLY border-connected black margins (preserves dark internal pores!)."""
        if self._base_bgr is None or self._full_size is None:
            return
        img = self._base_bgr
        if abs(self._rotation_deg) > 1e-3:
            img = rotate_image_bound(img, self._rotation_deg)
        dark = (np.sum(img.astype(np.int16), axis=2) <= 18).astype(np.uint8)
        ph, pw = dark.shape
        num_labels, labels = cv2.connectedComponents(dark, connectivity=4)
        border_labels = set()
        if num_labels > 1:
            border_labels.update(np.unique(labels[0, :]).tolist())
            border_labels.update(np.unique(labels[-1, :]).tolist())
            border_labels.update(np.unique(labels[:, 0]).tolist())
            border_labels.update(np.unique(labels[:, -1]).tolist())
            border_labels.discard(0)
        if border_labels:
            outer_black = np.isin(labels, list(border_labels))
            valid = ~outer_black
        else:
            valid = np.ones((ph, pw), dtype=bool)
        x1, y1, x2, y2 = find_largest_inscribed_rect(valid, step=8)
        if x2 - x1 > 20 and y2 - y1 > 20:
            fw, fh = float(self._full_size[0]), float(self._full_size[1])
            sx, sy = fw / max(1.0, float(pw)), fh / max(1.0, float(ph))
            self._crop_rect = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
            self.crop_changed.emit(self._crop_rect)
            self.update()

    def set_show_measurements(self, show):
        self._show_measurements = bool(show)
        if not self._show_measurements:
            self._click_start_full = None
            self._draw_start_full = None
            self._draw_curr_full = None
            self._edit_meas_action = None
        self.update()

    def show_measurements(self):
        return self._show_measurements

    def clear_measurements(self):
        self._measurements = []
        self._selected_meas_idx = -1
        self._click_start_full = None
        self.measurements_changed.emit([])
        self.update()

    def delete_measurement(self, idx):
        if 0 <= idx < len(self._measurements):
            self._measurements.pop(idx)
            if self._selected_meas_idx == idx:
                self._selected_meas_idx = -1
            elif self._selected_meas_idx > idx:
                self._selected_meas_idx -= 1
            self.measurements_changed.emit(list(self._measurements))
            self.update()

    def rename_measurement(self, idx, new_label):
        if 0 <= idx < len(self._measurements) and new_label.strip():
            self._measurements[idx]["label"] = new_label.strip()
            self.measurements_changed.emit(list(self._measurements))
            self.update()

    def select_measurement(self, idx):
        self._selected_meas_idx = idx if (0 <= idx < len(self._measurements)) else -1
        self.update()

    def selected_measurement(self):
        return self._selected_meas_idx

    def undo_last_measurement(self):
        if self._measurements:
            self.delete_measurement(len(self._measurements) - 1)
            return True
        return False

    def measurements(self):
        return [dict(m) for m in self._measurements]

    def clear_crop(self):
        self._crop_rect = None
        self.crop_changed.emit(None)
        self.update()

    def crop_rect(self):
        return self._crop_rect

    def _rebuild_pixmap(self, reset_view=False):
        if self._base_bgr is None:
            return
        img = self._base_bgr
        if abs(self._rotation_deg) > 1e-3:
            img = rotate_image_bound(img, self._rotation_deg)
            self._full_size = get_rotated_bounds(
                self._base_full_size[0], self._base_full_size[1], self._rotation_deg
            )
        else:
            self._full_size = self._base_full_size

        if not self._compare_original:
            img = apply_image_adjustments(img, self._brightness, self._contrast, self._sharpness)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        if reset_view:
            self._fit_mode = True
            self._pan = QPointF(0.0, 0.0)
            self._recompute_fit_zoom()
        self.update()

    def _stage_rect(self):
        return QRectF(24, 24, max(10, self.width() - 48), max(10, self.height() - 48))

    def _recompute_fit_zoom(self):
        if self._pixmap is None:
            return
        sr = self._stage_rect()
        pw, ph = self._pixmap.width(), self._pixmap.height()
        if pw <= 0 or ph <= 0:
            return
        self._zoom = min(sr.width() / pw, sr.height() / ph)
        self.zoom_changed.emit(self._zoom, self._fit_mode)

    def fit_to_window(self):
        if self._pixmap is None:
            return
        self._fit_mode = True
        self._pan = QPointF(0.0, 0.0)
        self._recompute_fit_zoom()
        self.update()

    def zoom_100(self):
        if self._pixmap is None:
            return
        self._fit_mode = False
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.zoom_changed.emit(self._zoom, False)
        self.update()

    def zoom_by(self, factor, anchor=None):
        if self._pixmap is None:
            return
        old_zoom = self._zoom
        new_zoom = max(0.08, min(8.0, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-5:
            return
        self._fit_mode = False
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        if anchor is not None:
            rel = anchor - center - self._pan
            self._pan -= rel * (new_zoom / old_zoom - 1.0)
        self._zoom = new_zoom
        self.zoom_changed.emit(self._zoom, False)
        self.update()

    def zoom_in(self):
        self.zoom_by(1.25)

    def zoom_out(self):
        self.zoom_by(0.8)

    def _image_draw_rect(self):
        pw, ph = self._pixmap.width() * self._zoom, self._pixmap.height() * self._zoom
        cx = self.width() / 2.0 + self._pan.x()
        cy = self.height() / 2.0 + self._pan.y()
        return QRectF(cx - pw / 2.0, cy - ph / 2.0, pw, ph)

    def _widget_to_full(self, pt):
        rect = self._image_draw_rect()
        fw, fh = self._full_size
        u = (pt.x() - rect.left()) / max(1.0, rect.width())
        v = (pt.y() - rect.top()) / max(1.0, rect.height())
        return (max(0.0, min(float(fw), u * fw)), max(0.0, min(float(fh), v * fh)))

    def _full_to_widget(self, fx, fy):
        rect = self._image_draw_rect()
        fw, fh = self._full_size
        x = rect.left() + (fx / max(1.0, float(fw))) * rect.width()
        y = rect.top() + (fy / max(1.0, float(fh))) * rect.height()
        return QPointF(x, y)

    # ---- Hit testing helpers ----
    def _hit_test_measurement(self, pt):
        """Return (idx, 'p1'|'p2'|'move') or None."""
        if not self._show_measurements or not self._measurements:
            return None
        px, py = pt.x(), pt.y()
        # Endpoints first (higher priority)
        for i in range(len(self._measurements) - 1, -1, -1):
            m = self._measurements[i]
            wp1 = self._full_to_widget(m["x1"], m["y1"])
            wp2 = self._full_to_widget(m["x2"], m["y2"])
            if math.hypot(px - wp1.x(), py - wp1.y()) <= 10.0:
                return (i, "p1")
            if math.hypot(px - wp2.x(), py - wp2.y()) <= 10.0:
                return (i, "p2")
        for i in range(len(self._measurements) - 1, -1, -1):
            m = self._measurements[i]
            wp1 = self._full_to_widget(m["x1"], m["y1"])
            wp2 = self._full_to_widget(m["x2"], m["y2"])
            if _dist_point_to_seg(px, py, wp1.x(), wp1.y(), wp2.x(), wp2.y()) <= 7.0:
                return (i, "move")
        return None

    def _crop_handles_widget(self):
        """Return dict of handle_name -> QPointF for current _crop_rect."""
        if self._crop_rect is None:
            return {}
        x1, y1, x2, y2 = self._crop_rect
        tl = self._full_to_widget(x1, y1)
        br = self._full_to_widget(x2, y2)
        mx = (tl.x() + br.x()) / 2.0
        my = (tl.y() + br.y()) / 2.0
        return {
            "nw": QPointF(tl.x(), tl.y()), "n": QPointF(mx, tl.y()), "ne": QPointF(br.x(), tl.y()),
            "e": QPointF(br.x(), my), "se": QPointF(br.x(), br.y()), "s": QPointF(mx, br.y()),
            "sw": QPointF(tl.x(), br.y()), "w": QPointF(tl.x(), my),
        }

    def _hit_test_crop(self, pt):
        """Return handle name ('nw'..'w', 'move') or None."""
        if self._crop_rect is None:
            return None
        px, py = pt.x(), pt.y()
        for name, hp in self._crop_handles_widget().items():
            if abs(px - hp.x()) <= 8.0 and abs(py - hp.y()) <= 8.0:
                return name
        tl = self._full_to_widget(self._crop_rect[0], self._crop_rect[1])
        br = self._full_to_widget(self._crop_rect[2], self._crop_rect[3])
        if QRectF(tl, br).contains(pt):
            return "move"
        return None

    def _tile_polygon_full(self, tb):
        """Return 4 corners of tile_box in current (possibly rotated) full-res coordinates."""
        x, y, w, h = tb["x"], tb["y"], tb["w"], tb["h"]
        corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        if abs(self._rotation_deg) > 1e-3 and self._base_full_size is not None:
            bw, bh = self._base_full_size
            corners = [transform_point_on_rotate(cx, cy, bw, bh, self._rotation_deg) for (cx, cy) in corners]
        return corners

    def _tiles_at_full(self, fx, fy):
        """Return list of tile indices covering (fx, fy), works at any rotation angle."""
        if not self._show_tiles or not self._tile_boxes:
            return []
        qpt = QPointF(fx, fy)
        hits = []
        for idx, tb in enumerate(self._tile_boxes):
            poly = QPolygonF([QPointF(cx, cy) for (cx, cy) in self._tile_polygon_full(tb)])
            if poly.containsPoint(qpt, Qt.OddEvenFill):
                hits.append(idx)
        return hits

    def _apply_aspect_rect(self, p1, p2, ratio, fw, fh):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        if ratio > 0:
            adx, ady = abs(dx), abs(dy)
            if adx >= ady * ratio:
                ady = adx / ratio
            else:
                adx = ady * ratio
            sx = 1.0 if dx >= 0 else -1.0
            sy = 1.0 if dy >= 0 else -1.0
            ex = max(0.0, min(fw, p1[0] + sx * adx))
            ey = max(0.0, min(fh, p1[1] + sy * ady))
            adx2 = abs(ex - p1[0])
            ady2 = abs(ey - p1[1])
            if adx2 > ady2 * ratio:
                adx2 = ady2 * ratio
            else:
                ady2 = adx2 / ratio
            ex = p1[0] + sx * adx2
            ey = p1[1] + sy * ady2
            x1, x2 = sorted([p1[0], ex])
            y1, y2 = sorted([p1[1], ey])
            return (x1, y1, x2, y2)
        x1, x2 = sorted([p1[0], p2[0]])
        y1, y2 = sorted([p1[1], p2[1]])
        return (x1, y1, x2, y2)

    # ---- Qt Events ----
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit_mode and self._pixmap is not None:
            self._recompute_fit_zoom()

    def wheelEvent(self, event):
        if self._pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self.zoom_by(factor, anchor=QPointF(event.pos()))

    def mousePressEvent(self, event):
        self.setFocus(Qt.MouseFocusReason)
        if self._pixmap is None:
            return
        pt = QPointF(event.pos())
        em = self._effective_mode()

        if event.button() == Qt.RightButton:
            if self.cancel_active_draw():
                return
            self._show_canvas_context_menu(event.pos(), event.globalPos())
            return

        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and em == "pan"):
            self._dragging = True
            self._drag_start_pos = event.pos()
            self._drag_last = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() != Qt.LeftButton:
            return

        if em == "measure":
            if not self._show_measurements:
                return
            # 1. If waiting for second click of 2-click measurement, finish immediately!
            if self._click_start_full is not None:
                p2 = self._widget_to_full(pt)
                if event.modifiers() & Qt.ShiftModifier:
                    p2 = _snap_45(self._click_start_full, p2)
                self._commit_new_measurement(self._click_start_full, p2)
                self._click_start_full = None
                self._draw_curr_full = None
                self.update()
                return

            # 2. Check if grabbing an existing measurement's endpoint or segment
            hit = self._hit_test_measurement(pt)
            if hit is not None:
                idx, kind = hit
                self._selected_meas_idx = idx
                self.measurement_selected.emit(idx)
                self._edit_meas_action = (idx, kind, dict(self._measurements[idx]), self._widget_to_full(pt))
                self.update()
                return

            # 3. Start new measurement (supports both drag and 2-click!)
            if self._image_draw_rect().contains(pt):
                fp = self._widget_to_full(pt)
                self._drag_start_pos = event.pos()
                self._draw_start_full = fp
                self._draw_curr_full = fp
                self.update()

        elif em == "straighten":
            if self._image_draw_rect().contains(pt):
                fp = self._widget_to_full(pt)
                self._draw_start_full = fp
                self._draw_curr_full = fp
                self.update()

        elif em == "crop":
            hit = self._hit_test_crop(pt)
            if hit is not None:
                self._edit_crop_action = (hit, self._crop_rect, self._widget_to_full(pt))
                return
            if self._image_draw_rect().contains(pt):
                fp = self._widget_to_full(pt)
                self._draw_start_full = fp
                self._draw_curr_full = fp
                self.update()

    def mouseMoveEvent(self, event):
        if self._pixmap is None:
            return
        pt = QPointF(event.pos())
        em = self._effective_mode()

        if self._dragging:
            delta = event.pos() - self._drag_last
            self._drag_last = event.pos()
            self._fit_mode = False
            self._pan += QPointF(delta.x(), delta.y())
            self.zoom_changed.emit(self._zoom, False)
            self.update()
            return

        # Editing existing measurement endpoint / moving whole line
        if self._edit_meas_action is not None:
            idx, kind, orig, start_f = self._edit_meas_action
            curr_f = self._widget_to_full(pt)
            m = self._measurements[idx]
            if kind == "p1":
                p1 = _snap_45((orig["x2"], orig["y2"]), curr_f) if (event.modifiers() & Qt.ShiftModifier) else curr_f
                m["x1"], m["y1"] = p1
            elif kind == "p2":
                p2 = _snap_45((orig["x1"], orig["y1"]), curr_f) if (event.modifiers() & Qt.ShiftModifier) else curr_f
                m["x2"], m["y2"] = p2
            else:
                dx, dy = curr_f[0] - start_f[0], curr_f[1] - start_f[1]
                fw, fh = self._full_size
                m["x1"] = max(0.0, min(float(fw), orig["x1"] + dx))
                m["y1"] = max(0.0, min(float(fh), orig["y1"] + dy))
                m["x2"] = max(0.0, min(float(fw), orig["x2"] + dx))
                m["y2"] = max(0.0, min(float(fh), orig["y2"] + dy))
            self._hover_img_pt = (int(curr_f[0]), int(curr_f[1]))
            self.measurements_changed.emit(list(self._measurements))
            self.update()
            return

        # Editing existing crop handles or moving crop box
        if self._edit_crop_action is not None:
            handle, orig, start_f = self._edit_crop_action
            curr_f = self._widget_to_full(pt)
            fw, fh = float(self._full_size[0]), float(self._full_size[1])
            x1, y1, x2, y2 = orig
            if handle == "move":
                dx, dy = curr_f[0] - start_f[0], curr_f[1] - start_f[1]
                bw, bh = x2 - x1, y2 - y1
                nx1 = max(0.0, min(fw - bw, x1 + dx))
                ny1 = max(0.0, min(fh - bh, y1 + dy))
                self._crop_rect = (nx1, ny1, nx1 + bw, ny1 + bh)
            else:
                if "w" in handle:
                    x1 = curr_f[0]
                if "e" in handle:
                    x2 = curr_f[0]
                if "n" in handle:
                    y1 = curr_f[1]
                if "s" in handle:
                    y2 = curr_f[1]
                eff_ratio = self._crop_aspect if self._crop_aspect > 0 else (1.0 if (event.modifiers() & Qt.ShiftModifier) else 0.0)
                if eff_ratio > 0 and len(handle) == 2:
                    ax = orig[2] if "w" in handle else orig[0]
                    ay = orig[3] if "n" in handle else orig[1]
                    nx1, ny1, nx2, ny2 = self._apply_aspect_rect((ax, ay), curr_f, eff_ratio, fw, fh)
                elif eff_ratio > 0 and len(handle) == 1:
                    # Preserve aspect ratio on single-edge (n/s/e/w) drags centered on perpendicular axis
                    if handle in ("w", "e"):
                        nx1, nx2 = sorted([max(0.0, min(fw, x1)), max(0.0, min(fw, x2))])
                        new_w = nx2 - nx1
                        new_h = min(fh, new_w / eff_ratio)
                        new_w = new_h * eff_ratio
                        if handle == "w":
                            nx1 = nx2 - new_w
                        else:
                            nx2 = nx1 + new_w
                        cy = (orig[1] + orig[3]) / 2.0
                        ny1 = max(0.0, min(fh - new_h, cy - new_h / 2.0))
                        ny2 = ny1 + new_h
                    else:
                        ny1, ny2 = sorted([max(0.0, min(fh, y1)), max(0.0, min(fh, y2))])
                        new_h = ny2 - ny1
                        new_w = min(fw, new_h * eff_ratio)
                        new_h = new_w / eff_ratio
                        if handle == "n":
                            ny1 = ny2 - new_h
                        else:
                            ny2 = ny1 + new_h
                        cx = (orig[0] + orig[2]) / 2.0
                        nx1 = max(0.0, min(fw - new_w, cx - new_w / 2.0))
                        nx2 = nx1 + new_w
                else:
                    nx1, nx2 = sorted([max(0.0, min(fw, x1)), max(0.0, min(fw, x2))])
                    ny1, ny2 = sorted([max(0.0, min(fh, y1)), max(0.0, min(fh, y2))])
                if nx2 - nx1 >= 20 and ny2 - ny1 >= 20:
                    self._crop_rect = (nx1, ny1, nx2, ny2)
            self.crop_changed.emit(self._crop_rect)
            self.update()
            return

        # Drawing new line / crop box / 2-click rubber-band preview
        if self._draw_start_full is not None or self._click_start_full is not None:
            curr_f = self._widget_to_full(pt)
            anchor = self._draw_start_full or self._click_start_full
            if em == "measure" and (event.modifiers() & Qt.ShiftModifier):
                curr_f = _snap_45(anchor, curr_f)
            self._draw_curr_full = curr_f
            self._hover_img_pt = (int(curr_f[0]), int(curr_f[1]))
            self.update()
            return

        # Idle hover feedback
        rect = self._image_draw_rect()
        if rect.contains(pt):
            fx, fy = self._widget_to_full(pt)
            self._hover_img_pt = (int(fx), int(fy))

            # Hover tile highlight
            hits = self._tiles_at_full(fx, fy)
            self._hover_tile_idx = hits[-1] if hits else -1

            if em == "measure":
                hit = self._hit_test_measurement(pt)
                self.setCursor(Qt.SizeAllCursor if hit else Qt.CrossCursor)
            elif em == "crop":
                ch = self._hit_test_crop(pt)
                cursor_map = {
                    "nw": Qt.SizeFDiagCursor, "se": Qt.SizeFDiagCursor,
                    "ne": Qt.SizeBDiagCursor, "sw": Qt.SizeBDiagCursor,
                    "n": Qt.SizeVerCursor, "s": Qt.SizeVerCursor,
                    "e": Qt.SizeHorCursor, "w": Qt.SizeHorCursor,
                    "move": Qt.SizeAllCursor,
                }
                self.setCursor(cursor_map.get(ch, Qt.CrossCursor))
            elif em == "pan":
                self.setCursor(Qt.PointingHandCursor if (hits and self._show_tiles) else Qt.OpenHandCursor)
            else:
                self.setCursor(Qt.CrossCursor)
        else:
            self._hover_img_pt = None
            self._hover_tile_idx = -1
            self.setCursor(Qt.ArrowCursor)
        self.update()

    def mouseReleaseEvent(self, event):
        if self._dragging and event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._dragging = False
            moved = (event.pos() - self._drag_start_pos).manhattanLength()
            # If user clicked without dragging while tile overlay is ON, select/cycle overlapping tile!
            if moved < 5 and event.button() == Qt.LeftButton and self._show_tiles and self._pixmap is not None:
                pt = QPointF(event.pos())
                if self._image_draw_rect().contains(pt):
                    fx, fy = self._widget_to_full(pt)
                    hits = self._tiles_at_full(fx, fy)
                    if hits:
                        # Start from top-most tile (hits[-1], matching hover) and cycle downward
                        ordered = list(reversed(hits))
                        if self._selected_tile_idx in ordered:
                            nxt = (ordered.index(self._selected_tile_idx) + 1) % len(ordered)
                            self._selected_tile_idx = ordered[nxt]
                        else:
                            self._selected_tile_idx = ordered[0]
                    else:
                        self._selected_tile_idx = -1
                    self.update()
            self._update_idle_cursor()
            return

        if self._edit_meas_action is not None:
            self._edit_meas_action = None
            self.measurements_changed.emit(list(self._measurements))
            self.update()
            return

        if self._edit_crop_action is not None:
            self._edit_crop_action = None
            self.crop_changed.emit(self._crop_rect)
            self.update()
            return

        if event.button() == Qt.LeftButton and self._draw_start_full is not None:
            p1 = self._draw_start_full
            p2 = self._draw_curr_full or p1
            moved_w = (event.pos() - self._drag_start_pos).manhattanLength()
            self._draw_start_full = None
            self._draw_curr_full = None
            em = self._effective_mode()

            if em == "measure":
                if moved_w <= 4:
                    # Entered 2-click measurement mode: pin start point!
                    self._click_start_full = p1
                    self._draw_curr_full = p1
                else:
                    if event.modifiers() & Qt.ShiftModifier:
                        p2 = _snap_45(p1, p2)
                    self._commit_new_measurement(p1, p2)
            elif em == "straighten":
                dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                if dist > 20.0:
                    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
                    if dx < 0:
                        dx, dy = -dx, -dy
                    ang = math.degrees(math.atan2(dy, dx))
                    # Auto-detect vertical leveling when line is steeper than 45 degrees
                    if abs(ang) > 45.0:
                        delta = ang - 90.0 if ang > 0 else ang + 90.0
                    else:
                        delta = ang
                    self.straighten_requested.emit(delta)
            elif em == "crop":
                fw, fh = float(self._full_size[0]), float(self._full_size[1])
                eff_ratio = self._crop_aspect if self._crop_aspect > 0 else (1.0 if (event.modifiers() & Qt.ShiftModifier) else 0.0)
                x1, y1, x2, y2 = self._apply_aspect_rect(p1, p2, eff_ratio, fw, fh)
                if x2 - x1 > 40 and y2 - y1 > 40:
                    self._crop_rect = (x1, y1, x2, y2)
                    self.crop_changed.emit(self._crop_rect)
            self.update()

    def _commit_new_measurement(self, p1, p2):
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) <= 6.0:
            return
        self._meas_counter += 1
        self._measurements.append({
            "x1": p1[0], "y1": p1[1], "x2": p2[0], "y2": p2[1],
            "label": f"L{self._meas_counter}",
        })
        self._selected_meas_idx = len(self._measurements) - 1
        self.measurements_changed.emit(list(self._measurements))
        self.measurement_selected.emit(self._selected_meas_idx)

    def _show_canvas_context_menu(self, local_pos, global_pos):
        pt = QPointF(local_pos)
        menu = QMenu(self)
        act_del_meas = None
        act_open_tile = None
        act_clear_tile = None

        hit_m = self._hit_test_measurement(pt)
        if hit_m is not None:
            m_idx = hit_m[0]
            act_del_meas = menu.addAction(f"删除测距「{self._measurements[m_idx]['label']}」")

        tile_name = None
        if self._show_tiles and self._image_draw_rect().contains(pt):
            fx, fy = self._widget_to_full(pt)
            hits = self._tiles_at_full(fx, fy)
            target_idx = self._selected_tile_idx if self._selected_tile_idx in hits else (hits[0] if hits else -1)
            if target_idx >= 0:
                tile_name = self._tile_boxes[target_idx]["name"]
                act_open_tile = menu.addAction(f"打开该原图 ({tile_name})")
            if self._selected_tile_idx >= 0:
                act_clear_tile = menu.addAction("取消选中瓦片")

        if menu.isEmpty():
            return
        chosen = menu.exec_(global_pos)
        if chosen is None:
            return
        if chosen == act_del_meas:
            self.delete_measurement(hit_m[0])
        elif chosen == act_open_tile and tile_name:
            self.open_tile_requested.emit(tile_name)
        elif chosen == act_clear_tile:
            self._selected_tile_idx = -1
            self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and self._pixmap is not None and self._effective_mode() == "pan":
            self.fit_to_window()

    def leaveEvent(self, event):
        self._hover_img_pt = None
        self._hover_tile_idx = -1
        self.update()

    # ---- Paint ----
    def paintEvent(self, event):
        t = theme.current
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()

        p.fillRect(0, 0, w, h, QColor(t["BG_DEEPEST"]))

        # Background grid & optical ruler ticks
        grid_pen = QPen(QColor(*t["GRID_RGBA"]), 1.0)
        p.setPen(grid_pen)
        for x in range(24, w, 24):
            p.drawLine(x, 0, x, h)
        for y in range(24, h, 24):
            p.drawLine(0, y, w, y)

        tick_minor = QPen(QColor(*t["TICK_MINOR_RGBA"]), 1.0)
        tick_major = QPen(QColor(*t["TICK_MAJOR_RGBA"]), 1.0)
        for x in range(24, w - 16, 12):
            is_major = ((x - 24) % 60 == 0)
            p.setPen(tick_major if is_major else tick_minor)
            p.drawLine(x, 0, x, 7 if is_major else 4)
        for y in range(24, h - 16, 12):
            is_major = ((y - 24) % 60 == 0)
            p.setPen(tick_major if is_major else tick_minor)
            p.drawLine(0, y, 7 if is_major else 4, y)

        if self._pixmap is not None:
            rect = self._image_draw_rect()
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            p.drawPixmap(rect, self._pixmap, QRectF(self._pixmap.rect()))
            p.setPen(QPen(QColor(*t["FRAME_RGBA"]), 1.0))
            p.setBrush(Qt.NoBrush)
            p.drawRect(rect)

            # 0. Leveling crosshair guide when straightening or tweaking angle
            if self._mode == "straighten" or self._show_level_guide:
                p.save()
                p.setClipRect(rect)
                guide_pen = QPen(QColor(t["ACCENT_AMBER"]), 1.0, Qt.DotLine)
                p.setPen(guide_pen)
                for frac in (0.25, 0.5, 0.75):
                    gy = rect.top() + rect.height() * frac
                    gx = rect.left() + rect.width() * frac
                    p.drawLine(QPointF(rect.left(), gy), QPointF(rect.right(), gy))
                    p.drawLine(QPointF(gx, rect.top()), QPointF(gx, rect.bottom()))
                p.restore()

            # 1. Tile seam overlay (supports ANY rotation angle via polygon transform!)
            if self._show_tiles and self._tile_boxes:
                p.save()
                p.setClipRect(rect)
                muted_pen = QPen(QColor(t["ACCENT_AMBER"]), 0.9, Qt.DashLine)
                muted_c = QColor(t["ACCENT_AMBER"])
                muted_c.setAlpha(95 if self._selected_tile_idx >= 0 else 175)
                muted_pen.setColor(muted_c)

                p.setFont(QFont("Consolas", 8))
                fm_tile = p.fontMetrics()

                for idx_t, tb in enumerate(self._tile_boxes):
                    if idx_t == self._selected_tile_idx:
                        continue
                    poly_w = QPolygonF([self._full_to_widget(cx, cy) for (cx, cy) in self._tile_polygon_full(tb)])
                    if idx_t == self._hover_tile_idx and self._selected_tile_idx < 0:
                        p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.5, Qt.SolidLine))
                    else:
                        p.setPen(muted_pen)
                    p.setBrush(Qt.NoBrush)
                    p.drawPolygon(poly_w)
                    if self._selected_tile_idx < 0:
                        tag = f"#{idx_t + 1}"
                        tw = _text_width(fm_tile, tag) + 8
                        br_poly = poly_w.boundingRect()
                        lx = max(rect.left() + 2, br_poly.left() + 2)
                        ly = max(rect.top() + 2, br_poly.top() + 2)
                        p.fillRect(QRectF(lx, ly, tw, 14), QColor(18, 18, 20, 155))
                        p.setPen(QColor("#F0ECE4"))
                        p.drawText(QRectF(lx + 4, ly, tw - 4, 14), Qt.AlignLeft | Qt.AlignVCenter, tag)

                if 0 <= self._selected_tile_idx < len(self._tile_boxes):
                    tb = self._tile_boxes[self._selected_tile_idx]
                    poly_w = QPolygonF([self._full_to_widget(cx, cy) for (cx, cy) in self._tile_polygon_full(tb)])
                    veil = QPainterPath()
                    veil.addRect(rect)
                    hole = QPainterPath()
                    hole.addPolygon(poly_w)
                    hole.closeSubpath()
                    p.fillPath(veil.subtracted(hole), QColor(0, 0, 0, 75))
                    p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 2.0, Qt.SolidLine))
                    p.setBrush(Qt.NoBrush)
                    p.drawPolygon(poly_w)
                    lbl_t = f"#{self._selected_tile_idx + 1} {tb['name']}"
                    tw = _text_width(fm_tile, lbl_t) + 12
                    br_poly = poly_w.boundingRect()
                    lx = max(rect.left() + 4, br_poly.left() + 4)
                    ly = max(rect.top() + 4, br_poly.top() + 4)
                    p.fillRect(QRectF(lx, ly, tw, 18), QColor(20, 20, 22, 225))
                    p.setPen(QColor("#F0ECE4"))
                    p.drawText(QRectF(lx + 6, ly, tw - 6, 18), Qt.AlignLeft | Qt.AlignVCenter, lbl_t)
                p.restore()

            # 2. Active crop box overlay + 8 resize handles
            active_crop = self._crop_rect
            if self._mode == "crop" and self._draw_start_full and self._draw_curr_full:
                fw, fh = float(self._full_size[0]), float(self._full_size[1])
                eff_ratio = self._crop_aspect if self._crop_aspect > 0 else (1.0 if (QApplication.keyboardModifiers() & Qt.ShiftModifier) else 0.0)
                active_crop = self._apply_aspect_rect(self._draw_start_full, self._draw_curr_full, eff_ratio, fw, fh)
            if active_crop is not None:
                c_tl = self._full_to_widget(active_crop[0], active_crop[1])
                c_br = self._full_to_widget(active_crop[2], active_crop[3])
                cr = QRectF(c_tl, c_br)
                veil = QPainterPath()
                veil.addRect(rect)
                hole = QPainterPath()
                hole.addRect(cr)
                p.fillPath(veil.subtracted(hole), QColor(0, 0, 0, 110))
                p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.6, Qt.SolidLine))
                p.setBrush(Qt.NoBrush)
                p.drawRect(cr)
                # Draw 8 interactive handles when in crop mode
                if self._mode == "crop" and self._crop_rect is not None and self._draw_start_full is None:
                    p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.2))
                    p.setBrush(QColor("#FFFFFF"))
                    for hp in self._crop_handles_widget().values():
                        p.drawRect(QRectF(hp.x() - 4, hp.y() - 4, 8, 8))
                cw = int(round(active_crop[2] - active_crop[0]))
                ch = int(round(active_crop[3] - active_crop[1]))
                p.setFont(QFont("Consolas", 8))
                c_txt = f"{cw:,} × {ch:,} px"
                ctw = _text_width(p.fontMetrics(), c_txt) + 12
                p.fillRect(QRectF(cr.left(), max(0, cr.top() - 18), ctw, 16), QColor(20, 20, 22, 215))
                p.setPen(QColor("#F0ECE4"))
                p.drawText(QRectF(cr.left() + 6, max(0, cr.top() - 18), ctw - 6, 16), Qt.AlignVCenter, c_txt)

            # 3. Measurement lines (respects show_measurements switch!)
            if self._show_measurements:
                for idx_m, m in enumerate(self._measurements):
                    is_sel = (idx_m == self._selected_meas_idx)
                    self._draw_measure_line(p, m["x1"], m["y1"], m["x2"], m["y2"], m["label"], selected=is_sel)
                live_start = self._draw_start_full or self._click_start_full
                if self._mode == "measure" and live_start and self._draw_curr_full:
                    self._draw_measure_line(p, *live_start, *self._draw_curr_full, f"L{self._meas_counter + 1}", selected=True)

            # 4. Straighten reference line (shows 拉平 or 拉直)
            if self._mode == "straighten" and self._draw_start_full and self._draw_curr_full:
                wp1 = self._full_to_widget(*self._draw_start_full)
                wp2 = self._full_to_widget(*self._draw_curr_full)
                p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.6, Qt.DashLine))
                p.drawLine(wp1, wp2)
                dx = self._draw_curr_full[0] - self._draw_start_full[0]
                dy = self._draw_curr_full[1] - self._draw_start_full[1]
                if dx < 0:
                    dx, dy = -dx, -dy
                ang = math.degrees(math.atan2(dy, dx)) if math.hypot(dx, dy) > 1 else 0.0
                if abs(ang) > 45.0:
                    delta = ang - 90.0 if ang > 0 else ang + 90.0
                    lbl_s = f"拉直 {delta:+.2f}°"
                else:
                    lbl_s = f"拉平 {ang:+.2f}°"
                mid = QPointF((wp1.x() + wp2.x()) / 2.0, (wp1.y() + wp2.y()) / 2.0)
                p.setFont(QFont("Consolas", 9))
                stw = _text_width(p.fontMetrics(), lbl_s) + 14
                p.fillRect(QRectF(mid.x() - stw / 2.0, mid.y() - 24, stw, 20), QColor(20, 20, 22, 225))
                p.setPen(QColor("#F0ECE4"))
                p.drawText(QRectF(mid.x() - stw / 2.0, mid.y() - 24, stw, 20), Qt.AlignCenter, lbl_s)

            # 5. Scale Bar overlay (synced with crop_rect when active)
            if self._show_scale_bar and self._um_per_px > 0:
                if active_crop is not None:
                    c_tl = self._full_to_widget(active_crop[0], active_crop[1])
                    c_br = self._full_to_widget(active_crop[2], active_crop[3])
                    self._draw_scale_bar_preview(
                        p, QRectF(c_tl, c_br), ref_full_w=(active_crop[2] - active_crop[0])
                    )
                else:
                    self._draw_scale_bar_preview(p, rect, ref_full_w=float(self._full_size[0]))

            # 6. Compare-original indicator banner
            if self._compare_original:
                p.setFont(QFont("Microsoft YaHei UI", 9, QFont.DemiBold))
                c_msg = "原图对比中"
                cw_b = _text_width(p.fontMetrics(), c_msg) + 20
                bx = (w - cw_b) / 2.0
                p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.0))
                p.setBrush(QColor(20, 20, 22, 220))
                p.drawRoundedRect(QRectF(bx, 14, cw_b, 24), 5.0, 5.0)
                p.setPen(QColor("#F0ECE4"))
                p.drawText(QRectF(bx, 14, cw_b, 24), Qt.AlignCenter, c_msg)

            # 7. Corner telemetry badges
            mono_font = QFont("Consolas", 9)
            p.setFont(mono_font)
            if self._hover_img_pt is not None:
                coord_str = f"X {self._hover_img_pt[0]:,}  Y {self._hover_img_pt[1]:,} px"
                if self._show_tiles and 0 <= self._selected_tile_idx < len(self._tile_boxes):
                    coord_str += f"  |  {self._tile_boxes[self._selected_tile_idx]['name']}"
                self._draw_corner_badge(p, coord_str, align_right=False)

            pct = int(round(self._zoom * 100))
            zoom_str = f"适应窗口 · {pct}%" if self._fit_mode else f"缩放 · {pct}%"
            self._draw_corner_badge(p, zoom_str, align_right=True)
        else:
            p.setPen(QColor(t["TEXT_MUTED"]))
            p.setFont(QFont("Microsoft YaHei UI", 10))
            p.drawText(
                QRect(0, 0, w, h),
                Qt.AlignCenter,
                "拖入试样文件夹后点击「开始拼接」\n拼接完成的金相全景将在此处显示，支持滚轮缩放与拖拽检视",
            )

        p.end()

    def _draw_measure_line(self, p, x1, y1, x2, y2, tag, selected=False):
        t = theme.current
        wp1 = self._full_to_widget(x1, y1)
        wp2 = self._full_to_widget(x2, y2)
        dist_full = math.hypot(x2 - x1, y2 - y1)
        dist_w = math.hypot(wp2.x() - wp1.x(), wp2.y() - wp1.y())

        line_color = QColor("#F2A65A" if selected else t["ACCENT_AMBER"])
        line_w = 2.4 if selected else 1.8

        p.setPen(QPen(QColor(18, 18, 20, 215), line_w + 1.6))
        p.drawLine(wp1, wp2)
        p.setPen(QPen(line_color, line_w))
        p.drawLine(wp1, wp2)

        if dist_w > 4:
            nx = -(wp2.y() - wp1.y()) / dist_w * 5.0
            ny = (wp2.x() - wp1.x()) / dist_w * 5.0
            for wp in (wp1, wp2):
                p.setPen(QPen(QColor(18, 18, 20, 215), 3.0))
                p.drawLine(QPointF(wp.x() - nx, wp.y() - ny), QPointF(wp.x() + nx, wp.y() + ny))
                p.setPen(QPen(line_color, 1.6))
                p.drawLine(QPointF(wp.x() - nx, wp.y() - ny), QPointF(wp.x() + nx, wp.y() + ny))

        # Draw interactive endpoint dots when in measure mode or selected
        if self._mode == "measure" or selected:
            p.setPen(QPen(line_color, 1.5))
            p.setBrush(QColor("#FFFFFF"))
            r = 4.2 if selected else 3.2
            p.drawEllipse(wp1, r, r)
            p.drawEllipse(wp2, r, r)

        if self._um_per_px > 0:
            lbl = f"{tag}: {format_length_um(dist_full * self._um_per_px, ascii_only=False)}"
        else:
            lbl = f"{tag}: {dist_full:.1f} px"
        p.setFont(QFont("Consolas", 8))
        fm = p.fontMetrics()
        tw = _text_width(fm, lbl) + 12
        th = fm.height() + 6
        mx = (wp1.x() + wp2.x()) / 2.0
        my = (wp1.y() + wp2.y()) / 2.0 - 14
        box = QRectF(mx - tw / 2.0, my - th / 2.0, tw, th)
        p.setPen(QPen(line_color, 1.2 if selected else 1.0))
        p.setBrush(QColor(20, 20, 22, 228))
        p.drawRoundedRect(box, 3.0, 3.0)
        p.setPen(QColor("#F0ECE4"))
        p.drawText(box, Qt.AlignCenter, lbl)

    def _draw_scale_bar_preview(self, p, target_rect, ref_full_w):
        resolved_um, bar_px_full = resolve_scale_bar_um(ref_full_w, self._um_per_px, self._scale_bar_um)
        if resolved_um <= 0 or bar_px_full <= 0 or target_rect.width() < 40:
            return
        bar_px_w = (bar_px_full / max(1.0, float(ref_full_w))) * target_rect.width()
        if bar_px_w < 2.0 or bar_px_w > target_rect.width() * 0.85:
            return

        label = format_length_um(resolved_um, ascii_only=False)
        p.setFont(QFont("Consolas", 9, QFont.DemiBold))
        fm = p.fontMetrics()
        tw = _text_width(fm, label)
        th = fm.height()

        pad_x, pad_y = 10, 6
        bw = max(bar_px_w, tw) + pad_x * 2
        bh = th + 4 + pad_y * 2 + 4
        margin = 12

        pos = self._scale_bar_pos
        x1 = (target_rect.left() + margin) if "l" in pos else (target_rect.right() - margin - bw)
        y1 = (target_rect.top() + margin) if "t" in pos else (target_rect.bottom() - margin - bh)
        box = QRectF(x1, y1, bw, bh)

        bx = box.left() + (box.width() - bar_px_w) / 2.0
        by = box.bottom() - pad_y - 4
        txt_rect = QRectF(box.left(), box.top() + pad_y - 1, box.width(), th)

        if self._scale_bar_style == "card":
            p.setPen(QPen(QColor(30, 30, 32, 180), 1.0))
            p.setBrush(QColor(252, 252, 250, 232))
            p.drawRect(box)
            p.setPen(QColor(20, 20, 22))
            p.drawText(txt_rect, Qt.AlignCenter, label)
            p.fillRect(QRectF(bx, by, bar_px_w, 3.5), QColor(20, 20, 22))
        else:
            fg = QColor(20, 20, 22) if self._scale_bar_style == "dark" else QColor(250, 250, 248)
            halo = QColor(250, 250, 248, 210) if self._scale_bar_style == "dark" else QColor(20, 20, 22, 210)
            p.setPen(halo)
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                p.drawText(txt_rect.translated(ox, oy), Qt.AlignCenter, label)
            p.setPen(fg)
            p.drawText(txt_rect, Qt.AlignCenter, label)
            p.fillRect(QRectF(bx - 1, by - 1, bar_px_w + 2, 5.5), halo)
            p.fillRect(QRectF(bx, by, bar_px_w, 3.5), fg)

    def _draw_corner_badge(self, p, text, align_right=True):
        t = theme.current
        fm = p.fontMetrics()
        tw = _text_width(fm, text)
        th = fm.height()
        bw = tw + 16
        bh = th + 8
        margin = 16
        x = (self.width() - bw - margin) if align_right else margin
        y = self.height() - bh - margin

        p.setPen(QPen(QColor(t["BORDER_BUTTON"]), 1.0))
        p.setBrush(QColor(*t["BADGE_BG_RGBA"]))
        p.drawRoundedRect(QRectF(x, y, bw, bh), 5.0, 5.0)
        p.setPen(QColor(t["TEXT_PRIMARY"]))
        p.drawText(QRectF(x, y, bw, bh), Qt.AlignCenter, text)
