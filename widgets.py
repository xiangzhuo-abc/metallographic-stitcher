"""
Custom native PyQt5 widgets for Metallography Stitcher (Dual-Theme Edition).
Unified 16px / 1.5px stroke vector icons, zero emojis, live dark/light theme sync.
"""
import os
import math
import copy
import threading
import numpy as np
import cv2
from PyQt5.QtCore import (
    Qt, QRect, QRectF, QPoint, QPointF, QSize, QTimer,
    pyqtSignal, pyqtProperty, QPropertyAnimation, QEasingCurve
)
from PyQt5.QtGui import (
    QPainter, QPen, QBrush, QColor, QPixmap, QImage, QIcon, QFont, QPainterPath, QPolygonF
)
from PyQt5.QtWidgets import (
    QApplication, QWidget, QFrame, QLabel, QPushButton, QAbstractButton,
    QVBoxLayout, QHBoxLayout, QMenu, QSizePolicy, QInputDialog
)

import theme
from i18n import tr
from ai_worker import AsyncInpaintWorker
from deep_zoom import FullResTileEngine
from analysis_core import (
    compute_wb_gains, compute_luma_histogram, calc_angle_deg,
    calc_polygon_metrics, measure_display_value, analyze_phase_fraction,
)
from stitch_core import (
    imread_unicode, apply_image_adjustments, rotate_image_bound,
    get_rotated_bounds, resolve_scale_bar_um, format_length_um,
    transform_point_on_rotate, normalize_measurement, find_largest_inscribed_rect,
    is_light_rgb, apply_eraser_strokes_on_bgr, normalize_annotation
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
    elif name == "annotate":
        # Clean typographic 'A' + pointer corner
        p.drawLine(QPointF(3.5, 13.0), QPointF(7.2, 3.0))
        p.drawLine(QPointF(7.2, 3.0), QPointF(10.9, 13.0))
        p.drawLine(QPointF(4.8, 9.6), QPointF(9.6, 9.6))
        p.drawLine(QPointF(11.5, 4.0), QPointF(14.0, 4.0))
        p.drawLine(QPointF(12.75, 2.75), QPointF(12.75, 5.25))
    elif name == "eraser":
        # Precision angled eraser block + baseline
        poly = QPolygonF([
            QPointF(4.8, 12.5),
            QPointF(2.2, 9.9),
            QPointF(8.8, 3.3),
            QPointF(13.2, 7.7),
            QPointF(8.4, 12.5),
        ])
        p.drawPolygon(poly)
        p.drawLine(QPointF(5.6, 6.5), QPointF(10.0, 10.9))
        p.drawLine(QPointF(8.2, 12.5), QPointF(13.8, 12.5))
    elif name == "image_plus":
        p.drawRoundedRect(QRectF(2.2, 3.0, 11.6, 10.0), 1.5, 1.5)
        p.drawEllipse(QPointF(5.5, 6.2), 1.1, 1.1)
        p.drawLine(QPointF(3.2, 11.5), QPointF(7.0, 8.2))
        p.drawLine(QPointF(7.0, 8.2), QPointF(9.6, 10.5))
        p.drawLine(QPointF(9.0, 9.9), QPointF(11.2, 7.8))
        p.drawLine(QPointF(11.2, 7.8), QPointF(13.0, 10.2))
    elif name == "eyedropper":
        p.drawLine(QPointF(3.0, 13.0), QPointF(5.2, 12.2))
        p.drawLine(QPointF(5.2, 12.2), QPointF(11.2, 6.2))
        p.drawLine(QPointF(9.8, 4.8), QPointF(3.8, 10.8))
        p.drawLine(QPointF(3.8, 10.8), QPointF(3.0, 13.0))
        p.drawLine(QPointF(8.8, 3.8), QPointF(12.2, 7.2))
        p.drawLine(QPointF(10.5, 3.5), QPointF(12.5, 5.5))
    elif name == "eye":
        path = QPainterPath()
        path.moveTo(2.0, 8.0)
        path.quadTo(8.0, 3.0, 14.0, 8.0)
        path.quadTo(8.0, 13.0, 2.0, 8.0)
        p.drawPath(path)
        p.drawEllipse(QPointF(8.0, 8.0), 1.8, 1.8)
    elif name == "eye_off":
        path = QPainterPath()
        path.moveTo(2.0, 8.0)
        path.quadTo(8.0, 3.0, 14.0, 8.0)
        path.quadTo(8.0, 13.0, 2.0, 8.0)
        p.drawPath(path)
        p.drawLine(QPointF(2.8, 13.2), QPointF(13.2, 2.8))
    elif name == "edit":
        p.drawLine(QPointF(3.0, 13.0), QPointF(5.6, 12.3))
        p.drawLine(QPointF(5.6, 12.3), QPointF(12.6, 5.3))
        p.drawLine(QPointF(12.6, 5.3), QPointF(10.7, 3.4))
        p.drawLine(QPointF(10.7, 3.4), QPointF(3.7, 10.4))
        p.drawLine(QPointF(3.7, 10.4), QPointF(3.0, 13.0))
    elif name == "palette":
        # Clean theme-palette circle with 3 dots
        p.drawEllipse(QPointF(8.0, 8.0), 5.5, 5.5)
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(6.2, 6.4), 0.9, 0.9)
        p.drawEllipse(QPointF(9.8, 6.4), 0.9, 0.9)
        p.drawEllipse(QPointF(8.0, 9.8), 0.9, 0.9)
    elif name == "update":
        # Clean download-to-tray icon (1.5px stroke)
        p.drawLine(QPointF(8.0, 2.5), QPointF(8.0, 10.2))
        p.drawLine(QPointF(5.2, 7.6), QPointF(8.0, 10.4))
        p.drawLine(QPointF(10.8, 7.6), QPointF(8.0, 10.4))
        path = QPainterPath()
        path.moveTo(2.8, 10.5)
        path.lineTo(2.8, 13.0)
        path.lineTo(13.2, 13.0)
        path.lineTo(13.2, 10.5)
        p.drawPath(path)
    elif name == "undo":
        path = QPainterPath()
        path.moveTo(4.0, 6.0)
        path.lineTo(9.5, 6.0)
        path.arcTo(QRectF(6.5, 6.0, 6.5, 6.5), 90, -180)
        path.lineTo(6.0, 12.5)
        p.drawPath(path)
        p.drawLine(QPointF(6.5, 3.6), QPointF(3.8, 6.0))
        p.drawLine(QPointF(6.5, 8.4), QPointF(3.8, 6.0))
    elif name == "redo":
        path = QPainterPath()
        path.moveTo(12.0, 6.0)
        path.lineTo(6.5, 6.0)
        path.arcTo(QRectF(3.0, 6.0, 6.5, 6.5), 90, 180)
        path.lineTo(10.0, 12.5)
        p.drawPath(path)
        p.drawLine(QPointF(9.5, 3.6), QPointF(12.2, 6.0))
        p.drawLine(QPointF(9.5, 8.4), QPointF(12.2, 6.0))
    elif name == "split":
        p.drawRoundedRect(QRectF(2.2, 3.0, 11.6, 10.0), 1.5, 1.5)
        p.drawLine(QPointF(8.0, 1.8), QPointF(8.0, 14.2))
        p.drawLine(QPointF(5.6, 6.5), QPointF(4.2, 8.0))
        p.drawLine(QPointF(5.6, 9.5), QPointF(4.2, 8.0))
        p.drawLine(QPointF(10.4, 6.5), QPointF(11.8, 8.0))
        p.drawLine(QPointF(10.4, 9.5), QPointF(11.8, 8.0))
    elif name == "help":
        p.drawEllipse(QPointF(8.0, 8.0), 5.8, 5.8)
        path = QPainterPath()
        path.moveTo(6.3, 6.4)
        path.cubicTo(6.3, 4.9, 9.7, 4.9, 9.7, 6.5)
        path.cubicTo(9.7, 7.6, 8.0, 7.8, 8.0, 9.1)
        p.drawPath(path)
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(8.0, 11.2), 0.75, 0.75)
    elif name == "batch":
        p.drawRoundedRect(QRectF(2.2, 2.5, 8.6, 8.0), 1.4, 1.4)
        path = QPainterPath()
        path.moveTo(5.2, 12.8)
        path.lineTo(13.4, 12.8)
        path.lineTo(13.4, 5.2)
        p.drawPath(path)

    p.end()
    return QIcon(pm)


class CowMascotBadge(QWidget):
    """Interactive cow mascot badge with spring hover-pop, playful click-wiggle, and busy breathing pulse."""
    clicked = pyqtSignal()

    def __init__(self, size=34, parent=None):
        super().__init__(parent)
        self._base_size = int(size)
        self.setFixedSize(self._base_size, self._base_size)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tr("app.mascot_tip"))
        self._pixmap = None
        self._scale = 1.0
        self._tilt = 0.0
        self._busy = False

        self._hover_anim = QPropertyAnimation(self, b"badgeScale", self)
        self._hover_anim.setDuration(220)
        self._hover_anim.setEasingCurve(QEasingCurve.OutBack)

        self._wiggle_anim = QPropertyAnimation(self, b"badgeTilt", self)
        self._wiggle_anim.setDuration(420)
        self._wiggle_anim.setKeyValueAt(0.0, 0.0)
        self._wiggle_anim.setKeyValueAt(0.22, -14.0)
        self._wiggle_anim.setKeyValueAt(0.50, 11.0)
        self._wiggle_anim.setKeyValueAt(0.76, -5.0)
        self._wiggle_anim.setKeyValueAt(1.0, 0.0)
        self._wiggle_anim.setEasingCurve(QEasingCurve.InOutSine)

        self._pulse_anim = QPropertyAnimation(self, b"badgeScale", self)
        self._pulse_anim.setDuration(900)
        self._pulse_anim.setKeyValueAt(0.0, 0.94)
        self._pulse_anim.setKeyValueAt(0.5, 1.07)
        self._pulse_anim.setKeyValueAt(1.0, 0.94)
        self._pulse_anim.setLoopCount(-1)
        self._pulse_anim.setEasingCurve(QEasingCurve.InOutSine)

    def get_badge_scale(self):
        return self._scale

    def set_badge_scale(self, v):
        self._scale = float(v)
        self.update()

    badgeScale = pyqtProperty(float, get_badge_scale, set_badge_scale)

    def get_badge_tilt(self):
        return self._tilt

    def set_badge_tilt(self, v):
        self._tilt = float(v)
        self.update()

    badgeTilt = pyqtProperty(float, get_badge_tilt, set_badge_tilt)

    def set_pixmap(self, pm):
        self._pixmap = pm
        self.update()

    def pixmap(self):
        return self._pixmap

    def play_wiggle(self):
        self._wiggle_anim.stop()
        self._wiggle_anim.start()

    def retranslate_ui(self):
        self.setToolTip(tr("app.mascot_tip"))

    def set_busy(self, busy):
        busy = bool(busy)
        if self._busy == busy:
            return
        self._busy = busy
        if busy:
            self._hover_anim.stop()
            self._pulse_anim.start()
        else:
            self._pulse_anim.stop()
            self._hover_anim.stop()
            self._hover_anim.setStartValue(self._scale)
            self._hover_anim.setEndValue(1.10 if self.underMouse() else 1.0)
            self._hover_anim.start()

    def enterEvent(self, event):
        if not self._busy:
            self._hover_anim.stop()
            self._hover_anim.setStartValue(self._scale)
            self._hover_anim.setEndValue(1.10)
            self._hover_anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event):
        if not self._busy:
            self._hover_anim.stop()
            self._hover_anim.setStartValue(self._scale)
            self._hover_anim.setEndValue(1.0)
            self._hover_anim.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.play_wiggle()
            self.clicked.emit()
        super().mousePressEvent(event)

    def paintEvent(self, event):
        if self._pixmap is None or self._pixmap.isNull():
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        p.translate(cx, cy)
        if abs(self._tilt) > 1e-3:
            p.rotate(self._tilt)
        p.scale(self._scale, self._scale)
        draw_sz = self._base_size - 8.0
        p.drawPixmap(QRectF(-draw_sz / 2.0, -draw_sz / 2.0, draw_sz, draw_sz), self._pixmap, QRectF(self._pixmap.rect()))
        p.end()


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

    def checkStateSet(self):
        super().checkStateSet()
        if self.signalsBlocked():
            self._anim.stop()
            self._pos = 1.0 if self.isChecked() else 0.0
            self.update()

    def apply_theme(self):
        self.update()

    def retranslate_ui(self):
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
        is_cow = bool(t.get("is_cow", False))
        track_bg = t["BG_DEEPEST"] if t["is_dark"] else ("#F2DFC6" if is_cow else "#E6E2D8")
        r_outer = "10px" if is_cow else "6px"
        r_inner = "8px" if is_cow else "4px"
        self.setStyleSheet(
            f"SegmentedControl {{ background-color: {track_bg}; "
            f"border: 1px solid {t['BORDER_BUTTON']}; border-radius: {r_outer}; }}"
        )
        for btn, val in zip(self._buttons, self._values):
            if val == self._current:
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: {t['BG_CONTROL']}; color: {t['TEXT_PRIMARY']}; "
                    f"border: 1px solid {t['BORDER_BUTTON']}; border-radius: {r_inner}; font-size: 12px; font-weight: 600; }}"
                )
            else:
                btn.setStyleSheet(
                    f"QPushButton {{ background: transparent; color: {t['TEXT_SECONDARY']}; "
                    f"border: none; border-radius: {r_inner}; font-size: 12px; font-weight: 400; }}"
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
        self.setFixedHeight(54)
        self._drag_over = False
        self._hovered = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignCenter)

        self._icon_lbl = QLabel()
        self._icon_lbl.setStyleSheet("background: transparent; border: none;")

        self._title_lbl = QLabel(tr("sb.drop_hint"))

        layout.addWidget(self._icon_lbl)
        layout.addWidget(self._title_lbl)

        self.apply_theme()

    def retranslate_ui(self):
        self._title_lbl.setText(tr("sb.drop_hint"))

    def apply_theme(self):
        t = theme.current
        self._icon_lbl.setPixmap(make_icon("folder_plus", t["ACCENT_AMBER"], 16).pixmap(16, 16))
        self._title_lbl.setStyleSheet(
            f"color: {t['TEXT_PRIMARY']}; font-size: 13px; font-weight: 500; background: transparent; border: none;"
        )
        self._update_style()

    def _update_style(self):
        t = theme.current
        is_cow = bool(t.get("is_cow", False))
        rad = "12px" if is_cow else "8px"
        if self._drag_over:
            border = t["ACCENT_AMBER"]
            bg = t["BG_ACTIVE_ROW"]
        elif self._hovered:
            border = t["BORDER_STRONG"]
            bg = t["BG_RAISED"]
        else:
            border = t["BORDER_BUTTON"]
            bg = t["BG_SURFACE"]
        bw = "1.5px" if (is_cow or self._drag_over) else "1px"
        self.setStyleSheet(
            f"DropZoneWidget {{ background-color: {bg}; border: {bw} dashed {border}; border-radius: {rad}; }}"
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
    reset_edits_requested = pyqtSignal(int)
    remove_requested = pyqtSignal(int)

    def __init__(self, row_idx, name, tile_count, folder_path, is_single=False, parent=None):
        super().__init__(parent)
        self.row_idx = row_idx
        self.name = name
        self.tile_count = tile_count
        self.folder_path = folder_path
        self.is_single = bool(is_single)
        self.state = "pending"
        self.progress_pct = 0
        self.status_text = tr("row.single") if self.is_single else tr("row.pending")
        self.meta_text = tr("row.single") if self.is_single else tr("row.tiles_n", n=tile_count)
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

    def retranslate_ui(self):
        if self.is_single:
            self.status_text = tr("row.single")
            if self.meta_text in ("单图", "Single"):
                self.meta_text = tr("row.single")
        else:
            if self.state == "pending":
                if self.status_text in ("已停止", "Stopped"):
                    self.status_text = tr("row.stopped")
                else:
                    self.status_text = tr("row.pending")
            elif self.state == "done" and self.status_text in ("已完成", "Done", "已重融", "Reblended", "已取消", "Cancelled"):
                if self.status_text in ("已重融", "Reblended"):
                    self.status_text = tr("row.reblended")
                elif self.status_text in ("已取消", "Cancelled"):
                    self.status_text = tr("row.cancelled")
                else:
                    self.status_text = tr("row.done")
            elif self.state == "error":
                self.status_text = tr("row.failed")
            if self.state not in ("running", "error"):
                self.meta_text = tr("row.tiles_n", n=self.tile_count)
        self.apply_theme()

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        act_stitch = None
        act_reset = None
        if not self.is_single:
            label_stitch = tr("row.menu_restitch") if self.state == "done" else tr("row.menu_stitch_one")
            act_stitch = menu.addAction(label_stitch)
        if self.state == "done":
            act_reset = menu.addAction(tr("row.menu_reset"))
        act_remove = menu.addAction(tr("row.menu_remove"))
        chosen = menu.exec_(event.globalPos())
        if act_stitch is not None and chosen == act_stitch:
            self.stitch_single_requested.emit(self.row_idx)
        elif act_reset is not None and chosen == act_reset:
            self.reset_edits_requested.emit(self.row_idx)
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


def _index_to_letters(n):
    """Convert 1-based index to Excel-style uppercase letters: 1->A, 26->Z, 27->AA."""
    out = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out)) or "A"


class OpticalCanvasWidget(QWidget):
    """
    Pure QPainter optical inspection stage supporting:
    - Pan/Zoom (wheel around cursor, drag, Spacebar temp-pan, double-click fit)
    - Measure mode (click-to-click OR drag, Shift 45-deg snap, endpoint/segment drag editing, show/hide, right-click delete)
    - Annotate mode (free text, auto-increment number/letter badges, arrows with drag & double-click edit)
    - Non-destructive Eraser mode (local Telea inpaint repair OR solid/eyedropper color brush, undoable)
    - Straighten mode (auto horizontal/vertical snap, live guide crosshair, preserves measurements/annotations/eraser on rotation)
    - Crop mode (8 resize handles + drag-inside move)
    - Tile seam overlay (hover/click highlight single tile, cycle overlapping tiles, right-click open original)
    - Live non-destructive Brightness / Contrast / Sharpness + press-and-hold compare original
    - Publication-grade Scale Bar overlay (draggable to any position + custom colors, synced with crop ROI)
    """
    zoom_changed = pyqtSignal(float, bool)
    measurements_changed = pyqtSignal(list)        # list of normalized dicts
    measurement_selected = pyqtSignal(int)         # selected measurement index (-1 if none)
    annotations_changed = pyqtSignal(list)         # list of normalized annotation dicts
    annotation_selected = pyqtSignal(int)          # selected annotation index (-1 if none)
    eraser_changed = pyqtSignal(int)               # stroke count
    eyedropper_picked = pyqtSignal(str)            # '#RRGGBB'
    scale_bar_moved = pyqtSignal(object)           # (rx, ry) or None
    straighten_requested = pyqtSignal(float)       # delta angle in degrees
    crop_changed = pyqtSignal(object)              # (x1, y1, x2, y2) or None
    open_tile_requested = pyqtSignal(str)          # tile filename
    reblend_tiles_requested = pyqtSignal(list)     # nudged tile_boxes list
    history_changed = pyqtSignal(bool, bool)       # (can_undo, can_redo)
    history_restored = pyqtSignal(dict)            # full canvas snapshot after undo/redo
    state_mutated = pyqtSignal()                   # fires whenever persistent edits change
    ai_inpaint_busy = pyqtSignal(bool)             # async AI eraser running indicator
    histogram_changed = pyqtSignal(list)           # 64-bin normalized luminance histogram
    phase_result_changed = pyqtSignal(dict)        # porosity / phase analysis result dict
    image_loaded = pyqtSignal(bool)                # fires when image (sync or async) becomes ready
    image_load_failed = pyqtSignal(str)            # fires when async decode fails (corrupt/unreadable file)
    _async_preview_ready = pyqtSignal(int, str, object, object, object, object)  # (gen, path, bgr, full_size, tile_boxes, saved_state)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._base_bgr = None
        self._rot_clean_bgr = None     # cached rotated clean BGR for instant compare-original
        self._clean_pixmap = None      # lazy QPixmap for split-screen compare
        self._pre_adj_bgr = None       # cached rotated + eraser-applied BGR for instant slider adjustments
        self._display_bgr = None
        self._pixmap = None
        self._uid_seq = 0
        self._base_full_size = None
        self._full_size = None
        self._full_path = None
        self._load_gen = 0
        self._loading_image = False
        self._async_preview_ready.connect(self._on_async_preview_ready)

        # Single serialized latest-wins background decoder for >12MB images (prevents multi-decode RAM spikes)
        self._load_cond = threading.Condition()
        self._load_req = None
        self._load_stopped = False
        self._load_thread = threading.Thread(target=self._async_load_loop, name="AsyncImageLoader", daemon=True)
        self._load_thread.start()

        # On-demand 1:1 full-resolution deep-zoom viewport
        self._hd_engine = FullResTileEngine(self)
        self._hd_engine.tile_ready.connect(self._on_hd_tile_ready)
        self._hd_gen = 0
        self._hd_roi = None
        self._hd_pixmap = None
        self._hd_clean_pixmap = None
        self._hd_timer = QTimer(self)
        self._hd_timer.setSingleShot(True)
        self._hd_timer.setInterval(95)
        self._hd_timer.timeout.connect(self._request_hd_viewport)

        # Minimap navigator
        self._minimap_rect = QRectF()
        self._dragging_minimap = False

        # Split-screen before/after compare
        self._split_compare = False
        self._split_ratio = 0.5
        self._dragging_split = False
        self._hover_split = False

        # Full snapshot Undo / Redo history (up to 40 steps)
        self._history_undo = []
        self._history_redo = []
        self._max_history = 40
        self._adj_history_base = None

        # Background asynchronous AI inpainting queue
        self._inpaint_gen = 0
        self._pending_ai_strokes = []
        self._running_ai_stroke = None
        self._ai_worker = AsyncInpaintWorker(self)
        self._ai_worker.job_done.connect(self._on_ai_job_done)
        self._ai_worker.job_failed.connect(self._on_ai_job_failed)
        self._ai_worker.busy_changed.connect(self._sync_ai_busy_state)

        self._fit_mode = True
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._mode = "pan"          # pan | measure | annotate | eraser | eyedropper | straighten | crop
        self._temp_pan = False      # Spacebar temporary pan

        # Non-destructive image parameters
        self._brightness = 0
        self._contrast = 1.0
        self._sharpness = 0.0
        self._auto_wb = False
        self._wb_gains = None
        self._clahe = 0.0
        self._compare_original = False
        self._rotation_deg = 0.0
        self._show_level_guide = False

        # Porosity / phase area fraction overlay
        self._phase_enabled = False
        self._phase_mode = "dark"
        self._phase_threshold = None   # None -> auto Otsu
        self._phase_overlay_pixmap = None
        self._phase_result = {}

        # Overlays & annotations (stored in current post-rotation full-res coords)
        self._tile_boxes = []
        self._orig_tile_boxes = []
        self._tiles_dirty = False
        self._show_tiles = False
        self._selected_tile_idx = -1
        self._hover_tile_idx = -1

        self._show_scale_bar = False
        self._um_per_px = 0.0
        self._scale_bar_um = 0
        self._scale_bar_pos = "br"
        self._scale_bar_style = "card"
        self._scale_bar_color = "#141416"
        self._scale_bar_custom_pos = None          # (rx, ry) in [0, 1] or None
        self._scale_bar_widget_rect = QRectF()
        self._scale_bar_target_rect = QRectF()
        self._hover_scale_bar = False
        self._drag_scale_bar = None                # (offset_x, offset_y) in widget px

        self._measurements = []        # list[dict]
        self._show_measurements = True
        self._selected_meas_idx = -1
        self._meas_kind = "line"       # line | angle | circle | polygon
        self._meas_color = "#B8661B"
        self._meas_style = "ticks"     # ticks | arrows | dots | dashed
        self._meas_width = 1.0
        self._meas_show_name = True
        self._poly_pts = []            # active vertices while placing angle / polygon

        self._annotations = []         # list[dict]
        self._show_annotations = True
        self._selected_annot_idx = -1
        self._annot_kind = "text"      # text | number | letter | arrow
        self._annot_color = "#F5C518"
        self._annot_font_scale = 1.0
        self._annot_font_weight = "normal"  # light | normal | bold
        self._annot_scale_x = 1.0
        self._annot_scale_y = 1.0
        self._annot_bg = True
        self._annot_arrow_style = "solid"  # solid | open | dashed | dot
        self._annot_line_width = 1.0
        self._annot_widget_rects = {}  # idx -> QRectF (cached during paint for 8-handle resize)
        self._opt_drag_active = False
        self._opt_history_base = None

        self._eraser_strokes = []      # list[dict]
        self._eraser_submode = "inpaint"  # inpaint | color
        self._eraser_size_level = 22      # 4..120 (relative to short edge)
        self._eraser_color = "#FFFFFF"
        self._active_eraser_pts = None    # list[(fx, fy)] while dragging

        self._undo_stack = []          # list['measure'|'annot'|'eraser']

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
        self._edit_annot_action = None # (idx, 'tip'|'tail'|'move', orig_dict, start_full)
        self._edit_crop_action = None  # (handle_str, orig_rect, start_full)
        self._hover_img_pt = None
        self._hover_widget_pt = None

    def apply_theme(self):
        self.update()

    def retranslate_ui(self):
        self.update()

    def has_image(self):
        return self._pixmap is not None

    def is_loading_image(self):
        return bool(self._loading_image)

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
        if em == "pan":
            self.setCursor(Qt.OpenHandCursor)
        elif em == "eraser":
            self.setCursor(Qt.BlankCursor)
        else:
            self.setCursor(Qt.CrossCursor)

    def set_mode(self, mode):
        self._mode = mode
        self._dragging = False
        self._drag_scale_bar = None
        self._draw_start_full = None
        self._draw_curr_full = None
        self._click_start_full = None
        self._poly_pts = []
        self._edit_meas_action = None
        self._edit_annot_action = None
        self._edit_crop_action = None
        self._active_eraser_pts = None
        self._update_idle_cursor()
        self.update()

    def _next_uid(self):
        self._uid_seq += 1
        return self._uid_seq

    def cancel_active_draw(self):
        """Cancel pending 2-click/polygon measurement or drag, restoring original state cleanly. Returns True if cancelled."""
        if (
            self._click_start_full is not None
            or bool(self._poly_pts)
            or self._draw_start_full is not None
            or self._active_eraser_pts is not None
            or self._drag_scale_bar is not None
            or self._edit_meas_action is not None
            or self._edit_annot_action is not None
            or self._edit_crop_action is not None
        ):
            if self._edit_meas_action is not None:
                m_idx, _, m_orig, _ = self._edit_meas_action
                if 0 <= m_idx < len(self._measurements):
                    self._measurements[m_idx] = copy.deepcopy(m_orig)
                    self.measurements_changed.emit(list(self._measurements))
            if self._edit_annot_action is not None:
                a_idx, _, a_orig, _, _ = self._edit_annot_action
                if 0 <= a_idx < len(self._annotations):
                    self._annotations[a_idx] = copy.deepcopy(a_orig)
                    self.annotations_changed.emit(list(self._annotations))
            if self._edit_crop_action is not None:
                _, orig_rect, _ = self._edit_crop_action
                self._crop_rect = tuple(orig_rect) if orig_rect is not None else None
                self.crop_changed.emit(self._crop_rect)
            if self._drag_scale_bar is not None and getattr(self, "_drag_undo_snap", None) is not None:
                old_sb = self._drag_undo_snap.get("scale_bar_custom_pos")
                self._scale_bar_custom_pos = tuple(old_sb) if old_sb is not None else None
                self.scale_bar_moved.emit(self._scale_bar_custom_pos)
            self._click_start_full = None
            self._poly_pts = []
            self._draw_start_full = None
            self._draw_curr_full = None
            self._active_eraser_pts = None
            self._drag_scale_bar = None
            self._edit_meas_action = None
            self._edit_annot_action = None
            self._edit_crop_action = None
            if hasattr(self, "_drag_undo_snap"):
                self._drag_undo_snap = None
            self.update()
            return True
        return False

    def _invalidate_ai_jobs(self):
        self._inpaint_gen += 1
        self._pending_ai_strokes.clear()
        self._running_ai_stroke = None
        self._ai_worker.set_generation(self._inpaint_gen)
        self._sync_ai_busy_state()

    def shutdown_workers(self):
        self._invalidate_ai_jobs()
        self._ai_worker.shutdown()
        self._hd_timer.stop()
        self._hd_engine.shutdown()
        with self._load_cond:
            self._load_stopped = True
            self._load_req = None
            self._load_cond.notify_all()

    def _async_load_loop(self):
        while True:
            with self._load_cond:
                while not self._load_stopped and self._load_req is None:
                    self._load_cond.wait()
                if self._load_stopped:
                    return
                gen, path, full_size, tile_boxes, saved_state = self._load_req
                self._load_req = None

            bgr = imread_unicode(path)
            if bgr is not None:
                hh, ww = bgr.shape[:2]
                eff_full = full_size or (ww, hh)
                max_d = max(ww, hh)
                if max_d > 2400:
                    sc = 2400.0 / max_d
                    bgr = cv2.resize(bgr, (max(1, int(round(ww * sc))), max(1, int(round(hh * sc)))), interpolation=cv2.INTER_AREA)
            else:
                eff_full = full_size

            with self._load_cond:
                stale = self._load_stopped or (self._load_req is not None)
            if not stale:
                try:
                    self._async_preview_ready.emit(gen, path, bgr, eff_full, tile_boxes, saved_state)
                except RuntimeError:
                    pass

    def _clear_hd_patch(self):
        self._hd_timer.stop()
        self._hd_gen = self._hd_engine.invalidate()
        self._hd_roi = None
        self._hd_pixmap = None
        self._hd_clean_pixmap = None

    def _schedule_hd_viewport(self, clear_old=False):
        if clear_old:
            self._hd_roi = None
            self._hd_pixmap = None
            self._hd_clean_pixmap = None
        if (
            self._pixmap is None
            or self._full_size is None
            or not self._full_path
            or self._compare_original
        ):
            self._hd_timer.stop()
            return
        pw = self._pixmap.width()
        fw = self._full_size[0]
        if fw <= pw * 1.05:
            self._hd_timer.stop()
            return
        rect = self._image_draw_rect()
        if rect.width() <= pw * 1.12:
            self._hd_timer.stop()
            if self._hd_pixmap is not None:
                self._hd_roi = None
                self._hd_pixmap = None
                self._hd_clean_pixmap = None
            return
        self._hd_timer.start()

    def _request_hd_viewport(self):
        if self._pixmap is None or self._full_size is None or not self._full_path:
            return
        rect = self._image_draw_rect()
        pw = self._pixmap.width()
        fw, fh = float(self._full_size[0]), float(self._full_size[1])
        if fw <= pw * 1.05 or rect.width() <= pw * 1.12:
            return
        # Intersect widget bounds with image draw rect
        vis = rect.intersected(QRectF(0.0, 0.0, float(self.width()), float(self.height())))
        if vis.width() < 16.0 or vis.height() < 16.0:
            return
        x1 = max(0.0, (vis.left() - rect.left()) / max(1.0, rect.width()) * fw)
        y1 = max(0.0, (vis.top() - rect.top()) / max(1.0, rect.height()) * fh)
        x2 = min(fw, (vis.right() - rect.left()) / max(1.0, rect.width()) * fw)
        y2 = min(fh, (vis.bottom() - rect.top()) / max(1.0, rect.height()) * fh)
        if x2 - x1 < 4.0 or y2 - y1 < 4.0:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()) if hasattr(self, "devicePixelRatioF") else 1.0)
        raw_ow = max(16.0, vis.width() * dpr)
        raw_oh = max(16.0, vis.height() * dpr)
        # Uniform scale cap so sx_out == sy_out (never distorts aspect ratio on 2K/4K screens!)
        cap = min(1.0, 2200.0 / raw_ow, 1600.0 / raw_oh)
        ow = max(16, int(round(raw_ow * cap)))
        oh = max(16, int(round(raw_oh * cap)))
        adj = {
            "brightness": self._brightness,
            "contrast": self._contrast,
            "sharpness": self._sharpness,
            "auto_wb": self._auto_wb,
            "wb_gains": self._wb_gains,
            "clahe": self._clahe,
        }
        self._hd_engine.request_viewport(
            generation=self._hd_gen,
            roi_full=(x1, y1, x2, y2),
            out_size=(ow, oh),
            rotation_deg=self._rotation_deg,
            full_size=self._full_size,
            adjustments=adj,
            eraser_strokes=self._eraser_strokes,
            need_clean=self._split_compare,
        )

    def _on_hd_tile_ready(self, gen, roi_full, disp_qimg, clean_qimg):
        if gen != self._hd_gen or self._pixmap is None:
            return
        self._hd_roi = roi_full
        self._hd_pixmap = QPixmap.fromImage(disp_qimg) if disp_qimg is not None else None
        self._hd_clean_pixmap = QPixmap.fromImage(clean_qimg) if clean_qimg is not None else None
        self.update()

    def _capture_history_snapshot(self):
        return {
            "rotation_deg": float(self._rotation_deg),
            "brightness": int(self._brightness),
            "contrast": float(self._contrast),
            "sharpness": float(self._sharpness),
            "auto_wb": bool(self._auto_wb),
            "clahe": float(self._clahe),
            "measurements": copy.deepcopy(self._measurements),
            "annotations": copy.deepcopy(self._annotations),
            "eraser_strokes": copy.deepcopy(self._eraser_strokes),
            "crop_rect": tuple(self._crop_rect) if self._crop_rect is not None else None,
            "scale_bar_custom_pos": tuple(self._scale_bar_custom_pos) if self._scale_bar_custom_pos is not None else None,
        }

    def _emit_history_flags(self):
        self.history_changed.emit(bool(self._history_undo), bool(self._history_redo))

    def _push_undo_snapshot(self, snap=None):
        if self._base_bgr is None:
            return
        entry = snap if snap is not None else self._capture_history_snapshot()
        self._history_undo.append(entry)
        if len(self._history_undo) > self._max_history:
            self._history_undo.pop(0)
        self._history_redo.clear()
        self._emit_history_flags()

    def _mark_mutated(self):
        self.state_mutated.emit()

    def can_undo(self):
        return bool(self._history_undo)

    def can_redo(self):
        return bool(self._history_redo)

    def _apply_history_snapshot(self, snap):
        had_pending_ai = (self._running_ai_stroke is not None or bool(self._pending_ai_strokes))
        self._invalidate_ai_jobs()
        prev_rot = self._rotation_deg
        prev_strokes = self._eraser_strokes

        self._rotation_deg = float(snap.get("rotation_deg", 0.0))
        self._brightness = int(snap.get("brightness", 0))
        self._contrast = float(snap.get("contrast", 1.0))
        self._sharpness = float(snap.get("sharpness", 0.0))
        self._auto_wb = bool(snap.get("auto_wb", False))
        self._clahe = float(snap.get("clahe", 0.0))
        self._measurements = copy.deepcopy(snap.get("measurements", []))
        self._annotations = copy.deepcopy(snap.get("annotations", []))
        self._eraser_strokes = copy.deepcopy(snap.get("eraser_strokes", []))
        self._crop_rect = tuple(snap["crop_rect"]) if snap.get("crop_rect") is not None else None
        self._scale_bar_custom_pos = tuple(snap["scale_bar_custom_pos"]) if snap.get("scale_bar_custom_pos") is not None else None

        self._selected_meas_idx = -1
        self._selected_annot_idx = -1
        self._click_start_full = None
        self._poly_pts = []
        self._draw_start_full = None
        self._draw_curr_full = None
        self._edit_meas_action = None
        self._edit_annot_action = None
        self._edit_crop_action = None
        self._active_eraser_pts = None
        self._drag_scale_bar = None
        self._dragging = False
        self._dragging_split = False
        self._dragging_minimap = False
        self._adj_history_base = None
        self._opt_drag_active = False
        self._opt_history_base = None
        if hasattr(self, "_drag_undo_snap"):
            self._drag_undo_snap = None

        need_base = (abs(prev_rot - self._rotation_deg) > 1e-4) or (prev_strokes != self._eraser_strokes) or had_pending_ai
        reset_view = abs(prev_rot - self._rotation_deg) > 1e-4
        self._rebuild_pixmap(reset_view=reset_view, recompute_base=need_base)

        self.measurements_changed.emit(list(self._measurements))
        self.annotations_changed.emit(list(self._annotations))
        self.eraser_changed.emit(len(self._eraser_strokes))
        self.scale_bar_moved.emit(self._scale_bar_custom_pos)
        self.crop_changed.emit(self._crop_rect)
        self.image_loaded.emit(True)
        self.history_restored.emit(self.export_state())
        self._emit_history_flags()
        self._mark_mutated()

    def undo(self):
        self.commit_adjustment_history()
        self.commit_option_history()
        if not self._history_undo or self._base_bgr is None:
            return False
        cur = self._capture_history_snapshot()
        target = self._history_undo.pop()
        self._history_redo.append(cur)
        if len(self._history_redo) > self._max_history:
            self._history_redo.pop(0)
        self._apply_history_snapshot(target)
        return True

    def redo(self):
        self.commit_adjustment_history()
        self.commit_option_history()
        if not self._history_redo or self._base_bgr is None:
            return False
        cur = self._capture_history_snapshot()
        target = self._history_redo.pop()
        self._history_undo.append(cur)
        if len(self._history_undo) > self._max_history:
            self._history_undo.pop(0)
        self._apply_history_snapshot(target)
        return True

    def set_split_compare(self, enabled):
        flag = bool(enabled)
        if self._split_compare == flag:
            return
        self._split_compare = flag
        if flag:
            self._ensure_clean_pixmap()
            self._schedule_hd_viewport(clear_old=True)
        self.update()

    def is_split_compare(self):
        return self._split_compare

    def _ensure_clean_pixmap(self):
        if self._rot_clean_bgr is None:
            self._clean_pixmap = None
            return
        rgb = cv2.cvtColor(self._rot_clean_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self._clean_pixmap = QPixmap.fromImage(qimg)

    def _sync_ai_busy_state(self, *_):
        busy = bool(self._running_ai_stroke is not None or self._pending_ai_strokes or self._ai_worker.is_busy())
        self.ai_inpaint_busy.emit(busy)

    def _kick_next_ai_stroke(self):
        if self._running_ai_stroke is not None or not self._pending_ai_strokes:
            self._sync_ai_busy_state()
            self.update()
            return
        if self._pre_adj_bgr is None or self._full_size is None:
            self._pending_ai_strokes.clear()
            self._sync_ai_busy_state()
            return
        # Batch all currently queued strokes together so coalesced LaMa accelerates project restores 10x
        batch = list(self._pending_ai_strokes)
        self._pending_ai_strokes.clear()
        self._running_ai_stroke = batch
        self._ai_worker.submit(
            self._inpaint_gen,
            int(batch[-1].get("_uid", 0)),
            self._pre_adj_bgr,
            batch,
            self._full_size,
        )
        self._sync_ai_busy_state()
        self.update()

    def _on_ai_job_done(self, gen, uid, res_bgr):
        if gen != self._inpaint_gen:
            return
        self._pre_adj_bgr = res_bgr
        self._running_ai_stroke = None
        self._rebuild_pixmap(reset_view=False, recompute_base=False)
        self._kick_next_ai_stroke()

    def _on_ai_job_failed(self, gen, uid, err):
        if gen != self._inpaint_gen:
            return
        failed_st = self._running_ai_stroke
        self._running_ai_stroke = None
        # Fallback cleanly to fast Scheme A inpaint so stroke(s) are never orphaned unrendered
        if failed_st is not None and self._pre_adj_bgr is not None and self._full_size is not None:
            try:
                batch = failed_st if isinstance(failed_st, list) else [failed_st]
                fb_list = []
                for st in batch:
                    fb = dict(st)
                    if fb.get("mode") == "lama":
                        fb["mode"] = "inpaint"
                    fb_list.append(fb)
                self._pre_adj_bgr = apply_eraser_strokes_on_bgr(self._pre_adj_bgr, fb_list, full_size=self._full_size)
                self._rebuild_pixmap(reset_view=False, recompute_base=False)
            except Exception:
                self.update()
        else:
            self.update()
        self._kick_next_ai_stroke()

    def set_image(self, path, full_size=None, tile_boxes=None, saved_state=None, full_path=None):
        self._invalidate_ai_jobs()
        self._load_gen += 1
        cur_load_gen = self._load_gen
        self._loading_image = False
        self._hd_timer.stop()
        self._hd_roi = None
        self._hd_pixmap = None
        self._hd_clean_pixmap = None
        self._full_path = full_path if (full_path and os.path.isfile(full_path)) else (path if (path and os.path.isfile(path)) else None)
        self._hd_gen = self._hd_engine.set_source(self._full_path)
        self._history_undo.clear()
        self._history_redo.clear()
        self._adj_history_base = None
        self._opt_drag_active = False
        self._opt_history_base = None
        self._dragging_split = False
        self._hover_split = False
        self._dragging_minimap = False
        self._phase_overlay_pixmap = None
        self._phase_result = {}
        self._wb_gains = None
        if path and os.path.isfile(path):
            # Decode huge single images (>12MB, e.g. 244MB 153MP PNG) asynchronously so UI never freezes!
            try:
                fsize = os.path.getsize(path)
            except OSError:
                fsize = 0
            if fsize > 12 * 1024 * 1024:
                self._base_bgr = None
                self._rot_clean_bgr = None
                self._pre_adj_bgr = None
                self._display_bgr = None
                self._clean_pixmap = None
                self._pixmap = None
                self._measurements = []
                self._annotations = []
                self._eraser_strokes = []
                self._tile_boxes = []
                self._crop_rect = None
                self._scale_bar_custom_pos = None
                self._selected_meas_idx = -1
                self._selected_annot_idx = -1
                self._poly_pts = []
                self._loading_image = True
                self.measurements_changed.emit([])
                self.annotations_changed.emit([])
                self.eraser_changed.emit(0)
                self.crop_changed.emit(None)
                self.image_loaded.emit(False)
                self.update()
                with self._load_cond:
                    self._load_req = (cur_load_gen, path, full_size, list(tile_boxes or []), saved_state)
                    self._load_cond.notify()
                return

            bgr = imread_unicode(path)
            if bgr is not None:
                h, w = bgr.shape[:2]
                eff_full = full_size or (w, h)
                max_dim = max(w, h)
                if max_dim > 2400:
                    s = 2400.0 / max_dim
                    bgr = cv2.resize(bgr, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
                self._finish_set_image(bgr, eff_full, list(tile_boxes or []), saved_state)
                return
            self.clear_image()
            self.image_load_failed.emit(path)
            return
        self.clear_image()

    def _on_async_preview_ready(self, gen, path, bgr, eff_full, tile_boxes, saved_state):
        if gen != self._load_gen:
            return
        self._loading_image = False
        if bgr is not None:
            self._finish_set_image(bgr, eff_full, tile_boxes, saved_state)
        else:
            self.clear_image()
            self.image_loaded.emit(False)
            self.image_load_failed.emit(path)

    def _finish_set_image(self, bgr, eff_full, tile_boxes, saved_state):
        self._base_full_size = eff_full
        self._base_bgr = bgr
        self._tile_boxes = [dict(tb) for tb in (tile_boxes or [])]
        self._orig_tile_boxes = [dict(tb) for tb in (tile_boxes or [])]
        self._tiles_dirty = False
        self._selected_tile_idx = -1
        self._hover_tile_idx = -1
        self._click_start_full = None
        self._poly_pts = []
        self._draw_start_full = None
        self._draw_curr_full = None
        self._edit_meas_action = None
        self._edit_annot_action = None
        self._edit_crop_action = None
        self._drag_scale_bar = None
        self._active_eraser_pts = None
        self._undo_stack = []

        if saved_state:
            self._rotation_deg = float(saved_state.get("rotation_deg", 0.0))
            self._brightness = int(saved_state.get("brightness", 0))
            self._contrast = float(saved_state.get("contrast", 1.0))
            self._sharpness = float(saved_state.get("sharpness", 0.0))
            self._auto_wb = bool(saved_state.get("auto_wb", False))
            self._clahe = float(saved_state.get("clahe", 0.0))
            self._measurements = []
            for i, m in enumerate(saved_state.get("measurements", []), 1):
                nm = normalize_measurement(m, i)
                nm["_uid"] = int(m.get("_uid", self._next_uid())) if isinstance(m, dict) else self._next_uid()
                self._measurements.append(nm)
            self._show_measurements = bool(saved_state.get("show_measurements", True))
            self._annotations = []
            for a in saved_state.get("annotations", []):
                na = normalize_annotation(a)
                na["_uid"] = int(a.get("_uid", self._next_uid()))
                self._annotations.append(na)
            self._show_annotations = bool(saved_state.get("show_annotations", True))
            self._eraser_strokes = [
                {
                    "_uid": int(st.get("_uid", self._next_uid())),
                    "mode": str(st.get("mode", "inpaint")),
                    "radius": float(st.get("radius", 30.0)),
                    "color": str(st.get("color", "#FFFFFF")),
                    "points": [tuple(pt) for pt in st.get("points", [])],
                }
                for st in saved_state.get("eraser_strokes", [])
            ]
            self._undo_stack = [tuple(x) for x in saved_state.get("undo_stack", [])]
            self._scale_bar_custom_pos = saved_state.get("scale_bar_custom_pos", None)
            self._crop_rect = saved_state.get("crop_rect", None)
        else:
            self._rotation_deg = 0.0
            self._brightness = 0
            self._contrast = 1.0
            self._sharpness = 0.0
            self._auto_wb = False
            self._clahe = 0.0
            self._measurements = []
            self._show_measurements = True
            self._annotations = []
            self._show_annotations = True
            self._eraser_strokes = []
            self._undo_stack = []
            self._scale_bar_custom_pos = None
            self._crop_rect = None

        self._selected_meas_idx = -1
        self._selected_annot_idx = -1
        self._compare_original = False
        self._pre_adj_bgr = None
        self._clean_pixmap = None
        self._rebuild_pixmap(reset_view=True, recompute_base=True)
        self._emit_history_flags()
        self.measurements_changed.emit(list(self._measurements))
        self.annotations_changed.emit(list(self._annotations))
        self.eraser_changed.emit(len(self._eraser_strokes))
        self.scale_bar_moved.emit(self._scale_bar_custom_pos)
        self.crop_changed.emit(self._crop_rect)
        self.image_loaded.emit(True)

    def export_state(self):
        return {
            "rotation_deg": self._rotation_deg,
            "brightness": self._brightness,
            "contrast": self._contrast,
            "sharpness": self._sharpness,
            "auto_wb": self._auto_wb,
            "clahe": self._clahe,
            "measurements": [dict(m) for m in self._measurements],
            "show_measurements": self._show_measurements,
            "annotations": [dict(a) for a in self._annotations],
            "show_annotations": self._show_annotations,
            "eraser_strokes": [
                {
                    "_uid": st.get("_uid", 0),
                    "mode": st["mode"],
                    "radius": st["radius"],
                    "color": st["color"],
                    "points": list(st["points"]),
                }
                for st in self._eraser_strokes
            ],
            "undo_stack": list(self._undo_stack),
            "scale_bar_custom_pos": self._scale_bar_custom_pos,
            "crop_rect": self._crop_rect,
        }

    def clear_image(self):
        self._invalidate_ai_jobs()
        self._load_gen += 1
        self._loading_image = False
        with self._load_cond:
            self._load_req = None
        self._hd_timer.stop()
        self._full_path = None
        self._hd_gen = self._hd_engine.set_source(None)
        self._hd_roi = None
        self._hd_pixmap = None
        self._hd_clean_pixmap = None
        self._history_undo.clear()
        self._history_redo.clear()
        self._adj_history_base = None
        self._opt_drag_active = False
        self._opt_history_base = None
        self._base_bgr = None
        self._rot_clean_bgr = None
        self._clean_pixmap = None
        self._pre_adj_bgr = None
        self._display_bgr = None
        self._pixmap = None
        self._base_full_size = None
        self._full_size = None
        self._wb_gains = None
        self._auto_wb = False
        self._clahe = 0.0
        self._phase_overlay_pixmap = None
        self._phase_result = {}
        self._tile_boxes = []
        self._selected_tile_idx = -1
        self._hover_tile_idx = -1
        self._measurements = []
        self._show_measurements = True
        self._selected_meas_idx = -1
        self._poly_pts = []
        self._annotations = []
        self._show_annotations = True
        self._selected_annot_idx = -1
        self._eraser_strokes = []
        self._undo_stack = []
        self._scale_bar_custom_pos = None
        self._crop_rect = None
        self._rotation_deg = 0.0
        self._dragging = False
        self._dragging_split = False
        self._hover_split = False
        self._dragging_minimap = False
        self._drag_scale_bar = None
        self._active_eraser_pts = None
        self._click_start_full = None
        self._draw_start_full = None
        self._draw_curr_full = None
        self._fit_mode = True
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._hover_img_pt = None
        self._hover_widget_pt = None
        self._emit_history_flags()
        self.histogram_changed.emit([0.0] * 64)
        self.phase_result_changed.emit({})
        self.zoom_changed.emit(1.0, True)
        self.measurements_changed.emit([])
        self.annotations_changed.emit([])
        self.eraser_changed.emit(0)
        self.crop_changed.emit(None)
        self.image_loaded.emit(False)
        self.update()

    def wb_gains(self):
        return self._wb_gains

    def set_adjustments(self, brightness, contrast, sharpness, auto_wb=None, clahe=None):
        nb, nc, ns = int(brightness), float(contrast), float(sharpness)
        nwb = self._auto_wb if auto_wb is None else bool(auto_wb)
        ncl = self._clahe if clahe is None else max(0.0, min(1.0, float(clahe)))
        if (
            nb == self._brightness
            and abs(nc - self._contrast) < 1e-4
            and abs(ns - self._sharpness) < 1e-4
            and nwb == self._auto_wb
            and abs(ncl - self._clahe) < 1e-4
        ):
            return
        if self._adj_history_base is None and self._base_bgr is not None:
            self._adj_history_base = self._capture_history_snapshot()
        self._brightness = nb
        self._contrast = nc
        self._sharpness = ns
        self._auto_wb = nwb
        self._clahe = ncl
        self._rebuild_pixmap(reset_view=False, recompute_base=False)
        self._mark_mutated()

    def commit_adjustment_history(self):
        """Record one clean undo step after user finishes dragging or resetting tone sliders."""
        if self._adj_history_base is not None:
            base = self._adj_history_base
            self._adj_history_base = None
            if (
                base["brightness"] != self._brightness
                or abs(base["contrast"] - self._contrast) > 1e-4
                or abs(base["sharpness"] - self._sharpness) > 1e-4
                or bool(base.get("auto_wb", False)) != self._auto_wb
                or abs(float(base.get("clahe", 0.0)) - self._clahe) > 1e-4
            ):
                self._push_undo_snapshot(base)
                self._mark_mutated()

    def set_phase_analysis(self, enabled, mode="dark", threshold=None):
        self._phase_enabled = bool(enabled)
        self._phase_mode = str(mode or "dark")
        self._phase_threshold = None if threshold is None else int(threshold)
        self._recompute_phase_overlay()
        self.update()

    def run_otsu_phase(self):
        self._phase_threshold = None
        self._recompute_phase_overlay()
        self.update()
        return self._phase_result.get("threshold")

    def _recompute_phase_overlay(self):
        if not self._phase_enabled or self._display_bgr is None or self._full_size is None:
            self._phase_overlay_pixmap = None
            self._phase_result = {}
            self.phase_result_changed.emit({})
            return
        ph, pw = self._display_bgr.shape[:2]
        fw, fh = float(self._full_size[0]), float(self._full_size[1])
        sx = pw / max(1.0, fw)
        sy = ph / max(1.0, fh)
        roi_px = None
        if self._crop_rect is not None:
            roi_px = (
                self._crop_rect[0] * sx, self._crop_rect[1] * sy,
                self._crop_rect[2] * sx, self._crop_rect[3] * sy,
            )
        full_scale = max(1.0, fw / max(1.0, float(pw)))
        res = analyze_phase_fraction(
            self._display_bgr,
            threshold=self._phase_threshold,
            mode=self._phase_mode,
            roi_px=roi_px,
            um_per_px=self._um_per_px,
            full_scale=full_scale,
            min_blob_px=3,
        )
        self._phase_threshold = res["threshold"]
        self._phase_result = {k: v for k, v in res.items() if k != "mask_u8"}
        mask = res["mask_u8"]
        rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
        hit = mask > 0
        if self._phase_mode == "bright":
            rgba[hit] = (0, 210, 95, 118)
        else:
            rgba[hit] = (232, 62, 56, 122)
        qimg = QImage(rgba.data, pw, ph, pw * 4, QImage.Format_RGBA8888).copy()
        self._phase_overlay_pixmap = QPixmap.fromImage(qimg)
        self.phase_result_changed.emit(dict(self._phase_result))

    def set_compare_original(self, active):
        if self._compare_original != bool(active):
            self._compare_original = bool(active)
            self._rebuild_pixmap(reset_view=False, recompute_base=False)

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
        self._invalidate_ai_jobs()
        self._push_undo_snapshot()

        # Transform existing measurements, annotations & eraser strokes cleanly into true target bounds (0.0px drift!)
        if self._full_size is not None and self._base_full_size is not None:
            old_w, old_h = self._full_size
            dst_size = get_rotated_bounds(self._base_full_size[0], self._base_full_size[1], new_angle)
            if self._measurements:
                rotated_meas = []
                for m in self._measurements:
                    nx1, ny1 = transform_point_on_rotate(m["x1"], m["y1"], old_w, old_h, delta, dst_size=dst_size)
                    nx2, ny2 = transform_point_on_rotate(m["x2"], m["y2"], old_w, old_h, delta, dst_size=dst_size)
                    nm = dict(m)
                    nm["x1"], nm["y1"], nm["x2"], nm["y2"] = nx1, ny1, nx2, ny2
                    if nm.get("points"):
                        nm["points"] = [
                            transform_point_on_rotate(px, py, old_w, old_h, delta, dst_size=dst_size)
                            for (px, py) in nm["points"]
                        ]
                    rotated_meas.append(nm)
                self._measurements = rotated_meas
            if self._annotations:
                rotated_annots = []
                for a in self._annotations:
                    nx, ny = transform_point_on_rotate(a["x"], a["y"], old_w, old_h, delta, dst_size=dst_size)
                    ntx, nty = transform_point_on_rotate(a["tx"], a["ty"], old_w, old_h, delta, dst_size=dst_size)
                    na = dict(a)
                    na["x"], na["y"], na["tx"], na["ty"] = nx, ny, ntx, nty
                    rotated_annots.append(na)
                self._annotations = rotated_annots
            if self._eraser_strokes:
                rotated_strokes = []
                for st in self._eraser_strokes:
                    npts = [
                        transform_point_on_rotate(px, py, old_w, old_h, delta, dst_size=dst_size)
                        for (px, py) in st["points"]
                    ]
                    rotated_strokes.append({
                        "_uid": st.get("_uid", self._next_uid()),
                        "mode": st["mode"],
                        "radius": st["radius"],
                        "color": st["color"],
                        "points": npts,
                    })
                self._eraser_strokes = rotated_strokes

        self._rotation_deg = new_angle
        self._crop_rect = None
        self._click_start_full = None
        self._poly_pts = []
        self._draw_start_full = None
        self._draw_curr_full = None
        self._rebuild_pixmap(reset_view=True, recompute_base=True)
        self.measurements_changed.emit(list(self._measurements))
        self.annotations_changed.emit(list(self._annotations))
        self.crop_changed.emit(None)
        self._mark_mutated()

    def rotation_deg(self):
        return self._rotation_deg

    def set_show_tiles(self, show):
        self._show_tiles = bool(show)
        if not show:
            self._selected_tile_idx = -1
            self._hover_tile_idx = -1
        self.update()

    def nudge_selected_tile(self, dx, dy):
        """Nudge currently selected seam tile in full-res pixels (arrow keys in seam mode)."""
        if not self._show_tiles or not (0 <= self._selected_tile_idx < len(self._tile_boxes)):
            return False
        tb = self._tile_boxes[self._selected_tile_idx]
        tb["x"] = float(tb["x"]) + float(dx)
        tb["y"] = float(tb["y"]) + float(dy)
        self._tiles_dirty = True
        self.update()
        return True

    def reset_tile_nudges(self):
        if self._orig_tile_boxes:
            self._tile_boxes = [dict(tb) for tb in self._orig_tile_boxes]
            self._tiles_dirty = False
            self.update()

    def set_scale_bar(self, show, um_per_px, bar_um=0, position="br", style="card", color=None, reset_custom_pos=False, preserve_custom_pos=False):
        self._show_scale_bar = bool(show)
        self._um_per_px = float(um_per_px)
        self._scale_bar_um = int(bar_um)
        old_pos = self._scale_bar_pos
        self._scale_bar_pos = str(position or "br")
        self._scale_bar_style = str(style or "card")
        if color is not None:
            self._scale_bar_color = str(color)
        if reset_custom_pos or (not preserve_custom_pos and old_pos != self._scale_bar_pos):
            self._scale_bar_custom_pos = None
            self.scale_bar_moved.emit(None)
        if self._phase_enabled:
            self._recompute_phase_overlay()
        self.update()

    def scale_bar_custom_pos(self):
        return self._scale_bar_custom_pos

    def reset_scale_bar_pos(self):
        if self._scale_bar_custom_pos is not None:
            self._push_undo_snapshot()
            self._scale_bar_custom_pos = None
            self.scale_bar_moved.emit(None)
            self._mark_mutated()
            self.update()

    # ---- First-available numbering helpers (reuses deleted L1 / 1 / A automatically) ----
    def _next_meas_label(self, kind=None):
        k = kind or self._meas_kind
        prefix = {"angle": "∠", "circle": "C", "polygon": "S"}.get(k, "L")
        used = set()
        for m in self._measurements:
            lbl = str(m.get("label", "")).strip()
            if lbl.startswith(prefix) and lbl[len(prefix):].isdigit():
                used.add(int(lbl[len(prefix):]))
        n = 1
        while n in used:
            n += 1
        return f"{prefix}{n}"

    def set_measurement_kind(self, kind):
        nk = str(kind or "line")
        if nk not in ("line", "angle", "circle", "polygon"):
            nk = "line"
        if nk != self._meas_kind:
            self._meas_kind = nk
            self._click_start_full = None
            self._poly_pts = []
            self._draw_start_full = None
            self._draw_curr_full = None
            self.update()

    def _next_annot_number(self):
        used = set()
        for a in self._annotations:
            if a.get("kind") == "number":
                t = str(a.get("text", "")).strip()
                if t.isdigit():
                    used.add(int(t))
        n = 1
        while n in used:
            n += 1
        return str(n)

    def _next_annot_letter(self):
        used = set()
        for a in self._annotations:
            if a.get("kind") == "letter":
                t = str(a.get("text", "")).strip().upper()
                if t:
                    used.add(t)
        n = 1
        while _index_to_letters(n) in used:
            n += 1
        return _index_to_letters(n)

    # ---- Measurements Style & Per-Item Controls ----
    def begin_option_drag(self):
        """Start batching measurement/annotation slider drags into a single undo snapshot."""
        self._opt_drag_active = True
        self._opt_history_base = None

    def commit_option_history(self):
        """Commit one clean undo step when a measurement/annotation slider drag finishes."""
        self._opt_drag_active = False
        if self._opt_history_base is not None:
            base = self._opt_history_base
            self._opt_history_base = None
            if (
                base.get("measurements") != self._measurements
                or base.get("annotations") != self._annotations
            ):
                self._push_undo_snapshot(base)
                self._mark_mutated()

    def set_measurement_options(self, color=None, style=None, width=None, show_name=None, apply_to_selected=True):
        if color is not None:
            self._meas_color = str(color)
        if style is not None:
            self._meas_style = str(style)
        if width is not None:
            self._meas_width = max(0.5, min(3.0, float(width)))
        if show_name is not None:
            self._meas_show_name = bool(show_name)
        if apply_to_selected and 0 <= self._selected_meas_idx < len(self._measurements):
            m = self._measurements[self._selected_meas_idx]
            changed = (
                (color is not None and m.get("color") != self._meas_color)
                or (style is not None and m.get("style") != self._meas_style)
                or (width is not None and abs(float(m.get("width", 1.0)) - self._meas_width) > 1e-4)
                or (show_name is not None and bool(m.get("show_name", True)) != self._meas_show_name)
            )
            if changed:
                if self._opt_drag_active:
                    if self._opt_history_base is None:
                        self._opt_history_base = self._capture_history_snapshot()
                else:
                    self._push_undo_snapshot()
                if color is not None:
                    m["color"] = self._meas_color
                if style is not None:
                    m["style"] = self._meas_style
                if width is not None:
                    m["width"] = self._meas_width
                if show_name is not None:
                    m["show_name"] = self._meas_show_name
                self.measurements_changed.emit(list(self._measurements))
                self._mark_mutated()
        self.update()

    def toggle_measurement_visible(self, idx):
        if 0 <= idx < len(self._measurements):
            self._push_undo_snapshot()
            self._measurements[idx]["visible"] = not self._measurements[idx].get("visible", True)
            self.measurements_changed.emit(list(self._measurements))
            self._mark_mutated()
            self.update()

    def toggle_measurement_name(self, idx):
        if 0 <= idx < len(self._measurements):
            self._push_undo_snapshot()
            self._measurements[idx]["show_name"] = not self._measurements[idx].get("show_name", True)
            self.measurements_changed.emit(list(self._measurements))
            self._mark_mutated()
            self.update()

    # ---- Annotations API ----
    def set_annotation_options(
        self, kind=None, color=None, font_scale=None, bg=None,
        arrow_style=None, line_width=None, scale_x=None, scale_y=None,
        font_weight=None, apply_to_selected=True
    ):
        if kind is not None:
            self._annot_kind = str(kind)
        if color is not None:
            self._annot_color = str(color)
        if font_scale is not None:
            self._annot_font_scale = max(0.4, min(4.0, float(font_scale)))
        if font_weight is not None:
            fw = str(font_weight).lower()
            if fw in ("light", "normal", "bold"):
                self._annot_font_weight = fw
        if scale_x is not None:
            self._annot_scale_x = max(0.3, min(4.0, float(scale_x)))
        if scale_y is not None:
            self._annot_scale_y = max(0.3, min(4.0, float(scale_y)))
        if bg is not None:
            self._annot_bg = bool(bg)
        if arrow_style is not None:
            self._annot_arrow_style = str(arrow_style)
        if line_width is not None:
            self._annot_line_width = max(0.5, min(3.0, float(line_width)))
        if apply_to_selected and 0 <= self._selected_annot_idx < len(self._annotations):
            a = self._annotations[self._selected_annot_idx]
            changed = (
                (color is not None and a.get("color") != self._annot_color)
                or (font_scale is not None and abs(float(a.get("font_scale", 1.0)) - self._annot_font_scale) > 1e-4)
                or (font_weight is not None and str(a.get("font_weight", "normal")) != self._annot_font_weight)
                or (scale_x is not None and abs(float(a.get("scale_x", 1.0)) - self._annot_scale_x) > 1e-4)
                or (scale_y is not None and abs(float(a.get("scale_y", 1.0)) - self._annot_scale_y) > 1e-4)
                or (bg is not None and bool(a.get("bg", True)) != self._annot_bg)
                or (arrow_style is not None and a["kind"] == "arrow" and a.get("arrow_style") != self._annot_arrow_style)
                or (line_width is not None and a["kind"] == "arrow" and abs(float(a.get("line_width", 1.0)) - self._annot_line_width) > 1e-4)
            )
            if changed:
                if self._opt_drag_active:
                    if self._opt_history_base is None:
                        self._opt_history_base = self._capture_history_snapshot()
                else:
                    self._push_undo_snapshot()
                if color is not None:
                    a["color"] = self._annot_color
                if font_scale is not None:
                    a["font_scale"] = self._annot_font_scale
                if font_weight is not None:
                    a["font_weight"] = self._annot_font_weight
                if scale_x is not None:
                    a["scale_x"] = self._annot_scale_x
                if scale_y is not None:
                    a["scale_y"] = self._annot_scale_y
                if bg is not None:
                    a["bg"] = self._annot_bg
                if arrow_style is not None and a["kind"] == "arrow":
                    a["arrow_style"] = self._annot_arrow_style
                if line_width is not None and a["kind"] == "arrow":
                    a["line_width"] = self._annot_line_width
                self.annotations_changed.emit(list(self._annotations))
                self._mark_mutated()
        self.update()

    def toggle_annotation_visible(self, idx):
        if 0 <= idx < len(self._annotations):
            self._push_undo_snapshot()
            self._annotations[idx]["visible"] = not self._annotations[idx].get("visible", True)
            self.annotations_changed.emit(list(self._annotations))
            self._mark_mutated()
            self.update()

    def set_show_annotations(self, show):
        nv = bool(show)
        if nv == self._show_annotations:
            return
        self._show_annotations = nv
        self._mark_mutated()
        self.update()

    def show_annotations(self):
        return self._show_annotations

    def annotations(self):
        return [dict(a) for a in self._annotations]

    def selected_annotation(self):
        return self._selected_annot_idx

    def select_annotation(self, idx):
        self._selected_annot_idx = idx if (0 <= idx < len(self._annotations)) else -1
        self.update()

    def delete_annotation(self, idx):
        if 0 <= idx < len(self._annotations):
            self._push_undo_snapshot()
            uid = self._annotations[idx].get("_uid")
            self._annotations.pop(idx)
            if uid is not None:
                self._undo_stack = [x for x in self._undo_stack if x != ("annot", uid)]
            if self._selected_annot_idx == idx:
                self._selected_annot_idx = -1
            elif self._selected_annot_idx > idx:
                self._selected_annot_idx -= 1
            self.annotations_changed.emit(list(self._annotations))
            self._mark_mutated()
            self.update()

    def edit_annotation_text(self, idx, new_text):
        if 0 <= idx < len(self._annotations):
            nt = str(new_text).strip()
            if nt == self._annotations[idx].get("text", ""):
                return
            self._push_undo_snapshot()
            self._annotations[idx]["text"] = nt
            self.annotations_changed.emit(list(self._annotations))
            self._mark_mutated()
            self.update()

    def clear_annotations(self):
        if not self._annotations:
            return
        self._push_undo_snapshot()
        self._annotations = []
        self._selected_annot_idx = -1
        self._undo_stack = [x for x in self._undo_stack if x[0] != "annot"]
        self.annotations_changed.emit([])
        self._mark_mutated()
        self.update()

    # ---- Eraser API ----
    def set_eraser_options(self, submode=None, size_level=None, color=None):
        if submode is not None:
            self._eraser_submode = str(submode)
        if size_level is not None:
            self._eraser_size_level = max(4, min(140, int(size_level)))
        if color is not None:
            self._eraser_color = str(color)
        self.update()

    def _current_eraser_radius_full(self):
        if not self._full_size:
            return 30.0
        short_edge = float(min(self._full_size[0], self._full_size[1]))
        return max(3.0, short_edge * (self._eraser_size_level / 1000.0))

    def eraser_strokes(self):
        return [
            {"mode": st["mode"], "radius": st["radius"], "color": st["color"], "points": list(st["points"])}
            for st in self._eraser_strokes
        ]

    def undo_last_eraser(self):
        if self._eraser_strokes:
            self._push_undo_snapshot()
            st = self._eraser_strokes.pop()
            uid = st.get("_uid")
            if uid is not None:
                self._undo_stack = [x for x in self._undo_stack if x != ("eraser", uid)]
            self._rebuild_pixmap(reset_view=False, recompute_base=True)
            self.eraser_changed.emit(len(self._eraser_strokes))
            self._mark_mutated()
            return True
        return False

    def clear_eraser_strokes(self):
        if self._eraser_strokes:
            self._push_undo_snapshot()
            self._eraser_strokes = []
            self._undo_stack = [x for x in self._undo_stack if x[0] != "eraser"]
            self._rebuild_pixmap(reset_view=False, recompute_base=True)
            self.eraser_changed.emit(0)
            self._mark_mutated()

    def undo_last_action(self):
        """Delegate Ctrl+Z to the full snapshot undo stack (covers all edit types)."""
        return self.undo()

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
            self._push_undo_snapshot()
            fw, fh = float(self._full_size[0]), float(self._full_size[1])
            sx, sy = fw / max(1.0, float(pw)), fh / max(1.0, float(ph))
            self._crop_rect = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
            self.crop_changed.emit(self._crop_rect)
            if self._phase_enabled:
                self._recompute_phase_overlay()
            self._mark_mutated()
            self.update()

    def set_show_measurements(self, show):
        nv = bool(show)
        if nv == self._show_measurements:
            return
        self._show_measurements = nv
        if not self._show_measurements:
            self._click_start_full = None
            self._draw_start_full = None
            self._draw_curr_full = None
            self._edit_meas_action = None
        self._mark_mutated()
        self.update()

    def show_measurements(self):
        return self._show_measurements

    def clear_measurements(self):
        if not self._measurements:
            return
        self._push_undo_snapshot()
        self._measurements = []
        self._selected_meas_idx = -1
        self._click_start_full = None
        self._undo_stack = [x for x in self._undo_stack if x[0] != "measure"]
        self.measurements_changed.emit([])
        self._mark_mutated()
        self.update()

    def delete_measurement(self, idx):
        if 0 <= idx < len(self._measurements):
            self._push_undo_snapshot()
            uid = self._measurements[idx].get("_uid")
            self._measurements.pop(idx)
            if uid is not None:
                self._undo_stack = [x for x in self._undo_stack if x != ("measure", uid)]
            if self._selected_meas_idx == idx:
                self._selected_meas_idx = -1
            elif self._selected_meas_idx > idx:
                self._selected_meas_idx -= 1
            self.measurements_changed.emit(list(self._measurements))
            self._mark_mutated()
            self.update()

    def rename_measurement(self, idx, new_label):
        if 0 <= idx < len(self._measurements) and new_label.strip():
            nl = new_label.strip()
            if nl == self._measurements[idx].get("label"):
                return
            self._push_undo_snapshot()
            self._measurements[idx]["label"] = nl
            self.measurements_changed.emit(list(self._measurements))
            self._mark_mutated()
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
        if self._crop_rect is None:
            return
        self._push_undo_snapshot()
        self._crop_rect = None
        self.crop_changed.emit(None)
        if self._phase_enabled:
            self._recompute_phase_overlay()
        self._mark_mutated()
        self.update()

    def crop_rect(self):
        return self._crop_rect

    def _rebuild_pixmap(self, reset_view=False, recompute_base=True):
        if self._base_bgr is None:
            return
        if recompute_base or self._pre_adj_bgr is None:
            self._invalidate_ai_jobs()
            rot_img = self._base_bgr
            if abs(self._rotation_deg) > 1e-3:
                rot_img = rotate_image_bound(rot_img, self._rotation_deg)
                self._full_size = get_rotated_bounds(
                    self._base_full_size[0], self._base_full_size[1], self._rotation_deg
                )
            else:
                self._full_size = self._base_full_size
            self._rot_clean_bgr = rot_img
            self._wb_gains = compute_wb_gains(rot_img)
            if self._split_compare:
                self._ensure_clean_pixmap()
            else:
                self._clean_pixmap = None

            if self._eraser_strokes:
                has_lama = any(str(st.get("mode", "")) == "lama" for st in self._eraser_strokes)
                if has_lama:
                    # Non-blocking rebuild: show clean rotated image immediately, run full stroke stack in background
                    self._pre_adj_bgr = rot_img
                    self._pending_ai_strokes = list(self._eraser_strokes)
                    self._kick_next_ai_stroke()
                else:
                    self._pre_adj_bgr = apply_eraser_strokes_on_bgr(rot_img, self._eraser_strokes, full_size=self._full_size)
            else:
                self._pre_adj_bgr = rot_img

        if self._compare_original:
            img = self._rot_clean_bgr
        else:
            if self._auto_wb and self._wb_gains is None and self._rot_clean_bgr is not None:
                self._wb_gains = compute_wb_gains(self._rot_clean_bgr)
            img = apply_image_adjustments(
                self._pre_adj_bgr,
                brightness=self._brightness,
                contrast=self._contrast,
                sharpness=self._sharpness,
                auto_wb=self._auto_wb,
                wb_gains=self._wb_gains,
                clahe_strength=self._clahe,
            )
        self._display_bgr = img
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        if reset_view:
            self._fit_mode = True
            self._pan = QPointF(0.0, 0.0)
            self._recompute_fit_zoom()
        self.histogram_changed.emit(compute_luma_histogram(img))
        if self._phase_enabled:
            self._recompute_phase_overlay()
        self._clear_hd_patch()
        self._schedule_hd_viewport(clear_old=False)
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
        self._schedule_hd_viewport(clear_old=True)
        self.update()

    def zoom_100(self):
        if self._pixmap is None:
            return
        self._fit_mode = False
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.zoom_changed.emit(self._zoom, False)
        self._schedule_hd_viewport()
        self.update()

    def zoom_by(self, factor, anchor=None):
        if self._pixmap is None:
            return
        old_zoom = self._zoom
        new_zoom = max(0.08, min(16.0, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-5:
            return
        self._fit_mode = False
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        if anchor is not None:
            rel = anchor - center - self._pan
            self._pan -= rel * (new_zoom / old_zoom - 1.0)
        self._zoom = new_zoom
        self.zoom_changed.emit(self._zoom, False)
        self._schedule_hd_viewport()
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
        """Return (idx, handle_kind) or None. Supports line | angle | circle | polygon."""
        if not self._show_measurements or not self._measurements:
            return None
        px, py = pt.x(), pt.y()
        # Vertices / control points first (higher priority)
        for i in range(len(self._measurements) - 1, -1, -1):
            m = self._measurements[i]
            if not m.get("visible", True):
                continue
            kind = str(m.get("kind", "line"))
            if kind in ("angle", "polygon"):
                for vi, (vx, vy) in enumerate(m.get("points") or []):
                    wp = self._full_to_widget(vx, vy)
                    if math.hypot(px - wp.x(), py - wp.y()) <= 10.0:
                        return (i, f"pt_{vi}")
            else:
                wp1 = self._full_to_widget(m["x1"], m["y1"])
                wp2 = self._full_to_widget(m["x2"], m["y2"])
                if math.hypot(px - wp1.x(), py - wp1.y()) <= 10.0:
                    return (i, "p1")
                if math.hypot(px - wp2.x(), py - wp2.y()) <= 10.0:
                    return (i, "p2")
        # Edges / bodies second
        for i in range(len(self._measurements) - 1, -1, -1):
            m = self._measurements[i]
            if not m.get("visible", True):
                continue
            kind = str(m.get("kind", "line"))
            if kind == "circle":
                wc = self._full_to_widget(m["x1"], m["y1"])
                we = self._full_to_widget(m["x2"], m["y2"])
                rw = math.hypot(we.x() - wc.x(), we.y() - wc.y())
                dist_c = math.hypot(px - wc.x(), py - wc.y())
                if abs(dist_c - rw) <= 8.0:
                    return (i, "p2")
                if dist_c < rw:
                    return (i, "move")
            elif kind == "angle":
                pts = m.get("points") or []
                if len(pts) >= 3:
                    w1 = self._full_to_widget(*pts[0])
                    wv = self._full_to_widget(*pts[1])
                    w3 = self._full_to_widget(*pts[2])
                    if (
                        _dist_point_to_seg(px, py, wv.x(), wv.y(), w1.x(), w1.y()) <= 7.0
                        or _dist_point_to_seg(px, py, wv.x(), wv.y(), w3.x(), w3.y()) <= 7.0
                    ):
                        return (i, "move")
            elif kind == "polygon":
                pts = m.get("points") or []
                if len(pts) >= 3:
                    wpts = [self._full_to_widget(vx, vy) for (vx, vy) in pts]
                    for k in range(len(wpts)):
                        a, b = wpts[k], wpts[(k + 1) % len(wpts)]
                        if _dist_point_to_seg(px, py, a.x(), a.y(), b.x(), b.y()) <= 7.0:
                            return (i, "move")
                    if QPolygonF(wpts).containsPoint(pt, Qt.OddEvenFill):
                        return (i, "move")
            else:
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

    def _hit_test_scale_bar(self, pt):
        if self._show_scale_bar and self._um_per_px > 0 and not self._scale_bar_widget_rect.isEmpty():
            return self._scale_bar_widget_rect.adjusted(-4, -4, 4, 4).contains(pt)
        return False

    def _hit_test_split_bar(self, pt):
        if not self._split_compare or self._compare_original or self._pixmap is None:
            return False
        rect = self._image_draw_rect()
        split_x = rect.left() + rect.width() * self._split_ratio
        if rect.top() - 10 <= pt.y() <= rect.bottom() + 10:
            if abs(pt.x() - split_x) <= 10.0:
                return True
            cy = rect.center().y()
            if math.hypot(pt.x() - split_x, pt.y() - cy) <= 15.0:
                return True
        return False

    def _annot_handles_widget(self, idx):
        """Return 8 resize handles dict around cached annotation widget rect."""
        box = self._annot_widget_rects.get(idx)
        if box is None or box.isEmpty():
            return {}
        mx, my = box.center().x(), box.center().y()
        return {
            "nw": QPointF(box.left(), box.top()), "n": QPointF(mx, box.top()), "ne": QPointF(box.right(), box.top()),
            "e": QPointF(box.right(), my), "se": QPointF(box.right(), box.bottom()), "s": QPointF(mx, box.bottom()),
            "sw": QPointF(box.left(), box.bottom()), "w": QPointF(box.left(), my),
        }

    def _hit_test_annotation(self, pt):
        """Return (idx, 'resize_<h>'|'tip'|'tail'|'move') or None."""
        if not self._show_annotations or not self._annotations:
            return None
        px, py = pt.x(), pt.y()
        # First check 8 resize handles of currently selected annotation
        if 0 <= self._selected_annot_idx < len(self._annotations):
            sel_a = self._annotations[self._selected_annot_idx]
            if sel_a.get("visible", True):
                for hname, hp in self._annot_handles_widget(self._selected_annot_idx).items():
                    if abs(px - hp.x()) <= 7.0 and abs(py - hp.y()) <= 7.0:
                        return (self._selected_annot_idx, f"resize_{hname}")

        for i in range(len(self._annotations) - 1, -1, -1):
            a = self._annotations[i]
            if not a.get("visible", True):
                continue
            if a["kind"] == "arrow":
                wtip = self._full_to_widget(a["x"], a["y"])
                wtail = self._full_to_widget(a["tx"], a["ty"])
                if math.hypot(px - wtip.x(), py - wtip.y()) <= 11.0:
                    return (i, "tip")
                box = self._annot_widget_rects.get(i)
                if box is not None and not box.isEmpty() and box.adjusted(-4, -4, 4, 4).contains(pt):
                    return (i, "move")
                if math.hypot(px - wtail.x(), py - wtail.y()) <= 11.0:
                    return (i, "tail")
                if _dist_point_to_seg(px, py, wtail.x(), wtail.y(), wtip.x(), wtip.y()) <= 8.0:
                    return (i, "move")
            else:
                box = self._annot_widget_rects.get(i)
                if box is not None and not box.isEmpty():
                    if box.adjusted(-4, -4, 4, 4).contains(pt):
                        return (i, "move")
                else:
                    wp = self._full_to_widget(a["x"], a["y"])
                    hit_r = max(16.0, 14.0 * a.get("font_scale", 1.0))
                    if math.hypot(px - wp.x(), py - wp.y()) <= hit_r:
                        return (i, "move")
        return None

    def _pick_color_at_full(self, fx, fy):
        """Sample pre-adjustment BGR image at full-res (fx, fy) so solid strokes avoid double adjustments."""
        if self._compare_original:
            src = self._rot_clean_bgr if self._rot_clean_bgr is not None else self._base_bgr
        else:
            src = self._pre_adj_bgr if self._pre_adj_bgr is not None else (
                self._rot_clean_bgr if self._rot_clean_bgr is not None else self._base_bgr
            )
        if src is None or self._full_size is None:
            return "#FFFFFF"
        ph, pw = src.shape[:2]
        fw, fh = self._full_size
        ix = max(0, min(pw - 1, int(round(fx / max(1.0, float(fw)) * (pw - 1)))))
        iy = max(0, min(ph - 1, int(round(fy / max(1.0, float(fh)) * (ph - 1)))))
        b, g, r = [int(v) for v in src[iy, ix]]
        return f"#{r:02X}{g:02X}{b:02X}"

    def _pan_to_minimap_point(self, pt):
        """Center viewport at normalized point clicked inside the minimap navigator."""
        mr = self._minimap_rect
        if mr.isEmpty() or self._pixmap is None:
            return
        u = max(0.0, min(1.0, (pt.x() - mr.left()) / max(1.0, mr.width())))
        v = max(0.0, min(1.0, (pt.y() - mr.top()) / max(1.0, mr.height())))
        pw = self._pixmap.width() * self._zoom
        ph = self._pixmap.height() * self._zoom
        self._fit_mode = False
        self._pan = QPointF((0.5 - u) * pw, (0.5 - v) * ph)
        self.zoom_changed.emit(self._zoom, False)
        self._schedule_hd_viewport()
        self.update()

    # ---- Qt Events ----
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit_mode and self._pixmap is not None:
            self._recompute_fit_zoom()
        elif self._pixmap is not None:
            self._schedule_hd_viewport()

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
            if em == "measure" and self._meas_kind == "polygon" and len(self._poly_pts) >= 3:
                self._commit_new_polygon(list(self._poly_pts))
                self._poly_pts = []
                self._draw_curr_full = None
                self.update()
                return
            if self.cancel_active_draw():
                return
            self._show_canvas_context_menu(event.pos(), event.globalPos())
            return

        # Left-click inside minimap navigator jumps/drags viewport directly
        if event.button() == Qt.LeftButton and not self._minimap_rect.isEmpty() and self._minimap_rect.contains(pt):
            self._dragging_minimap = True
            self.setCursor(Qt.ClosedHandCursor)
            self._pan_to_minimap_point(pt)
            return

        # Left-click drag on split-screen comparison bar (highest priority in any mode)
        if event.button() == Qt.LeftButton and self._hit_test_split_bar(pt):
            self._dragging_split = True
            self.setCursor(Qt.SplitHCursor)
            self.update()
            return

        # Left-click drag on scale bar (works in pan / measure / annotate when not busy drawing)
        if (
            event.button() == Qt.LeftButton
            and em in ("pan", "measure", "annotate")
            and self._click_start_full is None
            and self._hit_test_scale_bar(pt)
        ):
            self._drag_undo_snap = self._capture_history_snapshot()
            self._drag_scale_bar = (pt.x() - self._scale_bar_widget_rect.left(), pt.y() - self._scale_bar_widget_rect.top())
            self.setCursor(Qt.SizeAllCursor)
            self.update()
            return

        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and em == "pan"):
            self._dragging = True
            self._drag_start_pos = event.pos()
            self._drag_last = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() != Qt.LeftButton:
            return

        if em == "eyedropper":
            if self._image_draw_rect().contains(pt):
                fx, fy = self._widget_to_full(pt)
                picked = self._pick_color_at_full(fx, fy)
                self._eraser_color = picked
                self._eraser_submode = "color"
                self.eyedropper_picked.emit(picked)
                self.set_mode("eraser")
            return

        if em == "eraser":
            if self._image_draw_rect().contains(pt):
                fp = self._widget_to_full(pt)
                self._active_eraser_pts = [fp]
                self.update()
            return

        if em == "annotate":
            if not self._show_annotations:
                return
            hit_a = self._hit_test_annotation(pt)
            if hit_a is not None:
                idx, kind = hit_a
                self._selected_annot_idx = idx
                self.annotation_selected.emit(idx)
                self._drag_undo_snap = self._capture_history_snapshot()
                orig_box = QRectF(self._annot_widget_rects.get(idx, QRectF()))
                self._edit_annot_action = (idx, kind, dict(self._annotations[idx]), self._widget_to_full(pt), orig_box)
                self.update()
                return
            if self._image_draw_rect().contains(pt):
                fp = self._widget_to_full(pt)
                if self._annot_kind == "arrow":
                    self._drag_start_pos = event.pos()
                    self._draw_start_full = fp
                    self._draw_curr_full = fp
                    self.update()
                elif self._annot_kind == "number":
                    self._commit_new_annotation({
                        "kind": "number", "x": fp[0], "y": fp[1], "tx": fp[0], "ty": fp[1],
                        "text": self._next_annot_number(),
                        "color": self._annot_color, "font_scale": self._annot_font_scale,
                        "font_weight": self._annot_font_weight,
                        "scale_x": self._annot_scale_x, "scale_y": self._annot_scale_y, "bg": self._annot_bg,
                        "arrow_style": self._annot_arrow_style, "line_width": self._annot_line_width, "visible": True,
                    })
                elif self._annot_kind == "letter":
                    self._commit_new_annotation({
                        "kind": "letter", "x": fp[0], "y": fp[1], "tx": fp[0], "ty": fp[1],
                        "text": self._next_annot_letter(),
                        "color": self._annot_color, "font_scale": self._annot_font_scale,
                        "font_weight": self._annot_font_weight,
                        "scale_x": self._annot_scale_x, "scale_y": self._annot_scale_y, "bg": self._annot_bg,
                        "arrow_style": self._annot_arrow_style, "line_width": self._annot_line_width, "visible": True,
                    })
                else:
                    txt, ok = QInputDialog.getText(self, tr("cv.dlg_add_text_title"), tr("cv.dlg_text_prompt"))
                    if ok and txt.strip():
                        self._commit_new_annotation({
                            "kind": "text", "x": fp[0], "y": fp[1], "tx": fp[0], "ty": fp[1],
                            "text": txt.strip(),
                            "color": self._annot_color, "font_scale": self._annot_font_scale,
                            "font_weight": self._annot_font_weight,
                            "scale_x": self._annot_scale_x, "scale_y": self._annot_scale_y, "bg": self._annot_bg,
                            "arrow_style": self._annot_arrow_style, "line_width": self._annot_line_width, "visible": True,
                        })
            else:
                if self._selected_annot_idx != -1:
                    self._selected_annot_idx = -1
                    self.annotation_selected.emit(-1)
                    self.update()
            return

        if em == "measure":
            if not self._show_measurements:
                return
            # 0. Multi-point angle / polygon placement in progress
            if self._meas_kind == "angle":
                if self._poly_pts:
                    fp = self._widget_to_full(pt)
                    self._poly_pts.append(fp)
                    if len(self._poly_pts) >= 3:
                        self._commit_new_angle(self._poly_pts[:3])
                        self._poly_pts = []
                        self._draw_curr_full = None
                    self.update()
                    return
                hit = self._hit_test_measurement(pt)
                if hit is not None:
                    idx, kind = hit
                    self._selected_meas_idx = idx
                    self.measurement_selected.emit(idx)
                    self._drag_undo_snap = self._capture_history_snapshot()
                    self._edit_meas_action = (idx, kind, copy.deepcopy(self._measurements[idx]), self._widget_to_full(pt))
                    self.update()
                    return
                if self._image_draw_rect().contains(pt):
                    fp = self._widget_to_full(pt)
                    self._poly_pts = [fp]
                    self._draw_curr_full = fp
                    self.update()
                return

            if self._meas_kind == "polygon":
                if self._poly_pts:
                    fp = self._widget_to_full(pt)
                    # Close polygon if clicking near first vertex with >= 3 points
                    if len(self._poly_pts) >= 3:
                        w0 = self._full_to_widget(*self._poly_pts[0])
                        if math.hypot(pt.x() - w0.x(), pt.y() - w0.y()) <= 11.0:
                            self._commit_new_polygon(list(self._poly_pts))
                            self._poly_pts = []
                            self._draw_curr_full = None
                            self.update()
                            return
                    self._poly_pts.append(fp)
                    self._draw_curr_full = fp
                    self.update()
                    return
                hit = self._hit_test_measurement(pt)
                if hit is not None:
                    idx, kind = hit
                    self._selected_meas_idx = idx
                    self.measurement_selected.emit(idx)
                    self._drag_undo_snap = self._capture_history_snapshot()
                    self._edit_meas_action = (idx, kind, copy.deepcopy(self._measurements[idx]), self._widget_to_full(pt))
                    self.update()
                    return
                if self._image_draw_rect().contains(pt):
                    fp = self._widget_to_full(pt)
                    self._poly_pts = [fp]
                    self._draw_curr_full = fp
                    self.update()
                return

            # 1. If waiting for second click of 2-click line/circle measurement, finish immediately!
            if self._click_start_full is not None:
                p2 = self._widget_to_full(pt)
                if self._meas_kind == "line" and (event.modifiers() & Qt.ShiftModifier):
                    p2 = _snap_45(self._click_start_full, p2)
                if self._meas_kind == "circle":
                    self._commit_new_circle(self._click_start_full, p2)
                else:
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
                self._drag_undo_snap = self._capture_history_snapshot()
                self._edit_meas_action = (idx, kind, copy.deepcopy(self._measurements[idx]), self._widget_to_full(pt))
                self.update()
                return

            # 3. Start new line/circle measurement (supports both drag and 2-click!)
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
                self._drag_undo_snap = self._capture_history_snapshot()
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
        self._hover_widget_pt = pt
        em = self._effective_mode()

        # Dragging minimap viewport box
        if self._dragging_minimap:
            self._pan_to_minimap_point(pt)
            return

        # Dragging split-screen comparison bar
        if self._dragging_split:
            rect = self._image_draw_rect()
            if rect.width() > 2.0:
                self._split_ratio = max(0.04, min(0.96, (pt.x() - rect.left()) / rect.width()))
            self.update()
            return

        # Dragging scale bar to custom position
        if self._drag_scale_bar is not None:
            tr = self._scale_bar_target_rect
            br = self._scale_bar_widget_rect
            avail_w = max(1.0, tr.width() - br.width())
            avail_h = max(1.0, tr.height() - br.height())
            new_x1 = pt.x() - self._drag_scale_bar[0]
            new_y1 = pt.y() - self._drag_scale_bar[1]
            rx = max(0.0, min(1.0, (new_x1 - tr.left()) / avail_w))
            ry = max(0.0, min(1.0, (new_y1 - tr.top()) / avail_h))
            self._scale_bar_custom_pos = (rx, ry)
            self.update()
            return

        # Active eraser stroke dragging
        if self._active_eraser_pts is not None:
            fp = self._widget_to_full(pt)
            last = self._active_eraser_pts[-1]
            min_step = max(2.0, self._current_eraser_radius_full() * 0.25)
            if math.hypot(fp[0] - last[0], fp[1] - last[1]) >= min_step:
                self._active_eraser_pts.append(fp)
            self._hover_img_pt = (int(fp[0]), int(fp[1]))
            self.update()
            return

        if self._dragging:
            delta = event.pos() - self._drag_last
            self._drag_last = event.pos()
            self._fit_mode = False
            self._pan += QPointF(delta.x(), delta.y())
            self.zoom_changed.emit(self._zoom, False)
            self._schedule_hd_viewport()
            self.update()
            return

        # Editing existing annotation position, arrow endpoints, or 8-handle scaling (proportional / X / Y)
        if self._edit_annot_action is not None:
            idx, kind, orig, start_f, orig_box = self._edit_annot_action
            curr_f = self._widget_to_full(pt)
            fw, fh = float(self._full_size[0]), float(self._full_size[1])
            a = self._annotations[idx]
            if kind.startswith("resize_") and not orig_box.isEmpty():
                hname = kind[7:]
                cx, cy = orig_box.center().x(), orig_box.center().y()
                half_w = max(8.0, orig_box.width() / 2.0)
                half_h = max(8.0, orig_box.height() / 2.0)
                if hname in ("nw", "ne", "sw", "se"):
                    # Corner handle -> proportional scale (font_scale)
                    orig_r = max(10.0, math.hypot(half_w, half_h))
                    cur_r = max(6.0, math.hypot(pt.x() - cx, pt.y() - cy))
                    ratio = cur_r / orig_r
                    a["font_scale"] = max(0.4, min(4.0, float(orig.get("font_scale", 1.0)) * ratio))
                elif hname in ("w", "e"):
                    # Left/right handle -> horizontal stretch / squash (scale_x)
                    cur_hw = max(6.0, abs(pt.x() - cx))
                    ratio = cur_hw / half_w
                    a["scale_x"] = max(0.3, min(4.0, float(orig.get("scale_x", 1.0)) * ratio))
                elif hname in ("n", "s"):
                    # Top/bottom handle -> vertical stretch / squash (scale_y)
                    cur_hh = max(6.0, abs(pt.y() - cy))
                    ratio = cur_hh / half_h
                    a["scale_y"] = max(0.3, min(4.0, float(orig.get("scale_y", 1.0)) * ratio))
                self.annotations_changed.emit(list(self._annotations))
            elif kind == "tip":
                a["x"], a["y"] = curr_f
            elif kind == "tail":
                a["tx"], a["ty"] = curr_f
            else:
                dx, dy = curr_f[0] - start_f[0], curr_f[1] - start_f[1]
                min_dx = -min(orig["x"], orig["tx"])
                max_dx = fw - max(orig["x"], orig["tx"])
                min_dy = -min(orig["y"], orig["ty"])
                max_dy = fh - max(orig["y"], orig["ty"])
                dx = max(min_dx, min(max_dx, dx))
                dy = max(min_dy, min(max_dy, dy))
                a["x"] = orig["x"] + dx
                a["y"] = orig["y"] + dy
                a["tx"] = orig["tx"] + dx
                a["ty"] = orig["ty"] + dy
            self._hover_img_pt = (int(curr_f[0]), int(curr_f[1]))
            self.update()
            return

        # Editing existing measurement vertex / radius / moving whole shape
        if self._edit_meas_action is not None:
            idx, kind, orig, start_f = self._edit_meas_action
            curr_f = self._widget_to_full(pt)
            m = self._measurements[idx]
            mkind = str(m.get("kind", "line"))
            if kind.startswith("pt_") and m.get("points"):
                vi = int(kind[3:])
                if 0 <= vi < len(m["points"]):
                    pts = list(m["points"])
                    pts[vi] = curr_f
                    m["points"] = pts
                    m["x1"], m["y1"] = pts[0]
                    m["x2"], m["y2"] = pts[-1]
            elif kind == "p1":
                if mkind == "circle":
                    dx, dy = curr_f[0] - orig["x1"], curr_f[1] - orig["y1"]
                    m["x1"], m["y1"] = orig["x1"] + dx, orig["y1"] + dy
                    m["x2"], m["y2"] = orig["x2"] + dx, orig["y2"] + dy
                else:
                    p1 = _snap_45((orig["x2"], orig["y2"]), curr_f) if (event.modifiers() & Qt.ShiftModifier) else curr_f
                    m["x1"], m["y1"] = p1
            elif kind == "p2":
                if mkind == "circle":
                    m["x2"], m["y2"] = curr_f
                else:
                    p2 = _snap_45((orig["x1"], orig["y1"]), curr_f) if (event.modifiers() & Qt.ShiftModifier) else curr_f
                    m["x2"], m["y2"] = p2
            else:
                dx, dy = curr_f[0] - start_f[0], curr_f[1] - start_f[1]
                fw, fh = float(self._full_size[0]), float(self._full_size[1])
                if m.get("points"):
                    orig_pts = orig.get("points") or []
                    xs = [p[0] for p in orig_pts]
                    ys = [p[1] for p in orig_pts]
                    dx = max(-min(xs), min(fw - max(xs), dx))
                    dy = max(-min(ys), min(fh - max(ys), dy))
                    npts = [(p[0] + dx, p[1] + dy) for p in orig_pts]
                    m["points"] = npts
                    m["x1"], m["y1"] = npts[0]
                    m["x2"], m["y2"] = npts[-1]
                else:
                    min_dx = -min(orig["x1"], orig["x2"])
                    max_dx = fw - max(orig["x1"], orig["x2"])
                    min_dy = -min(orig["y1"], orig["y2"])
                    max_dy = fh - max(orig["y1"], orig["y2"])
                    dx = max(min_dx, min(max_dx, dx))
                    dy = max(min_dy, min(max_dy, dy))
                    m["x1"] = orig["x1"] + dx
                    m["y1"] = orig["y1"] + dy
                    m["x2"] = orig["x2"] + dx
                    m["y2"] = orig["y2"] + dy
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

        # Drawing new line / circle / angle / polygon / crop box rubber-band preview
        if self._draw_start_full is not None or self._click_start_full is not None or bool(self._poly_pts):
            curr_f = self._widget_to_full(pt)
            anchor = self._draw_start_full or self._click_start_full or (self._poly_pts[-1] if self._poly_pts else None)
            if em == "measure" and self._meas_kind == "line" and anchor is not None and (event.modifiers() & Qt.ShiftModifier):
                curr_f = _snap_45(anchor, curr_f)
            self._draw_curr_full = curr_f
            self._hover_img_pt = (int(curr_f[0]), int(curr_f[1]))
            self.update()
            return

        # Idle hover feedback (avoid expensive full-canvas repaints during quiet pan hover!)
        rect = self._image_draw_rect()
        prev_split = self._hover_split
        prev_sb = self._hover_scale_bar
        prev_tile = self._hover_tile_idx
        self._hover_split = self._hit_test_split_bar(pt)
        self._hover_scale_bar = (not self._hover_split) and self._hit_test_scale_bar(pt)
        if self._hover_split:
            self.setCursor(Qt.SplitHCursor)
            if rect.contains(pt):
                fx, fy = self._widget_to_full(pt)
                self._hover_img_pt = (int(fx), int(fy))
            self.update()
            return
        if rect.contains(pt):
            fx, fy = self._widget_to_full(pt)
            self._hover_img_pt = (int(fx), int(fy))

            # Hover tile highlight
            hits = self._tiles_at_full(fx, fy)
            self._hover_tile_idx = hits[-1] if hits else -1

            if self._hover_scale_bar and em in ("pan", "measure", "annotate"):
                self.setCursor(Qt.SizeAllCursor)
            elif em == "eraser":
                self.setCursor(Qt.BlankCursor)
            elif em == "eyedropper":
                self.setCursor(Qt.CrossCursor)
            elif em == "annotate":
                hit_a = self._hit_test_annotation(pt)
                if hit_a and hit_a[1].startswith("resize_"):
                    hname = hit_a[1][7:]
                    cmap = {
                        "nw": Qt.SizeFDiagCursor, "se": Qt.SizeFDiagCursor,
                        "ne": Qt.SizeBDiagCursor, "sw": Qt.SizeBDiagCursor,
                        "n": Qt.SizeVerCursor, "s": Qt.SizeVerCursor,
                        "e": Qt.SizeHorCursor, "w": Qt.SizeHorCursor,
                    }
                    self.setCursor(cmap.get(hname, Qt.SizeAllCursor))
                else:
                    self.setCursor(Qt.SizeAllCursor if hit_a else Qt.CrossCursor)
            elif em == "measure":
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
            self.setCursor(Qt.SizeAllCursor if (self._hover_scale_bar and em in ("pan", "measure", "annotate")) else Qt.ArrowCursor)

        need_full = (
            em in ("eraser", "measure", "straighten")
            or prev_split != self._hover_split
            or prev_sb != self._hover_scale_bar
            or prev_tile != self._hover_tile_idx
        )
        if need_full:
            self.update()
        else:
            # Repaint only bottom-left coordinate badge strip (~95% less CPU during idle mouse movement!)
            self.update(QRect(0, max(0, self.height() - 48), min(self.width(), 440), 48))

    def mouseReleaseEvent(self, event):
        if self._dragging_minimap and event.button() == Qt.LeftButton:
            self._dragging_minimap = False
            self._update_idle_cursor()
            self._schedule_hd_viewport()
            self.update()
            return

        if self._dragging_split and event.button() == Qt.LeftButton:
            self._dragging_split = False
            self._update_idle_cursor()
            self.update()
            return

        if self._drag_scale_bar is not None and event.button() == Qt.LeftButton:
            self._drag_scale_bar = None
            snap = getattr(self, "_drag_undo_snap", None)
            self._drag_undo_snap = None
            if snap is not None and snap.get("scale_bar_custom_pos") != self._scale_bar_custom_pos:
                self._push_undo_snapshot(snap)
                self._mark_mutated()
            self.scale_bar_moved.emit(self._scale_bar_custom_pos)
            self._update_idle_cursor()
            self.update()
            return

        if self._active_eraser_pts is not None and event.button() == Qt.LeftButton:
            pts = self._active_eraser_pts
            self._active_eraser_pts = None
            if pts:
                self._push_undo_snapshot()
                uid = self._next_uid()
                new_stroke = {
                    "_uid": uid,
                    "mode": self._eraser_submode,
                    "radius": self._current_eraser_radius_full(),
                    "color": self._eraser_color,
                    "points": pts,
                }
                self._eraser_strokes.append(new_stroke)
                self._undo_stack.append(("eraser", uid))
                is_async_needed = (
                    self._eraser_submode == "lama"
                    or self._running_ai_stroke is not None
                    or bool(self._pending_ai_strokes)
                )
                if is_async_needed and self._pre_adj_bgr is not None:
                    self._pending_ai_strokes.append(new_stroke)
                    self._kick_next_ai_stroke()
                elif self._pre_adj_bgr is not None:
                    try:
                        next_bgr = apply_eraser_strokes_on_bgr(
                            self._pre_adj_bgr, [new_stroke], full_size=self._full_size
                        )
                        self._pre_adj_bgr = next_bgr
                        self._rebuild_pixmap(reset_view=False, recompute_base=False)
                    except Exception:
                        self.update()
                else:
                    self._rebuild_pixmap(reset_view=False, recompute_base=True)
                self.eraser_changed.emit(len(self._eraser_strokes))
                self._mark_mutated()
            return

        if self._edit_annot_action is not None and event.button() == Qt.LeftButton:
            idx_e = self._edit_annot_action[0]
            orig_e = self._edit_annot_action[2]
            self._edit_annot_action = None
            snap = getattr(self, "_drag_undo_snap", None)
            self._drag_undo_snap = None
            if snap is not None and 0 <= idx_e < len(self._annotations) and self._annotations[idx_e] != orig_e:
                self._push_undo_snapshot(snap)
                self._mark_mutated()
            self.annotations_changed.emit(list(self._annotations))
            self.update()
            return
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

        if self._edit_meas_action is not None and event.button() == Qt.LeftButton:
            idx_e = self._edit_meas_action[0]
            orig_e = self._edit_meas_action[2]
            self._edit_meas_action = None
            snap = getattr(self, "_drag_undo_snap", None)
            self._drag_undo_snap = None
            if snap is not None and 0 <= idx_e < len(self._measurements) and self._measurements[idx_e] != orig_e:
                self._push_undo_snapshot(snap)
                self._mark_mutated()
            self.measurements_changed.emit(list(self._measurements))
            self.update()
            return

        if self._edit_crop_action is not None and event.button() == Qt.LeftButton:
            orig_r = self._edit_crop_action[1]
            self._edit_crop_action = None
            snap = getattr(self, "_drag_undo_snap", None)
            self._drag_undo_snap = None
            if snap is not None and self._crop_rect != orig_r:
                self._push_undo_snapshot(snap)
                if self._phase_enabled:
                    self._recompute_phase_overlay()
                self._mark_mutated()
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
                    if self._meas_kind == "circle":
                        self._commit_new_circle(p1, p2)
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
            elif em == "annotate" and self._annot_kind == "arrow":
                if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 10.0:
                    note_txt, ok = QInputDialog.getText(
                        self, tr("cv.dlg_arrow_title"), tr("cv.dlg_arrow_prompt")
                    )
                    final_txt = note_txt.strip() if ok else ""
                    self._commit_new_annotation({
                        "kind": "arrow",
                        "tx": p1[0], "ty": p1[1],
                        "x": p2[0], "y": p2[1],
                        "text": final_txt,
                        "color": self._annot_color,
                        "font_scale": self._annot_font_scale,
                        "font_weight": self._annot_font_weight,
                        "scale_x": self._annot_scale_x,
                        "scale_y": self._annot_scale_y,
                        "bg": self._annot_bg,
                        "arrow_style": self._annot_arrow_style,
                        "line_width": self._annot_line_width,
                        "visible": True,
                    })
            elif em == "crop":
                fw, fh = float(self._full_size[0]), float(self._full_size[1])
                eff_ratio = self._crop_aspect if self._crop_aspect > 0 else (1.0 if (event.modifiers() & Qt.ShiftModifier) else 0.0)
                x1, y1, x2, y2 = self._apply_aspect_rect(p1, p2, eff_ratio, fw, fh)
                if x2 - x1 > 40 and y2 - y1 > 40:
                    self._push_undo_snapshot()
                    self._crop_rect = (x1, y1, x2, y2)
                    self.crop_changed.emit(self._crop_rect)
                    if self._phase_enabled:
                        self._recompute_phase_overlay()
                    self._mark_mutated()
            self.update()

    def _commit_new_annotation(self, annot_dict):
        self._push_undo_snapshot()
        na = normalize_annotation(annot_dict)
        uid = self._next_uid()
        na["_uid"] = uid
        self._annotations.append(na)
        self._selected_annot_idx = len(self._annotations) - 1
        self._undo_stack.append(("annot", uid))
        self.annotations_changed.emit(list(self._annotations))
        self.annotation_selected.emit(self._selected_annot_idx)
        self._mark_mutated()
        self.update()

    def _commit_new_measurement(self, p1, p2):
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) <= 6.0:
            return
        self._push_undo_snapshot()
        nm = normalize_measurement({
            "kind": "line",
            "x1": p1[0], "y1": p1[1], "x2": p2[0], "y2": p2[1],
            "points": [],
            "label": self._next_meas_label("line"),
            "color": self._meas_color,
            "style": self._meas_style,
            "width": self._meas_width,
            "visible": True,
            "show_name": self._meas_show_name,
        })
        uid = self._next_uid()
        nm["_uid"] = uid
        self._measurements.append(nm)
        self._selected_meas_idx = len(self._measurements) - 1
        self._undo_stack.append(("measure", uid))
        self.measurements_changed.emit(list(self._measurements))
        self.measurement_selected.emit(self._selected_meas_idx)
        self._mark_mutated()

    def _commit_new_circle(self, center, edge):
        if math.hypot(edge[0] - center[0], edge[1] - center[1]) <= 4.0:
            return
        self._push_undo_snapshot()
        nm = normalize_measurement({
            "kind": "circle",
            "x1": center[0], "y1": center[1], "x2": edge[0], "y2": edge[1],
            "points": [],
            "label": self._next_meas_label("circle"),
            "color": self._meas_color,
            "style": self._meas_style,
            "width": self._meas_width,
            "visible": True,
            "show_name": self._meas_show_name,
        })
        uid = self._next_uid()
        nm["_uid"] = uid
        self._measurements.append(nm)
        self._selected_meas_idx = len(self._measurements) - 1
        self._undo_stack.append(("measure", uid))
        self.measurements_changed.emit(list(self._measurements))
        self.measurement_selected.emit(self._selected_meas_idx)
        self._mark_mutated()

    def _commit_new_angle(self, pts3):
        if len(pts3) < 3:
            return
        self._push_undo_snapshot()
        nm = normalize_measurement({
            "kind": "angle",
            "x1": pts3[0][0], "y1": pts3[0][1], "x2": pts3[2][0], "y2": pts3[2][1],
            "points": list(pts3),
            "label": self._next_meas_label("angle"),
            "color": self._meas_color,
            "style": self._meas_style,
            "width": self._meas_width,
            "visible": True,
            "show_name": self._meas_show_name,
        })
        uid = self._next_uid()
        nm["_uid"] = uid
        self._measurements.append(nm)
        self._selected_meas_idx = len(self._measurements) - 1
        self._undo_stack.append(("measure", uid))
        self.measurements_changed.emit(list(self._measurements))
        self.measurement_selected.emit(self._selected_meas_idx)
        self._mark_mutated()

    def _commit_new_polygon(self, pts):
        if len(pts) < 3:
            return
        self._push_undo_snapshot()
        nm = normalize_measurement({
            "kind": "polygon",
            "x1": pts[0][0], "y1": pts[0][1], "x2": pts[-1][0], "y2": pts[-1][1],
            "points": list(pts),
            "label": self._next_meas_label("polygon"),
            "color": self._meas_color,
            "style": self._meas_style,
            "width": self._meas_width,
            "visible": True,
            "show_name": self._meas_show_name,
        })
        uid = self._next_uid()
        nm["_uid"] = uid
        self._measurements.append(nm)
        self._selected_meas_idx = len(self._measurements) - 1
        self._undo_stack.append(("measure", uid))
        self.measurements_changed.emit(list(self._measurements))
        self.measurement_selected.emit(self._selected_meas_idx)
        self._mark_mutated()

    def _show_canvas_context_menu(self, local_pos, global_pos):
        pt = QPointF(local_pos)
        menu = QMenu(self)
        act_rename_meas = None
        act_toggle_mname = None
        act_hide_meas = None
        act_del_meas = None
        act_edit_annot = None
        act_hide_annot = None
        act_del_annot = None
        act_reset_sb = None
        act_open_tile = None
        act_clear_tile = None

        hit_m = self._hit_test_measurement(pt)
        if hit_m is not None:
            m_idx = hit_m[0]
            m_item = self._measurements[m_idx]
            m_lbl = m_item["label"]
            act_rename_meas = menu.addAction(tr("cv.ctx_rename_m", lbl=m_lbl))
            name_act_txt = tr("cv.ctx_hide_mname") if m_item.get("show_name", True) else tr("cv.ctx_show_mname")
            act_toggle_mname = menu.addAction(name_act_txt)
            act_hide_meas = menu.addAction(tr("cv.ctx_hide_m", lbl=m_lbl))
            act_del_meas = menu.addAction(tr("cv.ctx_del_m", lbl=m_lbl))

        hit_a = self._hit_test_annotation(pt)
        if hit_a is not None:
            a_idx = hit_a[0]
            a_txt = self._annotations[a_idx]["text"] or tr("ins.akind_arrow")
            act_edit_annot = menu.addAction(tr("cv.ctx_edit_a", txt=a_txt[:10]))
            act_hide_annot = menu.addAction(tr("cv.ctx_hide_a", txt=a_txt[:10]))
            act_del_annot = menu.addAction(tr("cv.ctx_del_a", txt=a_txt[:10]))

        if self._hit_test_scale_bar(pt) and self._scale_bar_custom_pos is not None:
            act_reset_sb = menu.addAction(tr("cv.ctx_reset_sb"))

        tile_name = None
        act_reblend = None
        act_reset_tiles = None
        if self._show_tiles and self._image_draw_rect().contains(pt):
            fx, fy = self._widget_to_full(pt)
            hits = self._tiles_at_full(fx, fy)
            target_idx = self._selected_tile_idx if self._selected_tile_idx in hits else (hits[0] if hits else -1)
            if target_idx >= 0:
                tile_name = self._tile_boxes[target_idx]["name"]
                act_open_tile = menu.addAction(tr("cv.ctx_open_tile", name=tile_name))
            if self._tiles_dirty:
                act_reblend = menu.addAction(tr("cv.ctx_reblend"))
                act_reset_tiles = menu.addAction(tr("cv.ctx_reset_tiles"))
            if self._selected_tile_idx >= 0:
                act_clear_tile = menu.addAction(tr("cv.ctx_clear_tile"))

        if menu.isEmpty():
            return
        chosen = menu.exec_(global_pos)
        if chosen is None:
            return
        if chosen == act_rename_meas:
            self._prompt_rename_measurement(hit_m[0])
        elif chosen == act_toggle_mname:
            self.toggle_measurement_name(hit_m[0])
        elif chosen == act_hide_meas:
            self.toggle_measurement_visible(hit_m[0])
        elif chosen == act_del_meas:
            self.delete_measurement(hit_m[0])
        elif chosen == act_edit_annot:
            self._prompt_edit_annotation(hit_a[0])
        elif chosen == act_hide_annot:
            self.toggle_annotation_visible(hit_a[0])
        elif chosen == act_del_annot:
            self.delete_annotation(hit_a[0])
        elif chosen == act_reset_sb:
            self.reset_scale_bar_pos()
        elif chosen == act_open_tile and tile_name:
            self.open_tile_requested.emit(tile_name)
        elif act_reblend is not None and chosen == act_reblend:
            self.reblend_tiles_requested.emit([dict(tb) for tb in self._tile_boxes])
        elif act_reset_tiles is not None and chosen == act_reset_tiles:
            self.reset_tile_nudges()
        elif chosen == act_clear_tile:
            self._selected_tile_idx = -1
            self.update()

    def _prompt_rename_measurement(self, idx):
        if 0 <= idx < len(self._measurements):
            old = self._measurements[idx]["label"]
            new_l, ok = QInputDialog.getText(self, tr("cv.dlg_rename_title"), tr("cv.dlg_rename_prompt"), text=old)
            if ok and new_l.strip():
                self.rename_measurement(idx, new_l.strip())

    def _prompt_edit_annotation(self, idx):
        if 0 <= idx < len(self._annotations):
            old = self._annotations[idx]["text"]
            new_t, ok = QInputDialog.getText(self, tr("cv.dlg_edit_annot_title"), tr("cv.dlg_text_prompt"), text=old)
            if ok:
                if self._annotations[idx]["kind"] == "arrow" or new_t.strip():
                    self.edit_annotation_text(idx, new_t)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and self._pixmap is not None:
            pt = QPointF(event.pos())
            em = self._effective_mode()
            if em == "annotate":
                hit_a = self._hit_test_annotation(pt)
                if hit_a is not None:
                    self._prompt_edit_annotation(hit_a[0])
                    return
            elif em == "measure":
                if self._meas_kind == "polygon" and len(self._poly_pts) >= 3:
                    # Double-click finishes polygon (drop the extra point added by the 2nd press if very close)
                    pts_close = list(self._poly_pts)
                    if len(pts_close) >= 4:
                        a, b = pts_close[-1], pts_close[-2]
                        if math.hypot(a[0] - b[0], a[1] - b[1]) < 8.0:
                            pts_close.pop()
                    if len(pts_close) >= 3:
                        self._commit_new_polygon(pts_close)
                    self._poly_pts = []
                    self._draw_curr_full = None
                    self.update()
                    return
                hit_m = self._hit_test_measurement(pt)
                if hit_m is not None:
                    self._prompt_rename_measurement(hit_m[0])
                    return
            if em == "pan":
                self.fit_to_window()

    def leaveEvent(self, event):
        self._hover_img_pt = None
        self._hover_widget_pt = None
        self._hover_tile_idx = -1
        self._hover_scale_bar = False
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
            hd_rect = None
            if self._hd_pixmap is not None and self._hd_roi is not None and not self._compare_original:
                htl = self._full_to_widget(self._hd_roi[0], self._hd_roi[1])
                hbr = self._full_to_widget(self._hd_roi[2], self._hd_roi[3])
                hd_rect = QRectF(htl, hbr)

            if self._split_compare and not self._compare_original:
                if self._clean_pixmap is None:
                    self._ensure_clean_pixmap()
                if self._clean_pixmap is not None:
                    split_x = rect.left() + rect.width() * self._split_ratio
                    p.save()
                    p.setClipRect(QRectF(rect.left(), rect.top(), max(0.0, split_x - rect.left()), rect.height()))
                    p.drawPixmap(rect, self._clean_pixmap, QRectF(self._clean_pixmap.rect()))
                    if hd_rect is not None and self._hd_clean_pixmap is not None:
                        p.drawPixmap(hd_rect, self._hd_clean_pixmap, QRectF(self._hd_clean_pixmap.rect()))
                    p.restore()
                    p.save()
                    p.setClipRect(QRectF(split_x, rect.top(), max(0.0, rect.right() - split_x), rect.height()))
                    p.drawPixmap(rect, self._pixmap, QRectF(self._pixmap.rect()))
                    if hd_rect is not None and self._hd_pixmap is not None:
                        p.drawPixmap(hd_rect, self._hd_pixmap, QRectF(self._hd_pixmap.rect()))
                    p.restore()
                else:
                    p.drawPixmap(rect, self._pixmap, QRectF(self._pixmap.rect()))
                    if hd_rect is not None and self._hd_pixmap is not None:
                        p.drawPixmap(hd_rect, self._hd_pixmap, QRectF(self._hd_pixmap.rect()))
            else:
                p.drawPixmap(rect, self._pixmap, QRectF(self._pixmap.rect()))
                if hd_rect is not None and self._hd_pixmap is not None:
                    p.drawPixmap(hd_rect, self._hd_pixmap, QRectF(self._hd_pixmap.rect()))

            # 00. Phase / porosity area fraction translucent overlay
            if self._phase_enabled and self._phase_overlay_pixmap is not None and not self._compare_original:
                p.save()
                if self._split_compare:
                    split_x = rect.left() + rect.width() * self._split_ratio
                    p.setClipRect(QRectF(split_x, rect.top(), max(0.0, rect.right() - split_x), rect.height()))
                p.drawPixmap(rect, self._phase_overlay_pixmap, QRectF(self._phase_overlay_pixmap.rect()))
                p.restore()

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

            # 3. Measurement shapes (line | angle | circle | polygon)
            if self._show_measurements:
                for idx_m, m in enumerate(self._measurements):
                    if not m.get("visible", True):
                        continue
                    is_sel = (idx_m == self._selected_meas_idx)
                    self._draw_measure_line(p, m, selected=is_sel)
                live_start = self._draw_start_full or self._click_start_full
                if self._mode == "measure" and self._meas_kind in ("line", "circle") and live_start and self._draw_curr_full:
                    live_m = {
                        "kind": self._meas_kind,
                        "x1": live_start[0], "y1": live_start[1],
                        "x2": self._draw_curr_full[0], "y2": self._draw_curr_full[1],
                        "points": [],
                        "label": self._next_meas_label(self._meas_kind),
                        "color": self._meas_color,
                        "style": self._meas_style,
                        "width": self._meas_width,
                        "show_name": self._meas_show_name,
                    }
                    self._draw_measure_line(p, live_m, selected=True)
                elif self._mode == "measure" and self._poly_pts:
                    self._draw_live_poly_or_angle(p)

            # 3b. Vector annotations (text / number / letter / arrow)
            self._annot_widget_rects.clear()
            if self._show_annotations:
                for idx_a, a in enumerate(self._annotations):
                    if not a.get("visible", True):
                        continue
                    self._draw_annotation_item(p, a, selected=(idx_a == self._selected_annot_idx), annot_idx=idx_a)
                if self._mode == "annotate" and self._annot_kind == "arrow" and self._draw_start_full and self._draw_curr_full:
                    preview_a = {
                        "kind": "arrow",
                        "tx": self._draw_start_full[0], "ty": self._draw_start_full[1],
                        "x": self._draw_curr_full[0], "y": self._draw_curr_full[1],
                        "text": "",
                        "color": self._annot_color,
                        "font_scale": self._annot_font_scale,
                        "scale_x": self._annot_scale_x,
                        "scale_y": self._annot_scale_y,
                        "bg": self._annot_bg,
                        "arrow_style": self._annot_arrow_style,
                        "line_width": self._annot_line_width,
                    }
                    self._draw_annotation_item(p, preview_a, selected=True, annot_idx=-1)

            # 3c. Active eraser live stroke preview + async pending AI strokes + brush ring cursor
            queued_ai = []
            if self._running_ai_stroke is not None:
                if isinstance(self._running_ai_stroke, list):
                    queued_ai.extend(self._running_ai_stroke)
                else:
                    queued_ai.append(self._running_ai_stroke)
            if self._pending_ai_strokes:
                queued_ai.extend(self._pending_ai_strokes)
            if queued_ai and self._full_size and not self._compare_original:
                p.save()
                if self._split_compare:
                    sx_clip = rect.left() + rect.width() * self._split_ratio
                    p.setClipRect(QRectF(sx_clip, rect.top(), max(0.0, rect.right() - sx_clip), rect.height()))
                else:
                    p.setClipRect(rect)
                for qst in queued_ai:
                    if not isinstance(qst, dict):
                        continue
                    qpts = qst.get("points") or []
                    if not qpts:
                        continue
                    r_w = max(2.0, (float(qst.get("radius", 30.0)) / max(1.0, float(self._full_size[0]))) * rect.width())
                    wpts = [self._full_to_widget(px, py) for (px, py) in qpts]
                    c_ai = QColor(t["ACCENT_AMBER"])
                    c_ai.setAlpha(95)
                    p.setPen(QPen(c_ai, r_w * 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                    p.setBrush(Qt.NoBrush)
                    if len(wpts) == 1:
                        p.setPen(Qt.NoPen)
                        p.setBrush(c_ai)
                        p.drawEllipse(wpts[0], r_w, r_w)
                    else:
                        path_q = QPainterPath(wpts[0])
                        for wp in wpts[1:]:
                            path_q.lineTo(wp)
                        p.drawPath(path_q)
                p.restore()

            if self._active_eraser_pts and self._full_size:
                r_full = self._current_eraser_radius_full()
                r_w = max(2.0, (r_full / max(1.0, float(self._full_size[0]))) * rect.width())
                wpts = [self._full_to_widget(px, py) for (px, py) in self._active_eraser_pts]
                if self._eraser_submode == "color":
                    c = QColor(self._eraser_color)
                    c.setAlpha(210)
                else:
                    c = QColor(t["ACCENT_AMBER"])
                    c.setAlpha(115)
                pen_e = QPen(c, r_w * 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
                p.setPen(pen_e)
                p.setBrush(Qt.NoBrush)
                if len(wpts) == 1:
                    p.setPen(Qt.NoPen)
                    p.setBrush(c)
                    p.drawEllipse(wpts[0], r_w, r_w)
                else:
                    path_e = QPainterPath(wpts[0])
                    for wp in wpts[1:]:
                        path_e.lineTo(wp)
                    p.drawPath(path_e)

            if self._effective_mode() == "eraser" and self._hover_widget_pt is not None and self._full_size:
                r_full = self._current_eraser_radius_full()
                r_w = max(3.0, (r_full / max(1.0, float(self._full_size[0]))) * rect.width())
                hp = self._hover_widget_pt
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(20, 20, 22, 220), 2.2))
                p.drawEllipse(hp, r_w, r_w)
                ring_c = QColor(self._eraser_color) if self._eraser_submode == "color" else QColor(t["ACCENT_AMBER"])
                p.setPen(QPen(ring_c, 1.3))
                p.drawEllipse(hp, r_w, r_w)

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
                    lbl_s = tr("cv.level_v", delta=delta)
                else:
                    lbl_s = tr("cv.level_h", delta=ang)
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
            else:
                self._scale_bar_widget_rect = QRectF()

            # 6. Compare-original banner / Split-screen divider handle
            if self._compare_original:
                p.setFont(QFont("Microsoft YaHei UI", 9, QFont.DemiBold))
                c_msg = tr("cv.compare_banner")
                cw_b = _text_width(p.fontMetrics(), c_msg) + 20
                bx = (w - cw_b) / 2.0
                p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.0))
                p.setBrush(QColor(20, 20, 22, 220))
                p.drawRoundedRect(QRectF(bx, 14, cw_b, 24), 5.0, 5.0)
                p.setPen(QColor("#F0ECE4"))
                p.drawText(QRectF(bx, 14, cw_b, 24), Qt.AlignCenter, c_msg)
            elif self._split_compare:
                split_x = rect.left() + rect.width() * self._split_ratio
                vis_top = max(0.0, rect.top())
                vis_bot = min(float(h), rect.bottom())
                if vis_bot > vis_top:
                    p.setPen(QPen(QColor(20, 20, 22, 200), 3.0))
                    p.drawLine(QPointF(split_x, vis_top), QPointF(split_x, vis_bot))
                    p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.6))
                    p.drawLine(QPointF(split_x, vis_top), QPointF(split_x, vis_bot))

                    cy = max(vis_top + 22.0, min(vis_bot - 22.0, (vis_top + vis_bot) / 2.0))
                    knob_r = 12.0 if (self._hover_split or self._dragging_split) else 10.5
                    p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.6))
                    p.setBrush(QColor(20, 20, 22, 232))
                    p.drawEllipse(QPointF(split_x, cy), knob_r, knob_r)
                    # Crisp left/right chevrons inside knob
                    p.setPen(QPen(QColor("#F0ECE4"), 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                    p.drawLine(QPointF(split_x - 2.6, cy - 3.2), QPointF(split_x - 5.4, cy))
                    p.drawLine(QPointF(split_x - 2.6, cy + 3.2), QPointF(split_x - 5.4, cy))
                    p.drawLine(QPointF(split_x + 2.6, cy - 3.2), QPointF(split_x + 5.4, cy))
                    p.drawLine(QPointF(split_x + 2.6, cy + 3.2), QPointF(split_x + 5.4, cy))

                    # Minimal "Original" / "Current" pills near top of split bar
                    p.setFont(QFont("Microsoft YaHei UI", 8, QFont.DemiBold))
                    pill_y = vis_top + 10.0
                    for lbl_s, align_left in ((tr("cv.split_orig"), False), (tr("cv.split_curr"), True)):
                        pw_b = _text_width(p.fontMetrics(), lbl_s) + 14
                        px_b = (split_x + 8.0) if align_left else (split_x - 8.0 - pw_b)
                        if px_b >= rect.left() + 2 and px_b + pw_b <= rect.right() - 2:
                            p.setPen(QPen(QColor(t["BORDER_BUTTON"]), 0.9))
                            p.setBrush(QColor(20, 20, 22, 210))
                            p.drawRoundedRect(QRectF(px_b, pill_y, pw_b, 20), 4.0, 4.0)
                            p.setPen(QColor("#F0ECE4"))
                            p.drawText(QRectF(px_b, pill_y, pw_b, 20), Qt.AlignCenter, lbl_s)

            # 6b. Async AI inpainting subtle corner pill
            if self._running_ai_stroke is not None or self._pending_ai_strokes:
                run_n = len(self._running_ai_stroke) if isinstance(self._running_ai_stroke, list) else (1 if self._running_ai_stroke is not None else 0)
                n_ai = run_n + len(self._pending_ai_strokes)
                ai_msg = tr("app.ai_busy_n", n=n_ai) if n_ai > 1 else tr("app.ai_busy")
                p.setFont(QFont("Microsoft YaHei UI", 9, QFont.DemiBold))
                aw_b = _text_width(p.fontMetrics(), ai_msg) + 20
                ax = (w - aw_b) / 2.0
                ay = 44 if self._compare_original else 14
                p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.0))
                p.setBrush(QColor(20, 20, 22, 225))
                p.drawRoundedRect(QRectF(ax, ay, aw_b, 24), 5.0, 5.0)
                p.setPen(QColor(t["ACCENT_AMBER"]))
                p.drawText(QRectF(ax, ay, aw_b, 24), Qt.AlignCenter, ai_msg)

            # 7. Minimap navigator (auto-shown when zoomed beyond viewport) + Precision Loupe + Corner badges
            self._draw_minimap_navigator(p, rect)
            self._draw_precision_loupe(p, rect)

            mono_font = QFont("Consolas", 9)
            p.setFont(mono_font)
            if self._hover_img_pt is not None:
                coord_str = f"X {self._hover_img_pt[0]:,}  Y {self._hover_img_pt[1]:,} px"
                if self._show_tiles and 0 <= self._selected_tile_idx < len(self._tile_boxes):
                    coord_str += f"  |  {self._tile_boxes[self._selected_tile_idx]['name']}"
                self._draw_corner_badge(p, coord_str, align_right=False)

            pct = int(round(self._zoom * 100))
            hd_tag = " · HD" if (self._hd_pixmap is not None and not self._compare_original) else ""
            zoom_str = tr("cv.fit_zoom", pct=pct) if self._fit_mode else tr("cv.zoom_pct", pct=pct, hd=hd_tag)
            self._draw_corner_badge(p, zoom_str, align_right=True)
        else:
            self._minimap_rect = QRectF()
            p.setPen(QColor(t["TEXT_MUTED"]))
            p.setFont(QFont("Microsoft YaHei UI", 10))
            p.drawText(
                QRect(0, 0, w, h),
                Qt.AlignCenter,
                tr("cv.loading") if self._loading_image else tr("cv.empty"),
            )

        p.end()

    def _draw_q_arrowhead(self, p, tail_pt, tip_pt, fg, halo, lw, style="solid"):
        dx, dy = tip_pt.x() - tail_pt.x(), tip_pt.y() - tail_pt.y()
        dist = math.hypot(dx, dy)
        if dist < 4.0:
            return
        ux, uy = dx / dist, dy / dist
        head_len = max(7.0, min(dist * 0.40, 8.5 + lw * 2.4))
        head_w = head_len * 0.36
        bx, by = tip_pt.x() - ux * head_len, tip_pt.y() - uy * head_len
        px, py = -uy * head_w, ux * head_w
        p_l = QPointF(bx + px, by + py)
        p_r = QPointF(bx - px, by - py)
        if style == "open":
            p.setPen(QPen(halo, lw + 1.4, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(tip_pt, p_l)
            p.drawLine(tip_pt, p_r)
            p.setPen(QPen(fg, lw, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(tip_pt, p_l)
            p.drawLine(tip_pt, p_r)
        else:
            tri = QPolygonF([tip_pt, p_l, p_r])
            p.setPen(QPen(halo, 0.9))
            p.setBrush(fg)
            p.drawPolygon(tri)

    def _draw_minimap_navigator(self, p, img_rect):
        """Compact bottom-left overview map shown automatically whenever image overflows viewport."""
        w, h = float(self.width()), float(self.height())
        if (
            self._pixmap is None
            or self._fit_mode
            or (img_rect.width() <= w * 1.12 and img_rect.height() <= h * 1.12)
            or w < 420
            or h < 300
        ):
            self._minimap_rect = QRectF()
            return

        t = theme.current
        pw, ph = float(self._pixmap.width()), float(self._pixmap.height())
        if pw <= 0 or ph <= 0:
            self._minimap_rect = QRectF()
            return
        max_w, max_h = 152.0, 102.0
        sc = min(max_w / pw, max_h / ph)
        mw, mh = max(44.0, pw * sc), max(32.0, ph * sc)
        mx = 16.0
        my = h - 46.0 - mh
        mr = QRectF(mx, my, mw, mh)
        self._minimap_rect = mr

        p.save()
        p.setPen(QPen(QColor(t["BORDER_STRONG"]), 1.0))
        p.setBrush(QColor(*t["BADGE_BG_RGBA"]))
        p.drawRoundedRect(mr.adjusted(-4, -4, 4, 4), 6.0, 6.0)
        p.drawPixmap(mr, self._pixmap, QRectF(self._pixmap.rect()))

        # Compute normalized viewport box inside the image
        u1 = max(0.0, min(1.0, (0.0 - img_rect.left()) / max(1.0, img_rect.width())))
        v1 = max(0.0, min(1.0, (0.0 - img_rect.top()) / max(1.0, img_rect.height())))
        u2 = max(0.0, min(1.0, (w - img_rect.left()) / max(1.0, img_rect.width())))
        v2 = max(0.0, min(1.0, (h - img_rect.top()) / max(1.0, img_rect.height())))
        vr = QRectF(mx + u1 * mw, my + v1 * mh, max(6.0, (u2 - u1) * mw), max(6.0, (v2 - v1) * mh))

        veil = QPainterPath()
        veil.addRect(mr)
        hole = QPainterPath()
        hole.addRect(vr.intersected(mr))
        p.fillPath(veil.subtracted(hole), QColor(0, 0, 0, 95))
        p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.6))
        p.setBrush(Qt.NoBrush)
        p.drawRect(vr.intersected(mr))
        p.restore()

    def _draw_precision_loupe(self, p, img_rect):
        """4x optical pixel loupe with precision crosshair during measure/straighten cursor hover."""
        em = self._effective_mode()
        if (
            em not in ("measure", "straighten")
            or self._hover_widget_pt is None
            or self._hover_img_pt is None
            or self._dragging
            or self._dragging_split
            or self._dragging_minimap
            or self._drag_scale_bar is not None
            or not img_rect.contains(self._hover_widget_pt)
        ):
            return

        t = theme.current
        hp = self._hover_widget_pt
        rad = 54.0
        # Place loupe cleanly away from cursor, flipping automatically near canvas edges
        lx = hp.x() + 26.0 + rad
        ly = hp.y() - 26.0 - rad
        if lx + rad + 8 > self.width():
            lx = hp.x() - 26.0 - rad
        if ly - rad - 8 < 8:
            ly = hp.y() + 26.0 + rad
        if ly + rad + 8 > self.height():
            return

        src_pm = self._pixmap
        src_rect = img_rect
        if self._hd_pixmap is not None and self._hd_roi is not None and not self._compare_original:
            htl = self._full_to_widget(self._hd_roi[0], self._hd_roi[1])
            hbr = self._full_to_widget(self._hd_roi[2], self._hd_roi[3])
            h_rect = QRectF(htl, hbr)
            if h_rect.contains(hp):
                src_pm = self._hd_pixmap
                src_rect = h_rect

        if src_pm is None or src_rect.width() < 2.0 or src_rect.height() < 2.0:
            return
        u = (hp.x() - src_rect.left()) / src_rect.width()
        v = (hp.y() - src_rect.top()) / src_rect.height()
        sx = u * src_pm.width()
        sy = v * src_pm.height()
        # Sample ~28x28 source pixels magnified ~4x inside 108px circle (exact edge clamping so reticle never shifts)
        half_span = max(8.0, min(28.0, (rad / 4.0) * (src_pm.width() / max(1.0, src_rect.width()))))
        crop_src = QRectF(sx - half_span, sy - half_span, half_span * 2.0, half_span * 2.0)
        dst_box = QRectF(lx - rad, ly - rad, rad * 2.0, rad * 2.0)

        p.save()
        clip = QPainterPath()
        clip.addEllipse(dst_box)
        p.setClipPath(clip)
        p.fillRect(dst_box, QColor(t["BG_DEEPEST"]))
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        img_bounds = QRectF(0.0, 0.0, float(src_pm.width()), float(src_pm.height()))
        valid_src = crop_src.intersected(img_bounds)
        if valid_src.isValid() and valid_src.width() > 0.0 and valid_src.height() > 0.0:
            sc_l = rad / max(1e-6, half_span)
            valid_dst = QRectF(
                dst_box.left() + (valid_src.left() - crop_src.left()) * sc_l,
                dst_box.top() + (valid_src.top() - crop_src.top()) * sc_l,
                valid_src.width() * sc_l,
                valid_src.height() * sc_l,
            )
            p.drawPixmap(valid_dst, src_pm, valid_src)

        # Precision 1px optical amber reticle
        p.setPen(QPen(QColor(20, 20, 22, 180), 2.2))
        p.drawLine(QPointF(lx - 14, ly), QPointF(lx - 3, ly))
        p.drawLine(QPointF(lx + 3, ly), QPointF(lx + 14, ly))
        p.drawLine(QPointF(lx, ly - 14), QPointF(lx, ly - 3))
        p.drawLine(QPointF(lx, ly + 3), QPointF(lx, ly + 14))
        p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.1))
        p.drawLine(QPointF(lx - 14, ly), QPointF(lx - 3, ly))
        p.drawLine(QPointF(lx + 3, ly), QPointF(lx + 14, ly))
        p.drawLine(QPointF(lx, ly - 14), QPointF(lx, ly - 3))
        p.drawLine(QPointF(lx, ly + 3), QPointF(lx, ly + 14))
        p.restore()

        p.save()
        p.setPen(QPen(QColor(20, 20, 22, 220), 3.0))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(dst_box)
        p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.6))
        p.drawEllipse(dst_box)
        p.restore()

    def _draw_live_poly_or_angle(self, p):
        pts = list(self._poly_pts)
        if self._draw_curr_full is not None:
            pts.append(self._draw_curr_full)
        if not pts:
            return
        line_color = QColor(self._meas_color or "#B8661B")
        rgb = (line_color.red(), line_color.green(), line_color.blue())
        halo = QColor(18, 18, 20, 200) if is_light_rgb(rgb) else QColor(248, 248, 246, 200)
        lw = 1.6 * float(self._meas_width)
        wpts = [self._full_to_widget(px, py) for (px, py) in pts]

        if self._meas_kind == "angle" and len(pts) >= 3:
            live_m = {
                "kind": "angle", "x1": pts[0][0], "y1": pts[0][1], "x2": pts[2][0], "y2": pts[2][1],
                "points": pts[:3], "label": self._next_meas_label("angle"),
                "color": self._meas_color, "style": self._meas_style,
                "width": self._meas_width, "show_name": self._meas_show_name,
            }
            self._draw_measure_line(p, live_m, selected=True)
            return

        if self._meas_kind == "polygon" and len(pts) >= 3:
            fill_c = QColor(line_color)
            fill_c.setAlpha(42)
            p.setPen(Qt.NoPen)
            p.setBrush(fill_c)
            p.drawPolygon(QPolygonF(wpts))

        for k in range(len(wpts) - 1):
            p.setPen(QPen(halo, lw + 1.2, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(wpts[k], wpts[k + 1])
            p.setPen(QPen(line_color, lw, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(wpts[k], wpts[k + 1])

        if self._meas_kind == "polygon" and len(wpts) >= 3:
            p.setPen(QPen(line_color, 1.0, Qt.DashLine))
            p.drawLine(wpts[-1], wpts[0])

        for i_v, wp in enumerate(wpts):
            p.setPen(QPen(line_color, 1.4))
            p.setBrush(QColor("#FFFFFF"))
            r = 4.6 if (self._meas_kind == "polygon" and i_v == 0 and len(self._poly_pts) >= 3) else 3.2
            p.drawEllipse(wp, r, r)

        if self._meas_kind == "polygon" and len(pts) >= 3:
            tmp_m = {"kind": "polygon", "points": pts, "x1": 0, "y1": 0, "x2": 0, "y2": 0}
            val_part = measure_display_value(tmp_m, self._um_per_px, format_length_um, ascii_only=False)
            _, _, (cx, cy) = calc_polygon_metrics(pts)
            wcent = self._full_to_widget(cx, cy)
            self._draw_measure_label_pill(p, val_part, wcent.x(), wcent.y(), line_color, selected=True)

    def _draw_measure_label_pill(self, p, lbl, mx, my, line_color, selected=False):
        p.setFont(QFont("Consolas", 8))
        fm = p.fontMetrics()
        tw = _text_width(fm, lbl) + 10
        th = fm.height() + 4
        box = QRectF(mx - tw / 2.0, my - th / 2.0, tw, th)
        p.setPen(QPen(line_color, 1.2 if selected else 0.9))
        p.setBrush(QColor(20, 20, 22, 220))
        p.drawRoundedRect(box, 3.0, 3.0)
        p.setPen(QColor("#F0ECE4"))
        p.drawText(box, Qt.AlignCenter, lbl)

    def _draw_measure_line(self, p, m, selected=False):
        kind = str(m.get("kind", "line"))
        tag = m["label"]
        line_color = QColor(m.get("color") or "#B8661B")
        rgb = (line_color.red(), line_color.green(), line_color.blue())
        halo = QColor(18, 18, 20, 200) if is_light_rgb(rgb) else QColor(248, 248, 246, 200)
        w_mult = float(m.get("width", 1.0))
        line_w = (1.6 if selected else 1.2) * w_mult
        val_part = measure_display_value(m, self._um_per_px, format_length_um, ascii_only=False)
        lbl = f"{tag}: {val_part}" if m.get("show_name", True) else val_part

        if kind == "angle":
            pts = m.get("points") or []
            if len(pts) < 3:
                return
            w1 = self._full_to_widget(*pts[0])
            wv = self._full_to_widget(*pts[1])
            w3 = self._full_to_widget(*pts[2])
            for a_pt, b_pt in ((wv, w1), (wv, w3)):
                p.setPen(QPen(halo, line_w + 1.2, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(a_pt, b_pt)
                p.setPen(QPen(line_color, line_w, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(a_pt, b_pt)
            # Interior arc in Qt angle units (1/16 deg, CCW positive -> negate y!)
            a1 = math.degrees(math.atan2(-(w1.y() - wv.y()), w1.x() - wv.x()))
            a2 = math.degrees(math.atan2(-(w3.y() - wv.y()), w3.x() - wv.x()))
            span = (a2 - a1) % 360.0
            if span > 180.0:
                a1 = a2
                span = 360.0 - span
            arc_r = max(14.0, min(
                math.hypot(w1.x() - wv.x(), w1.y() - wv.y()),
                math.hypot(w3.x() - wv.x(), w3.y() - wv.y()),
            ) * 0.30)
            arc_box = QRectF(wv.x() - arc_r, wv.y() - arc_r, arc_r * 2.0, arc_r * 2.0)
            p.setPen(QPen(halo, line_w + 1.0))
            p.drawArc(arc_box, int(round(a1 * 16)), int(round(span * 16)))
            p.setPen(QPen(line_color, line_w))
            p.drawArc(arc_box, int(round(a1 * 16)), int(round(span * 16)))
            if self._mode == "measure" or selected:
                p.setPen(QPen(line_color, 1.3))
                p.setBrush(QColor("#FFFFFF"))
                r = 3.6 if selected else 2.6
                for wp in (w1, wv, w3):
                    p.drawEllipse(wp, r, r)
            mid_rad = math.radians(a1 + span * 0.5)
            lx = wv.x() + math.cos(mid_rad) * (arc_r + 18.0)
            ly = wv.y() - math.sin(mid_rad) * (arc_r + 18.0)
            self._draw_measure_label_pill(p, lbl, lx, ly, line_color, selected=selected)
            return

        if kind == "circle":
            wc = self._full_to_widget(m["x1"], m["y1"])
            we = self._full_to_widget(m["x2"], m["y2"])
            rw = math.hypot(we.x() - wc.x(), we.y() - wc.y())
            fill_c = QColor(line_color)
            fill_c.setAlpha(30 if selected else 18)
            p.setPen(QPen(halo, line_w + 1.2))
            p.setBrush(fill_c)
            p.drawEllipse(wc, rw, rw)
            p.setPen(QPen(line_color, line_w))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(wc, rw, rw)
            # Center cross
            p.drawLine(QPointF(wc.x() - 4, wc.y()), QPointF(wc.x() + 4, wc.y()))
            p.drawLine(QPointF(wc.x(), wc.y() - 4), QPointF(wc.x(), wc.y() + 4))
            if self._mode == "measure" or selected:
                p.setPen(QPen(line_color, 1.3))
                p.setBrush(QColor("#FFFFFF"))
                r = 3.6 if selected else 2.6
                p.drawEllipse(wc, r, r)
                p.drawEllipse(we, r, r)
            self._draw_measure_label_pill(p, lbl, wc.x(), wc.y() - rw - 12.0, line_color, selected=selected)
            return

        if kind == "polygon":
            pts = m.get("points") or []
            if len(pts) < 3:
                return
            wpts = [self._full_to_widget(px, py) for (px, py) in pts]
            poly = QPolygonF(wpts)
            fill_c = QColor(line_color)
            fill_c.setAlpha(46 if selected else 28)
            p.setPen(QPen(halo, line_w + 1.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.setBrush(fill_c)
            p.drawPolygon(poly)
            p.setPen(QPen(line_color, line_w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(poly)
            if self._mode == "measure" or selected:
                p.setPen(QPen(line_color, 1.3))
                p.setBrush(QColor("#FFFFFF"))
                r = 3.6 if selected else 2.6
                for wp in wpts:
                    p.drawEllipse(wp, r, r)
            _, _, (cx, cy) = calc_polygon_metrics(pts)
            wcent = self._full_to_widget(cx, cy)
            self._draw_measure_label_pill(p, lbl, wcent.x(), wcent.y(), line_color, selected=selected)
            return

        # Default: line
        x1, y1, x2, y2 = m["x1"], m["y1"], m["x2"], m["y2"]
        wp1 = self._full_to_widget(x1, y1)
        wp2 = self._full_to_widget(x2, y2)
        dist_w = math.hypot(wp2.x() - wp1.x(), wp2.y() - wp1.y())
        style = str(m.get("style", "ticks"))
        pen_style = Qt.DashLine if style == "dashed" else Qt.SolidLine

        p.setPen(QPen(halo, line_w + 1.2, pen_style, Qt.RoundCap))
        p.drawLine(wp1, wp2)
        p.setPen(QPen(line_color, line_w, pen_style, Qt.RoundCap))
        p.drawLine(wp1, wp2)

        if dist_w > 4:
            if style == "arrows":
                self._draw_q_arrowhead(p, wp2, wp1, line_color, halo, line_w, style="solid")
                self._draw_q_arrowhead(p, wp1, wp2, line_color, halo, line_w, style="solid")
            elif style == "dots":
                r_dot = max(2.4, 2.2 * w_mult)
                for wp in (wp1, wp2):
                    p.setPen(QPen(halo, 1.0))
                    p.setBrush(line_color)
                    p.drawEllipse(wp, r_dot, r_dot)
            else:
                tick_r = max(3.5, 4.0 * w_mult)
                nx = -(wp2.y() - wp1.y()) / dist_w * tick_r
                ny = (wp2.x() - wp1.x()) / dist_w * tick_r
                for wp in (wp1, wp2):
                    p.setPen(QPen(halo, line_w + 1.2, Qt.SolidLine, Qt.RoundCap))
                    p.drawLine(QPointF(wp.x() - nx, wp.y() - ny), QPointF(wp.x() + nx, wp.y() + ny))
                    p.setPen(QPen(line_color, line_w, Qt.SolidLine, Qt.RoundCap))
                    p.drawLine(QPointF(wp.x() - nx, wp.y() - ny), QPointF(wp.x() + nx, wp.y() + ny))

        if self._mode == "measure" or selected:
            p.setPen(QPen(line_color, 1.3))
            p.setBrush(QColor("#FFFFFF"))
            r = 3.6 if selected else 2.6
            p.drawEllipse(wp1, r, r)
            p.drawEllipse(wp2, r, r)

        mx = (wp1.x() + wp2.x()) / 2.0
        my = (wp1.y() + wp2.y()) / 2.0 - 13
        self._draw_measure_label_pill(p, lbl, mx, my, line_color, selected=selected)

    def _draw_annotation_item(self, p, a, selected=False, annot_idx=-1):
        kind = a["kind"]
        fg = QColor(a.get("color", "#F5C518"))
        rgb = (fg.red(), fg.green(), fg.blue())
        light_fg = is_light_rgb(rgb)
        halo = QColor(20, 20, 22, 210) if light_fg else QColor(248, 248, 246, 210)
        fscale = float(a.get("font_scale", 1.0))
        sx = float(a.get("scale_x", 1.0))
        sy = float(a.get("scale_y", 1.0))
        with_bg = bool(a.get("bg", True))
        txt = a.get("text", "")

        pt_size = max(8, int(round(10.5 * fscale)))
        fw_key = str(a.get("font_weight", "normal")).lower()
        q_weight = QFont.Light if fw_key == "light" else (QFont.Bold if fw_key == "bold" else QFont.Normal)
        font = QFont("Microsoft YaHei UI", pt_size, q_weight)
        p.setFont(font)
        fm = p.fontMetrics()

        if kind == "arrow":
            wtail = self._full_to_widget(a["tx"], a["ty"])
            wtip = self._full_to_widget(a["x"], a["y"])
            dx, dy = wtip.x() - wtail.x(), wtip.y() - wtail.y()
            dist = math.hypot(dx, dy)
            l_mult = float(a.get("line_width", 1.0))
            lw = (1.6 if selected else 1.25) * l_mult
            astyle = str(a.get("arrow_style", "solid"))
            pen_style = Qt.DashLine if astyle == "dashed" else Qt.SolidLine
            if dist > 4.0:
                p.setPen(QPen(halo, lw + 1.3, pen_style, Qt.RoundCap))
                p.drawLine(wtail, wtip)
                p.setPen(QPen(fg, lw, pen_style, Qt.RoundCap))
                p.drawLine(wtail, wtip)

                if astyle == "dot":
                    r_dot = max(2.6, 2.5 * l_mult)
                    p.setPen(QPen(halo, 1.0))
                    p.setBrush(fg)
                    p.drawEllipse(wtip, r_dot, r_dot)
                else:
                    head_kind = "open" if astyle == "open" else "solid"
                    self._draw_q_arrowhead(p, wtail, wtip, fg, halo, lw, style=head_kind)

            if self._mode == "annotate" or selected:
                p.setPen(QPen(fg, 1.3))
                p.setBrush(QColor("#FFFFFF"))
                r = 3.4 if selected else 2.5
                p.drawEllipse(wtail, r, r)
                p.drawEllipse(wtip, r, r)

            if txt:
                box = self._draw_annot_label(p, fm, txt, wtail, fg, halo, light_fg, with_bg, False, selected, sx=sx, sy=sy)
                if annot_idx >= 0:
                    self._annot_widget_rects[annot_idx] = box
        else:
            wp = self._full_to_widget(a["x"], a["y"])
            box = self._draw_annot_label(
                p, fm, txt, wp, fg, halo, light_fg, with_bg,
                circle_badge=(kind in ("number", "letter")),
                selected=selected, sx=sx, sy=sy,
            )
            if annot_idx >= 0:
                self._annot_widget_rects[annot_idx] = box

    def _draw_annot_label(self, p, fm, txt, center, fg, halo, light_fg, with_bg, circle_badge, selected, sx=1.0, sy=1.0):
        tw = _text_width(fm, txt)
        th = fm.height()
        if circle_badge and with_bg:
            rad = max(11.0, max(tw, th) * 0.68)
            base_w, base_h = rad * 2.0, rad * 2.0
        else:
            base_w, base_h = tw + 14.0, th + 6.0

        p.save()
        p.translate(center)
        if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
            p.scale(sx, sy)
        local_box = QRectF(-base_w / 2.0, -base_h / 2.0, base_w, base_h)
        if circle_badge and with_bg:
            p.setPen(QPen(QColor("#FFFFFF") if selected else halo, 2.0 if selected else 1.4))
            p.setBrush(fg)
            p.drawEllipse(local_box)
            p.setPen(QColor(20, 20, 22) if light_fg else QColor(250, 250, 248))
            p.drawText(local_box, Qt.AlignCenter, txt)
        else:
            if with_bg:
                bg = QColor(22, 22, 26, 215) if light_fg else QColor(250, 250, 248, 225)
                p.setPen(QPen(fg, 1.5 if selected else 1.1))
                p.setBrush(bg)
                p.drawRoundedRect(local_box, 4.0, 4.0)
                p.setPen(fg)
                p.drawText(local_box, Qt.AlignCenter, txt)
            else:
                p.setPen(halo)
                for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    p.drawText(local_box.translated(ox, oy), Qt.AlignCenter, txt)
                p.setPen(fg)
                p.drawText(local_box, Qt.AlignCenter, txt)
        p.restore()

        vis_w, vis_h = base_w * sx, base_h * sy
        outer_box = QRectF(center.x() - vis_w / 2.0, center.y() - vis_h / 2.0, vis_w, vis_h)
        # Draw 8-handle transform box when selected (corners = proportional, edges = X/Y stretch!)
        if selected:
            sel_box = outer_box.adjusted(-3, -3, 3, 3)
            p.setPen(QPen(QColor(theme.current["ACCENT_AMBER"]), 1.1, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(sel_box)
            p.setPen(QPen(QColor(theme.current["ACCENT_AMBER"]), 1.1))
            p.setBrush(QColor("#FFFFFF"))
            mx, my = sel_box.center().x(), sel_box.center().y()
            for hx, hy in (
                (sel_box.left(), sel_box.top()), (mx, sel_box.top()), (sel_box.right(), sel_box.top()),
                (sel_box.right(), my), (sel_box.right(), sel_box.bottom()), (mx, sel_box.bottom()),
                (sel_box.left(), sel_box.bottom()), (sel_box.left(), my),
            ):
                p.drawRect(QRectF(hx - 3.2, hy - 3.2, 6.4, 6.4))
        return outer_box

    def _draw_scale_bar_preview(self, p, target_rect, ref_full_w):
        resolved_um, bar_px_full = resolve_scale_bar_um(ref_full_w, self._um_per_px, self._scale_bar_um)
        if resolved_um <= 0 or bar_px_full <= 0 or target_rect.width() < 40:
            self._scale_bar_widget_rect = QRectF()
            return
        bar_px_w = (bar_px_full / max(1.0, float(ref_full_w))) * target_rect.width()
        if bar_px_w < 2.0 or bar_px_w > target_rect.width() * 0.85:
            self._scale_bar_widget_rect = QRectF()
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

        self._scale_bar_target_rect = QRectF(target_rect)
        if self._scale_bar_custom_pos is not None:
            rx, ry = self._scale_bar_custom_pos
            avail_w = max(0.0, target_rect.width() - bw)
            avail_h = max(0.0, target_rect.height() - bh)
            x1 = target_rect.left() + rx * avail_w
            y1 = target_rect.top() + ry * avail_h
        else:
            pos = self._scale_bar_pos
            x1 = (target_rect.left() + margin) if "l" in pos else (target_rect.right() - margin - bw)
            y1 = (target_rect.top() + margin) if "t" in pos else (target_rect.bottom() - margin - bh)
        box = QRectF(x1, y1, bw, bh)
        self._scale_bar_widget_rect = QRectF(box)

        bx = box.left() + (box.width() - bar_px_w) / 2.0
        by = box.bottom() - pad_y - 4
        txt_rect = QRectF(box.left(), box.top() + pad_y - 1, box.width(), th)

        if self._scale_bar_color:
            fg = QColor(self._scale_bar_color)
        else:
            fg = QColor(250, 250, 248) if self._scale_bar_style == "light" else QColor(20, 20, 22)
        light_fg = is_light_rgb((fg.red(), fg.green(), fg.blue()))

        if self._scale_bar_style == "card":
            plate = QColor(24, 24, 28, 228) if light_fg else QColor(252, 252, 250, 232)
            border = QColor(210, 210, 215, 190) if light_fg else QColor(30, 30, 32, 180)
            p.setPen(QPen(border, 1.0))
            p.setBrush(plate)
            p.drawRect(box)
            p.setPen(fg)
            p.drawText(txt_rect, Qt.AlignCenter, label)
            p.fillRect(QRectF(bx, by, bar_px_w, 3.5), fg)
        else:
            halo = QColor(20, 20, 22, 215) if light_fg else QColor(250, 250, 248, 215)
            p.setPen(halo)
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                p.drawText(txt_rect.translated(ox, oy), Qt.AlignCenter, label)
            p.setPen(fg)
            p.drawText(txt_rect, Qt.AlignCenter, label)
            p.fillRect(QRectF(bx - 1, by - 1, bar_px_w + 2, 5.5), halo)
            p.fillRect(QRectF(bx, by, bar_px_w, 3.5), fg)

        if self._hover_scale_bar or self._drag_scale_bar is not None:
            p.setPen(QPen(QColor(theme.current["ACCENT_AMBER"]), 1.2, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(box.adjusted(-2, -2, 2, 2))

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
