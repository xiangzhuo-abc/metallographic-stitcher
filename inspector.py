"""
Collapsible Right-Side Metallography Inspector Panel (268px).
Includes all core UX upgrades:
- Saveable calibration presets + persistent custom um/px + um/mm calibration dialog
- Interactive per-row measurement list (click highlight, double-click rename, single delete) + Show/Hide toggle
- Precision +/-0.1 deg angle spinbox + bidirectional 90 deg rotate + live level guide
- Press-and-hold Before/After compare button + double-click reset sliders + 30ms debounce
"""
import os
import sys
import json
import math
import importlib
from PyQt5.QtCore import Qt, QEvent, QObject, QTimer, QSize, QRectF, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QPainterPath
from PyQt5.QtWidgets import (
    QFrame, QWidget, QLabel, QPushButton, QComboBox, QDoubleSpinBox,
    QSlider, QScrollArea, QVBoxLayout, QHBoxLayout, QInputDialog,
    QMessageBox, QDialog, QCheckBox, QDialogButtonBox, QColorDialog
)

import theme
from i18n import tr, is_en, translate_preset_name, canonical_preset_key
from widgets import ToggleSwitch, make_icon
from stitch_core import format_length_um, normalize_measurement, normalize_annotation
from analysis_core import measure_display_value

PALETTE_SWATCHES = [
    ("#141416", "col.black"),
    ("#FAFAFA", "col.white"),
    ("#F5C518", "col.yellow"),
    ("#E53935", "col.red"),
    ("#00C853", "col.green"),
    ("#1E88E5", "col.blue"),
]


_COLOR_DIALOG_ZH_MAP = {
    "basic colors": "基本颜色",
    "custom colors": "自定义颜色",
    "hue:": "色调：",
    "sat:": "饱和度：",
    "val:": "亮度：",
    "red:": "红：",
    "green:": "绿：",
    "blue:": "蓝：",
    "alpha channel:": "透明度：",
    "html:": "色值：",
    "pick screen color": "屏幕取色",
    "add to custom colors": "添加到自定义颜色",
    "ok": "确定",
    "cancel": "取消",
    "基本颜色(b)": "基本颜色",
    "自定义颜色(c)": "自定义颜色",
    "色调(e)：": "色调：",
    "饱和度(s)：": "饱和度：",
    "亮度(v)：": "亮度：",
    "红色(r)：": "红：",
    "绿色(g)：": "绿：",
    "蓝色(u)：": "蓝：",
    "alpha通道(a)：": "透明度：",
    "添加到自定义颜色(a)": "添加到自定义颜色",
}


def _localize_color_dialog(dlg):
    """Localize QColorDialog labels/buttons to active language regardless of Qt .qm bundling."""
    if is_en():
        return
    for w in dlg.findChildren((QLabel, QPushButton)):
        raw = w.text()
        if not raw:
            continue
        key = raw.replace("&", "").strip().lower()
        if key in _COLOR_DIALOG_ZH_MAP:
            w.setText(_COLOR_DIALOG_ZH_MAP[key])


def _localize_color_dialog_zh(dlg):
    """Backward-compatible helper that forces Chinese localization on a QColorDialog."""
    for w in dlg.findChildren((QLabel, QPushButton)):
        raw = w.text()
        if not raw:
            continue
        key = raw.replace("&", "").strip().lower()
        if key in _COLOR_DIALOG_ZH_MAP:
            w.setText(_COLOR_DIALOG_ZH_MAP[key])


class ColorSwatchBar(QWidget):
    """Compact row of high-contrast circular swatches + custom color picker button."""
    color_changed = pyqtSignal(str)

    def __init__(self, initial_color="#141416", swatches=None, parent=None):
        super().__init__(parent)
        self._swatches = list(swatches or PALETTE_SWATCHES)
        self._color = str(initial_color).upper()
        self._buttons = []

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        for hex_c, tip_key in self._swatches:
            btn = QPushButton()
            btn.setFocusPolicy(Qt.NoFocus)
            btn.setFixedSize(20, 20)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(f"{tr(tip_key)} ({hex_c})")
            btn.clicked.connect(lambda _=False, c=hex_c: self.set_color(c, emit=True))
            lay.addWidget(btn)
            self._buttons.append((btn, hex_c.upper(), tip_key))

        self._btn_custom = QPushButton("…")
        self._btn_custom.setFocusPolicy(Qt.NoFocus)
        self._btn_custom.setFixedSize(22, 20)
        self._btn_custom.setCursor(Qt.PointingHandCursor)
        self._btn_custom.setToolTip(tr("ins.custom_color_tip"))
        self._btn_custom.clicked.connect(self._pick_custom)
        lay.addWidget(self._btn_custom)
        lay.addStretch()
        self.apply_theme()

    def retranslate_ui(self):
        for btn, hex_c, tip_key in self._buttons:
            btn.setToolTip(f"{tr(tip_key)} ({hex_c})")
        self._btn_custom.setToolTip(tr("ins.custom_color_tip"))

    def color(self):
        return self._color

    def set_color(self, hex_color, emit=False):
        nc = str(hex_color).upper()
        changed = (nc != self._color)
        self._color = nc
        self.apply_theme()
        if emit and changed:
            self.color_changed.emit(self._color)

    def _pick_custom(self):
        dlg = QColorDialog(QColor(self._color), self)
        dlg.setWindowTitle(tr("ins.pick_color"))
        dlg.setOption(QColorDialog.DontUseNativeDialog, True)
        _localize_color_dialog(dlg)
        t = theme.current
        dlg.setStyleSheet(theme.build_stylesheet(t))
        theme.enable_windows_titlebar_theme(dlg.winId(), dark=t["is_dark"])
        if dlg.exec_() == QDialog.Accepted:
            c = dlg.currentColor()
            if c.isValid():
                self.set_color(c.name().upper(), emit=True)

    def apply_theme(self):
        t = theme.current
        in_presets = False
        for btn, hex_c, _ in self._buttons:
            sel = (hex_c == self._color)
            if sel:
                in_presets = True
            bd = t["ACCENT_AMBER"] if sel else t["BORDER_STRONG"]
            bw = "2.5px" if sel else "1px"
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {hex_c}; border: {bw} solid {bd}; border-radius: 10px; }}"
            )
        if not in_presets:
            self._btn_custom.setStyleSheet(
                f"QPushButton {{ background-color: {self._color}; color: {t['TEXT_PRIMARY']}; "
                f"border: 2px solid {t['ACCENT_AMBER']}; border-radius: 5px; font-weight: 700; font-size: 11px; }}"
            )
        else:
            self._btn_custom.setStyleSheet(
                f"QPushButton {{ background-color: {t['BG_INPUT']}; color: {t['TEXT_SECONDARY']}; "
                f"border: 1px solid {t['BORDER_BUTTON']}; border-radius: 5px; font-size: 11px; }}"
                f"QPushButton:hover {{ border-color: {t['BORDER_STRONG']}; color: {t['TEXT_PRIMARY']}; }}"
            )

_APP_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
_APPDATA_ROOT = os.environ.get("APPDATA") or os.path.expanduser("~")
_USER_CFG_DIR = os.path.join(_APPDATA_ROOT, "金相显微拼图工作台")
PRESETS_FILE = os.path.join(_USER_CFG_DIR, "calibration_presets.json")
_LEGACY_PRESETS_FILE = os.path.join(_APP_DIR, "calibration_presets.json")
DEFAULT_PRESETS = {
    "自定义": 0.0,
    "5X 物镜": 0.90,
    "10X 物镜": 0.45,
    "20X 物镜": 0.225,
    "50X 物镜": 0.09,
}


def _h_line():
    f = QFrame()
    f.setObjectName("SectionDivider")
    return f


class MiniHistogramWidget(QWidget):
    """Compact 44px real-time luminance histogram (zero chrome clutter)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(44)
        self._bins = [0.0] * 64
        self.setToolTip(tr("ins.hist_tip"))

    def retranslate_ui(self):
        self.setToolTip(tr("ins.hist_tip"))

    def set_bins(self, bins):
        if bins and len(bins) >= 4:
            self._bins = [max(0.0, min(1.0, float(v))) for v in bins]
        else:
            self._bins = [0.0] * 64
        self.update()

    def apply_theme(self):
        self.update()

    def paintEvent(self, event):
        t = theme.current
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        r = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        p.setPen(QPen(QColor(t["BORDER_HAIRLINE"]), 1.0))
        p.setBrush(QColor(t["BG_SURFACE"]))
        p.drawRoundedRect(r, 5.0, 5.0)

        n = len(self._bins)
        if n > 1 and any(v > 0.0 for v in self._bins):
            pad_x, pad_y = 4.0, 4.0
            iw = max(1.0, w - pad_x * 2.0)
            ih = max(1.0, h - pad_y * 2.0)
            base_y = h - pad_y
            path = QPainterPath()
            path.moveTo(pad_x, base_y)
            for i, v in enumerate(self._bins):
                x = pad_x + (i / float(n - 1)) * iw
                y = base_y - v * ih
                path.lineTo(x, y)
            path.lineTo(pad_x + iw, base_y)
            path.closeSubpath()

            fill_c = QColor(t["ACCENT_AMBER"])
            fill_c.setAlpha(68)
            p.setPen(Qt.NoPen)
            p.setBrush(fill_c)
            p.drawPath(path)

            line_p = QPainterPath()
            for i, v in enumerate(self._bins):
                x = pad_x + (i / float(n - 1)) * iw
                y = base_y - v * ih
                if i == 0:
                    line_p.moveTo(x, y)
                else:
                    line_p.lineTo(x, y)
            p.setPen(QPen(QColor(t["ACCENT_AMBER"]), 1.2))
            p.setBrush(Qt.NoBrush)
            p.drawPath(line_p)
        p.end()


class ResettableSlider(QSlider):
    """QSlider that resets to its default value on double-click."""
    reset_triggered = pyqtSignal()

    def __init__(self, orientation, default_val=0, parent=None):
        super().__init__(orientation, parent)
        self._default_val = default_val
        self.setToolTip(tr("ins.slider_reset_tip"))

    def retranslate_ui(self):
        self.setToolTip(tr("ins.slider_reset_tip"))

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self.value() != self._default_val:
                self.setValue(self._default_val)
                self.reset_triggered.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class CalibrationDialog(QDialog):
    """Clean dialog for line-based calibration supporting um / mm units and auto-removing reference line."""

    def __init__(self, dist_px, line_label, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("cal.title"))
        self.setFixedWidth(320)
        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        info = QLabel(f"{line_label} · {dist_px:.1f} px")
        info.setWordWrap(True)
        lay.addWidget(info)

        row = QHBoxLayout()
        self.spin_val = QDoubleSpinBox()
        self.spin_val.setRange(0.01, 1e6)
        self.spin_val.setDecimals(3)
        self.spin_val.setValue(1.0)
        self.combo_unit = QComboBox()
        self.combo_unit.addItems(["mm", "μm"])
        row.addWidget(self.spin_val, 1)
        row.addWidget(self.combo_unit)
        lay.addLayout(row)

        self.chk_remove = QCheckBox(tr("cal.remove_ref"))
        self.chk_remove.setChecked(True)
        lay.addWidget(self.chk_remove)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        if btns.button(QDialogButtonBox.Ok):
            btns.button(QDialogButtonBox.Ok).setText(tr("dlg.ok"))
        if btns.button(QDialogButtonBox.Cancel):
            btns.button(QDialogButtonBox.Cancel).setText(tr("dlg.cancel"))
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

        t = theme.current
        self.setStyleSheet(theme.build_stylesheet(t))
        theme.enable_windows_titlebar_theme(self.winId(), dark=t["is_dark"])

    def physical_um(self):
        v = float(self.spin_val.value())
        return v * 1000.0 if self.combo_unit.currentText() == "mm" else v


class _WheelGuard(QObject):
    """Ignore wheel events on embedded combo/spin/slider controls so QScrollArea scrolls smoothly without accidental edits."""
    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel:
            event.ignore()
            return True
        return False


class MeasurementItemRow(QFrame):
    """Single compact measurement/annotation row: click highlight, eye toggle, edit rename, × delete."""
    clicked = pyqtSignal(int)
    toggle_visible_requested = pyqtSignal(int)
    rename_requested = pyqtSignal(int)
    delete_requested = pyqtSignal(int)

    def __init__(self, idx, label, value_text, selected=False, item_visible=True, parent=None):
        super().__init__(parent)
        self.idx = idx
        self._selected = selected
        self._item_visible = bool(item_visible)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(26)
        self.setToolTip(tr("ins.item_row_tip"))

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 0, 4, 0)
        lay.setSpacing(3)

        self._lbl_name = QLabel(label)
        self._lbl_val = QLabel(value_text)
        self._lbl_val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self._btn_vis = QPushButton()
        self._btn_vis.setFocusPolicy(Qt.NoFocus)
        self._btn_vis.setFixedSize(18, 18)
        self._btn_vis.setIconSize(QSize(12, 12))
        self._btn_vis.setCursor(Qt.PointingHandCursor)
        self._btn_vis.setToolTip(tr("ins.item_hide_tip") if self._item_visible else tr("ins.item_show_tip"))
        self._btn_vis.clicked.connect(lambda: self.toggle_visible_requested.emit(self.idx))

        self._btn_edit = QPushButton()
        self._btn_edit.setFocusPolicy(Qt.NoFocus)
        self._btn_edit.setFixedSize(18, 18)
        self._btn_edit.setIconSize(QSize(11, 11))
        self._btn_edit.setCursor(Qt.PointingHandCursor)
        self._btn_edit.setToolTip(tr("ins.item_edit_tip"))
        self._btn_edit.clicked.connect(lambda: self.rename_requested.emit(self.idx))

        self._btn_del = QPushButton("×")
        self._btn_del.setFocusPolicy(Qt.NoFocus)
        self._btn_del.setFixedSize(18, 18)
        self._btn_del.setCursor(Qt.PointingHandCursor)
        self._btn_del.setToolTip(tr("ins.item_del_tip"))
        self._btn_del.clicked.connect(lambda: self.delete_requested.emit(self.idx))

        lay.addWidget(self._lbl_name)
        lay.addWidget(self._lbl_val, 1)
        lay.addWidget(self._btn_vis)
        lay.addWidget(self._btn_edit)
        lay.addWidget(self._btn_del)
        self.apply_theme()

    def retranslate_ui(self):
        self.setToolTip(tr("ins.item_row_tip"))
        self._btn_vis.setToolTip(tr("ins.item_hide_tip") if self._item_visible else tr("ins.item_show_tip"))
        self._btn_edit.setToolTip(tr("ins.item_edit_tip"))
        self._btn_del.setToolTip(tr("ins.item_del_tip"))

    def update_row(self, idx, label, value_text, selected, item_visible):
        self.idx = idx
        self._lbl_name.setText(label)
        self._lbl_val.setText(value_text)
        vis = bool(item_visible)
        if self._selected != bool(selected) or self._item_visible != vis:
            self._selected = bool(selected)
            self._item_visible = vis
            self._btn_vis.setToolTip(tr("ins.item_hide_tip") if vis else tr("ins.item_show_tip"))
            self.apply_theme()

    def apply_theme(self):
        t = theme.current
        bg = t["BG_ACTIVE_ROW"] if self._selected else "transparent"
        border = t["ACCENT_AMBER"] if self._selected else "transparent"
        self.setStyleSheet(
            f"MeasurementItemRow {{ background-color: {bg}; border: 1px solid {border}; border-radius: 4px; }}"
        )
        name_c = t["TEXT_MUTED"] if not self._item_visible else (t["ACCENT_AMBER"] if self._selected else t["TEXT_PRIMARY"])
        val_c = t["TEXT_MUTED"] if not self._item_visible else t["TEXT_SECONDARY"]
        self._lbl_name.setStyleSheet(
            f"color: {name_c}; font-size: 11px; font-weight: 600; background: transparent; border: none;"
        )
        self._lbl_val.setStyleSheet(
            f"color: {val_c}; font-family: {theme.FONT_MONO}; font-size: 10px; background: transparent; border: none;"
        )
        icon_c = t["TEXT_MUTED"] if not self._item_visible else t["TEXT_SECONDARY"]
        self._btn_vis.setIcon(make_icon("eye" if self._item_visible else "eye_off", icon_c, 12))
        self._btn_edit.setIcon(make_icon("edit", t["TEXT_MUTED"], 11))
        subtle_css = (
            f"QPushButton {{ background: transparent; border: none; border-radius: 3px; }}"
            f"QPushButton:hover {{ background-color: {t['BG_RAISED']}; }}"
        )
        self._btn_vis.setStyleSheet(subtle_css)
        self._btn_edit.setStyleSheet(subtle_css)
        self._btn_del.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {t['TEXT_MUTED']}; "
            f"font-size: 13px; border-radius: 3px; }}"
            f"QPushButton:hover {{ background-color: {t['DANGER_BG']}; color: {t['DANGER_TEXT']}; }}"
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.idx)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.rename_requested.emit(self.idx)


class InspectorPanel(QFrame):
    activate_tool_requested = pyqtSignal(str)                   # auto-switch canvas tool on user panel interaction
    scale_bar_changed = pyqtSignal(bool, float, int, str, str, str)  # show, um_per_px, bar_um, pos, style, color
    scale_bar_reset_pos_requested = pyqtSignal()
    adjustments_changed = pyqtSignal(int, float, float, bool, float)  # brightness, contrast, sharpness, auto_wb, clahe
    adjustments_committed = pyqtSignal()                        # fires when slider drag/reset completes
    compare_original_changed = pyqtSignal(bool)
    split_compare_changed = pyqtSignal(bool)
    angle_changed = pyqtSignal(float)                           # absolute rotation deg
    level_guide_changed = pyqtSignal(bool)
    # Measurement signals
    measurement_kind_changed = pyqtSignal(str)                  # line | angle | circle | polygon
    measurement_options_changed = pyqtSignal(str, str, float, bool)  # color, style, width, show_name
    show_measurements_changed = pyqtSignal(bool)
    select_measurement_requested = pyqtSignal(int)
    toggle_measurement_visible_requested = pyqtSignal(int)
    delete_measurement_requested = pyqtSignal(int)
    rename_measurement_requested = pyqtSignal(int, str)
    clear_measurements_requested = pyqtSignal()
    copy_measurements_requested = pyqtSignal()
    export_measurements_csv_requested = pyqtSignal()
    # Phase / porosity analysis signals
    phase_analysis_changed = pyqtSignal(bool, str, object)      # enabled, mode, threshold_or_None
    phase_otsu_requested = pyqtSignal()
    # Annotation signals
    annotation_options_changed = pyqtSignal(str, str, float, bool, str, float, float, float, str)  # kind, color, font_scale, bg, arrow_style, line_width, sx, sy, font_weight
    option_drag_started = pyqtSignal()
    option_drag_finished = pyqtSignal()
    show_annotations_changed = pyqtSignal(bool)
    select_annotation_requested = pyqtSignal(int)
    toggle_annotation_visible_requested = pyqtSignal(int)
    edit_annotation_requested = pyqtSignal(int, str)
    delete_annotation_requested = pyqtSignal(int)
    clear_annotations_requested = pyqtSignal()
    # Eraser signals
    eraser_options_changed = pyqtSignal(str, int, str)          # submode, size_level, color
    eraser_eyedropper_requested = pyqtSignal()
    eraser_undo_requested = pyqtSignal()
    eraser_clear_requested = pyqtSignal()
    ai_model_download_requested = pyqtSignal()
    # Crop & export
    crop_aspect_changed = pyqtSignal(float)                     # 0.0 = free, else w/h
    auto_valid_crop_requested = pyqtSignal()
    clear_crop_requested = pyqtSignal()
    export_requested = pyqtSignal()
    batch_export_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("InspectorPanel")
        self.setMinimumWidth(0)
        self.setMaximumWidth(292)
        self._wheel_guard = _WheelGuard(self)
        self._presets = self._load_presets()
        self._last_custom_um = 0.90
        self._measurements = []
        self._selected_meas_idx = -1
        self._meas_rows = []
        self._annotations = []
        self._selected_annot_idx = -1
        self._annot_rows = []
        self._syncing = False

        # 30ms debounce for smooth slider dragging
        self._adj_timer = QTimer(self)
        self._adj_timer.setSingleShot(True)
        self._adj_timer.setInterval(30)
        self._adj_timer.timeout.connect(self._emit_adjustments)

        # 350ms commit timer so non-drag slider edits (groove click / arrow keys) record clean undo steps
        self._adj_commit_timer = QTimer(self)
        self._adj_commit_timer.setSingleShot(True)
        self._adj_commit_timer.setInterval(350)
        self._adj_commit_timer.timeout.connect(self._on_slider_committed)

        # Auto-hide leveling crosshair guide 1.5s after user finishes nudging angle
        self._guide_timer = QTimer(self)
        self._guide_timer.setSingleShot(True)
        self._guide_timer.setInterval(1500)
        self._guide_timer.timeout.connect(lambda: self.level_guide_changed.emit(False))

        self._init_ui()
        self.apply_theme()
        self.retranslate_ui()

    def _load_presets(self):
        data = dict(DEFAULT_PRESETS)
        for fp in (_LEGACY_PRESETS_FILE, PRESETS_FILE):
            if os.path.isfile(fp):
                try:
                    with open(fp, "r", encoding="utf-8") as f:
                        saved = json.load(f)
                    if isinstance(saved, dict):
                        for k, v in saved.items():
                            ck = canonical_preset_key(k)
                            if not ck:
                                continue
                            try:
                                fv = float(v)
                                if math.isfinite(fv) and fv >= 0.0:
                                    data[ck] = fv
                            except (TypeError, ValueError):
                                continue
                except Exception:
                    pass
        return data

    def _save_presets(self):
        try:
            os.makedirs(os.path.dirname(PRESETS_FILE), exist_ok=True)
            with open(PRESETS_FILE, "w", encoding="utf-8") as f:
                json.dump(self._presets, f, ensure_ascii=False, indent=2)
        except Exception as e:
            QMessageBox.warning(self, tr("cal.save_err_title"), tr("cal.save_err_msg", err=e))

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(12, 14, 12, 14)
        lay.setSpacing(14)

        # ===== 1. 标定与比例尺 =====
        s1 = QVBoxLayout()
        s1.setSpacing(8)
        self._sec_cal = QLabel(tr("ins.sec_cal"))
        self._sec_cal.setObjectName("SectionLabel")
        s1.addWidget(self._sec_cal)

        p_row = QHBoxLayout()
        p_row.setSpacing(6)
        self._lbl_obj = QLabel(tr("ins.obj"))
        self.combo_preset = QComboBox()
        for k in self._presets:
            self.combo_preset.addItem(translate_preset_name(k), k)
        idx_5x = self.combo_preset.findData("5X 物镜")
        if idx_5x >= 0:
            self.combo_preset.setCurrentIndex(idx_5x)
        self.combo_preset.currentIndexChanged.connect(self._on_preset_changed)

        self.btn_save_preset = QPushButton("保存")
        self.btn_save_preset.setObjectName("SecondaryBtn")
        self.btn_save_preset.setFixedHeight(26)
        self.btn_save_preset.setToolTip("将当前 μm/px 另存为常用物镜预设")
        self.btn_save_preset.setCursor(Qt.PointingHandCursor)
        self.btn_save_preset.clicked.connect(self._on_save_preset)

        p_row.addWidget(self._lbl_obj)
        p_row.addWidget(self.combo_preset, 1)
        p_row.addWidget(self.btn_save_preset)
        s1.addLayout(p_row)

        u_row = QHBoxLayout()
        u_row.setSpacing(6)
        self._lbl_um = QLabel("μm/px")
        self.spin_um = QDoubleSpinBox()
        self.spin_um.setRange(0.0, 100.0)
        self.spin_um.setDecimals(5)
        self.spin_um.setSingleStep(0.01)
        self.spin_um.setValue(self._presets.get("5X 物镜", 0.90))
        self.spin_um.valueChanged.connect(self._on_um_changed)

        self.btn_cal = QPushButton("拉线标定")
        self.btn_cal.setObjectName("SecondaryBtn")
        self.btn_cal.setFixedHeight(26)
        self.btn_cal.setToolTip("按最近一条测距线的已知物理长度自动计算 μm/px")
        self.btn_cal.setCursor(Qt.PointingHandCursor)
        self.btn_cal.clicked.connect(self._on_calibrate_from_line)

        u_row.addWidget(self._lbl_um)
        u_row.addWidget(self.spin_um, 1)
        u_row.addWidget(self.btn_cal)
        s1.addLayout(u_row)

        sb_row = QHBoxLayout()
        self._lbl_sb = QLabel("比例尺")
        self.sw_scale = ToggleSwitch(checked=False)
        self.sw_scale.toggled.connect(self._emit_scale_bar)
        self.btn_reset_sb_pos = QPushButton("归位")
        self.btn_reset_sb_pos.setObjectName("GhostBtn")
        self.btn_reset_sb_pos.setCursor(Qt.PointingHandCursor)
        self.btn_reset_sb_pos.setToolTip("将自由拖动后的比例尺复位到预设角落")
        self.btn_reset_sb_pos.setVisible(False)
        self.btn_reset_sb_pos.clicked.connect(self.scale_bar_reset_pos_requested.emit)
        sb_row.addWidget(self._lbl_sb)
        sb_row.addStretch()
        sb_row.addWidget(self.btn_reset_sb_pos)
        sb_row.addWidget(self.sw_scale)
        s1.addLayout(sb_row)

        len_row = QHBoxLayout()
        len_row.setSpacing(8)
        self._lbl_sblen = QLabel("长度")
        self.combo_bar_len = QComboBox()
        for label, val in [
            ("自动", 0), ("10 μm", 10), ("20 μm", 20), ("50 μm", 50), ("100 μm", 100),
            ("200 μm", 200), ("500 μm", 500), ("1 mm", 1000), ("2 mm", 2000), ("5 mm", 5000), ("10 mm", 10000)
        ]:
            self.combo_bar_len.addItem(label, val)
        self.combo_bar_len.currentIndexChanged.connect(self._emit_scale_bar)
        len_row.addWidget(self._lbl_sblen)
        len_row.addWidget(self.combo_bar_len, 1)
        s1.addLayout(len_row)

        pos_style_row = QHBoxLayout()
        pos_style_row.setSpacing(6)
        self.combo_bar_pos = QComboBox()
        for label, val in [("右下", "br"), ("左下", "bl"), ("右上", "tr"), ("左上", "tl")]:
            self.combo_bar_pos.addItem(label, val)
        self.combo_bar_pos.setToolTip("预设停靠角落，也可在画布直接拖动比例尺")
        self.combo_bar_pos.currentIndexChanged.connect(self._emit_scale_bar)

        self.combo_bar_style = QComboBox()
        for label, val in [("底板", "card"), ("描边", "nobg")]:
            self.combo_bar_style.addItem(label, val)
        self.combo_bar_style.currentIndexChanged.connect(self._emit_scale_bar)

        pos_style_row.addWidget(self.combo_bar_pos, 1)
        pos_style_row.addWidget(self.combo_bar_style, 1)
        s1.addLayout(pos_style_row)

        sb_color_row = QHBoxLayout()
        sb_color_row.setSpacing(6)
        self._lbl_sb_color = QLabel("颜色")
        self.sb_color_bar = ColorSwatchBar("#141416")
        self.sb_color_bar.color_changed.connect(self._emit_scale_bar)
        sb_color_row.addWidget(self._lbl_sb_color)
        sb_color_row.addWidget(self.sb_color_bar, 1)
        s1.addLayout(sb_color_row)

        lay.addLayout(s1)
        lay.addWidget(_h_line())

        # ===== 2. 测距 =====
        s2 = QVBoxLayout()
        s2.setSpacing(8)
        hdr2 = QHBoxLayout()
        hdr2.setSpacing(4)
        self._sec_meas = QLabel(tr("ins.sec_meas"))
        self._sec_meas.setObjectName("SectionLabel")
        self.btn_copy_meas = QPushButton("复制")
        self.btn_copy_meas.setObjectName("GhostBtn")
        self.btn_copy_meas.setCursor(Qt.PointingHandCursor)
        self.btn_copy_meas.setToolTip("复制测量数据表到剪贴板，可直接粘贴至 Excel")
        self.btn_copy_meas.setEnabled(False)
        self.btn_copy_meas.clicked.connect(self.copy_measurements_requested.emit)
        self.btn_csv_meas = QPushButton("CSV")
        self.btn_csv_meas.setObjectName("GhostBtn")
        self.btn_csv_meas.setCursor(Qt.PointingHandCursor)
        self.btn_csv_meas.setToolTip("导出测量明细与统计汇总为 CSV 表格")
        self.btn_csv_meas.setEnabled(False)
        self.btn_csv_meas.clicked.connect(self.export_measurements_csv_requested.emit)
        self.btn_clear_meas = QPushButton("清空")
        self.btn_clear_meas.setObjectName("GhostBtn")
        self.btn_clear_meas.setCursor(Qt.PointingHandCursor)
        self.btn_clear_meas.clicked.connect(self.clear_measurements_requested.emit)
        hdr2.addWidget(self._sec_meas)
        hdr2.addStretch()
        hdr2.addWidget(self.btn_copy_meas)
        hdr2.addWidget(self.btn_csv_meas)
        hdr2.addWidget(self.btn_clear_meas)
        s2.addLayout(hdr2)

        m_kind_row = QHBoxLayout()
        m_kind_row.setSpacing(6)
        self._lbl_m_kind = QLabel("形态")
        self.combo_meas_kind = QComboBox()
        for label, val in [
            ("直线", "line"),
            ("角度", "angle"),
            ("圆直径", "circle"),
            ("多边形面积", "polygon"),
        ]:
            self.combo_meas_kind.addItem(label, val)
        self.combo_meas_kind.setToolTip("直线：拖拽或两点；角度：依次点三点；圆：圆心拖半径；多边形：逐点点击、双击或右键闭合")
        self.combo_meas_kind.currentIndexChanged.connect(self._on_meas_kind_user)
        m_kind_row.addWidget(self._lbl_m_kind)
        m_kind_row.addWidget(self.combo_meas_kind, 1)
        s2.addLayout(m_kind_row)

        show_m_row = QHBoxLayout()
        self._lbl_show_m = QLabel("显示")
        self.sw_show_meas = ToggleSwitch(checked=True)
        self.sw_show_meas.toggled.connect(self.show_measurements_changed.emit)
        self._lbl_m_name = QLabel("名称")
        self.sw_meas_name = ToggleSwitch(checked=True)
        self.sw_meas_name.setToolTip("关闭后仅显示测量数值")
        self.sw_meas_name.toggled.connect(self._on_meas_opts_user)
        show_m_row.addWidget(self._lbl_show_m)
        show_m_row.addWidget(self.sw_show_meas)
        show_m_row.addStretch()
        show_m_row.addWidget(self._lbl_m_name)
        show_m_row.addWidget(self.sw_meas_name)
        s2.addLayout(show_m_row)

        m_style_row = QHBoxLayout()
        m_style_row.setSpacing(6)
        self._lbl_m_style = QLabel("样式")
        self.combo_meas_style = QComboBox()
        for label, val in [
            ("工字端", "ticks"),
            ("双箭头", "arrows"),
            ("圆点端", "dots"),
            ("虚线", "dashed"),
        ]:
            self.combo_meas_style.addItem(label, val)
        self.combo_meas_style.currentIndexChanged.connect(self._on_meas_opts_user)
        m_style_row.addWidget(self._lbl_m_style)
        m_style_row.addWidget(self.combo_meas_style, 1)
        s2.addLayout(m_style_row)

        m_col_row = QHBoxLayout()
        m_col_row.setSpacing(6)
        self._lbl_m_color = QLabel("颜色")
        self.meas_color_bar = ColorSwatchBar(
            "#B8661B",
            swatches=[
                ("#B8661B", "col.amber"),
                ("#FAFAFA", "col.white"),
                ("#141416", "col.black"),
                ("#F5C518", "col.yellow"),
                ("#E53935", "col.red"),
                ("#00C853", "col.green"),
            ],
        )
        self.meas_color_bar.color_changed.connect(self._on_meas_opts_user)
        m_col_row.addWidget(self._lbl_m_color)
        m_col_row.addWidget(self.meas_color_bar, 1)
        s2.addLayout(m_col_row)

        m_w_row = QHBoxLayout()
        m_w_row.setSpacing(6)
        self._lbl_m_width = QLabel("线宽")
        self.sl_meas_width = ResettableSlider(Qt.Horizontal, default_val=100)
        self.sl_meas_width.setRange(50, 220)
        self.sl_meas_width.setValue(100)
        self.sl_meas_width.valueChanged.connect(self._on_meas_opts_user)
        self.sl_meas_width.sliderPressed.connect(self.option_drag_started.emit)
        self.sl_meas_width.sliderReleased.connect(self.option_drag_finished.emit)
        self._val_meas_width = QLabel("1.0×")
        m_w_row.addWidget(self._lbl_m_width)
        m_w_row.addWidget(self.sl_meas_width, 1)
        m_w_row.addWidget(self._val_meas_width)
        s2.addLayout(m_w_row)

        self._meas_box = QFrame()
        self._meas_box_lay = QVBoxLayout(self._meas_box)
        self._meas_box_lay.setContentsMargins(4, 4, 4, 4)
        self._meas_box_lay.setSpacing(2)
        self._lbl_meas_empty = QLabel("暂无测距")
        self._lbl_meas_empty.setAlignment(Qt.AlignCenter)
        self._meas_box_lay.addWidget(self._lbl_meas_empty)
        s2.addWidget(self._meas_box)

        lay.addLayout(s2)
        lay.addWidget(_h_line())

        # ===== 2b. 标注 =====
        s_ann = QVBoxLayout()
        s_ann.setSpacing(8)
        hdr_ann = QHBoxLayout()
        self._sec_annot = QLabel(tr("ins.sec_annot"))
        self._sec_annot.setObjectName("SectionLabel")
        self.btn_clear_annot = QPushButton(tr("sb.clear"))
        self.btn_clear_annot.setObjectName("GhostBtn")
        self.btn_clear_annot.setCursor(Qt.PointingHandCursor)
        self.btn_clear_annot.setEnabled(False)
        self.btn_clear_annot.clicked.connect(self.clear_annotations_requested.emit)
        hdr_ann.addWidget(self._sec_annot)
        hdr_ann.addStretch()
        hdr_ann.addWidget(self.btn_clear_annot)
        s_ann.addLayout(hdr_ann)

        ann_top = QHBoxLayout()
        ann_top.setSpacing(6)
        self._lbl_ann_kind = QLabel("类型")
        self.combo_annot_kind = QComboBox()
        for label, val in [
            ("文字", "text"),
            ("数字", "number"),
            ("字母", "letter"),
            ("箭头", "arrow"),
        ]:
            self.combo_annot_kind.addItem(label, val)
        self.combo_annot_kind.currentIndexChanged.connect(self._on_annot_opts_user)
        ann_top.addWidget(self._lbl_ann_kind)
        ann_top.addWidget(self.combo_annot_kind, 1)
        s_ann.addLayout(ann_top)

        self._arrow_opt_widget = QWidget()
        ao_lay = QVBoxLayout(self._arrow_opt_widget)
        ao_lay.setContentsMargins(0, 2, 0, 2)
        ao_lay.setSpacing(8)
        ao_s_row = QHBoxLayout()
        ao_s_row.setSpacing(6)
        self._lbl_arrow_style = QLabel("箭头")
        self.combo_arrow_style = QComboBox()
        for label, val in [
            ("实心", "solid"),
            ("开放 V 形", "open"),
            ("虚线", "dashed"),
            ("圆点", "dot"),
        ]:
            self.combo_arrow_style.addItem(label, val)
        self.combo_arrow_style.currentIndexChanged.connect(self._on_annot_opts_user)
        ao_s_row.addWidget(self._lbl_arrow_style)
        ao_s_row.addWidget(self.combo_arrow_style, 1)
        ao_lay.addLayout(ao_s_row)

        ao_w_row = QHBoxLayout()
        ao_w_row.setSpacing(6)
        self._lbl_arrow_lw = QLabel("粗细")
        self.sl_annot_lw = ResettableSlider(Qt.Horizontal, default_val=100)
        self.sl_annot_lw.setRange(50, 220)
        self.sl_annot_lw.setValue(100)
        self.sl_annot_lw.valueChanged.connect(self._on_annot_opts_user)
        self.sl_annot_lw.sliderPressed.connect(self.option_drag_started.emit)
        self.sl_annot_lw.sliderReleased.connect(self.option_drag_finished.emit)
        self._val_annot_lw = QLabel("1.0×")
        ao_w_row.addWidget(self._lbl_arrow_lw)
        ao_w_row.addWidget(self.sl_annot_lw, 1)
        ao_w_row.addWidget(self._val_annot_lw)
        ao_lay.addLayout(ao_w_row)
        self._arrow_opt_widget.setVisible(False)
        s_ann.addWidget(self._arrow_opt_widget)

        ann_col_row = QHBoxLayout()
        ann_col_row.setSpacing(6)
        self._lbl_ann_color = QLabel("颜色")
        self.annot_color_bar = ColorSwatchBar("#F5C518")
        self.annot_color_bar.color_changed.connect(self._on_annot_opts_user)
        ann_col_row.addWidget(self._lbl_ann_color)
        ann_col_row.addWidget(self.annot_color_bar, 1)
        s_ann.addLayout(ann_col_row)

        ann_fw_row = QHBoxLayout()
        ann_fw_row.setSpacing(6)
        self._lbl_ann_fw = QLabel("字重")
        self.combo_annot_weight = QComboBox()
        for label, val in [
            ("细体", "light"),
            ("常规", "normal"),
            ("粗体", "bold"),
        ]:
            self.combo_annot_weight.addItem(label, val)
        self.combo_annot_weight.setCurrentIndex(1)
        self.combo_annot_weight.currentIndexChanged.connect(self._on_annot_opts_user)
        ann_fw_row.addWidget(self._lbl_ann_fw)
        ann_fw_row.addWidget(self.combo_annot_weight, 1)
        s_ann.addLayout(ann_fw_row)

        ann_size_row = QHBoxLayout()
        ann_size_row.setSpacing(6)
        self._lbl_ann_size = QLabel("等比")
        self.sl_annot_size = ResettableSlider(Qt.Horizontal, default_val=100)
        self.sl_annot_size.setRange(40, 400)
        self.sl_annot_size.setValue(100)
        self.sl_annot_size.valueChanged.connect(self._on_annot_opts_user)
        self.sl_annot_size.sliderPressed.connect(self.option_drag_started.emit)
        self.sl_annot_size.sliderReleased.connect(self.option_drag_finished.emit)
        self._val_annot_size = QLabel("1.0×")
        ann_size_row.addWidget(self._lbl_ann_size)
        ann_size_row.addWidget(self.sl_annot_size, 1)
        ann_size_row.addWidget(self._val_annot_size)
        s_ann.addLayout(ann_size_row)

        ann_sx_row = QHBoxLayout()
        ann_sx_row.setSpacing(6)
        self._lbl_ann_sx = QLabel("横宽")
        self.sl_annot_sx = ResettableSlider(Qt.Horizontal, default_val=100)
        self.sl_annot_sx.setRange(30, 400)
        self.sl_annot_sx.setValue(100)
        self.sl_annot_sx.valueChanged.connect(self._on_annot_opts_user)
        self.sl_annot_sx.sliderPressed.connect(self.option_drag_started.emit)
        self.sl_annot_sx.sliderReleased.connect(self.option_drag_finished.emit)
        self._val_annot_sx = QLabel("1.0×")
        ann_sx_row.addWidget(self._lbl_ann_sx)
        ann_sx_row.addWidget(self.sl_annot_sx, 1)
        ann_sx_row.addWidget(self._val_annot_sx)
        s_ann.addLayout(ann_sx_row)

        ann_sy_row = QHBoxLayout()
        ann_sy_row.setSpacing(6)
        self._lbl_ann_sy = QLabel("纵高")
        self.sl_annot_sy = ResettableSlider(Qt.Horizontal, default_val=100)
        self.sl_annot_sy.setRange(30, 400)
        self.sl_annot_sy.setValue(100)
        self.sl_annot_sy.valueChanged.connect(self._on_annot_opts_user)
        self.sl_annot_sy.sliderPressed.connect(self.option_drag_started.emit)
        self.sl_annot_sy.sliderReleased.connect(self.option_drag_finished.emit)
        self._val_annot_sy = QLabel("1.0×")
        ann_sy_row.addWidget(self._lbl_ann_sy)
        ann_sy_row.addWidget(self.sl_annot_sy, 1)
        ann_sy_row.addWidget(self._val_annot_sy)
        s_ann.addLayout(ann_sy_row)

        ann_sw_row = QHBoxLayout()
        self._lbl_ann_bg = QLabel("底框/徽章")
        self.sw_annot_bg = ToggleSwitch(checked=True)
        self.sw_annot_bg.toggled.connect(self._on_annot_opts_user)
        self._lbl_show_ann = QLabel("显示")
        self.sw_show_annot = ToggleSwitch(checked=True)
        self.sw_show_annot.toggled.connect(self.show_annotations_changed.emit)
        ann_sw_row.addWidget(self._lbl_ann_bg)
        ann_sw_row.addWidget(self.sw_annot_bg)
        ann_sw_row.addStretch()
        ann_sw_row.addWidget(self._lbl_show_ann)
        ann_sw_row.addWidget(self.sw_show_annot)
        s_ann.addLayout(ann_sw_row)

        self._annot_box = QFrame()
        self._annot_box_lay = QVBoxLayout(self._annot_box)
        self._annot_box_lay.setContentsMargins(4, 4, 4, 4)
        self._annot_box_lay.setSpacing(2)
        self._lbl_annot_empty = QLabel("暂无标注")
        self._lbl_annot_empty.setAlignment(Qt.AlignCenter)
        self._annot_box_lay.addWidget(self._lbl_annot_empty)
        s_ann.addWidget(self._annot_box)

        lay.addLayout(s_ann)
        lay.addWidget(_h_line())

        # ===== 2c. 橡皮擦 =====
        s_er = QVBoxLayout()
        s_er.setSpacing(8)
        hdr_er = QHBoxLayout()
        self._sec_eraser = QLabel(tr("ins.sec_eraser"))
        self._sec_eraser.setObjectName("SectionLabel")
        self._lbl_eraser_count = QLabel("")
        self._lbl_eraser_count.setVisible(False)
        self.btn_undo_eraser = QPushButton(tr("ins.undo"))
        self.btn_undo_eraser.setObjectName("GhostBtn")
        self.btn_undo_eraser.setCursor(Qt.PointingHandCursor)
        self.btn_undo_eraser.setEnabled(False)
        self.btn_undo_eraser.clicked.connect(self.eraser_undo_requested.emit)
        self.btn_clear_eraser = QPushButton(tr("sb.clear"))
        self.btn_clear_eraser.setObjectName("GhostBtn")
        self.btn_clear_eraser.setCursor(Qt.PointingHandCursor)
        self.btn_clear_eraser.setEnabled(False)
        self.btn_clear_eraser.clicked.connect(self.eraser_clear_requested.emit)
        hdr_er.addWidget(self._sec_eraser)
        hdr_er.addSpacing(4)
        hdr_er.addWidget(self._lbl_eraser_count)
        hdr_er.addStretch()
        hdr_er.addWidget(self.btn_undo_eraser)
        hdr_er.addWidget(self.btn_clear_eraser)
        s_er.addLayout(hdr_er)

        er_mode_row = QHBoxLayout()
        er_mode_row.setSpacing(6)
        self._lbl_er_mode = QLabel("模式")
        self.combo_eraser_mode = QComboBox()
        self.combo_eraser_mode.addItem("智能修补", "inpaint")
        try:
            ai_mod = importlib.import_module("ai_inpaint")
            can_ai = ai_mod.can_use_ai_eraser() if hasattr(ai_mod, "can_use_ai_eraser") else ai_mod.has_ai_runtime()
            if can_ai:
                self.combo_eraser_mode.addItem("AI 修补", "lama")
        except Exception:
            pass
        self.combo_eraser_mode.addItem("纯色覆盖", "color")
        self.combo_eraser_mode.currentIndexChanged.connect(self._on_eraser_mode_user)
        er_mode_row.addWidget(self._lbl_er_mode)
        er_mode_row.addWidget(self.combo_eraser_mode, 1)
        s_er.addLayout(er_mode_row)

        er_sz_row = QHBoxLayout()
        er_sz_row.setSpacing(6)
        self._lbl_er_sz = QLabel("画笔")
        self.sl_eraser_size = ResettableSlider(Qt.Horizontal, default_val=22)
        self.sl_eraser_size.setRange(4, 120)
        self.sl_eraser_size.setValue(22)
        self.sl_eraser_size.valueChanged.connect(self._on_eraser_opts_user)
        self._val_eraser_size = QLabel("22")
        er_sz_row.addWidget(self._lbl_er_sz)
        er_sz_row.addWidget(self.sl_eraser_size, 1)
        er_sz_row.addWidget(self._val_eraser_size)
        s_er.addLayout(er_sz_row)

        self._er_color_widget = QWidget()
        er_col_lay = QHBoxLayout(self._er_color_widget)
        er_col_lay.setContentsMargins(0, 0, 0, 0)
        er_col_lay.setSpacing(4)
        self.eraser_color_bar = ColorSwatchBar(
            "#FFFFFF",
            swatches=[("#FFFFFF", "col.white"), ("#000000", "col.black"), ("#C8C8C8", "col.lgray"), ("#808080", "col.mgray")],
        )
        self.eraser_color_bar.color_changed.connect(self._on_eraser_opts_user)
        self.btn_eyedropper = QPushButton("吸管")
        self.btn_eyedropper.setObjectName("SecondaryBtn")
        self.btn_eyedropper.setFixedHeight(24)
        self.btn_eyedropper.setCursor(Qt.PointingHandCursor)
        self.btn_eyedropper.setToolTip("在画布上点击吸取背景色作为覆盖颜色")
        self.btn_eyedropper.clicked.connect(self.eraser_eyedropper_requested.emit)
        er_col_lay.addWidget(self.eraser_color_bar, 1)
        er_col_lay.addWidget(self.btn_eyedropper)
        self._er_color_widget.setVisible(False)
        s_er.addWidget(self._er_color_widget)

        lay.addLayout(s_er)
        lay.addWidget(_h_line())

        # ===== 3. 旋转校直与框选 =====
        s2b = QVBoxLayout()
        s2b.setSpacing(8)
        self._sec_rot_crop = QLabel(tr("ins.sec_rot_crop"))
        self._sec_rot_crop.setObjectName("SectionLabel")
        s2b.addWidget(self._sec_rot_crop)

        ang_row = QHBoxLayout()
        ang_row.setSpacing(4)
        self.btn_ang_minus = QPushButton("-0.1°")
        self.btn_ang_minus.setObjectName("SecondaryBtn")
        self.btn_ang_minus.setFixedHeight(26)
        self.btn_ang_minus.setCursor(Qt.PointingHandCursor)
        self.btn_ang_minus.clicked.connect(lambda: self._nudge_angle(-0.1))

        self.spin_angle = QDoubleSpinBox()
        self.spin_angle.setRange(-180.0, 180.0)
        self.spin_angle.setDecimals(1)
        self.spin_angle.setSingleStep(0.1)
        self.spin_angle.setSuffix("°")
        self.spin_angle.setValue(0.0)
        self.spin_angle.valueChanged.connect(self._on_angle_spin_changed)

        self.btn_ang_plus = QPushButton("+0.1°")
        self.btn_ang_plus.setObjectName("SecondaryBtn")
        self.btn_ang_plus.setFixedHeight(26)
        self.btn_ang_plus.setCursor(Qt.PointingHandCursor)
        self.btn_ang_plus.clicked.connect(lambda: self._nudge_angle(0.1))

        ang_row.addWidget(self.btn_ang_minus)
        ang_row.addWidget(self.spin_angle, 1)
        ang_row.addWidget(self.btn_ang_plus)
        s2b.addLayout(ang_row)

        rot_row = QHBoxLayout()
        rot_row.setSpacing(6)
        self.btn_rot_ccw = QPushButton("↺ 90°")
        self.btn_rot_ccw.setObjectName("SecondaryBtn")
        self.btn_rot_ccw.setFixedHeight(26)
        self.btn_rot_ccw.setCursor(Qt.PointingHandCursor)
        self.btn_rot_ccw.clicked.connect(lambda: self._nudge_angle(90.0))

        self.btn_rot_cw = QPushButton("↻ 90°")
        self.btn_rot_cw.setObjectName("SecondaryBtn")
        self.btn_rot_cw.setFixedHeight(26)
        self.btn_rot_cw.setCursor(Qt.PointingHandCursor)
        self.btn_rot_cw.clicked.connect(lambda: self._nudge_angle(-90.0))

        self.btn_rot_reset = QPushButton("归零")
        self.btn_rot_reset.setObjectName("GhostBtn")
        self.btn_rot_reset.setCursor(Qt.PointingHandCursor)
        self.btn_rot_reset.setEnabled(False)
        self.btn_rot_reset.clicked.connect(lambda: self._set_angle_user(0.0))

        rot_row.addWidget(self.btn_rot_ccw, 1)
        rot_row.addWidget(self.btn_rot_cw, 1)
        rot_row.addWidget(self.btn_rot_reset)
        s2b.addLayout(rot_row)

        crop_opt_row = QHBoxLayout()
        crop_opt_row.setSpacing(6)
        self.combo_crop_ratio = QComboBox()
        for label, val in [("自由", 0.0), ("1:1", 1.0), ("4:3", 4.0 / 3.0), ("16:9", 16.0 / 9.0)]:
            self.combo_crop_ratio.addItem(label, val)
        self.combo_crop_ratio.currentIndexChanged.connect(self._on_crop_ratio_user)

        self.btn_auto_crop = QPushButton("去黑边")
        self.btn_auto_crop.setObjectName("SecondaryBtn")
        self.btn_auto_crop.setFixedHeight(26)
        self.btn_auto_crop.setToolTip("自动框选去除四周黑边的最大有效金相区域")
        self.btn_auto_crop.setCursor(Qt.PointingHandCursor)
        self.btn_auto_crop.clicked.connect(self.auto_valid_crop_requested.emit)

        crop_opt_row.addWidget(self.combo_crop_ratio, 1)
        crop_opt_row.addWidget(self.btn_auto_crop)
        s2b.addLayout(crop_opt_row)

        self._crop_info_widget = QWidget()
        crop_row = QHBoxLayout(self._crop_info_widget)
        crop_row.setContentsMargins(0, 0, 0, 0)
        crop_row.setSpacing(6)
        self.lbl_crop = QLabel("")
        self.btn_clear_crop = QPushButton("清除")
        self.btn_clear_crop.setObjectName("GhostBtn")
        self.btn_clear_crop.setCursor(Qt.PointingHandCursor)
        self.btn_clear_crop.setEnabled(False)
        self.btn_clear_crop.clicked.connect(self.clear_crop_requested.emit)
        crop_row.addWidget(self.lbl_crop, 1)
        crop_row.addWidget(self.btn_clear_crop)
        self._crop_info_widget.setVisible(False)
        s2b.addWidget(self._crop_info_widget)

        lay.addLayout(s2b)
        lay.addWidget(_h_line())

        # ===== 4. 画面微调 =====
        s3 = QVBoxLayout()
        s3.setSpacing(8)
        hdr3 = QHBoxLayout()
        hdr3.setSpacing(4)
        self._sec_tone = QLabel(tr("ins.sec_tone"))
        self._sec_tone.setObjectName("SectionLabel")

        self.btn_split_compare = QPushButton("分屏")
        self.btn_split_compare.setObjectName("ToolBtn")
        self.btn_split_compare.setFixedHeight(24)
        self.btn_split_compare.setCheckable(True)
        self.btn_split_compare.setIconSize(QSize(13, 13))
        self.btn_split_compare.setToolTip("开启左右拖拽分屏，实时对比原图与当前效果")
        self.btn_split_compare.setCursor(Qt.PointingHandCursor)
        self.btn_split_compare.toggled.connect(self._on_split_compare_toggled)

        self.btn_compare = QPushButton("对比")
        self.btn_compare.setObjectName("SecondaryBtn")
        self.btn_compare.setFixedHeight(24)
        self.btn_compare.setToolTip("按住查看未调色原图，松开恢复当前微调")
        self.btn_compare.setCursor(Qt.PointingHandCursor)
        self.btn_compare.pressed.connect(lambda: self.compare_original_changed.emit(True))
        self.btn_compare.released.connect(lambda: self.compare_original_changed.emit(False))

        self.btn_reset_adj = QPushButton("还原")
        self.btn_reset_adj.setObjectName("GhostBtn")
        self.btn_reset_adj.setCursor(Qt.PointingHandCursor)
        self.btn_reset_adj.clicked.connect(self._on_reset_adj_user)

        hdr3.addWidget(self._sec_tone)
        hdr3.addStretch()
        hdr3.addWidget(self.btn_split_compare)
        hdr3.addWidget(self.btn_compare)
        hdr3.addWidget(self.btn_reset_adj)
        s3.addLayout(hdr3)

        self.mini_hist = MiniHistogramWidget()
        s3.addWidget(self.mini_hist)

        wb_row = QHBoxLayout()
        self._lbl_wb = QLabel("白平衡")
        self._lbl_wb.setToolTip("自动校正显微镜光源偏色")
        self.sw_auto_wb = ToggleSwitch(checked=False)
        self.sw_auto_wb.setToolTip("自动校正显微镜光源偏色")
        self.sw_auto_wb.toggled.connect(self._on_wb_toggled)
        wb_row.addWidget(self._lbl_wb)
        wb_row.addStretch()
        wb_row.addWidget(self.sw_auto_wb)
        s3.addLayout(wb_row)

        self.sl_bright, self._val_bright, r_b, self._lbl_bright = self._make_slider(tr("ins.bright"), -50, 50, 0)
        self.sl_contrast, self._val_contrast, r_c, self._lbl_contrast = self._make_slider(tr("ins.contrast"), 50, 200, 100)
        self.sl_sharp, self._val_sharp, r_s, self._lbl_sharp = self._make_slider(tr("ins.sharp"), 0, 200, 0)
        self.sl_clahe, self._val_clahe, r_cl, self._lbl_clahe = self._make_slider(tr("ins.clahe"), 0, 100, 0)
        self.sl_clahe.setToolTip("LAB 空间局部对比度增强，凸显晶界与析出相（双击还原）")
        s3.addLayout(r_b)
        s3.addLayout(r_c)
        s3.addLayout(r_s)
        s3.addLayout(r_cl)

        lay.addLayout(s3)
        lay.addWidget(_h_line())

        # ===== 5. 相占比 / 孔隙率分析 =====
        s4 = QVBoxLayout()
        s4.setSpacing(8)
        hdr4 = QHBoxLayout()
        self._sec_phase = QLabel(tr("ins.sec_phase"))
        self._sec_phase.setObjectName("SectionLabel")
        self.sw_phase = ToggleSwitch(checked=False)
        self.sw_phase.setToolTip(tr("ins.phase_tip"))
        self.sw_phase.toggled.connect(self._on_phase_user)
        hdr4.addWidget(self._sec_phase)
        hdr4.addStretch()
        hdr4.addWidget(self.sw_phase)
        s4.addLayout(hdr4)

        self._phase_body = QWidget()
        pb_lay = QVBoxLayout(self._phase_body)
        pb_lay.setContentsMargins(0, 2, 0, 0)
        pb_lay.setSpacing(8)

        ph_top = QHBoxLayout()
        ph_top.setSpacing(6)
        self.combo_phase_mode = QComboBox()
        self.combo_phase_mode.addItem("暗相", "dark")
        self.combo_phase_mode.addItem("亮相", "bright")
        self.combo_phase_mode.setToolTip("暗相：气孔/石墨/黑相；亮相：高反光析出相")
        self.combo_phase_mode.currentIndexChanged.connect(self._on_phase_user)
        self.btn_phase_otsu = QPushButton("Otsu")
        self.btn_phase_otsu.setObjectName("SecondaryBtn")
        self.btn_phase_otsu.setFixedHeight(26)
        self.btn_phase_otsu.setCursor(Qt.PointingHandCursor)
        self.btn_phase_otsu.setToolTip("使用 Otsu 算法自动计算最佳分割阈值")
        self.btn_phase_otsu.clicked.connect(self.phase_otsu_requested.emit)
        ph_top.addWidget(self.combo_phase_mode, 1)
        ph_top.addWidget(self.btn_phase_otsu)
        pb_lay.addLayout(ph_top)

        ph_sl_row = QHBoxLayout()
        ph_sl_row.setSpacing(6)
        self._lbl_ph_t = QLabel("阈值")
        self.sl_phase_thresh = ResettableSlider(Qt.Horizontal, default_val=100)
        self.sl_phase_thresh.setRange(0, 255)
        self.sl_phase_thresh.setValue(100)
        self.sl_phase_thresh.valueChanged.connect(self._on_phase_slider_user)
        self._val_phase_thresh = QLabel("100")
        ph_sl_row.addWidget(self._lbl_ph_t)
        ph_sl_row.addWidget(self.sl_phase_thresh, 1)
        ph_sl_row.addWidget(self._val_phase_thresh)
        pb_lay.addLayout(ph_sl_row)

        self._phase_card = QFrame()
        pc_lay = QHBoxLayout(self._phase_card)
        pc_lay.setContentsMargins(8, 6, 8, 6)
        pc_lay.setSpacing(8)
        self._lbl_phase_pct = QLabel("0.00%")
        self._lbl_phase_meta = QLabel("0 个")
        self._lbl_phase_meta.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        pc_lay.addWidget(self._lbl_phase_pct)
        pc_lay.addWidget(self._lbl_phase_meta, 1)
        pb_lay.addWidget(self._phase_card)

        self._phase_body.setVisible(False)
        s4.addWidget(self._phase_body)
        lay.addLayout(s4)
        lay.addStretch()

        scroll.setWidget(container)
        root.addWidget(scroll, 1)

        # Pinned Export Footer
        root.addWidget(_h_line())
        exp_box = QWidget()
        el = QHBoxLayout(exp_box)
        el.setContentsMargins(16, 12, 16, 14)
        el.setSpacing(8)
        self.btn_batch = QPushButton("批量")
        self.btn_batch.setObjectName("SecondaryBtn")
        self.btn_batch.setFixedHeight(36)
        self.btn_batch.setCursor(Qt.PointingHandCursor)
        self.btn_batch.setToolTip("批量套用比例尺/增强参数并一键导出全部试样")
        self.btn_batch.clicked.connect(self.batch_export_requested.emit)

        self.btn_export = QPushButton("导出高清图")
        self.btn_export.setObjectName("PrimaryBtn")
        self.btn_export.setCursor(Qt.PointingHandCursor)
        self.btn_export.setToolTip("将校直、裁剪、比例尺、测距、标注与修补导出至全分辨率新文件")
        self.btn_export.clicked.connect(self.export_requested.emit)
        el.addWidget(self.btn_batch)
        el.addWidget(self.btn_export, 1)
        root.addWidget(exp_box)

        # Install scroll-wheel guard on ALL combo boxes, spin boxes, and sliders so panel scrolling never hijacks values!
        for ctrl in self.findChildren((QComboBox, QDoubleSpinBox, QSlider)):
            ctrl.installEventFilter(self._wheel_guard)

    def _make_slider(self, name, lo, hi, init):
        col = QVBoxLayout()
        col.setSpacing(2)
        top = QHBoxLayout()
        lbl = QLabel(name)
        val = QLabel("")
        top.addWidget(lbl)
        top.addStretch()
        top.addWidget(val)
        sl = ResettableSlider(Qt.Horizontal, default_val=init)
        sl.setRange(lo, hi)
        sl.setValue(init)
        sl.valueChanged.connect(self._on_slider_changed)
        sl.sliderPressed.connect(self._adj_commit_timer.stop)
        sl.sliderReleased.connect(self._on_slider_committed)
        sl.reset_triggered.connect(self._on_slider_committed)
        col.addLayout(top)
        col.addWidget(sl)
        return sl, val, col, lbl

    # ---- Calibration & Scale Bar ----
    def _current_preset_key(self):
        d = self.combo_preset.currentData()
        return str(d) if d else self.combo_preset.currentText()

    def _select_preset_key(self, key):
        ck = canonical_preset_key(key)
        idx = self.combo_preset.findData(ck)
        if idx < 0:
            idx = self.combo_preset.findText(str(key or ""))
        if idx >= 0:
            self.combo_preset.setCurrentIndex(idx)
            return True
        return False

    def _on_preset_changed(self, *_):
        if self._syncing:
            return
        key = self._current_preset_key()
        val = self._last_custom_um if key == "自定义" else self._presets.get(key, 0.0)
        self._syncing = True
        self.spin_um.setValue(val)
        self._syncing = False
        self._emit_scale_bar()
        self.update_measurements(self._measurements, self._selected_meas_idx)

    def _on_um_changed(self, val):
        if self._syncing:
            return
        self._last_custom_um = float(val)
        if self._current_preset_key() != "自定义":
            self._syncing = True
            self._select_preset_key("自定义")
            self._syncing = False
        self._emit_scale_bar()
        self.update_measurements(self._measurements, self._selected_meas_idx)

    def _on_save_preset(self):
        cur_um = float(self.spin_um.value())
        if cur_um <= 0:
            QMessageBox.warning(self, tr("cal.invalid_title"), tr("cal.invalid_msg"))
            return
        cur_key = self._current_preset_key()
        default_name = tr("cal.save_default") if cur_key == "自定义" else translate_preset_name(cur_key)
        name, ok = QInputDialog.getText(
            self, tr("cal.save_title"),
            tr("cal.save_prompt"),
            text=default_name,
        )
        if not ok or not name.strip():
            return
        name = canonical_preset_key(name.strip())
        if name == "自定义":
            return
        self._presets[name] = cur_um
        self._save_presets()
        self._syncing = True
        if self.combo_preset.findData(name) < 0:
            self.combo_preset.addItem(translate_preset_name(name), name)
        self._select_preset_key(name)
        self._syncing = False

    def _on_calibrate_from_line(self):
        target_idx = -1
        if 0 <= self._selected_meas_idx < len(self._measurements):
            sel_m = normalize_measurement(self._measurements[self._selected_meas_idx], self._selected_meas_idx + 1)
            if sel_m["kind"] == "line":
                target_idx = self._selected_meas_idx
        if target_idx < 0:
            for i in range(len(self._measurements) - 1, -1, -1):
                cand = normalize_measurement(self._measurements[i], i + 1)
                if cand["kind"] == "line":
                    target_idx = i
                    break
        if target_idx < 0:
            QMessageBox.information(self, tr("cal.need_line_title"), tr("cal.need_line_msg"))
            return
        m = normalize_measurement(self._measurements[target_idx], target_idx + 1)
        dist_px = math.hypot(m["x2"] - m["x1"], m["y2"] - m["y1"])
        if dist_px < 2.0:
            return
        dlg = CalibrationDialog(dist_px, m["label"], self)
        if dlg.exec_() == QDialog.Accepted:
            known_um = dlg.physical_um()
            if known_um > 0:
                self.spin_um.setValue(known_um / dist_px)
                self.sw_scale.setChecked(True)
                if dlg.chk_remove.isChecked():
                    self.delete_measurement_requested.emit(target_idx)

    def _emit_scale_bar(self, *_):
        if self._syncing:
            return
        self.scale_bar_changed.emit(
            self.sw_scale.isChecked(),
            float(self.spin_um.value()),
            int(self.combo_bar_len.currentData() or 0),
            str(self.combo_bar_pos.currentData() or "br"),
            str(self.combo_bar_style.currentData() or "card"),
            self.sb_color_bar.color(),
        )

    def update_scale_bar_custom_pos(self, custom_pos):
        has_custom = custom_pos is not None
        self.btn_reset_sb_pos.setEnabled(has_custom)
        self.btn_reset_sb_pos.setVisible(has_custom)

    # ---- Measurement Style & Sync ----
    def _on_meas_kind_user(self, *_):
        if self._syncing:
            return
        kind = str(self.combo_meas_kind.currentData() or "line")
        self.measurement_kind_changed.emit(kind)
        self.activate_tool_requested.emit("measure")

    def measurement_kind(self):
        return str(self.combo_meas_kind.currentData() or "line")

    def _on_meas_opts_user(self, *_):
        if self._syncing:
            return
        w = self.sl_meas_width.value() / 100.0
        self._val_meas_width.setText(f"{w:.1f}×")
        self.measurement_options_changed.emit(
            self.meas_color_bar.color(),
            str(self.combo_meas_style.currentData() or "ticks"),
            w,
            self.sw_meas_name.isChecked(),
        )
        self.activate_tool_requested.emit("measure")

    def measurement_options(self):
        return (
            self.meas_color_bar.color(),
            str(self.combo_meas_style.currentData() or "ticks"),
            self.sl_meas_width.value() / 100.0,
            self.sw_meas_name.isChecked(),
        )

    def sync_selected_measurement(self, m):
        """Reflect the selected measurement's color/style/width/show_name into inspector controls without re-emitting."""
        if not m:
            return
        self._syncing = True
        self.meas_color_bar.set_color(m.get("color", "#B8661B"), emit=False)
        idx = self.combo_meas_style.findData(m.get("style", "ticks"))
        if idx >= 0:
            self.combo_meas_style.setCurrentIndex(idx)
        wv = int(round(float(m.get("width", 1.0)) * 100))
        self.sl_meas_width.setValue(max(50, min(220, wv)))
        self._val_meas_width.setText(f"{self.sl_meas_width.value() / 100.0:.1f}×")
        self.sw_meas_name.blockSignals(True)
        self.sw_meas_name.setChecked(bool(m.get("show_name", True)))
        self.sw_meas_name.blockSignals(False)
        self._syncing = False

    # ---- Annotations ----
    def _on_annot_opts_user(self, *_):
        if self._syncing:
            return
        kind = str(self.combo_annot_kind.currentData() or "text")
        fscale = self.sl_annot_size.value() / 100.0
        sx = self.sl_annot_sx.value() / 100.0
        sy = self.sl_annot_sy.value() / 100.0
        lw = self.sl_annot_lw.value() / 100.0
        self._val_annot_size.setText(f"{fscale:.1f}×")
        self._val_annot_sx.setText(f"{sx:.1f}×")
        self._val_annot_sy.setText(f"{sy:.1f}×")
        self._val_annot_lw.setText(f"{lw:.1f}×")
        sel_is_arrow = (
            0 <= self._selected_annot_idx < len(self._annotations)
            and self._annotations[self._selected_annot_idx].get("kind") == "arrow"
        )
        self._arrow_opt_widget.setVisible(kind == "arrow" or sel_is_arrow)
        self.annotation_options_changed.emit(
            kind,
            self.annot_color_bar.color(),
            fscale,
            self.sw_annot_bg.isChecked(),
            str(self.combo_arrow_style.currentData() or "solid"),
            lw,
            sx,
            sy,
            str(self.combo_annot_weight.currentData() or "normal"),
        )
        self.activate_tool_requested.emit("annotate")

    def annotation_options(self):
        return (
            str(self.combo_annot_kind.currentData() or "text"),
            self.annot_color_bar.color(),
            self.sl_annot_size.value() / 100.0,
            self.sw_annot_bg.isChecked(),
            str(self.combo_arrow_style.currentData() or "solid"),
            self.sl_annot_lw.value() / 100.0,
            self.sl_annot_sx.value() / 100.0,
            self.sl_annot_sy.value() / 100.0,
            str(self.combo_annot_weight.currentData() or "normal"),
        )

    def sync_selected_annotation(self, a):
        """Reflect the selected annotation's properties into inspector controls without re-emitting."""
        if not a:
            self._arrow_opt_widget.setVisible(str(self.combo_annot_kind.currentData() or "text") == "arrow")
            return
        self._syncing = True
        self.annot_color_bar.set_color(a.get("color", "#F5C518"), emit=False)
        fw_idx = self.combo_annot_weight.findData(str(a.get("font_weight", "normal")))
        if fw_idx >= 0:
            self.combo_annot_weight.setCurrentIndex(fw_idx)
        fs = int(round(float(a.get("font_scale", 1.0)) * 100))
        self.sl_annot_size.setValue(max(40, min(400, fs)))
        self._val_annot_size.setText(f"{self.sl_annot_size.value() / 100.0:.1f}×")
        sx = int(round(float(a.get("scale_x", 1.0)) * 100))
        self.sl_annot_sx.setValue(max(30, min(400, sx)))
        self._val_annot_sx.setText(f"{self.sl_annot_sx.value() / 100.0:.1f}×")
        sy = int(round(float(a.get("scale_y", 1.0)) * 100))
        self.sl_annot_sy.setValue(max(30, min(400, sy)))
        self._val_annot_sy.setText(f"{self.sl_annot_sy.value() / 100.0:.1f}×")
        self.sw_annot_bg.blockSignals(True)
        self.sw_annot_bg.setChecked(bool(a.get("bg", True)))
        self.sw_annot_bg.blockSignals(False)
        is_arr = (a.get("kind") == "arrow")
        self._arrow_opt_widget.setVisible(is_arr or str(self.combo_annot_kind.currentData() or "text") == "arrow")
        if is_arr:
            idx = self.combo_arrow_style.findData(a.get("arrow_style", "solid"))
            if idx >= 0:
                self.combo_arrow_style.setCurrentIndex(idx)
            lw = int(round(float(a.get("line_width", 1.0)) * 100))
            self.sl_annot_lw.setValue(max(50, min(220, lw)))
            self._val_annot_lw.setText(f"{self.sl_annot_lw.value() / 100.0:.1f}×")
        self._syncing = False

    def set_show_annotations_ui(self, show):
        self.sw_show_annot.blockSignals(True)
        self.sw_show_annot.setChecked(bool(show))
        self.sw_show_annot.blockSignals(False)

    def update_annotations(self, annot_list, selected_idx=None):
        self._annotations = [normalize_annotation(a) for a in annot_list]
        if selected_idx is not None:
            self._selected_annot_idx = selected_idx
        elif self._selected_annot_idx >= len(self._annotations):
            self._selected_annot_idx = -1

        def _row_title(a):
            t_show = a["text"] if a["text"] else tr("ins.annot_empty_txt")
            return (t_show[:9] + "…") if len(t_show) > 10 else t_show

        kind_tag = {
            "text": tr("ins.akind_text"),
            "number": tr("ins.akind_number"),
            "letter": tr("ins.akind_letter"),
            "arrow": tr("ins.akind_arrow"),
        }

        # Always update existing rows in-place when count matches so double-click on unselected rows works!
        if self._annotations and len(self._annot_rows) == len(self._annotations):
            for idx, (rw, a) in enumerate(zip(self._annot_rows, self._annotations)):
                k_lbl = kind_tag.get(a["kind"], tr("ins.sec_annot"))
                rw.update_row(
                    idx, _row_title(a), k_lbl,
                    selected=(idx == self._selected_annot_idx),
                    item_visible=a.get("visible", True),
                )
            if 0 <= self._selected_annot_idx < len(self._annotations):
                self.sync_selected_annotation(self._annotations[self._selected_annot_idx])
            else:
                self.sync_selected_annotation(None)
            return

        for rw in self._annot_rows:
            self._annot_box_lay.removeWidget(rw)
            rw.hide()
            rw.setParent(None)
            rw.deleteLater()
        self._annot_rows.clear()

        if not self._annotations:
            self._lbl_annot_empty.setVisible(True)
            self.btn_clear_annot.setEnabled(False)
            self.sync_selected_annotation(None)
            return

        self._lbl_annot_empty.setVisible(False)
        self.btn_clear_annot.setEnabled(True)
        for idx, a in enumerate(self._annotations):
            k_lbl = kind_tag.get(a["kind"], tr("ins.sec_annot"))
            row = MeasurementItemRow(
                idx, _row_title(a), k_lbl,
                selected=(idx == self._selected_annot_idx),
                item_visible=a.get("visible", True),
            )
            row.clicked.connect(self._on_annot_row_clicked)
            row.toggle_visible_requested.connect(self.toggle_annotation_visible_requested.emit)
            row.rename_requested.connect(self._on_annot_row_edit)
            row.delete_requested.connect(self.delete_annotation_requested.emit)
            self._annot_box_lay.addWidget(row)
            self._annot_rows.append(row)

        if 0 <= self._selected_annot_idx < len(self._annotations):
            self.sync_selected_annotation(self._annotations[self._selected_annot_idx])
        else:
            self.sync_selected_annotation(None)

    def _on_annot_row_clicked(self, idx):
        self._selected_annot_idx = idx
        self.update_annotations(self._annotations, idx)
        self.select_annotation_requested.emit(idx)
        self.activate_tool_requested.emit("annotate")

    def _on_annot_row_edit(self, idx):
        if 0 <= idx < len(self._annotations):
            old_t = self._annotations[idx]["text"]
            new_t, ok = QInputDialog.getText(self, tr("cv.dlg_edit_annot_title"), tr("cv.dlg_text_prompt"), text=old_t)
            if ok:
                if self._annotations[idx]["kind"] == "arrow" or new_t.strip():
                    self.edit_annotation_requested.emit(idx, new_t.strip())

    # ---- Eraser ----
    def _on_eraser_mode_user(self, *_):
        if self._syncing:
            return
        mode = str(self.combo_eraser_mode.currentData() or "inpaint")
        self._er_color_widget.setVisible(mode == "color")
        if mode == "lama":
            try:
                ai_mod = importlib.import_module("ai_inpaint")
                if ai_mod.needs_model_download():
                    self.ai_model_download_requested.emit()
                    return
                if hasattr(ai_mod, "warmup_model_async") and ai_mod.is_lama_model_ready():
                    ai_mod.warmup_model_async()
            except Exception:
                pass
        self._emit_eraser_options()
        self.activate_tool_requested.emit("eraser")

    def _on_eraser_opts_user(self, *_):
        if self._syncing:
            return
        self._emit_eraser_options()
        self.activate_tool_requested.emit("eraser")

    def revert_eraser_to_inpaint(self):
        idx = self.combo_eraser_mode.findData("inpaint")
        if idx >= 0:
            self._syncing = True
            self.combo_eraser_mode.setCurrentIndex(idx)
            self._syncing = False
        self._emit_eraser_options()

    def _emit_eraser_options(self, *_):
        mode = str(self.combo_eraser_mode.currentData() or "inpaint")
        sz = int(self.sl_eraser_size.value())
        self._val_eraser_size.setText(str(sz))
        self._er_color_widget.setVisible(mode == "color")
        self.eraser_options_changed.emit(mode, sz, self.eraser_color_bar.color())

    def _on_crop_ratio_user(self, *_):
        if self._syncing:
            return
        self.crop_aspect_changed.emit(float(self.combo_crop_ratio.currentData() or 0.0))
        self.activate_tool_requested.emit("crop")

    def eraser_options(self):
        return (
            str(self.combo_eraser_mode.currentData() or "inpaint"),
            int(self.sl_eraser_size.value()),
            self.eraser_color_bar.color(),
        )

    def set_eraser_picked_color(self, hex_color):
        idx = self.combo_eraser_mode.findData("color")
        if idx >= 0:
            self.combo_eraser_mode.blockSignals(True)
            self.combo_eraser_mode.setCurrentIndex(idx)
            self.combo_eraser_mode.blockSignals(False)
        self._er_color_widget.setVisible(True)
        self.eraser_color_bar.set_color(hex_color, emit=False)
        self._emit_eraser_options()

    def update_eraser_count(self, count):
        c = int(count)
        self._last_eraser_count = c
        self.btn_undo_eraser.setEnabled(c > 0)
        self.btn_clear_eraser.setEnabled(c > 0)
        self._lbl_eraser_count.setText(tr("ins.strokes_n", n=c) if c > 0 else "")
        self._lbl_eraser_count.setVisible(c > 0)

    def nudge_eraser_size(self, delta):
        self.sl_eraser_size.setValue(max(4, min(120, self.sl_eraser_size.value() + int(delta))))

    # ---- Angle Controls ----
    def _nudge_angle(self, delta):
        val = (self.spin_angle.value() + delta) % 360.0
        if val > 180.0:
            val -= 360.0
        self._set_angle_user(val)

    def _flash_level_guide(self):
        self.level_guide_changed.emit(True)
        self._guide_timer.start()

    def _set_angle_user(self, val):
        if abs(val) > 1e-3:
            self._flash_level_guide()
        else:
            self._guide_timer.stop()
            self.level_guide_changed.emit(False)
            if abs(self.spin_angle.value()) <= 1e-3:
                self.btn_rot_reset.setEnabled(False)
                self.angle_changed.emit(0.0)
                return
        self.spin_angle.setValue(val)

    def _on_angle_spin_changed(self, val):
        self.btn_rot_reset.setEnabled(abs(val) > 1e-3)
        if not self._syncing:
            if abs(val) > 1e-3:
                self._flash_level_guide()
            else:
                self._guide_timer.stop()
                self.level_guide_changed.emit(False)
            self.angle_changed.emit(float(val))

    def update_angle(self, deg):
        self._syncing = True
        self.spin_angle.setValue(float(deg))
        self.btn_rot_reset.setEnabled(abs(deg) > 1e-3)
        self._syncing = False

    # ---- Measurements List ----
    def update_measurements(self, meas_list, selected_idx=None):
        self._measurements = [normalize_measurement(m, i) for i, m in enumerate(meas_list, 1)]
        if selected_idx is not None:
            self._selected_meas_idx = selected_idx
        elif self._selected_meas_idx >= len(self._measurements):
            self._selected_meas_idx = -1

        um_per_px = float(self.spin_um.value())

        # Always update existing rows in-place when count matches so double-click on unselected rows & name-toggle sync work!
        if self._measurements and len(self._meas_rows) == len(self._measurements):
            self.btn_copy_meas.setEnabled(True)
            self.btn_csv_meas.setEnabled(True)
            for idx, (rw, m) in enumerate(zip(self._meas_rows, self._measurements)):
                val_txt = measure_display_value(m, um_per_px, format_length_um, ascii_only=False)
                rw.update_row(
                    idx, m["label"], val_txt,
                    selected=(idx == self._selected_meas_idx),
                    item_visible=m.get("visible", True),
                )
            if 0 <= self._selected_meas_idx < len(self._measurements):
                self.sync_selected_measurement(self._measurements[self._selected_meas_idx])
            return

        # Rebuild compact interactive rows cleanly (hide + detach immediately to prevent ghost overlap)
        for rw in self._meas_rows:
            self._meas_box_lay.removeWidget(rw)
            rw.hide()
            rw.setParent(None)
            rw.deleteLater()
        self._meas_rows.clear()

        if not self._measurements:
            self._lbl_meas_empty.setVisible(True)
            self.btn_clear_meas.setEnabled(False)
            self.btn_copy_meas.setEnabled(False)
            self.btn_csv_meas.setEnabled(False)
            return

        self._lbl_meas_empty.setVisible(False)
        self.btn_clear_meas.setEnabled(True)
        self.btn_copy_meas.setEnabled(True)
        self.btn_csv_meas.setEnabled(True)
        for idx, m in enumerate(self._measurements):
            val_txt = measure_display_value(m, um_per_px, format_length_um, ascii_only=False)
            row = MeasurementItemRow(
                idx, m["label"], val_txt,
                selected=(idx == self._selected_meas_idx),
                item_visible=m.get("visible", True),
            )
            row.clicked.connect(self._on_meas_row_clicked)
            row.toggle_visible_requested.connect(self.toggle_measurement_visible_requested.emit)
            row.rename_requested.connect(self._on_meas_row_rename)
            row.delete_requested.connect(self.delete_measurement_requested.emit)
            self._meas_box_lay.addWidget(row)
            self._meas_rows.append(row)

        if 0 <= self._selected_meas_idx < len(self._measurements):
            self.sync_selected_measurement(self._measurements[self._selected_meas_idx])

    def _on_meas_row_clicked(self, idx):
        self._selected_meas_idx = idx
        self.update_measurements(self._measurements, idx)
        self.select_measurement_requested.emit(idx)
        self.activate_tool_requested.emit("measure")

    def _on_meas_row_rename(self, idx):
        if 0 <= idx < len(self._measurements):
            old_lbl = self._measurements[idx]["label"]
            new_lbl, ok = QInputDialog.getText(self, tr("cv.dlg_rename_title"), tr("cv.dlg_rename_prompt"), text=old_lbl)
            if ok and new_lbl.strip():
                self.rename_measurement_requested.emit(idx, new_lbl.strip())

    # ---- Sliders, WB/CLAHE, Histogram, Phase & Crop ----
    def update_histogram(self, bins):
        self.mini_hist.set_bins(bins)

    def _on_wb_toggled(self, _checked):
        if self._syncing:
            return
        self._emit_adjustments()
        self.adjustments_committed.emit()

    def _on_phase_user(self, *_):
        if self._syncing:
            return
        enabled = self.sw_phase.isChecked()
        self._phase_body.setVisible(enabled)
        mode = str(self.combo_phase_mode.currentData() or "dark")
        auto_otsu = enabled and (self.sender() in (self.sw_phase, self.combo_phase_mode))
        thresh = None if auto_otsu else int(self.sl_phase_thresh.value())
        self.phase_analysis_changed.emit(enabled, mode, thresh)

    def _on_phase_slider_user(self, val):
        self._val_phase_thresh.setText(str(int(val)))
        if self._syncing or not self.sw_phase.isChecked():
            return
        mode = str(self.combo_phase_mode.currentData() or "dark")
        self.phase_analysis_changed.emit(True, mode, int(val))

    def set_phase_ui_off(self):
        self._syncing = True
        self.sw_phase.blockSignals(True)
        self.sw_phase.setChecked(False)
        self.sw_phase.blockSignals(False)
        self._phase_body.setVisible(False)
        self._last_phase_res = {}
        self._lbl_phase_pct.setText("0.00%")
        self._lbl_phase_meta.setText(tr("ins.count_n", n=0))
        self._syncing = False

    def update_phase_result(self, res):
        self._last_phase_res = dict(res) if res else {}
        if not res:
            self._lbl_phase_pct.setText("0.00%")
            self._lbl_phase_meta.setText(tr("ins.count_n", n=0))
            return
        t_val = int(res.get("threshold", self.sl_phase_thresh.value()))
        self._syncing = True
        self.sl_phase_thresh.blockSignals(True)
        self.sl_phase_thresh.setValue(t_val)
        self.sl_phase_thresh.blockSignals(False)
        self._val_phase_thresh.setText(str(t_val))
        self._syncing = False

        pct = float(res.get("fraction_pct", 0.0))
        cnt = int(res.get("count", 0))
        d_um = float(res.get("mean_equiv_diam_um", 0.0))
        self._lbl_phase_pct.setText(f"{pct:.2f}%")
        if d_um > 0.01:
            self._lbl_phase_meta.setText(tr("ins.count_diam", n=cnt, d=format_length_um(d_um)))
        else:
            self._lbl_phase_meta.setText(tr("ins.count_n", n=cnt))

    def _refresh_slider_labels(self):
        b = self.sl_bright.value()
        c = self.sl_contrast.value() / 100.0
        s = self.sl_sharp.value() / 100.0
        cl = self.sl_clahe.value() / 100.0
        wb = self.sw_auto_wb.isChecked()
        self._val_bright.setText(f"{b:+d}")
        self._val_contrast.setText(f"{c:.2f}×")
        self._val_sharp.setText(f"{s:.2f}")
        self._val_clahe.setText(f"{int(round(cl * 100))}%")
        return b, c, s, wb, cl

    def _on_split_compare_toggled(self, checked):
        self.btn_split_compare.setProperty("active", "true" if checked else "false")
        self.btn_split_compare.style().unpolish(self.btn_split_compare)
        self.btn_split_compare.style().polish(self.btn_split_compare)
        self.split_compare_changed.emit(bool(checked))

    def set_split_compare_ui(self, checked):
        self.btn_split_compare.blockSignals(True)
        self.btn_split_compare.setChecked(bool(checked))
        self.btn_split_compare.setProperty("active", "true" if checked else "false")
        self.btn_split_compare.style().unpolish(self.btn_split_compare)
        self.btn_split_compare.style().polish(self.btn_split_compare)
        self.btn_split_compare.blockSignals(False)

    def _on_slider_changed(self, *_):
        self._refresh_slider_labels()
        self._adj_timer.start()
        if not any(sl.isSliderDown() for sl in (self.sl_bright, self.sl_contrast, self.sl_sharp, self.sl_clahe)):
            self._adj_commit_timer.start()

    def _on_slider_committed(self):
        self._adj_commit_timer.stop()
        if self._adj_timer.isActive():
            self._adj_timer.stop()
            self._emit_adjustments()
        self.adjustments_committed.emit()

    def _on_reset_adj_user(self):
        self._adj_commit_timer.stop()
        self.reset_adjustments(emit=True)
        self.adjustments_committed.emit()

    def _emit_adjustments(self):
        b, c, s, wb, cl = self._refresh_slider_labels()
        self.adjustments_changed.emit(b, c, s, wb, cl)

    def set_adjustments_ui(self, b, c, s, auto_wb=False, clahe=0.0):
        self._adj_timer.stop()
        self._adj_commit_timer.stop()
        self.sl_bright.blockSignals(True)
        self.sl_contrast.blockSignals(True)
        self.sl_sharp.blockSignals(True)
        self.sl_clahe.blockSignals(True)
        self.sw_auto_wb.blockSignals(True)
        self.sl_bright.setValue(int(b))
        self.sl_contrast.setValue(int(round(c * 100)))
        self.sl_sharp.setValue(int(round(s * 100)))
        self.sl_clahe.setValue(int(round(float(clahe) * 100)))
        self.sw_auto_wb.setChecked(bool(auto_wb))
        self.sl_bright.blockSignals(False)
        self.sl_contrast.blockSignals(False)
        self.sl_sharp.blockSignals(False)
        self.sl_clahe.blockSignals(False)
        self.sw_auto_wb.blockSignals(False)
        self._refresh_slider_labels()

    def reset_adjustments(self, emit=True):
        self._adj_timer.stop()
        self.set_adjustments_ui(0, 1.0, 0.0, False, 0.0)
        if emit:
            self._emit_adjustments()

    def adjustment_values(self):
        return (
            self.sl_bright.value(),
            self.sl_contrast.value() / 100.0,
            self.sl_sharp.value() / 100.0,
            self.sw_auto_wb.isChecked(),
            self.sl_clahe.value() / 100.0,
        )

    def scale_bar_values(self):
        return (
            self.sw_scale.isChecked(),
            float(self.spin_um.value()),
            int(self.combo_bar_len.currentData() or 0),
            str(self.combo_bar_pos.currentData() or "br"),
            str(self.combo_bar_style.currentData() or "card"),
            self.sb_color_bar.color(),
        )

    def scale_bar_state_dict(self):
        show, um_px, bar_um, pos, style, color = self.scale_bar_values()
        return {
            "show": show,
            "um_per_px": um_px,
            "bar_um": bar_um,
            "pos": pos,
            "style": style,
            "color": color,
            "preset": self._current_preset_key(),
        }

    def apply_scale_bar_state(self, sb_dict):
        if not isinstance(sb_dict, dict):
            return
        self._syncing = True
        try:
            preset = str(sb_dict.get("preset") or "")
            if preset:
                if not self._select_preset_key(preset):
                    self._select_preset_key("自定义")
            if "um_per_px" in sb_dict:
                um_val = float(sb_dict["um_per_px"])
                self.spin_um.setValue(um_val)
                cur_k = self._current_preset_key()
                if cur_k != "自定义" and abs(self._presets.get(cur_k, -1.0) - um_val) > 1e-5:
                    self._select_preset_key("自定义")
                if self._current_preset_key() == "自定义":
                    self._last_custom_um = um_val
            if "show" in sb_dict:
                self.sw_scale.blockSignals(True)
                self.sw_scale.setChecked(bool(sb_dict["show"]))
                self.sw_scale.blockSignals(False)
            if "bar_um" in sb_dict:
                idx = self.combo_bar_len.findData(int(sb_dict["bar_um"]))
                if idx >= 0:
                    self.combo_bar_len.setCurrentIndex(idx)
            if "pos" in sb_dict:
                idx = self.combo_bar_pos.findData(str(sb_dict["pos"]))
                if idx >= 0:
                    self.combo_bar_pos.setCurrentIndex(idx)
            if "style" in sb_dict:
                idx = self.combo_bar_style.findData(str(sb_dict["style"]))
                if idx >= 0:
                    self.combo_bar_style.setCurrentIndex(idx)
            if "color" in sb_dict and sb_dict["color"]:
                self.sb_color_bar.set_color(str(sb_dict["color"]), emit=False)
        finally:
            self._syncing = False
        if self._measurements:
            self.update_measurements(self._measurements, self._selected_meas_idx)

    def apply_calibration_pref(self, preset_name, um_val):
        self._syncing = True
        try:
            if preset_name:
                if not self._select_preset_key(preset_name):
                    self._select_preset_key("自定义")
            if um_val is not None and float(um_val) >= 0:
                uv = float(um_val)
                self.spin_um.setValue(uv)
                cur_k = self._current_preset_key()
                if cur_k != "自定义" and abs(self._presets.get(cur_k, -1.0) - uv) > 1e-5:
                    self._select_preset_key("自定义")
                self._last_custom_um = uv
        finally:
            self._syncing = False
        if self._measurements:
            self.update_measurements(self._measurements, self._selected_meas_idx)

    def calibration_pref(self):
        return self._current_preset_key(), float(self.spin_um.value())

    def retranslate_ui(self):
        """Hot-retranslate every label, button, tooltip and combobox item without resetting user state."""
        self._syncing = True
        try:
            self._sec_cal.setText(tr("ins.sec_cal"))
            self._lbl_obj.setText(tr("ins.obj"))
            for i in range(self.combo_preset.count()):
                k = str(self.combo_preset.itemData(i) or self.combo_preset.itemText(i))
                self.combo_preset.setItemText(i, translate_preset_name(k))
            self.btn_save_preset.setText(tr("ins.save"))
            self.btn_save_preset.setToolTip(tr("ins.save_preset_tip"))
            self.btn_cal.setText(tr("ins.cal_line"))
            self.btn_cal.setToolTip(tr("ins.cal_line_tip"))
            self._lbl_sb.setText(tr("ins.scale_bar"))
            self.btn_reset_sb_pos.setText(tr("ins.reset_pos"))
            self.btn_reset_sb_pos.setToolTip(tr("ins.reset_pos_tip"))
            self._lbl_sblen.setText(tr("ins.length"))
            if self.combo_bar_len.count() > 0:
                self.combo_bar_len.setItemText(0, tr("ins.auto"))
            pos_map = {"br": "ins.pos_br", "bl": "ins.pos_bl", "tr": "ins.pos_tr", "tl": "ins.pos_tl"}
            for i in range(self.combo_bar_pos.count()):
                k = pos_map.get(str(self.combo_bar_pos.itemData(i)))
                if k:
                    self.combo_bar_pos.setItemText(i, tr(k))
            self.combo_bar_pos.setToolTip(tr("ins.pos_tip"))
            st_map = {"card": "ins.style_card", "nobg": "ins.style_nobg"}
            for i in range(self.combo_bar_style.count()):
                k = st_map.get(str(self.combo_bar_style.itemData(i)))
                if k:
                    self.combo_bar_style.setItemText(i, tr(k))
            self._lbl_sb_color.setText(tr("ins.color"))

            self._sec_meas.setText(tr("ins.sec_meas"))
            self.btn_copy_meas.setText(tr("ins.copy"))
            self.btn_copy_meas.setToolTip(tr("ins.copy_tip"))
            self.btn_csv_meas.setToolTip(tr("ins.csv_tip"))
            self.btn_clear_meas.setText(tr("sb.clear"))
            self._lbl_m_kind.setText(tr("ins.kind"))
            mk_map = {"line": "ins.kind_line", "angle": "ins.kind_angle", "circle": "ins.kind_circle", "polygon": "ins.kind_polygon"}
            for i in range(self.combo_meas_kind.count()):
                k = mk_map.get(str(self.combo_meas_kind.itemData(i)))
                if k:
                    self.combo_meas_kind.setItemText(i, tr(k))
            self.combo_meas_kind.setToolTip(tr("ins.kind_tip"))
            self._lbl_show_m.setText(tr("ins.show"))
            self._lbl_m_name.setText(tr("ins.name"))
            self.sw_meas_name.setToolTip(tr("ins.name_tip"))
            self._lbl_m_style.setText(tr("ins.style"))
            ms_map = {"ticks": "ins.mstyle_ticks", "arrows": "ins.mstyle_arrows", "dots": "ins.mstyle_dots", "dashed": "ins.mstyle_dashed"}
            for i in range(self.combo_meas_style.count()):
                k = ms_map.get(str(self.combo_meas_style.itemData(i)))
                if k:
                    self.combo_meas_style.setItemText(i, tr(k))
            self._lbl_m_color.setText(tr("ins.color"))
            self._lbl_m_width.setText(tr("ins.line_width"))
            self._lbl_meas_empty.setText(tr("ins.meas_empty"))

            self._sec_annot.setText(tr("ins.sec_annot"))
            self.btn_clear_annot.setText(tr("sb.clear"))
            self._lbl_ann_kind.setText(tr("ins.type"))
            ak_map = {"text": "ins.akind_text", "number": "ins.akind_number", "letter": "ins.akind_letter", "arrow": "ins.akind_arrow"}
            for i in range(self.combo_annot_kind.count()):
                k = ak_map.get(str(self.combo_annot_kind.itemData(i)))
                if k:
                    self.combo_annot_kind.setItemText(i, tr(k))
            self._lbl_arrow_style.setText(tr("ins.arrow"))
            as_map = {"solid": "ins.astyle_solid", "open": "ins.astyle_open", "dashed": "ins.astyle_dashed", "dot": "ins.astyle_dot"}
            for i in range(self.combo_arrow_style.count()):
                k = as_map.get(str(self.combo_arrow_style.itemData(i)))
                if k:
                    self.combo_arrow_style.setItemText(i, tr(k))
            self._lbl_arrow_lw.setText(tr("ins.thickness"))
            self._lbl_ann_color.setText(tr("ins.color"))
            self._lbl_ann_fw.setText(tr("ins.font_weight"))
            fw_map = {"light": "ins.fw_light", "normal": "ins.fw_normal", "bold": "ins.fw_bold"}
            for i in range(self.combo_annot_weight.count()):
                k = fw_map.get(str(self.combo_annot_weight.itemData(i)))
                if k:
                    self.combo_annot_weight.setItemText(i, tr(k))
            self._lbl_ann_size.setText(tr("ins.scale_uniform"))
            self._lbl_ann_sx.setText(tr("ins.scale_x"))
            self._lbl_ann_sy.setText(tr("ins.scale_y"))
            self._lbl_ann_bg.setText(tr("ins.bg_badge"))
            self._lbl_show_ann.setText(tr("ins.show"))
            self._lbl_annot_empty.setText(tr("ins.annot_empty"))

            self._sec_eraser.setText(tr("ins.sec_eraser"))
            self.btn_undo_eraser.setText(tr("ins.undo"))
            self.btn_clear_eraser.setText(tr("sb.clear"))
            self._lbl_er_mode.setText(tr("ins.mode"))
            er_map = {"inpaint": "ins.er_inpaint", "lama": "ins.er_lama", "color": "ins.er_color"}
            for i in range(self.combo_eraser_mode.count()):
                k = er_map.get(str(self.combo_eraser_mode.itemData(i)))
                if k:
                    self.combo_eraser_mode.setItemText(i, tr(k))
            self._lbl_er_sz.setText(tr("ins.brush"))
            self.btn_eyedropper.setText(tr("ins.eyedropper"))
            self.btn_eyedropper.setToolTip(tr("ins.eyedropper_tip"))
            c_er = getattr(self, "_last_eraser_count", 0)
            self._lbl_eraser_count.setText(tr("ins.strokes_n", n=c_er) if c_er > 0 else "")

            self._sec_rot_crop.setText(tr("ins.sec_rot_crop"))
            self.btn_rot_reset.setText(tr("ins.zero"))
            if self.combo_crop_ratio.count() > 0:
                self.combo_crop_ratio.setItemText(0, tr("ins.crop_free"))
            self.btn_auto_crop.setText(tr("ins.auto_crop"))
            self.btn_auto_crop.setToolTip(tr("ins.auto_crop_tip"))
            self.btn_clear_crop.setText(tr("ins.clear_crop"))

            self._sec_tone.setText(tr("ins.sec_tone"))
            self.btn_split_compare.setText(tr("ins.split"))
            self.btn_split_compare.setToolTip(tr("ins.split_tip"))
            self.btn_compare.setText(tr("ins.compare"))
            self.btn_compare.setToolTip(tr("ins.compare_tip"))
            self.btn_reset_adj.setText(tr("ins.reset"))
            self.mini_hist.setToolTip(tr("ins.hist_tip"))
            self._lbl_wb.setText(tr("ins.wb"))
            self._lbl_wb.setToolTip(tr("ins.wb_tip"))
            self.sw_auto_wb.setToolTip(tr("ins.wb_tip"))
            self._lbl_bright.setText(tr("ins.bright"))
            self._lbl_contrast.setText(tr("ins.contrast"))
            self._lbl_sharp.setText(tr("ins.sharp"))
            self._lbl_clahe.setText(tr("ins.clahe"))
            self.sl_clahe.setToolTip(tr("ins.clahe_tip"))

            self._sec_phase.setText(tr("ins.sec_phase"))
            self.sw_phase.setToolTip(tr("ins.phase_tip"))
            ph_map = {"dark": "ins.phase_dark", "bright": "ins.phase_bright"}
            for i in range(self.combo_phase_mode.count()):
                k = ph_map.get(str(self.combo_phase_mode.itemData(i)))
                if k:
                    self.combo_phase_mode.setItemText(i, tr(k))
            self.combo_phase_mode.setToolTip(tr("ins.phase_mode_tip"))
            self.btn_phase_otsu.setToolTip(tr("ins.otsu_tip"))
            self._lbl_ph_t.setText(tr("ins.thresh"))

            self.btn_batch.setText(tr("ins.batch"))
            self.btn_batch.setToolTip(tr("ins.batch_tip"))
            self.btn_export.setText(tr("ins.export_hd"))
            self.btn_export.setToolTip(tr("ins.export_hd_tip"))

            self.mini_hist.retranslate_ui()
            for bar in (self.sb_color_bar, self.meas_color_bar, self.annot_color_bar, self.eraser_color_bar):
                bar.retranslate_ui()
            for sl in self.findChildren(ResettableSlider):
                sl.retranslate_ui()
            for rw in self._meas_rows:
                rw.retranslate_ui()
            for rw in self._annot_rows:
                rw.retranslate_ui()
        finally:
            self._syncing = False
        self.update_phase_result(getattr(self, "_last_phase_res", {}))
        if self._annotations:
            self.update_annotations(self._annotations, self._selected_annot_idx)

    def set_show_measurements_ui(self, show):
        self.sw_show_meas.blockSignals(True)
        self.sw_show_meas.setChecked(bool(show))
        self.sw_show_meas.blockSignals(False)

    def update_crop(self, rect):
        if rect is None:
            self.lbl_crop.setText("")
            self.btn_clear_crop.setEnabled(False)
            self._crop_info_widget.setVisible(False)
        else:
            w = int(round(rect[2] - rect[0]))
            h = int(round(rect[3] - rect[1]))
            self.lbl_crop.setText(f"{w:,} × {h:,} px")
            self.btn_clear_crop.setEnabled(True)
            self._crop_info_widget.setVisible(True)

    def apply_theme(self):
        t = theme.current
        is_cow = bool(t.get("is_cow", False))
        r_ctrl = "8px" if is_cow else "5px"
        r_box = "10px" if is_cow else "6px"
        self.setStyleSheet(f"""
            QFrame#InspectorPanel {{
                background-color: {t["BG_SIDEBAR"]};
                border-left: 1px solid {t["BORDER_HAIRLINE"]};
            }}
            QFrame#InspectorPanel QPushButton#SecondaryBtn {{
                padding: 0px 8px;
            }}
            QFrame#InspectorPanel QPushButton#ToolBtn {{
                padding: 0px 6px;
            }}
            QFrame#InspectorPanel QPushButton#GhostBtn {{
                padding: 0px 4px;
            }}
            QComboBox, QDoubleSpinBox {{
                background-color: {t["BG_INPUT"]};
                border: 1px solid {t["BORDER_BUTTON"]};
                border-radius: {r_ctrl};
                color: {t["TEXT_PRIMARY"]};
                padding: 2px 6px;
                min-height: 24px;
                font-size: 12px;
            }}
            QDoubleSpinBox {{
                font-family: {theme.FONT_MONO};
            }}
            QSlider::groove:horizontal {{
                height: 4px;
                background: {t["BORDER_BUTTON"]};
                border-radius: 2px;
            }}
            QSlider::sub-page:horizontal {{
                background: {t["ACCENT_AMBER"]};
                border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                background: {t["BG_RAISED"]};
                border: 1.5px solid {t["ACCENT_AMBER"]};
                width: 12px;
                height: 12px;
                margin: -5px 0;
                border-radius: 7px;
            }}
        """)
        for lbl in (
            self._lbl_obj, self._lbl_um, self._lbl_sb, self._lbl_sblen, self._lbl_sb_color,
            self._lbl_m_kind, self._lbl_show_m, self._lbl_m_name, self._lbl_m_style, self._lbl_m_color, self._lbl_m_width,
            self._lbl_ann_kind, self._lbl_arrow_style, self._lbl_arrow_lw,
            self._lbl_ann_color, self._lbl_ann_fw, self._lbl_ann_size, self._lbl_ann_sx, self._lbl_ann_sy,
            self._lbl_ann_bg, self._lbl_show_ann, self._lbl_er_mode, self._lbl_er_sz,
            self._lbl_wb, self._lbl_ph_t,
        ):
            lbl.setStyleSheet(f"color: {t['TEXT_SECONDARY']}; font-size: 12px;")
        for box in (self._meas_box, self._annot_box, self._phase_card):
            box.setStyleSheet(
                f"QFrame {{ background-color: {t['BG_SURFACE']}; border: 1px solid {t['BORDER_HAIRLINE']}; border-radius: {r_box}; }}"
            )
        self._lbl_phase_pct.setStyleSheet(
            f"color: {t['ACCENT_AMBER']}; font-family: {theme.FONT_MONO}; font-size: 13px; font-weight: 700; background: transparent; border: none;"
        )
        self._lbl_phase_meta.setStyleSheet(
            f"color: {t['TEXT_SECONDARY']}; font-family: {theme.FONT_MONO}; font-size: 11px; background: transparent; border: none;"
        )
        for empty_lbl in (self._lbl_meas_empty, self._lbl_annot_empty):
            empty_lbl.setStyleSheet(
                f"color: {t['TEXT_MUTED']}; font-size: 11px; background: transparent; border: none; padding: 4px;"
            )
        self._lbl_eraser_count.setStyleSheet(f"color: {t['TEXT_MUTED']}; font-family: {theme.FONT_MONO}; font-size: 11px;")
        self.lbl_crop.setStyleSheet(f"color: {t['TEXT_PRIMARY']}; font-family: {theme.FONT_MONO}; font-size: 11px;")
        for val_lbl in (
            self._val_bright, self._val_contrast, self._val_sharp, self._val_clahe,
            self._val_meas_width, self._val_annot_size, self._val_annot_sx, self._val_annot_sy,
            self._val_annot_lw, self._val_eraser_size, self._val_phase_thresh,
        ):
            val_lbl.setStyleSheet(f"color: {t['TEXT_SECONDARY']}; font-family: {theme.FONT_MONO}; font-size: 11px;")
        self.btn_eyedropper.setIcon(make_icon("eyedropper", t["TEXT_PRIMARY"], 13))
        self.btn_split_compare.setIcon(make_icon("split", t["TEXT_PRIMARY"], 13))
        self.btn_batch.setIcon(make_icon("batch", t["TEXT_PRIMARY"], 13))
        self.mini_hist.apply_theme()
        self.sw_scale.apply_theme()
        self.sw_show_meas.apply_theme()
        self.sw_meas_name.apply_theme()
        self.sw_annot_bg.apply_theme()
        self.sw_show_annot.apply_theme()
        self.sw_auto_wb.apply_theme()
        self.sw_phase.apply_theme()
        self.sb_color_bar.apply_theme()
        self.meas_color_bar.apply_theme()
        self.annot_color_bar.apply_theme()
        self.eraser_color_bar.apply_theme()
        for rw in self._meas_rows:
            rw.apply_theme()
        for rw in self._annot_rows:
            rw.apply_theme()
        self._refresh_slider_labels()
