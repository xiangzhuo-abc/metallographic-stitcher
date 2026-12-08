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
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QFrame, QWidget, QLabel, QPushButton, QComboBox, QDoubleSpinBox,
    QSlider, QScrollArea, QVBoxLayout, QHBoxLayout, QInputDialog,
    QMessageBox, QDialog, QCheckBox, QDialogButtonBox, QColorDialog
)

import theme
from widgets import ToggleSwitch, make_icon
from stitch_core import format_length_um, normalize_measurement, normalize_annotation

PALETTE_SWATCHES = [
    ("#141416", "纯黑"),
    ("#FAFAFA", "纯白"),
    ("#F5C518", "亮黄"),
    ("#E53935", "警示红"),
    ("#00C853", "青绿"),
    ("#1E88E5", "钴蓝"),
]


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

        for hex_c, tip in self._swatches:
            btn = QPushButton()
            btn.setFocusPolicy(Qt.NoFocus)
            btn.setFixedSize(20, 20)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(f"{tip} ({hex_c})")
            btn.clicked.connect(lambda _=False, c=hex_c: self.set_color(c, emit=True))
            lay.addWidget(btn)
            self._buttons.append((btn, hex_c.upper()))

        self._btn_custom = QPushButton("…")
        self._btn_custom.setFocusPolicy(Qt.NoFocus)
        self._btn_custom.setFixedSize(22, 20)
        self._btn_custom.setCursor(Qt.PointingHandCursor)
        self._btn_custom.setToolTip("自定义颜色")
        self._btn_custom.clicked.connect(self._pick_custom)
        lay.addWidget(self._btn_custom)
        lay.addStretch()
        self.apply_theme()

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
        c = QColorDialog.getColor(QColor(self._color), self, "选择颜色")
        if c.isValid():
            self.set_color(c.name().upper(), emit=True)

    def apply_theme(self):
        t = theme.current
        in_presets = False
        for btn, hex_c in self._buttons:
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
PRESETS_FILE = os.path.join(_APP_DIR, "calibration_presets.json")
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


class ResettableSlider(QSlider):
    """QSlider that resets to its default value on double-click."""

    def __init__(self, orientation, default_val=0, parent=None):
        super().__init__(orientation, parent)
        self._default_val = default_val
        self.setToolTip("双击滑块可单独还原该项")

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setValue(self._default_val)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class CalibrationDialog(QDialog):
    """Clean dialog for line-based calibration supporting um / mm units and auto-removing reference line."""

    def __init__(self, dist_px, line_label, parent=None):
        super().__init__(parent)
        self.setWindowTitle("按测距线标定")
        self.setFixedWidth(320)
        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        info = QLabel(f"当前参考线「{line_label}」长度：{dist_px:.1f} px\n请输入该线段的实际物理长度：")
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

        self.chk_remove = QCheckBox("标定完成后自动移除该参考线")
        self.chk_remove.setChecked(True)
        lay.addWidget(self.chk_remove)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def physical_um(self):
        v = float(self.spin_val.value())
        return v * 1000.0 if self.combo_unit.currentText() == "mm" else v


class MeasurementItemRow(QFrame):
    """Single compact measurement row: click to highlight, double-click to rename, × to delete."""
    clicked = pyqtSignal(int)
    rename_requested = pyqtSignal(int)
    delete_requested = pyqtSignal(int)

    def __init__(self, idx, label, value_text, selected=False, parent=None):
        super().__init__(parent)
        self.idx = idx
        self._selected = selected
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(26)
        self.setToolTip("单击高亮定位，双击重命名")

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 0, 4, 0)
        lay.setSpacing(6)

        self._lbl_name = QLabel(label)
        self._lbl_val = QLabel(value_text)
        self._lbl_val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self._btn_del = QPushButton("×")
        self._btn_del.setFocusPolicy(Qt.NoFocus)
        self._btn_del.setFixedSize(18, 18)
        self._btn_del.setCursor(Qt.PointingHandCursor)
        self._btn_del.setToolTip("删除此条测距")
        self._btn_del.clicked.connect(lambda: self.delete_requested.emit(self.idx))

        lay.addWidget(self._lbl_name)
        lay.addWidget(self._lbl_val, 1)
        lay.addWidget(self._btn_del)
        self.apply_theme()

    def apply_theme(self):
        t = theme.current
        bg = t["BG_ACTIVE_ROW"] if self._selected else "transparent"
        border = t["ACCENT_AMBER"] if self._selected else "transparent"
        self.setStyleSheet(
            f"MeasurementItemRow {{ background-color: {bg}; border: 1px solid {border}; border-radius: 4px; }}"
        )
        self._lbl_name.setStyleSheet(
            f"color: {t['ACCENT_AMBER'] if self._selected else t['TEXT_PRIMARY']}; "
            f"font-size: 11px; font-weight: 600; background: transparent; border: none;"
        )
        self._lbl_val.setStyleSheet(
            f"color: {t['TEXT_SECONDARY']}; font-family: {theme.FONT_MONO}; "
            f"font-size: 11px; background: transparent; border: none;"
        )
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
    scale_bar_changed = pyqtSignal(bool, float, int, str, str, str)  # show, um_per_px, bar_um, pos, style, color
    scale_bar_reset_pos_requested = pyqtSignal()
    adjustments_changed = pyqtSignal(int, float, float)         # brightness, contrast, sharpness
    compare_original_changed = pyqtSignal(bool)
    angle_changed = pyqtSignal(float)                           # absolute rotation deg
    level_guide_changed = pyqtSignal(bool)
    show_measurements_changed = pyqtSignal(bool)
    select_measurement_requested = pyqtSignal(int)
    delete_measurement_requested = pyqtSignal(int)
    rename_measurement_requested = pyqtSignal(int, str)
    clear_measurements_requested = pyqtSignal()
    # Annotation signals
    annotation_options_changed = pyqtSignal(str, str, float, bool)  # kind, color, font_scale, bg
    show_annotations_changed = pyqtSignal(bool)
    select_annotation_requested = pyqtSignal(int)
    edit_annotation_requested = pyqtSignal(int, str)
    delete_annotation_requested = pyqtSignal(int)
    clear_annotations_requested = pyqtSignal()
    # Eraser signals
    eraser_options_changed = pyqtSignal(str, int, str)          # submode, size_level, color
    eraser_eyedropper_requested = pyqtSignal()
    eraser_undo_requested = pyqtSignal()
    eraser_clear_requested = pyqtSignal()
    # Crop & export
    crop_aspect_changed = pyqtSignal(float)                     # 0.0 = free, else w/h
    auto_valid_crop_requested = pyqtSignal()
    clear_crop_requested = pyqtSignal()
    export_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("InspectorPanel")
        self.setFixedWidth(268)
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

        # Auto-hide leveling crosshair guide 1.5s after user finishes nudging angle
        self._guide_timer = QTimer(self)
        self._guide_timer.setSingleShot(True)
        self._guide_timer.setInterval(1500)
        self._guide_timer.timeout.connect(lambda: self.level_guide_changed.emit(False))

        self._init_ui()
        self.apply_theme()

    def _load_presets(self):
        data = dict(DEFAULT_PRESETS)
        if os.path.isfile(PRESETS_FILE):
            try:
                with open(PRESETS_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, dict):
                    data.update({k: float(v) for k, v in saved.items()})
            except Exception:
                pass
        return data

    def _save_presets(self):
        try:
            with open(PRESETS_FILE, "w", encoding="utf-8") as f:
                json.dump(self._presets, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(14)

        # ===== 1. 标定与比例尺 =====
        s1 = QVBoxLayout()
        s1.setSpacing(8)
        lbl1 = QLabel("标定与比例尺")
        lbl1.setObjectName("SectionLabel")
        s1.addWidget(lbl1)

        p_row = QHBoxLayout()
        p_row.setSpacing(6)
        self._lbl_obj = QLabel("物镜")
        self.combo_preset = QComboBox()
        for k in self._presets:
            self.combo_preset.addItem(k)
        self.combo_preset.setCurrentText("5X 物镜")
        self.combo_preset.currentTextChanged.connect(self._on_preset_changed)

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
        self._lbl_sb = QLabel("叠加标准比例尺")
        self.sw_scale = ToggleSwitch(checked=False)
        self.sw_scale.toggled.connect(self._emit_scale_bar)
        sb_row.addWidget(self._lbl_sb)
        sb_row.addStretch()
        sb_row.addWidget(self.sw_scale)
        s1.addLayout(sb_row)

        len_row = QHBoxLayout()
        len_row.setSpacing(8)
        self._lbl_sblen = QLabel("标尺长度")
        self.combo_bar_len = QComboBox()
        for label, val in [
            ("自动适配", 0), ("10 μm", 10), ("20 μm", 20), ("50 μm", 50), ("100 μm", 100),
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
        for label, val in [("右下角", "br"), ("左下角", "bl"), ("右上角", "tr"), ("左上角", "tl")]:
            self.combo_bar_pos.addItem(label, val)
        self.combo_bar_pos.currentIndexChanged.connect(self._emit_scale_bar)

        self.combo_bar_style = QComboBox()
        for label, val in [("卡片底板", "card"), ("无底描边", "nobg")]:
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

        sb_drag_row = QHBoxLayout()
        sb_drag_row.setSpacing(6)
        self._lbl_sb_drag = QLabel("提示：画布上可直接拖动标尺")
        self.btn_reset_sb_pos = QPushButton("归位")
        self.btn_reset_sb_pos.setObjectName("GhostBtn")
        self.btn_reset_sb_pos.setCursor(Qt.PointingHandCursor)
        self.btn_reset_sb_pos.setEnabled(False)
        self.btn_reset_sb_pos.clicked.connect(self.scale_bar_reset_pos_requested.emit)
        sb_drag_row.addWidget(self._lbl_sb_drag, 1)
        sb_drag_row.addWidget(self.btn_reset_sb_pos)
        s1.addLayout(sb_drag_row)

        lay.addLayout(s1)
        lay.addWidget(_h_line())

        # ===== 2. 测距管理 =====
        s2 = QVBoxLayout()
        s2.setSpacing(8)
        hdr2 = QHBoxLayout()
        lbl2 = QLabel("测距管理")
        lbl2.setObjectName("SectionLabel")
        self.btn_clear_meas = QPushButton("清空")
        self.btn_clear_meas.setObjectName("GhostBtn")
        self.btn_clear_meas.setCursor(Qt.PointingHandCursor)
        self.btn_clear_meas.clicked.connect(self.clear_measurements_requested.emit)
        hdr2.addWidget(lbl2)
        hdr2.addStretch()
        hdr2.addWidget(self.btn_clear_meas)
        s2.addLayout(hdr2)

        show_m_row = QHBoxLayout()
        self._lbl_show_m = QLabel("显示测距线")
        self.sw_show_meas = ToggleSwitch(checked=True)
        self.sw_show_meas.toggled.connect(self.show_measurements_changed.emit)
        show_m_row.addWidget(self._lbl_show_m)
        show_m_row.addStretch()
        show_m_row.addWidget(self.sw_show_meas)
        s2.addLayout(show_m_row)

        self._meas_box = QFrame()
        self._meas_box_lay = QVBoxLayout(self._meas_box)
        self._meas_box_lay.setContentsMargins(4, 4, 4, 4)
        self._meas_box_lay.setSpacing(2)
        self._lbl_meas_empty = QLabel("点击「测距」后支持两点点击或拖拽画线\n按住 Shift 锁 0°/45°/90°，可拖端点微调")
        self._lbl_meas_empty.setWordWrap(True)
        self._meas_box_lay.addWidget(self._lbl_meas_empty)
        s2.addWidget(self._meas_box)

        lay.addLayout(s2)
        lay.addWidget(_h_line())

        # ===== 2b. 文字与标号标注 =====
        s_ann = QVBoxLayout()
        s_ann.setSpacing(8)
        hdr_ann = QHBoxLayout()
        lbl_ann = QLabel("文字与标号标注")
        lbl_ann.setObjectName("SectionLabel")
        self.btn_clear_annot = QPushButton("清空")
        self.btn_clear_annot.setObjectName("GhostBtn")
        self.btn_clear_annot.setCursor(Qt.PointingHandCursor)
        self.btn_clear_annot.setEnabled(False)
        self.btn_clear_annot.clicked.connect(self.clear_annotations_requested.emit)
        hdr_ann.addWidget(lbl_ann)
        hdr_ann.addStretch()
        hdr_ann.addWidget(self.btn_clear_annot)
        s_ann.addLayout(hdr_ann)

        ann_top = QHBoxLayout()
        ann_top.setSpacing(6)
        self._lbl_ann_kind = QLabel("样式")
        self.combo_annot_kind = QComboBox()
        for label, val in [
            ("自由文字", "text"),
            ("数字标号 (1,2,3)", "number"),
            ("字母标号 (A,B,C)", "letter"),
            ("箭头指示", "arrow"),
        ]:
            self.combo_annot_kind.addItem(label, val)
        self.combo_annot_kind.currentIndexChanged.connect(self._emit_annot_options)
        ann_top.addWidget(self._lbl_ann_kind)
        ann_top.addWidget(self.combo_annot_kind, 1)
        s_ann.addLayout(ann_top)

        ann_col_row = QHBoxLayout()
        ann_col_row.setSpacing(6)
        self._lbl_ann_color = QLabel("颜色")
        self.annot_color_bar = ColorSwatchBar("#F5C518")
        self.annot_color_bar.color_changed.connect(self._emit_annot_options)
        ann_col_row.addWidget(self._lbl_ann_color)
        ann_col_row.addWidget(self.annot_color_bar, 1)
        s_ann.addLayout(ann_col_row)

        ann_size_row = QHBoxLayout()
        ann_size_row.setSpacing(6)
        self._lbl_ann_size = QLabel("字号")
        self.sl_annot_size = ResettableSlider(Qt.Horizontal, default_val=100)
        self.sl_annot_size.setRange(60, 240)
        self.sl_annot_size.setValue(100)
        self.sl_annot_size.valueChanged.connect(self._emit_annot_options)
        self._val_annot_size = QLabel("1.0×")
        ann_size_row.addWidget(self._lbl_ann_size)
        ann_size_row.addWidget(self.sl_annot_size, 1)
        ann_size_row.addWidget(self._val_annot_size)
        s_ann.addLayout(ann_size_row)

        ann_sw_row = QHBoxLayout()
        self._lbl_ann_bg = QLabel("底框/徽章")
        self.sw_annot_bg = ToggleSwitch(checked=True)
        self.sw_annot_bg.toggled.connect(self._emit_annot_options)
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
        self._lbl_annot_empty = QLabel("点击顶部「标注」后在画布单击放置\n箭头需拖拽拉出；可拖动移位，双击改字")
        self._lbl_annot_empty.setWordWrap(True)
        self._annot_box_lay.addWidget(self._lbl_annot_empty)
        s_ann.addWidget(self._annot_box)

        lay.addLayout(s_ann)
        lay.addWidget(_h_line())

        # ===== 2c. 橡皮擦修补 =====
        s_er = QVBoxLayout()
        s_er.setSpacing(8)
        hdr_er = QHBoxLayout()
        lbl_er = QLabel("橡皮擦修补")
        lbl_er.setObjectName("SectionLabel")
        self.btn_undo_eraser = QPushButton("撤销")
        self.btn_undo_eraser.setObjectName("GhostBtn")
        self.btn_undo_eraser.setCursor(Qt.PointingHandCursor)
        self.btn_undo_eraser.setEnabled(False)
        self.btn_undo_eraser.clicked.connect(self.eraser_undo_requested.emit)
        self.btn_clear_eraser = QPushButton("清空")
        self.btn_clear_eraser.setObjectName("GhostBtn")
        self.btn_clear_eraser.setCursor(Qt.PointingHandCursor)
        self.btn_clear_eraser.setEnabled(False)
        self.btn_clear_eraser.clicked.connect(self.eraser_clear_requested.emit)
        hdr_er.addWidget(lbl_er)
        hdr_er.addStretch()
        hdr_er.addWidget(self.btn_undo_eraser)
        hdr_er.addWidget(self.btn_clear_eraser)
        s_er.addLayout(hdr_er)

        er_mode_row = QHBoxLayout()
        er_mode_row.setSpacing(6)
        self._lbl_er_mode = QLabel("模式")
        self.combo_eraser_mode = QComboBox()
        self.combo_eraser_mode.addItem("智能修补（去污点/旧字）", "inpaint")
        self.combo_eraser_mode.addItem("纯色覆盖（擦杂边/涂白）", "color")
        self.combo_eraser_mode.currentIndexChanged.connect(self._emit_eraser_options)
        er_mode_row.addWidget(self._lbl_er_mode)
        er_mode_row.addWidget(self.combo_eraser_mode, 1)
        s_er.addLayout(er_mode_row)

        er_sz_row = QHBoxLayout()
        er_sz_row.setSpacing(6)
        self._lbl_er_sz = QLabel("画笔")
        self.sl_eraser_size = ResettableSlider(Qt.Horizontal, default_val=22)
        self.sl_eraser_size.setRange(4, 120)
        self.sl_eraser_size.setValue(22)
        self.sl_eraser_size.valueChanged.connect(self._emit_eraser_options)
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
            swatches=[("#FFFFFF", "纯白"), ("#000000", "纯黑"), ("#C8C8C8", "浅灰"), ("#808080", "中灰")],
        )
        self.eraser_color_bar.color_changed.connect(self._emit_eraser_options)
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

        self._lbl_eraser_count = QLabel("非破坏性修补：0 笔（原图不受损，支持 Ctrl+Z）")
        s_er.addWidget(self._lbl_eraser_count)

        lay.addLayout(s_er)
        lay.addWidget(_h_line())

        # ===== 3. 旋转校直与框选 =====
        s2b = QVBoxLayout()
        s2b.setSpacing(8)
        lbl2b = QLabel("旋转与框选")
        lbl2b.setObjectName("SectionLabel")
        s2b.addWidget(lbl2b)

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
        for label, val in [("自由比例", 0.0), ("1:1 正方", 1.0), ("4:3 报告", 4.0 / 3.0), ("16:9 宽屏", 16.0 / 9.0)]:
            self.combo_crop_ratio.addItem(label, val)
        self.combo_crop_ratio.currentIndexChanged.connect(
            lambda: self.crop_aspect_changed.emit(float(self.combo_crop_ratio.currentData() or 0.0))
        )

        self.btn_auto_crop = QPushButton("自动有效区")
        self.btn_auto_crop.setObjectName("SecondaryBtn")
        self.btn_auto_crop.setFixedHeight(26)
        self.btn_auto_crop.setToolTip("自动框选去除四周黑边的最大有效金相区域")
        self.btn_auto_crop.setCursor(Qt.PointingHandCursor)
        self.btn_auto_crop.clicked.connect(self.auto_valid_crop_requested.emit)

        crop_opt_row.addWidget(self.combo_crop_ratio, 1)
        crop_opt_row.addWidget(self.btn_auto_crop)
        s2b.addLayout(crop_opt_row)

        crop_row = QHBoxLayout()
        crop_row.setSpacing(6)
        self.lbl_crop = QLabel("框选：未框选")
        self.btn_clear_crop = QPushButton("清除")
        self.btn_clear_crop.setObjectName("GhostBtn")
        self.btn_clear_crop.setCursor(Qt.PointingHandCursor)
        self.btn_clear_crop.setEnabled(False)
        self.btn_clear_crop.clicked.connect(self.clear_crop_requested.emit)
        crop_row.addWidget(self.lbl_crop, 1)
        crop_row.addWidget(self.btn_clear_crop)
        s2b.addLayout(crop_row)

        lay.addLayout(s2b)
        lay.addWidget(_h_line())

        # ===== 4. 画面微调 =====
        s3 = QVBoxLayout()
        s3.setSpacing(8)
        hdr3 = QHBoxLayout()
        lbl3 = QLabel("画面微调")
        lbl3.setObjectName("SectionLabel")

        self.btn_compare = QPushButton("按住对比")
        self.btn_compare.setObjectName("SecondaryBtn")
        self.btn_compare.setFixedHeight(24)
        self.btn_compare.setToolTip("按住查看未调色原图，松开恢复当前微调")
        self.btn_compare.setCursor(Qt.PointingHandCursor)
        self.btn_compare.pressed.connect(lambda: self.compare_original_changed.emit(True))
        self.btn_compare.released.connect(lambda: self.compare_original_changed.emit(False))

        self.btn_reset_adj = QPushButton("还原")
        self.btn_reset_adj.setObjectName("GhostBtn")
        self.btn_reset_adj.setCursor(Qt.PointingHandCursor)
        self.btn_reset_adj.clicked.connect(lambda: self.reset_adjustments(emit=True))

        hdr3.addWidget(lbl3)
        hdr3.addStretch()
        hdr3.addWidget(self.btn_compare)
        hdr3.addWidget(self.btn_reset_adj)
        s3.addLayout(hdr3)

        self.sl_bright, self._val_bright, r_b = self._make_slider("亮度", -50, 50, 0)
        self.sl_contrast, self._val_contrast, r_c = self._make_slider("对比度", 50, 200, 100)
        self.sl_sharp, self._val_sharp, r_s = self._make_slider("锐度", 0, 200, 0)
        s3.addLayout(r_b)
        s3.addLayout(r_c)
        s3.addLayout(r_s)

        lay.addLayout(s3)
        lay.addStretch()

        scroll.setWidget(container)
        root.addWidget(scroll, 1)

        # Pinned Export Footer
        root.addWidget(_h_line())
        exp_box = QWidget()
        el = QVBoxLayout(exp_box)
        el.setContentsMargins(16, 12, 16, 14)
        el.setSpacing(4)
        self.btn_export = QPushButton("导出高清编辑图")
        self.btn_export.setObjectName("PrimaryBtn")
        self.btn_export.setCursor(Qt.PointingHandCursor)
        self.btn_export.clicked.connect(self.export_requested.emit)
        self._lbl_exp_hint = QLabel("将校直、裁剪、比例尺、测距与微调烘焙至全分辨率新文件")
        self._lbl_exp_hint.setWordWrap(True)
        el.addWidget(self.btn_export)
        el.addWidget(self._lbl_exp_hint)
        root.addWidget(exp_box)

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
        col.addLayout(top)
        col.addWidget(sl)
        return sl, val, col

    # ---- Calibration & Scale Bar ----
    def _on_preset_changed(self, text):
        if self._syncing:
            return
        val = self._last_custom_um if text == "自定义" else self._presets.get(text, 0.0)
        self._syncing = True
        self.spin_um.setValue(val)
        self._syncing = False
        self._emit_scale_bar()
        self.update_measurements(self._measurements, self._selected_meas_idx)

    def _on_um_changed(self, val):
        if not self._syncing:
            self._last_custom_um = float(val)
            if self.combo_preset.currentText() != "自定义":
                self._syncing = True
                self.combo_preset.setCurrentText("自定义")
                self._syncing = False
        self._emit_scale_bar()
        self.update_measurements(self._measurements, self._selected_meas_idx)

    def _on_save_preset(self):
        cur_um = float(self.spin_um.value())
        if cur_um <= 0:
            QMessageBox.warning(self, "无效标定值", "请先输入或标定一个大于 0 的 μm/px 数值。")
            return
        default_name = self.combo_preset.currentText()
        if default_name == "自定义":
            default_name = "新物镜预设"
        name, ok = QInputDialog.getText(
            self, "保存物镜预设",
            f"将当前标定值 ({cur_um:.5f} μm/px) 保存为预设名称：",
            text=default_name,
        )
        if not ok or not name.strip() or name.strip() == "自定义":
            return
        name = name.strip()
        self._presets[name] = cur_um
        self._save_presets()
        self._syncing = True
        if self.combo_preset.findText(name) < 0:
            self.combo_preset.addItem(name)
        self.combo_preset.setCurrentText(name)
        self._syncing = False

    def _on_calibrate_from_line(self):
        if not self._measurements:
            QMessageBox.information(
                self, "请先拉线",
                "请先点击顶部「测距」工具，在画布上沿已知长度（如标定尺或试样厚度）画一条直线，再点击「拉线标定」。"
            )
            return
        idx = self._selected_meas_idx if (0 <= self._selected_meas_idx < len(self._measurements)) else (len(self._measurements) - 1)
        m = normalize_measurement(self._measurements[idx], idx + 1)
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
                    self.delete_measurement_requested.emit(idx)

    def _emit_scale_bar(self, *_):
        self.scale_bar_changed.emit(
            self.sw_scale.isChecked(),
            float(self.spin_um.value()),
            int(self.combo_bar_len.currentData() or 0),
            str(self.combo_bar_pos.currentData() or "br"),
            str(self.combo_bar_style.currentData() or "card"),
            self.sb_color_bar.color(),
        )

    def update_scale_bar_custom_pos(self, custom_pos):
        self.btn_reset_sb_pos.setEnabled(custom_pos is not None)
        if custom_pos is not None:
            self._lbl_sb_drag.setText("位置：已自由拖动")
        else:
            self._lbl_sb_drag.setText("提示：画布上可直接拖动标尺")

    # ---- Annotations ----
    def _emit_annot_options(self, *_):
        fscale = self.sl_annot_size.value() / 100.0
        self._val_annot_size.setText(f"{fscale:.1f}×")
        self.annotation_options_changed.emit(
            str(self.combo_annot_kind.currentData() or "text"),
            self.annot_color_bar.color(),
            fscale,
            self.sw_annot_bg.isChecked(),
        )

    def annotation_options(self):
        return (
            str(self.combo_annot_kind.currentData() or "text"),
            self.annot_color_bar.color(),
            self.sl_annot_size.value() / 100.0,
            self.sw_annot_bg.isChecked(),
        )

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

        for rw in self._annot_rows:
            self._annot_box_lay.removeWidget(rw)
            rw.hide()
            rw.setParent(None)
            rw.deleteLater()
        self._annot_rows.clear()

        if not self._annotations:
            self._lbl_annot_empty.setVisible(True)
            self.btn_clear_annot.setEnabled(False)
            return

        self._lbl_annot_empty.setVisible(False)
        self.btn_clear_annot.setEnabled(True)
        kind_tag = {"text": "文字", "number": "数字", "letter": "字母", "arrow": "箭头"}
        for idx, a in enumerate(self._annotations):
            k_lbl = kind_tag.get(a["kind"], "标注")
            txt_show = a["text"] if a["text"] else "(无文字)"
            if len(txt_show) > 12:
                txt_show = txt_show[:11] + "…"
            row = MeasurementItemRow(idx, txt_show, k_lbl, selected=(idx == self._selected_annot_idx))
            row.setToolTip("单击高亮定位，双击修改文字")
            row.clicked.connect(self._on_annot_row_clicked)
            row.rename_requested.connect(self._on_annot_row_edit)
            row.delete_requested.connect(self.delete_annotation_requested.emit)
            self._annot_box_lay.addWidget(row)
            self._annot_rows.append(row)

    def _on_annot_row_clicked(self, idx):
        self._selected_annot_idx = idx
        self.select_annotation_requested.emit(idx)
        self.update_annotations(self._annotations, idx)

    def _on_annot_row_edit(self, idx):
        if 0 <= idx < len(self._annotations):
            old_t = self._annotations[idx]["text"]
            new_t, ok = QInputDialog.getText(self, "编辑标注文字", "输入新的标注文字（箭头可留空）：", text=old_t)
            if ok:
                if self._annotations[idx]["kind"] == "arrow" or new_t.strip():
                    self.edit_annotation_requested.emit(idx, new_t.strip())

    # ---- Eraser ----
    def _emit_eraser_options(self, *_):
        mode = str(self.combo_eraser_mode.currentData() or "inpaint")
        sz = int(self.sl_eraser_size.value())
        self._val_eraser_size.setText(str(sz))
        self._er_color_widget.setVisible(mode == "color")
        self.eraser_options_changed.emit(mode, sz, self.eraser_color_bar.color())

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
        self.btn_undo_eraser.setEnabled(c > 0)
        self.btn_clear_eraser.setEnabled(c > 0)
        self._lbl_eraser_count.setText(f"非破坏性修补：{c} 笔（原图不受损，支持 Ctrl+Z）")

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

        # Fast in-place update when row count, labels, and selection match (zero flicker while dragging endpoints!)
        if (
            self._measurements
            and len(self._meas_rows) == len(self._measurements)
            and all(
                rw._lbl_name.text() == m["label"] and rw._selected == (i == self._selected_meas_idx)
                for i, (rw, m) in enumerate(zip(self._meas_rows, self._measurements))
            )
        ):
            for rw, m in zip(self._meas_rows, self._measurements):
                d_px = math.hypot(m["x2"] - m["x1"], m["y2"] - m["y1"])
                rw._lbl_val.setText(
                    format_length_um(d_px * um_per_px, ascii_only=False) if um_per_px > 0 else f"{d_px:.1f} px"
                )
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
            return

        self._lbl_meas_empty.setVisible(False)
        self.btn_clear_meas.setEnabled(True)
        for idx, m in enumerate(self._measurements):
            d_px = math.hypot(m["x2"] - m["x1"], m["y2"] - m["y1"])
            val_txt = format_length_um(d_px * um_per_px, ascii_only=False) if um_per_px > 0 else f"{d_px:.1f} px"
            row = MeasurementItemRow(idx, m["label"], val_txt, selected=(idx == self._selected_meas_idx))
            row.clicked.connect(self._on_meas_row_clicked)
            row.rename_requested.connect(self._on_meas_row_rename)
            row.delete_requested.connect(self.delete_measurement_requested.emit)
            self._meas_box_lay.addWidget(row)
            self._meas_rows.append(row)

    def _on_meas_row_clicked(self, idx):
        self._selected_meas_idx = idx
        self.select_measurement_requested.emit(idx)
        self.update_measurements(self._measurements, idx)

    def _on_meas_row_rename(self, idx):
        if 0 <= idx < len(self._measurements):
            old_lbl = self._measurements[idx]["label"]
            new_lbl, ok = QInputDialog.getText(self, "重命名测距", "输入简短备注名称（如 熔宽、熔深、气孔）：", text=old_lbl)
            if ok and new_lbl.strip():
                self.rename_measurement_requested.emit(idx, new_lbl.strip())

    # ---- Sliders & Crop ----
    def _refresh_slider_labels(self):
        b = self.sl_bright.value()
        c = self.sl_contrast.value() / 100.0
        s = self.sl_sharp.value() / 100.0
        self._val_bright.setText(f"{b:+d}")
        self._val_contrast.setText(f"{c:.2f}×")
        self._val_sharp.setText(f"{s:.2f}")
        return b, c, s

    def _on_slider_changed(self, *_):
        self._refresh_slider_labels()
        self._adj_timer.start()

    def _emit_adjustments(self):
        b, c, s = self._refresh_slider_labels()
        self.adjustments_changed.emit(b, c, s)

    def set_adjustments_ui(self, b, c, s):
        self.sl_bright.blockSignals(True)
        self.sl_contrast.blockSignals(True)
        self.sl_sharp.blockSignals(True)
        self.sl_bright.setValue(int(b))
        self.sl_contrast.setValue(int(round(c * 100)))
        self.sl_sharp.setValue(int(round(s * 100)))
        self.sl_bright.blockSignals(False)
        self.sl_contrast.blockSignals(False)
        self.sl_sharp.blockSignals(False)
        self._refresh_slider_labels()

    def reset_adjustments(self, emit=True):
        self._adj_timer.stop()
        self.set_adjustments_ui(0, 1.0, 0.0)
        if emit:
            self._emit_adjustments()

    def adjustment_values(self):
        return (self.sl_bright.value(), self.sl_contrast.value() / 100.0, self.sl_sharp.value() / 100.0)

    def scale_bar_values(self):
        return (
            self.sw_scale.isChecked(),
            float(self.spin_um.value()),
            int(self.combo_bar_len.currentData() or 0),
            str(self.combo_bar_pos.currentData() or "br"),
            str(self.combo_bar_style.currentData() or "card"),
            self.sb_color_bar.color(),
        )

    def set_show_measurements_ui(self, show):
        self.sw_show_meas.blockSignals(True)
        self.sw_show_meas.setChecked(bool(show))
        self.sw_show_meas.blockSignals(False)

    def update_crop(self, rect):
        if rect is None:
            self.lbl_crop.setText("框选：未框选")
            self.btn_clear_crop.setEnabled(False)
        else:
            w = int(round(rect[2] - rect[0]))
            h = int(round(rect[3] - rect[1]))
            self.lbl_crop.setText(f"框选：{w:,} × {h:,} px")
            self.btn_clear_crop.setEnabled(True)

    def apply_theme(self):
        t = theme.current
        self.setStyleSheet(f"""
            QFrame#InspectorPanel {{
                background-color: {t["BG_SIDEBAR"]};
                border-left: 1px solid {t["BORDER_HAIRLINE"]};
            }}
            QComboBox, QDoubleSpinBox {{
                background-color: {t["BG_INPUT"]};
                border: 1px solid {t["BORDER_BUTTON"]};
                border-radius: 5px;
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
            self._lbl_show_m, self._lbl_ann_kind, self._lbl_ann_color, self._lbl_ann_size,
            self._lbl_ann_bg, self._lbl_show_ann, self._lbl_er_mode, self._lbl_er_sz,
        ):
            lbl.setStyleSheet(f"color: {t['TEXT_SECONDARY']}; font-size: 12px;")
        for box in (self._meas_box, self._annot_box):
            box.setStyleSheet(
                f"QFrame {{ background-color: {t['BG_SURFACE']}; border: 1px solid {t['BORDER_HAIRLINE']}; border-radius: 6px; }}"
            )
        for empty_lbl in (self._lbl_meas_empty, self._lbl_annot_empty):
            empty_lbl.setStyleSheet(
                f"color: {t['TEXT_MUTED']}; font-size: 11px; background: transparent; border: none; padding: 4px;"
            )
        self._lbl_sb_drag.setStyleSheet(f"color: {t['TEXT_MUTED']}; font-size: 11px;")
        self._lbl_eraser_count.setStyleSheet(f"color: {t['TEXT_MUTED']}; font-size: 11px;")
        self.lbl_crop.setStyleSheet(f"color: {t['TEXT_PRIMARY']}; font-family: {theme.FONT_MONO}; font-size: 11px;")
        for val_lbl in (self._val_bright, self._val_contrast, self._val_sharp, self._val_annot_size, self._val_eraser_size):
            val_lbl.setStyleSheet(f"color: {t['TEXT_SECONDARY']}; font-family: {theme.FONT_MONO}; font-size: 11px;")
        self._lbl_exp_hint.setStyleSheet(f"color: {t['TEXT_MUTED']}; font-size: 11px;")
        self.btn_eyedropper.setIcon(make_icon("eyedropper", t["TEXT_PRIMARY"], 13))
        self.sw_scale.apply_theme()
        self.sw_show_meas.apply_theme()
        self.sw_annot_bg.apply_theme()
        self.sw_show_annot.apply_theme()
        self.sb_color_bar.apply_theme()
        self.annot_color_bar.apply_theme()
        self.eraser_color_bar.apply_theme()
        for rw in self._meas_rows:
            rw.apply_theme()
        for rw in self._annot_rows:
            rw.apply_theme()
        self._refresh_slider_labels()
