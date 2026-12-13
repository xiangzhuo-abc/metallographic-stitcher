"""
金相显微拼图工作台 — 原生 PyQt5 三主题（暖奶牛工坊 / 实验室浅色 / 工业暗房）+ 金相检视测量标注完整版
"""
import os
import sys
import json
import traceback

# Preload modern MSVC runtime before PyQt5/OpenCV on Windows dev mode to avoid DLL conflict
if sys.platform.startswith("win") and "PyQt5" not in sys.modules and not getattr(sys, "frozen", False):
    import ctypes
    _sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for _dll in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll"):
        _dp = os.path.join(_sys32, _dll)
        if os.path.isfile(_dp):
            try:
                ctypes.WinDLL(_dp)
            except Exception:
                pass

from PIL import Image
from PyQt5.QtCore import Qt, QEvent, QThread, QTimer, pyqtSignal, QSize, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton,
    QLineEdit, QComboBox, QSlider, QProgressBar, QScrollArea, QFileDialog, QMessageBox,
    QVBoxLayout, QHBoxLayout, QSizePolicy
)

from stitch_core import (
    IMAGE_EXTS, discover_sample_folders, list_images, stitch_folder, export_processed_fullres
)
import theme
from widgets import (
    make_icon, CowMascotBadge, ToggleSwitch, SegmentedControl,
    DropZoneWidget, SpecimenRowWidget, OpticalCanvasWidget
)
from inspector import InspectorPanel
from updater import APP_VERSION, UpdateCheckWorker, UpdateDialog, load_ignored_version

Image.MAX_IMAGE_PIXELS = None


def _find_asset(filename):
    """Locate bundled asset (app_icon.png / app_icon.ico) in dev or PyInstaller frozen mode."""
    bases = []
    if getattr(sys, "frozen", False):
        if hasattr(sys, "_MEIPASS"):
            bases.append(sys._MEIPASS)
        bases.append(os.path.dirname(sys.executable))
    bases.append(os.path.dirname(os.path.abspath(__file__)))
    for b in bases:
        p = os.path.join(b, filename)
        if os.path.isfile(p):
            return p
    return None


class StitchWorker(QThread):
    item_started = pyqtSignal(int)
    item_progress = pyqtSignal(int, int, str)
    item_finished = pyqtSignal(int, dict)
    item_failed = pyqtSignal(int, str)
    all_finished = pyqtSignal()

    def __init__(self, tasks, out_dir, out_format, crop_black, save_preview):
        """tasks: list of (row_idx, folder_path) pairs to stitch."""
        super().__init__()
        self.tasks = list(tasks)
        self.out_dir = out_dir
        self.out_format = out_format
        self.crop_black = crop_black
        self.save_preview = save_preview
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        for idx, folder in self.tasks:
            if self._cancelled:
                break
            self.item_started.emit(idx)
            try:
                out_dir = self.out_dir
                if not out_dir:
                    out_dir = os.path.join(os.path.dirname(os.path.normpath(folder)), "stitched")
                res = stitch_folder(
                    folder_path=folder,
                    out_dir=out_dir,
                    out_format=self.out_format,
                    crop_black=self.crop_black,
                    save_preview=self.save_preview,
                    progress_cb=lambda pct, msg, r=idx: self.item_progress.emit(r, pct, msg),
                    cancel_check=lambda: self._cancelled,
                )
                self.item_finished.emit(idx, res)
            except InterruptedError:
                self.item_failed.emit(idx, "已停止")
                break
            except Exception as e:
                traceback.print_exc()
                self.item_failed.emit(idx, str(e))
        self.all_finished.emit()


class ExportWorker(QThread):
    finished_ok = pyqtSignal(str, int, int)
    failed = pyqtSignal(str)

    def __init__(self, kwargs):
        super().__init__()
        self.kwargs = kwargs

    def run(self):
        try:
            dst = self.kwargs["dst_path"]
            if not os.path.splitext(dst)[1]:
                dst = dst + ".jpg"
                self.kwargs["dst_path"] = dst
            w, h = export_processed_fullres(**self.kwargs)
            self.finished_ok.emit(dst, w, h)
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e))


def _h_divider():
    line = QFrame()
    line.setObjectName("SectionDivider")
    return line


def _v_divider(height=14):
    line = QFrame()
    line.setObjectName("VerticalDivider")
    line.setFixedHeight(height)
    return line


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("金相显微拼图工作台")
        icon_path = _find_asset("app_icon.ico") or _find_asset("app_icon.png")
        if icon_path:
            self.setWindowIcon(QIcon(icon_path))
        self.resize(1360, 790)
        self.setMinimumSize(1040, 640)
        self.setAcceptDrops(True)

        self.folders = []
        self.rows = []
        self.results = {}
        self.edit_states = {}  # folder_key -> canvas state dict (persists across specimen switches)
        self.selected_idx = -1
        self.worker = None
        self.export_worker = None
        self._is_running = False
        self._theme_mode = "cow"
        self._tool_mode = "pan"
        self._compact_toolbar = None
        self._update_worker = None
        self._pending_update = None
        self._update_check_manual = False

        self._init_ui()
        # Prevent buttons, toggles, combos & sliders from stealing Spacebar/Arrow keyboard focus
        for w in self.findChildren((QPushButton, ToggleSwitch, QComboBox, QSlider)):
            w.setFocusPolicy(Qt.NoFocus)
        self.apply_theme("cow")
        self._update_toolbar_compactness()
        QTimer.singleShot(2500, self._check_updates_silent)

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ==================== LEFT SIDEBAR (296px) ====================
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(296)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.setSpacing(0)

        # 1. Brand Header (56px)
        header = QWidget()
        header.setFixedHeight(56)
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(16, 0, 16, 0)
        h_lay.setSpacing(10)

        self._logo_box = CowMascotBadge(34)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        lbl_title = QLabel("金相显微拼图工作台")
        lbl_title.setObjectName("BrandTitle")

        status_line = QHBoxLayout()
        status_line.setContentsMargins(0, 0, 0, 0)
        status_line.setSpacing(6)
        self._engine_dot = QLabel()
        self._engine_dot.setFixedSize(6, 6)
        self._engine_lbl = QLabel("就绪")
        status_line.addWidget(self._engine_dot)
        status_line.addWidget(self._engine_lbl)
        status_line.addStretch()

        title_col.addWidget(lbl_title)
        title_col.addLayout(status_line)

        h_lay.addWidget(self._logo_box)
        h_lay.addLayout(title_col, 1)
        sb.addWidget(header)
        sb.addWidget(_h_divider())

        # 2. Control Body
        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(16, 16, 16, 16)
        body_lay.setSpacing(16)

        self.drop_zone = DropZoneWidget()
        self.drop_zone.clicked.connect(self.on_add_folder)
        self.drop_zone.paths_dropped.connect(self.on_paths_dropped)
        body_lay.addWidget(self.drop_zone)

        imp_row = QHBoxLayout()
        imp_row.setContentsMargins(0, 0, 0, 0)
        imp_row.setSpacing(8)
        self.btn_add_folder = QPushButton("添加目录")
        self.btn_add_folder.setObjectName("SecondaryBtn")
        self.btn_add_folder.setFixedHeight(28)
        self.btn_add_folder.setIconSize(QSize(14, 14))
        self.btn_add_folder.setCursor(Qt.PointingHandCursor)
        self.btn_add_folder.setToolTip("选择包含多张显微视野的试样文件夹进行拼接")
        self.btn_add_folder.clicked.connect(self.on_add_folder)

        self.btn_add_images = QPushButton("导入单图")
        self.btn_add_images.setObjectName("SecondaryBtn")
        self.btn_add_images.setFixedHeight(28)
        self.btn_add_images.setIconSize(QSize(14, 14))
        self.btn_add_images.setCursor(Qt.PointingHandCursor)
        self.btn_add_images.setToolTip("直接导入已拼好或单视野图片进行比例尺、标注、橡皮擦与导出")
        self.btn_add_images.clicked.connect(self.on_add_images)

        imp_row.addWidget(self.btn_add_folder, 1)
        imp_row.addWidget(self.btn_add_images, 1)
        body_lay.addLayout(imp_row)

        # Queue
        queue_block = QVBoxLayout()
        queue_block.setContentsMargins(0, 0, 0, 0)
        queue_block.setSpacing(8)

        q_hdr = QHBoxLayout()
        q_hdr.setContentsMargins(0, 0, 0, 0)
        self.lbl_queue_title = QLabel("试样队列")
        self.lbl_queue_title.setObjectName("SectionLabel")
        self.lbl_queue_count = QLabel("0 组")
        self.lbl_queue_count.setObjectName("MonoMeta")
        self.btn_clear = QPushButton("清空")
        self.btn_clear.setObjectName("GhostBtn")
        self.btn_clear.setCursor(Qt.PointingHandCursor)
        self.btn_clear.clicked.connect(self.on_clear)
        self.btn_clear.setEnabled(False)

        q_hdr.addWidget(self.lbl_queue_title)
        q_hdr.addSpacing(6)
        q_hdr.addWidget(self.lbl_queue_count)
        q_hdr.addStretch()
        q_hdr.addWidget(self.btn_clear)
        queue_block.addLayout(q_hdr)

        self.queue_scroll = QScrollArea()
        self.queue_scroll.setWidgetResizable(True)
        self.queue_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.queue_container = QWidget()
        self.queue_layout = QVBoxLayout(self.queue_container)
        self.queue_layout.setContentsMargins(0, 0, 0, 0)
        self.queue_layout.setSpacing(4)
        self.queue_layout.addStretch()
        self.queue_scroll.setWidget(self.queue_container)
        queue_block.addWidget(self.queue_scroll, 1)

        body_lay.addLayout(queue_block, 1)
        body_lay.addWidget(_h_divider())

        # Settings
        settings_block = QVBoxLayout()
        settings_block.setContentsMargins(0, 0, 0, 0)
        settings_block.setSpacing(12)

        lbl_set = QLabel("输出设置")
        lbl_set.setObjectName("SectionLabel")
        settings_block.addWidget(lbl_set)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        self.edit_out = QLineEdit()
        self.edit_out.setPlaceholderText("默认 stitched 目录")
        self.btn_browse_out = QPushButton("选择")
        self.btn_browse_out.setObjectName("SecondaryBtn")
        self.btn_browse_out.setCursor(Qt.PointingHandCursor)
        self.btn_browse_out.setFixedHeight(30)
        self.btn_browse_out.clicked.connect(self.on_browse_out)
        out_row.addWidget(self.edit_out, 1)
        out_row.addWidget(self.btn_browse_out)
        settings_block.addLayout(out_row)

        self.fmt_control = SegmentedControl([
            ("JPG 95%", "jpg"),
            ("PNG", "png"),
            ("TIFF", "tif"),
        ])
        settings_block.addWidget(self.fmt_control)

        t1_row = QHBoxLayout()
        self._t1_lbl = QLabel("生成预览图")
        self.sw_preview = ToggleSwitch(checked=True)
        t1_row.addWidget(self._t1_lbl)
        t1_row.addStretch()
        t1_row.addWidget(self.sw_preview)
        settings_block.addLayout(t1_row)

        t2_row = QHBoxLayout()
        self._t2_lbl = QLabel("裁切黑边")
        self.sw_crop = ToggleSwitch(checked=False)
        t2_row.addWidget(self._t2_lbl)
        t2_row.addStretch()
        t2_row.addWidget(self.sw_crop)
        settings_block.addLayout(t2_row)

        body_lay.addLayout(settings_block)
        sb.addWidget(body, 1)

        # 3. Bottom Action Bar
        sb.addWidget(_h_divider())
        action_bar = QWidget()
        act_lay = QVBoxLayout(action_bar)
        act_lay.setContentsMargins(16, 12, 16, 16)
        act_lay.setSpacing(8)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_start = QPushButton("开始拼接")
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.setIconSize(QSize(14, 14))
        self.btn_start.setCursor(Qt.PointingHandCursor)
        self.btn_start.clicked.connect(self.on_start)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("DangerBtn")
        self.btn_stop.setFixedWidth(64)
        self.btn_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.on_stop)

        btn_row.addWidget(self.btn_start, 1)
        btn_row.addWidget(self.btn_stop)
        act_lay.addLayout(btn_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("SlimProgress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        act_lay.addWidget(self.progress_bar)

        stat_row = QHBoxLayout()
        self.lbl_status = QLabel("就绪")
        self.lbl_progress_count = QLabel("")
        stat_row.addWidget(self.lbl_status, 1)
        stat_row.addWidget(self.lbl_progress_count)
        act_lay.addLayout(stat_row)

        sb.addWidget(action_bar)
        root.addWidget(sidebar)

        # ==================== RIGHT WORKSPACE ====================
        right_panel = QWidget()
        rp = QVBoxLayout(right_panel)
        rp.setContentsMargins(0, 0, 0, 0)
        rp.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(56)
        tb = QHBoxLayout(topbar)
        tb.setContentsMargins(16, 0, 16, 0)
        tb.setSpacing(10)

        self.lbl_viewport_title = QLabel("未选择试样")
        self.lbl_viewport_title.setObjectName("ViewportTitle")
        self.lbl_viewport_title.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        self.lbl_viewport_title.setMinimumWidth(64)
        self.lbl_viewport_title.setMaximumWidth(150)
        tb.addWidget(self.lbl_viewport_title)
        tb.addWidget(_v_divider(16))

        # Zoom cluster (Fixed horizontal policy — never squished)
        self._zoom_box = QFrame()
        self._zoom_box.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        zb = QHBoxLayout(self._zoom_box)
        zb.setContentsMargins(2, 2, 2, 2)
        zb.setSpacing(2)

        self.btn_zoom_out = self._make_tool_btn("", "缩小", 28)
        self.btn_zoom_out.setProperty("compact", "true")
        self.btn_zoom_out.clicked.connect(lambda: self.canvas.zoom_out())
        self.btn_zoom_100 = self._make_tool_btn("100%", "1:1 像素比例")
        self.btn_zoom_100.setObjectName("Zoom100Btn")
        self.btn_zoom_100.clicked.connect(lambda: self.canvas.zoom_100())
        self.btn_zoom_in = self._make_tool_btn("", "放大", 28)
        self.btn_zoom_in.setProperty("compact", "true")
        self.btn_zoom_in.clicked.connect(lambda: self.canvas.zoom_in())
        self.btn_fit = self._make_tool_btn("适应", "适应窗口")
        self.btn_fit.clicked.connect(lambda: self.canvas.fit_to_window())

        zb.addWidget(self.btn_zoom_out)
        zb.addWidget(self.btn_zoom_100)
        zb.addWidget(self.btn_zoom_in)
        zb.addWidget(_v_divider(14))
        zb.addWidget(self.btn_fit)
        tb.addWidget(self._zoom_box)

        # Tool Mode cluster (Fixed horizontal policy — never squished)
        self._mode_box = QFrame()
        self._mode_box.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        mb = QHBoxLayout(self._mode_box)
        mb.setContentsMargins(2, 2, 2, 2)
        mb.setSpacing(2)

        self.btn_mode_pan = self._make_tool_btn("平移", "拖拽平移画布（滚轮可随时缩放，可直接拖动比例尺）")
        self.btn_mode_pan.clicked.connect(lambda: self.set_tool_mode("pan"))
        self.btn_mode_measure = self._make_tool_btn("测距", "在画布上拉线测量距离（支持熔宽/熔深/气孔）")
        self.btn_mode_measure.clicked.connect(lambda: self.set_tool_mode("measure"))
        self.btn_mode_annotate = self._make_tool_btn("标注", "添加自由文字、数字/字母标号与箭头指示")
        self.btn_mode_annotate.clicked.connect(lambda: self.set_tool_mode("annotate"))
        self.btn_mode_eraser = self._make_tool_btn("橡皮擦", "非破坏性智能修补或纯色覆盖擦除（支持 Ctrl+Z 撤销，[ / ] 调画笔）")
        self.btn_mode_eraser.clicked.connect(lambda: self.set_tool_mode("eraser"))
        self.btn_mode_level = self._make_tool_btn("校直", "沿母材界面拉一条线，自动将整张试样旋平")
        self.btn_mode_level.clicked.connect(lambda: self.set_tool_mode("straighten"))
        self.btn_mode_crop = self._make_tool_btn("框选", "拉框选定焊缝核心区以导出高清裁剪图")
        self.btn_mode_crop.clicked.connect(lambda: self.set_tool_mode("crop"))

        self.btn_toggle_grid = self._make_tool_btn("拼缝", "叠加显示每张原图视野边界与编号")
        self.btn_toggle_grid.setCheckable(True)
        self.btn_toggle_grid.toggled.connect(self._on_toggle_grid)

        mb.addWidget(self.btn_mode_pan)
        mb.addWidget(self.btn_mode_measure)
        mb.addWidget(self.btn_mode_annotate)
        mb.addWidget(self.btn_mode_eraser)
        mb.addWidget(self.btn_mode_level)
        mb.addWidget(self.btn_mode_crop)
        mb.addWidget(_v_divider(14))
        mb.addWidget(self.btn_toggle_grid)
        tb.addWidget(self._mode_box)

        tb.addStretch(1)

        # Right actions (all Fixed size policy — never squished)
        self.btn_inspector = QPushButton("检视面板")
        self.btn_inspector.setObjectName("SecondaryBtn")
        self.btn_inspector.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.btn_inspector.setIconSize(QSize(15, 15))
        self.btn_inspector.setToolTip("展开/收起右侧检视与测量面板")
        self.btn_inspector.setCheckable(True)
        self.btn_inspector.setChecked(False)
        self.btn_inspector.setCursor(Qt.PointingHandCursor)
        self.btn_inspector.toggled.connect(self._on_toggle_inspector)

        self.btn_open_img = QPushButton("原图")
        self.btn_open_img.setObjectName("SecondaryBtn")
        self.btn_open_img.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.btn_open_img.setIconSize(QSize(15, 15))
        self.btn_open_img.setToolTip("用系统看图器打开全分辨率原图")
        self.btn_open_img.setCursor(Qt.PointingHandCursor)
        self.btn_open_img.setEnabled(False)
        self.btn_open_img.clicked.connect(self.on_open_image)

        self.btn_open_dir = QPushButton("目录")
        self.btn_open_dir.setObjectName("SecondaryBtn")
        self.btn_open_dir.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.btn_open_dir.setIconSize(QSize(15, 15))
        self.btn_open_dir.setToolTip("打开输出文件夹")
        self.btn_open_dir.setCursor(Qt.PointingHandCursor)
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.clicked.connect(self.on_open_output_dir)

        self.btn_update = QPushButton()
        self.btn_update.setObjectName("ThemeBtn")
        self.btn_update.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.btn_update.setIconSize(QSize(16, 16))
        self.btn_update.setCursor(Qt.PointingHandCursor)
        self.btn_update.setToolTip(f"检查更新 · v{APP_VERSION}")
        self.btn_update.clicked.connect(self.on_check_updates_manual)

        self.btn_theme = QPushButton()
        self.btn_theme.setObjectName("ThemeBtn")
        self.btn_theme.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.btn_theme.setIconSize(QSize(16, 16))
        self.btn_theme.setCursor(Qt.PointingHandCursor)
        self.btn_theme.clicked.connect(self.on_toggle_theme)

        self._responsive_buttons = [
            (self.btn_fit, "适应"),
            (self.btn_mode_pan, "平移"),
            (self.btn_mode_measure, "测距"),
            (self.btn_mode_annotate, "标注"),
            (self.btn_mode_eraser, "橡皮擦"),
            (self.btn_mode_level, "校直"),
            (self.btn_mode_crop, "框选"),
            (self.btn_toggle_grid, "拼缝"),
            (self.btn_inspector, "检视面板"),
            (self.btn_open_img, "原图"),
            (self.btn_open_dir, "目录"),
        ]
        self._topbar = topbar

        tb.addWidget(self.btn_inspector)
        tb.addWidget(self.btn_open_img)
        tb.addWidget(self.btn_open_dir)
        tb.addWidget(self.btn_update)
        tb.addWidget(self.btn_theme)
        rp.addWidget(topbar)

        # Center split: Optical Canvas + Collapsible Right Inspector
        center_row = QHBoxLayout()
        center_row.setContentsMargins(0, 0, 0, 0)
        center_row.setSpacing(0)

        self.canvas = OpticalCanvasWidget()
        self.canvas.zoom_changed.connect(self._on_canvas_zoom_changed)
        self.canvas.measurements_changed.connect(self._on_measurements_changed)
        self.canvas.measurement_selected.connect(self._on_measurement_selected)
        self.canvas.annotations_changed.connect(self._on_annotations_changed)
        self.canvas.annotation_selected.connect(self._on_annotation_selected)
        self.canvas.eraser_changed.connect(self._on_eraser_changed)
        self.canvas.eyedropper_picked.connect(self._on_eyedropper_picked)
        self.canvas.scale_bar_moved.connect(self._on_scale_bar_moved)
        self.canvas.straighten_requested.connect(self._on_straighten_requested)
        self.canvas.crop_changed.connect(self._on_crop_changed)
        self.canvas.open_tile_requested.connect(self._on_open_tile_file)

        self.inspector = InspectorPanel()
        self.inspector.setMaximumWidth(0)
        self.inspector.setVisible(False)
        self._inspector_anim = QPropertyAnimation(self.inspector, b"maximumWidth", self)
        self._inspector_anim.setDuration(220)
        self._inspector_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._inspector_anim.finished.connect(self._on_inspector_anim_done)
        self.inspector.activate_tool_requested.connect(self._on_auto_activate_tool)
        self.inspector.scale_bar_changed.connect(self.canvas.set_scale_bar)
        self.inspector.scale_bar_reset_pos_requested.connect(self.canvas.reset_scale_bar_pos)
        self.inspector.adjustments_changed.connect(self.canvas.set_adjustments)
        self.inspector.compare_original_changed.connect(self.canvas.set_compare_original)
        self.inspector.angle_changed.connect(self._on_angle_changed)
        self.inspector.level_guide_changed.connect(self.canvas.set_show_level_guide)
        self.inspector.measurement_options_changed.connect(self.canvas.set_measurement_options)
        self.inspector.show_measurements_changed.connect(self.canvas.set_show_measurements)
        self.inspector.select_measurement_requested.connect(self._on_inspector_select_measurement)
        self.inspector.toggle_measurement_visible_requested.connect(self.canvas.toggle_measurement_visible)
        self.inspector.delete_measurement_requested.connect(self.canvas.delete_measurement)
        self.inspector.rename_measurement_requested.connect(self.canvas.rename_measurement)
        self.inspector.clear_measurements_requested.connect(self.canvas.clear_measurements)
        self.inspector.annotation_options_changed.connect(self.canvas.set_annotation_options)
        self.inspector.show_annotations_changed.connect(self.canvas.set_show_annotations)
        self.inspector.select_annotation_requested.connect(self._on_inspector_select_annotation)
        self.inspector.toggle_annotation_visible_requested.connect(self.canvas.toggle_annotation_visible)
        self.inspector.edit_annotation_requested.connect(self.canvas.edit_annotation_text)
        self.inspector.delete_annotation_requested.connect(self.canvas.delete_annotation)
        self.inspector.clear_annotations_requested.connect(self.canvas.clear_annotations)
        self.inspector.eraser_options_changed.connect(self.canvas.set_eraser_options)
        self.inspector.eraser_eyedropper_requested.connect(lambda: self.set_tool_mode("eyedropper", auto_open_inspector=False))
        self.inspector.eraser_undo_requested.connect(self.canvas.undo_last_eraser)
        self.inspector.eraser_clear_requested.connect(self.canvas.clear_eraser_strokes)
        self.inspector.ai_model_download_requested.connect(self._on_request_ai_model_download)
        self.inspector.crop_aspect_changed.connect(self.canvas.set_crop_aspect)
        self.inspector.auto_valid_crop_requested.connect(self._on_auto_valid_crop)
        self.inspector.clear_crop_requested.connect(self.canvas.clear_crop)
        self.inspector.export_requested.connect(self.on_export_edited)

        center_row.addWidget(self.canvas, 1)
        center_row.addWidget(self.inspector)
        rp.addLayout(center_row, 1)

        # Bottom Telemetry Footer (36px)
        footer = QFrame()
        footer.setObjectName("BottomBar")
        footer.setFixedHeight(36)
        ft = QHBoxLayout(footer)
        ft.setContentsMargins(20, 0, 20, 0)
        ft.setSpacing(16)

        self._metric_items = []
        self._m_res = self._make_metric("分辨率", "—")
        self._m_edges = self._make_metric("重叠边", "—")
        self._m_mean = self._make_metric("平均误差", "—", accent=True)
        self._m_max = self._make_metric("最大误差", "—")
        self._m_time = self._make_metric("耗时", "—")

        ft.addLayout(self._m_res[0])
        ft.addWidget(_v_divider(12))
        ft.addLayout(self._m_edges[0])
        ft.addWidget(_v_divider(12))
        ft.addLayout(self._m_mean[0])
        ft.addWidget(_v_divider(12))
        ft.addLayout(self._m_max[0])
        ft.addWidget(_v_divider(12))
        ft.addLayout(self._m_time[0])
        ft.addStretch()

        rp.addWidget(footer)
        root.addWidget(right_panel, 1)

        self._set_viewport_tools_enabled(False)
        self.set_tool_mode("pan", auto_open_inspector=False)

    def _make_tool_btn(self, text, tooltip, fixed_w=None):
        btn = QPushButton(text)
        btn.setObjectName("ToolBtn")
        btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        btn.setToolTip(tooltip)
        btn.setFixedHeight(28)
        if fixed_w:
            btn.setFixedWidth(fixed_w)
        btn.setIconSize(QSize(15, 15))
        btn.setCursor(Qt.PointingHandCursor)
        return btn

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_toolbar_compactness()

    def _update_toolbar_compactness(self):
        """Auto-switch toolbar buttons between icon+text and crisp icon-only when narrow so buttons NEVER squish."""
        right_w = self.width() - 296
        # Full icon+text toolbar with annotate + eraser + update needs ~1160px; fold cleanly below 1160px
        want_compact = right_w < 1160
        if want_compact != self._compact_toolbar:
            self._compact_toolbar = want_compact
            for btn, full_text in self._responsive_buttons:
                btn.setText("" if want_compact else full_text)
                btn.setProperty("compact", "true" if want_compact else "false")
                btn.style().unpolish(btn)
                btn.style().polish(btn)
                if want_compact:
                    btn.setFixedWidth(30 if btn.objectName() == "ToolBtn" else 34)
                else:
                    btn.setMinimumWidth(0)
                    btn.setMaximumWidth(16777215)
                    btn.adjustSize()
            self._zoom_box.adjustSize()
            self._mode_box.adjustSize()
            self._topbar.updateGeometry()

    def _make_metric(self, label_text, value_text, accent=False):
        box = QHBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(6)
        lbl = QLabel(label_text)
        val = QLabel(value_text)
        box.addWidget(lbl)
        box.addWidget(val)
        self._metric_items.append((lbl, val, accent))
        return box, val

    # ==================== TOOL MODES & INSPECTOR ====================
    def set_tool_mode(self, mode, auto_open_inspector=True):
        self._tool_mode = mode
        self.canvas.set_mode(mode)
        mapping = {
            "pan": self.btn_mode_pan,
            "measure": self.btn_mode_measure,
            "annotate": self.btn_mode_annotate,
            "eraser": self.btn_mode_eraser,
            "straighten": self.btn_mode_level,
            "crop": self.btn_mode_crop,
        }
        highlight_mode = "eraser" if mode == "eyedropper" else mode
        for m, btn in mapping.items():
            btn.setProperty("active", "true" if m == highlight_mode else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if auto_open_inspector and mode in ("measure", "annotate", "eraser", "straighten", "crop") and not self.btn_inspector.isChecked():
            self.btn_inspector.setChecked(True)

    def _on_auto_activate_tool(self, mode):
        if self.canvas.has_image() and self._tool_mode != mode:
            self.set_tool_mode(mode, auto_open_inspector=False)

    def _on_toggle_grid(self, checked):
        self.btn_toggle_grid.setProperty("active", "true" if checked else "false")
        self.btn_toggle_grid.style().unpolish(self.btn_toggle_grid)
        self.btn_toggle_grid.style().polish(self.btn_toggle_grid)
        self.canvas.set_show_tiles(checked)

    def _on_toggle_inspector(self, checked):
        self._inspector_anim.stop()
        if checked:
            self.inspector.setVisible(True)
            self._inspector_anim.setStartValue(self.inspector.maximumWidth())
            self._inspector_anim.setEndValue(268)
            self._inspector_anim.start()
        else:
            self._inspector_anim.setStartValue(self.inspector.maximumWidth())
            self._inspector_anim.setEndValue(0)
            self._inspector_anim.start()

    def _on_inspector_anim_done(self):
        if not self.btn_inspector.isChecked():
            self.inspector.setVisible(False)

    def _on_measurements_changed(self, meas_list):
        self.inspector.update_measurements(meas_list, selected_idx=self.canvas.selected_measurement())

    def _on_measurement_selected(self, idx):
        self.inspector.update_measurements(self.canvas.measurements(), selected_idx=idx)
        if idx >= 0:
            self.canvas.set_measurement_options(*self.inspector.measurement_options(), apply_to_selected=False)

    def _on_inspector_select_measurement(self, idx):
        self.canvas.select_measurement(idx)
        if idx >= 0:
            self.canvas.set_measurement_options(*self.inspector.measurement_options(), apply_to_selected=False)

    def _on_annotations_changed(self, annot_list):
        self.inspector.update_annotations(annot_list, selected_idx=self.canvas.selected_annotation())

    def _on_annotation_selected(self, idx):
        self.inspector.update_annotations(self.canvas.annotations(), selected_idx=idx)
        if idx >= 0:
            self.canvas.set_annotation_options(*self.inspector.annotation_options(), apply_to_selected=False)

    def _on_inspector_select_annotation(self, idx):
        self.canvas.select_annotation(idx)
        if idx >= 0:
            self.canvas.set_annotation_options(*self.inspector.annotation_options(), apply_to_selected=False)

    def _on_eraser_changed(self, count):
        self.inspector.update_eraser_count(count)

    def _on_eyedropper_picked(self, hex_color):
        self.inspector.set_eraser_picked_color(hex_color)
        self.set_tool_mode("eraser", auto_open_inspector=False)

    def _on_request_ai_model_download(self):
        if self._is_busy():
            self.inspector.revert_eraser_to_inpaint()
            return
        try:
            import importlib
            ai_mod = importlib.import_module("ai_inpaint")
            if ai_mod.needs_model_download():
                ai_mod.open_model_download_dialog(parent=self)
            if ai_mod.is_lama_model_ready():
                if hasattr(ai_mod, "warmup_model_async"):
                    ai_mod.warmup_model_async()
                self.inspector._emit_eraser_options()
                self._on_auto_activate_tool("eraser")
            else:
                self.inspector.revert_eraser_to_inpaint()
                if self._tool_mode == "eyedropper":
                    self.set_tool_mode("eraser", auto_open_inspector=False)
        except Exception:
            self.inspector.revert_eraser_to_inpaint()
            if self._tool_mode == "eyedropper":
                self.set_tool_mode("eraser", auto_open_inspector=False)

    def _on_scale_bar_moved(self, custom_pos):
        self.inspector.update_scale_bar_custom_pos(custom_pos)

    def _safe_startfile(self, path):
        try:
            os.startfile(path)
        except OSError as e:
            QMessageBox.warning(self, "无法打开", f"无法用系统默认程序打开：\n{path}\n\n{e}")

    def _on_open_tile_file(self, tile_name):
        if 0 <= self.selected_idx < len(self.folders):
            full_tile = os.path.join(self.folders[self.selected_idx], tile_name)
            if os.path.isfile(full_tile):
                self._safe_startfile(full_tile)

    def _is_stitching(self):
        return bool(self.worker and self.worker.isRunning())

    def _is_exporting(self):
        return bool(self.export_worker and self.export_worker.isRunning())

    def _is_busy(self):
        return self._is_stitching() or self._is_exporting()

    def closeEvent(self, event):
        if self._is_busy():
            ret = QMessageBox.question(
                self, "后台任务正在运行",
                "当前有拼接或高清导出任务正在后台运行。\n确定要安全停止并退出吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if ret != QMessageBox.Yes:
                event.ignore()
                return
            still_running = False
            if self._is_stitching():
                self.worker.cancel()
                if not self.worker.wait(15000):
                    still_running = True
            if self._is_exporting():
                if not self.export_worker.wait(15000):
                    still_running = True
            if still_running:
                QMessageBox.information(self, "正在收尾写盘", "后台写盘尚未完全结束，请稍候片刻再关闭窗口。")
                event.ignore()
                return
        if self._update_worker:
            self._update_worker.cancel()
        event.accept()

    def _sync_grid_button_state(self):
        has_boxes = False
        if self.selected_idx in self.results:
            has_boxes = bool(self.results[self.selected_idx].get("tile_boxes"))
        can_grid = self.canvas.has_image() and has_boxes
        self.btn_toggle_grid.setEnabled(can_grid)
        if not can_grid and self.btn_toggle_grid.isChecked():
            self.btn_toggle_grid.setChecked(False)
        if not has_boxes and self.canvas.has_image():
            self.btn_toggle_grid.setToolTip("旧成图无瓦片元数据，重新拼接后可查看拼缝网格")
        else:
            self.btn_toggle_grid.setToolTip("叠加显示每张原图视野边界与编号（点击可选中单块，右键打开原图，支持旋转状态）")

    def _on_auto_valid_crop(self):
        if not self.canvas.has_image():
            return
        self.set_tool_mode("crop", auto_open_inspector=False)
        self.canvas.auto_fit_valid_crop()

    def _on_angle_changed(self, deg):
        if not self.canvas.has_image():
            return
        self.canvas.set_rotation(deg)
        self._sync_grid_button_state()

    def _on_straighten_requested(self, delta_deg):
        new_angle = self.canvas.rotation_deg() + delta_deg
        self.canvas.set_rotation(new_angle)
        self.inspector.update_angle(self.canvas.rotation_deg())
        self._sync_grid_button_state()

    def _on_crop_changed(self, rect):
        self.inspector.update_crop(rect)

    # ==================== KEYBOARD SHORTCUTS ====================
    def _is_text_input_focused(self):
        fw = QApplication.focusWidget()
        return isinstance(fw, (QLineEdit,)) or (fw is not None and fw.inherits("QAbstractSpinBox"))

    def keyPressEvent(self, event):
        if self._is_exporting():
            event.ignore()
            return
        if event.key() == Qt.Key_Escape:
            self.canvas.setFocus()
            if not self.canvas.cancel_active_draw():
                if self.canvas.selected_measurement() >= 0 or self.canvas.selected_annotation() >= 0:
                    self.canvas.select_measurement(-1)
                    self.canvas.select_annotation(-1)
                    self.inspector.update_measurements(self.canvas.measurements(), selected_idx=-1)
                    self.inspector.update_annotations(self.canvas.annotations(), selected_idx=-1)
                else:
                    self.canvas.set_show_level_guide(False)
                    self.set_tool_mode("pan", auto_open_inspector=False)
            event.accept()
            return
        if event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_Z and not self._is_text_input_focused():
            if self.canvas.undo_last_action():
                event.accept()
                return
        if not self._is_text_input_focused():
            if event.key() == Qt.Key_Space and not event.isAutoRepeat():
                self.canvas.set_temp_pan(True)
                event.accept()
                return
            if event.key() == Qt.Key_F and not event.modifiers():
                self.canvas.fit_to_window()
                event.accept()
                return
            if self._tool_mode == "eraser" and event.key() == Qt.Key_BracketLeft:
                self.inspector.nudge_eraser_size(-4)
                event.accept()
                return
            if self._tool_mode == "eraser" and event.key() == Qt.Key_BracketRight:
                self.inspector.nudge_eraser_size(4)
                event.accept()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self.canvas.set_temp_pan(False)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.ActivationChange and not self.isActiveWindow():
            self.canvas.set_temp_pan(False)
        super().changeEvent(event)

    # ==================== THEME SWITCHING ====================
    def on_toggle_theme(self):
        order = ["cow", "light", "dark"]
        idx = order.index(self._theme_mode) if self._theme_mode in order else 0
        next_mode = order[(idx + 1) % len(order)]
        self.apply_theme(next_mode)
        self._logo_box.play_wiggle()

    def apply_theme(self, mode):
        self._theme_mode = mode
        t = theme.set_theme(mode)
        is_cow = bool(t.get("is_cow", False))
        self.setStyleSheet(theme.build_stylesheet(t))
        theme.enable_windows_titlebar_theme(self.winId(), dark=t["is_dark"])

        logo_path = _find_asset("app_icon.png") or _find_asset("app_icon.ico")
        if logo_path:
            pm = QPixmap(logo_path).scaled(128, 128, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self._logo_box.set_pixmap(pm)
        else:
            self._logo_box.set_pixmap(make_icon("reticle", t["ACCENT_AMBER"], 24).pixmap(24, 24))
        self._engine_dot.setStyleSheet(
            f"background-color: {t['ACCENT_AMBER'] if self._is_running else t['SEMANTIC_OK']}; border-radius: 3px;"
        )
        self._engine_lbl.setStyleSheet(f"color: {t['TEXT_MUTED']}; font-size: 11px;")

        for lbl in (self._t1_lbl, self._t2_lbl):
            lbl.setStyleSheet(f"color: {t['TEXT_PRIMARY']}; font-size: 12px;")
        self.lbl_status.setStyleSheet(f"color: {t['TEXT_SECONDARY']}; font-size: 11px;")
        self.lbl_progress_count.setStyleSheet(
            f"color: {t['TEXT_SECONDARY']}; font-family: {theme.FONT_MONO}; font-size: 11px;"
        )

        z_bg = t["BG_DEEPEST"] if t["is_dark"] else ("#F3E1C8" if is_cow else "#E6E2D8")
        z_rad = "10px" if is_cow else "6px"
        box_css = f"QFrame {{ background-color: {z_bg}; border: 1px solid {t['BORDER_BUTTON']}; border-radius: {z_rad}; }}"
        self._zoom_box.setStyleSheet(box_css)
        self._mode_box.setStyleSheet(box_css)

        ink = t["TEXT_PRIMARY"]
        self.btn_add_folder.setIcon(make_icon("folder_plus", ink, 14))
        self.btn_add_images.setIcon(make_icon("image_plus", ink, 14))
        self.btn_start.setIcon(make_icon("play", t["BTN_PRIMARY_TEXT"], 14))
        self.btn_zoom_out.setIcon(make_icon("zoom_out", ink, 15))
        self.btn_zoom_in.setIcon(make_icon("zoom_in", ink, 15))
        self.btn_fit.setIcon(make_icon("fit", ink, 14))
        self.btn_mode_pan.setIcon(make_icon("hand", ink, 14))
        self.btn_mode_measure.setIcon(make_icon("ruler", ink, 14))
        self.btn_mode_annotate.setIcon(make_icon("annotate", ink, 14))
        self.btn_mode_eraser.setIcon(make_icon("eraser", ink, 14))
        self.btn_mode_level.setIcon(make_icon("level", ink, 14))
        self.btn_mode_crop.setIcon(make_icon("crop", ink, 14))
        self.btn_toggle_grid.setIcon(make_icon("grid", ink, 14))
        self.btn_inspector.setIcon(make_icon("sliders", ink, 14))
        self.btn_open_img.setIcon(make_icon("external", ink, 14))
        self.btn_open_dir.setIcon(make_icon("folder_open", ink, 14))
        self.btn_update.setIcon(make_icon("update", t["ACCENT_AMBER"] if self._pending_update else ink, 16))

        if mode == "cow":
            self.btn_theme.setIcon(make_icon("palette", t["ACCENT_AMBER"], 16))
            self.btn_theme.setToolTip("当前：暖奶牛工坊 · 点击切回原版浅色实验室模式")
        elif mode == "light":
            self.btn_theme.setIcon(make_icon("moon", ink, 16))
            self.btn_theme.setToolTip("当前：原版浅色实验室 · 点击切换到深色工业暗房模式")
        else:
            self.btn_theme.setIcon(make_icon("sun", t["ACCENT_AMBER"], 16))
            self.btn_theme.setToolTip("当前：原版深色工业暗房 · 点击切换到暖奶牛工坊模式")

        for lbl, val, accent in self._metric_items:
            lbl.setStyleSheet(f"color: {t['TEXT_MUTED']}; font-size: 11px;")
            c = t["SEMANTIC_OK"] if accent else t["TEXT_PRIMARY"]
            val.setStyleSheet(f"color: {c}; font-family: {theme.FONT_MONO}; font-size: 12px; font-weight: 500;")

        self.drop_zone.apply_theme()
        self.fmt_control.apply_theme()
        self.sw_preview.apply_theme()
        self.sw_crop.apply_theme()
        self.canvas.apply_theme()
        self.inspector.apply_theme()
        for rw in self.rows:
            rw.apply_theme()

    # ==================== IN-APP AUTO UPDATE ====================
    def _start_update_check(self, manual):
        if self._update_worker and self._update_worker.isRunning():
            if manual:
                self._update_check_manual = True
                if not self._is_busy():
                    self.lbl_status.setText("正在检查更新")
            return
        self._update_check_manual = bool(manual)
        if manual and not self._is_busy():
            self.lbl_status.setText("正在检查更新")
        self._update_worker = UpdateCheckWorker(current_version=APP_VERSION)
        self._update_worker.update_available.connect(self._on_update_available)
        self._update_worker.up_to_date.connect(self._on_up_to_date)
        self._update_worker.check_failed.connect(self._on_update_check_failed)
        self._update_worker.start()

    def _check_updates_silent(self):
        self._start_update_check(manual=False)

    def on_check_updates_manual(self):
        if self._pending_update is not None:
            self._open_update_dialog(self._pending_update)
            return
        self._start_update_check(manual=True)

    def _refresh_update_button_badge(self):
        t = theme.current
        has_upd = self._pending_update is not None
        self.btn_update.setProperty("has_update", "true" if has_upd else "false")
        self.btn_update.style().unpolish(self.btn_update)
        self.btn_update.style().polish(self.btn_update)
        self.btn_update.setIcon(make_icon("update", t["ACCENT_AMBER"] if has_upd else t["TEXT_PRIMARY"], 16))
        if has_upd:
            self.btn_update.setToolTip(f"发现新版本 {self._pending_update.get('tag', '')} · 点击更新")
        else:
            self.btn_update.setToolTip(f"检查更新 · v{APP_VERSION}")

    def _on_update_available(self, info):
        tag = info.get("tag", "")
        if not self._update_check_manual and tag and load_ignored_version() == tag:
            return
        self._pending_update = info
        self._refresh_update_button_badge()
        if not self._is_busy():
            self.lbl_status.setText(f"发现新版本 {tag}")
        if self._update_check_manual:
            self._open_update_dialog(info)

    def _on_up_to_date(self, latest_tag):
        if self._update_check_manual:
            if not self._is_busy():
                self.lbl_status.setText("就绪")
            QMessageBox.information(self, "已是最新版", f"当前 v{APP_VERSION} 已是最新版本。")

    def _on_update_check_failed(self, err):
        if self._update_check_manual:
            if not self._is_busy():
                self.lbl_status.setText("就绪")
            QMessageBox.warning(self, "检查更新失败", f"无法连接 GitHub 获取最新版本：\n{err}")

    def _open_update_dialog(self, info):
        dlg = UpdateDialog(info, can_restart_cb=lambda: not self._is_busy(), parent=self)
        ignored = []
        dlg.ignored_requested.connect(lambda tag: ignored.append(tag))
        dlg.restart_requested.connect(QApplication.instance().quit)
        dlg.exec_()
        dlg.deleteLater()
        if ignored:
            self._pending_update = None
            self._refresh_update_button_badge()
            if not self._is_busy():
                self.lbl_status.setText("就绪")

    def _set_viewport_tools_enabled(self, enabled):
        for btn in (
            self.btn_zoom_out, self.btn_zoom_100, self.btn_zoom_in, self.btn_fit,
            self.btn_mode_pan, self.btn_mode_measure, self.btn_mode_annotate,
            self.btn_mode_eraser, self.btn_mode_level, self.btn_mode_crop
        ):
            btn.setEnabled(enabled)
        self._sync_grid_button_state()
        self.inspector.btn_export.setEnabled(enabled and not self._is_busy())

    def _on_canvas_zoom_changed(self, zoom, is_fit):
        self.btn_fit.setProperty("active", "true" if is_fit else "false")
        self.btn_fit.style().unpolish(self.btn_fit)
        self.btn_fit.style().polish(self.btn_fit)

    # ==================== DRAG & DROP + EXISTING RESULT DETECTION ====================
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and not self._is_busy():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if self._is_busy():
            return
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        self.on_paths_dropped(paths)

    def on_paths_dropped(self, paths):
        if self._is_busy():
            return
        added = 0
        already = 0
        last_single_idx = -1
        for p in paths:
            a, dup = self._add_path(p, return_dup=True, auto_select=False)
            added += a
            already += dup
            if a > 0 and self.rows and self.rows[-1].is_single:
                last_single_idx = len(self.rows) - 1
        if added > 0:
            if last_single_idx >= 0:
                self.on_select_row(last_single_idx)
            elif self.selected_idx < 0 and self.rows:
                self.on_select_row(0)
        elif added == 0:
            if already > 0:
                QMessageBox.information(self, "已在队列中", "拖入的图片或试样文件夹已经存在于当前队列中。")
            else:
                QMessageBox.information(self, "未发现可用图片", "拖入的路径中未找到图片文件或试样目录。")

    def _try_load_existing_result(self, folder, out_dir):
        """If stitched image (or meta.json) already exists in out_dir, preload it for immediate inspection."""
        sample = os.path.basename(os.path.normpath(folder))
        meta_path = os.path.join(out_dir, f"{sample}_meta.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                fp = d.get("full_path", "")
                if fp and not os.path.isfile(fp):
                    alt_fp = os.path.join(out_dir, os.path.basename(fp))
                    if os.path.isfile(alt_fp):
                        d["full_path"] = alt_fp
                        fp = alt_fp
                pp = d.get("preview_path", "")
                if pp and not os.path.isfile(pp):
                    alt_pp = os.path.join(out_dir, os.path.basename(pp))
                    d["preview_path"] = alt_pp if os.path.isfile(alt_pp) else None
                if fp and os.path.isfile(fp):
                    return d
            except Exception:
                pass

        for ext in ("jpg", "png", "tif", "tiff"):
            full_path = os.path.join(out_dir, f"{sample}_stitched.{ext}")
            if os.path.isfile(full_path):
                prev_path = os.path.join(out_dir, f"{sample}_preview.jpg")
                try:
                    with Image.open(full_path) as im:
                        cw, ch = im.size
                except Exception:
                    return None
                return {
                    "sample": sample,
                    "tiles": len(list_images(folder)),
                    "edges": 0,
                    "mean_err_px": None,
                    "median_err_px": None,
                    "max_err_px": None,
                    "canvas_w": cw,
                    "canvas_h": ch,
                    "full_path": full_path,
                    "preview_path": prev_path if os.path.isfile(prev_path) else None,
                    "elapsed_s": None,
                    "tile_boxes": [],
                }
        return None

    def _add_single_image(self, img_path, existing_keys):
        """Import a single already-stitched or single-field image directly into the inspection workspace."""
        norm = os.path.normpath(img_path)
        key = os.path.normcase(os.path.abspath(norm))
        if key in existing_keys:
            return 0, 1
        try:
            with Image.open(norm) as im:
                cw, ch = im.size
        except Exception:
            return 0, 0
        existing_keys.add(key)
        idx = len(self.folders)
        self.folders.append(norm)
        sample_name = os.path.splitext(os.path.basename(norm))[0]
        row_w = SpecimenRowWidget(idx, sample_name, 1, norm, is_single=True)
        row_w.selected_signal.connect(self.on_select_row)
        row_w.remove_requested.connect(self.on_remove_row)
        self.queue_layout.insertWidget(self.queue_layout.count() - 1, row_w)
        self.rows.append(row_w)

        res = {
            "sample": sample_name,
            "tiles": 1,
            "edges": 0,
            "mean_err_px": None,
            "median_err_px": None,
            "max_err_px": None,
            "canvas_w": cw,
            "canvas_h": ch,
            "full_path": norm,
            "preview_path": None,
            "elapsed_s": None,
            "tile_boxes": [],
            "is_single": True,
        }
        self.results[idx] = res
        row_w.set_state("done", "单图", f"{cw:,}×{ch:,}", 100)
        return 1, 0

    def _add_path(self, path, return_dup=False, auto_select=True):
        existing_keys = {os.path.normcase(os.path.abspath(p)) for p in self.folders}
        added = 0
        dup = 0
        first_new_idx = -1

        if os.path.isfile(path):
            ext = os.path.splitext(path)[1].lower()
            if ext in IMAGE_EXTS:
                a, d = self._add_single_image(path, existing_keys)
                if a:
                    first_new_idx = len(self.folders) - 1
                added += a
                dup += d
        elif os.path.isdir(path):
            found = discover_sample_folders(path)
            if not found:
                # Folder with exactly 1 image: import that image directly in single-image mode!
                direct_imgs = list_images(path)
                if len(direct_imgs) == 1:
                    a, d = self._add_single_image(direct_imgs[0], existing_keys)
                    if a:
                        first_new_idx = len(self.folders) - 1
                    added += a
                    dup += d
            for f in found:
                key = os.path.normcase(os.path.abspath(f))
                if key in existing_keys:
                    dup += 1
                    continue
                existing_keys.add(key)
                idx = len(self.folders)
                if first_new_idx < 0:
                    first_new_idx = idx
                self.folders.append(f)
                cnt = len(list_images(f))
                name = os.path.basename(f)
                row_w = SpecimenRowWidget(idx, name, cnt, f, is_single=False)
                row_w.selected_signal.connect(self.on_select_row)
                row_w.stitch_single_requested.connect(self.on_stitch_single)
                row_w.remove_requested.connect(self.on_remove_row)
                self.queue_layout.insertWidget(self.queue_layout.count() - 1, row_w)
                self.rows.append(row_w)
                added += 1

                check_out = self.edit_out.text().strip() or os.path.join(os.path.dirname(f), "stitched")
                existing = self._try_load_existing_result(f, check_out)
                if existing is not None:
                    self.results[idx] = existing
                    err = existing.get("mean_err_px")
                    err_str = f"{err:.2f} px" if err is not None else "已有成图"
                    row_w.set_state("done", err_str, f"{cnt} 张", 100)

        if added > 0:
            self._update_queue_counter()
            if auto_select:
                if self.selected_idx < 0 and self.rows:
                    self.on_select_row(0)
                elif first_new_idx >= 0 and first_new_idx in self.results and self.results[first_new_idx].get("is_single"):
                    self.on_select_row(first_new_idx)
        return (added, dup) if return_dup else added

    def _update_queue_counter(self):
        total = len(self.folders)
        done = len(self.results)
        self.btn_clear.setEnabled(total > 0 and not self._is_busy())
        if done > 0:
            self.lbl_queue_count.setText(f"{done} / {total}")
        else:
            self.lbl_queue_count.setText(f"{total} 组")

    # ==================== ACTIONS ====================
    def on_add_folder(self):
        if self._is_busy():
            return
        folder = QFileDialog.getExistingDirectory(self, "选择试样文件夹（或包含多组试样的总目录）")
        if folder:
            added, dup = self._add_path(folder, return_dup=True)
            if added == 0:
                if dup > 0:
                    QMessageBox.information(self, "已在队列中", "所选试样文件夹已经存在于当前队列中。")
                else:
                    QMessageBox.information(self, "未发现可用图片", "所选目录中未找到图片文件或试样文件夹。")

    def on_add_images(self):
        if self._is_busy():
            return
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择单张或多张图片直接导入标注", "",
            "图像文件 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;所有文件 (*.*)"
        )
        if not files:
            return
        added = 0
        dup = 0
        last_single_idx = -1
        for fp in files:
            a, d = self._add_path(fp, return_dup=True, auto_select=False)
            added += a
            dup += d
            if a > 0 and self.rows:
                last_single_idx = len(self.rows) - 1
        if added > 0 and last_single_idx >= 0:
            self.on_select_row(last_single_idx)
        elif added == 0:
            if dup > 0:
                QMessageBox.information(self, "已在队列中", "所选图片已经存在于当前队列中。")
            else:
                QMessageBox.information(self, "格式不支持", "所选文件不是受支持的图像格式。")

    def on_remove_row(self, idx):
        if self._is_busy():
            return
        if 0 <= idx < len(self.folders):
            if idx != self.selected_idx:
                self._save_current_edit_state()
            key = self._folder_key(idx)
            if key:
                self.edit_states.pop(key, None)
            self.folders.pop(idx)
            w = self.rows.pop(idx)
            self.queue_layout.removeWidget(w)
            w.deleteLater()
            new_results = {}
            for new_i, rw in enumerate(self.rows):
                old_i = rw.row_idx
                rw.row_idx = new_i
                if old_i in self.results:
                    new_results[new_i] = self.results[old_i]
            self.results = new_results
            self.selected_idx = -1
            if self.rows:
                self.on_select_row(min(idx, len(self.rows) - 1))
            else:
                self._reset_viewport()
            self._update_queue_counter()

    def on_clear(self):
        if self._is_busy():
            return
        for w in self.rows:
            self.queue_layout.removeWidget(w)
            w.deleteLater()
        self.rows.clear()
        self.folders.clear()
        self.results.clear()
        self.edit_states.clear()
        self.selected_idx = -1
        self.progress_bar.setValue(0)
        self.lbl_status.setText("就绪")
        self.lbl_progress_count.setText("")
        self._reset_viewport()
        self._update_queue_counter()

    def _reset_viewport(self):
        self.lbl_viewport_title.setText("未选择试样")
        self.canvas.clear_image()
        self.inspector.reset_adjustments(emit=False)
        self.inspector.update_angle(0.0)
        self.inspector.update_crop(None)
        self.inspector.update_measurements([])
        self.inspector.update_annotations([])
        self.inspector.set_show_measurements_ui(True)
        self.inspector.set_show_annotations_ui(True)
        self.inspector.update_eraser_count(0)
        self.inspector.update_scale_bar_custom_pos(None)
        self._set_viewport_tools_enabled(False)
        self.btn_open_img.setEnabled(False)
        self.btn_open_dir.setEnabled(bool(self.results))
        for _, val in (self._m_res, self._m_edges, self._m_mean, self._m_max, self._m_time):
            val.setText("—")

    def on_browse_out(self):
        folder = QFileDialog.getExistingDirectory(self, "选择拼接结果输出目录")
        if folder:
            self.edit_out.setText(folder)

    def _folder_key(self, idx):
        if 0 <= idx < len(self.folders):
            return os.path.normcase(os.path.abspath(self.folders[idx]))
        return None

    def _save_current_edit_state(self):
        if self.selected_idx in self.results and self.canvas.has_image():
            key = self._folder_key(self.selected_idx)
            if key:
                self.edit_states[key] = self.canvas.export_state()

    def on_select_row(self, idx):
        if self._is_exporting() or not (0 <= idx < len(self.rows)):
            return
        if self.selected_idx != idx:
            self._save_current_edit_state()
        self.selected_idx = idx
        for i, rw in enumerate(self.rows):
            rw.set_selected(i == idx)
        self.lbl_viewport_title.setText(self.rows[idx].name)
        if idx in self.results:
            self._show_result(self.results[idx])
        else:
            self.canvas.clear_image()
            self.inspector.reset_adjustments(emit=False)
            self.inspector.update_angle(0.0)
            self.inspector.update_crop(None)
            self.inspector.update_measurements([])
            self.inspector.update_annotations([])
            self.inspector.set_show_measurements_ui(True)
            self.inspector.set_show_annotations_ui(True)
            self.inspector.update_eraser_count(0)
            self.inspector.update_scale_bar_custom_pos(None)
            self._set_viewport_tools_enabled(False)
            self.btn_open_img.setEnabled(False)
            for _, val in (self._m_res, self._m_edges, self._m_mean, self._m_max, self._m_time):
                val.setText("—")

    def on_stitch_single(self, idx):
        if self._is_busy() or not (0 <= idx < len(self.folders)):
            return
        if self.rows[idx].is_single:
            return
        key = self._folder_key(idx)
        if key:
            self.edit_states.pop(key, None)
        self.results.pop(idx, None)
        rw = self.rows[idx]
        rw.set_state("pending", "待拼接", f"{rw.tile_count} 张", 0)
        self._launch_stitch_tasks([(idx, self.folders[idx])])

    def on_start(self):
        if self._is_busy():
            return
        if not self.folders:
            QMessageBox.warning(self, "队列为空", "请先拖入或添加试样文件夹，或导入单张图片。")
            return

        # Skip single-image items and already-completed samples by default
        multi_indices = [i for i in range(len(self.folders)) if not self.rows[i].is_single]
        if not multi_indices:
            QMessageBox.information(
                self, "单图无需拼接",
                "当前队列均为直接导入的单张图片，无需执行拼接。\n请点击右侧「检视面板」直接添加比例尺、文字/标号标注、橡皮擦修补并导出高清图。"
            )
            return

        pending_tasks = [(i, self.folders[i]) for i in multi_indices if i not in self.results]
        if not pending_tasks:
            ret = QMessageBox.question(
                self, "队列均已完成",
                "当前队列中的全部多图试样均已有拼接结果。\n是否要全部重新拼接？\n（如只需重拼某一组，可在左侧右键该试样选择「重新拼接此试样」）",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if ret != QMessageBox.Yes:
                return
            for i in multi_indices:
                self.results.pop(i, None)
                k = self._folder_key(i)
                if k:
                    self.edit_states.pop(k, None)
            pending_tasks = [(i, self.folders[i]) for i in multi_indices]

        for idx, _ in pending_tasks:
            rw = self.rows[idx]
            rw.set_state("pending", "待拼接", f"{rw.tile_count} 张", 0)
        self._launch_stitch_tasks(pending_tasks)

    def _launch_stitch_tasks(self, tasks):
        self._set_running(True)
        self.worker = StitchWorker(
            tasks=tasks,
            out_dir=self.edit_out.text().strip(),
            out_format=self.fmt_control.value(),
            crop_black=self.sw_crop.isChecked(),
            save_preview=self.sw_preview.isChecked(),
        )
        self.worker.item_started.connect(self.on_item_started)
        self.worker.item_progress.connect(self.on_item_progress)
        self.worker.item_finished.connect(self.on_item_finished)
        self.worker.item_failed.connect(self.on_item_failed)
        self.worker.all_finished.connect(self.on_all_finished)
        self.worker.start()

    def on_stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.lbl_status.setText("正在停止")
            self.btn_stop.setEnabled(False)

    def _set_running(self, running):
        self._is_running = running
        t = theme.current
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.drop_zone.setEnabled(not running)
        self.btn_add_folder.setEnabled(not running)
        self.btn_add_images.setEnabled(not running)
        self.btn_clear.setEnabled(not running and len(self.folders) > 0)
        self.fmt_control.setEnabled(not running)
        self.sw_preview.setEnabled(not running)
        self.sw_crop.setEnabled(not running)
        self.edit_out.setEnabled(not running)
        self.btn_browse_out.setEnabled(not running)
        self.inspector.combo_eraser_mode.setEnabled(not running)
        self._engine_dot.setStyleSheet(
            f"background-color: {t['ACCENT_AMBER'] if running else t['SEMANTIC_OK']}; border-radius: 3px;"
        )
        self._engine_lbl.setText("拼接中" if running else "就绪")
        self.inspector.btn_export.setEnabled((not running) and self.canvas.has_image())
        self._logo_box.set_busy(running)

    # ==================== WORKER CALLBACKS ====================
    def on_item_started(self, row):
        rw = self.rows[row]
        rw.set_state("running", "0%", f"{rw.tile_count} 张 · 读取原图", 0)
        self.on_select_row(row)
        self.progress_bar.setValue(0)
        self.lbl_progress_count.setText(f"{len(self.results)} / {len(self.folders)}")

    def on_item_progress(self, row, pct, msg):
        short = msg.split("] ", 1)[1] if "] " in msg else msg
        rw = self.rows[row]
        rw.set_state("running", f"{pct}%", f"{rw.tile_count} 张 · {short}", pct)
        self.progress_bar.setValue(pct)
        self.lbl_status.setText(short)

    def on_item_finished(self, row, res):
        self.results[row] = res
        rw = self.rows[row]
        rw.set_state("done", f"{res['mean_err_px']:.2f} px", f"{rw.tile_count} 张", 100)
        self._update_queue_counter()
        self.lbl_progress_count.setText(f"{len(self.results)} / {len(self.folders)}")
        if self.selected_idx == row:
            self._show_result(res)

    def on_item_failed(self, row, err_msg):
        rw = self.rows[row]
        rw.set_state("error", "失败", err_msg[:18], 0)
        self.lbl_status.setText(f"{rw.name}：{err_msg}")

    def on_all_finished(self):
        self._set_running(False)
        self.inspector.btn_export.setEnabled(self.canvas.has_image() and not self._is_busy())
        ok = len(self.results)
        total = len(self.folders)
        self.lbl_status.setText(f"已完成 {ok} / {total} 组")
        self.lbl_progress_count.setText(f"{ok} / {total}")
        if ok > 0:
            self.btn_open_dir.setEnabled(True)

    def _show_result(self, res):
        prev_p = res.get("preview_path")
        full_p = res.get("full_path")
        show_path = prev_p if (prev_p and os.path.isfile(prev_p)) else (full_p if (full_p and os.path.isfile(full_p)) else None)

        key = self._folder_key(self.selected_idx)
        saved_state = self.edit_states.get(key) if key else None

        self.canvas.set_image(
            show_path,
            full_size=(res["canvas_w"], res["canvas_h"]),
            tile_boxes=res.get("tile_boxes", []),
            saved_state=saved_state,
        )
        if saved_state:
            self.inspector.set_adjustments_ui(
                saved_state.get("brightness", 0),
                saved_state.get("contrast", 1.0),
                saved_state.get("sharpness", 0.0),
            )
            self.inspector.update_angle(saved_state.get("rotation_deg", 0.0))
            self.inspector.update_crop(saved_state.get("crop_rect", None))
            self.inspector.set_show_measurements_ui(saved_state.get("show_measurements", True))
            self.inspector.set_show_annotations_ui(saved_state.get("show_annotations", True))
        else:
            self.inspector.reset_adjustments(emit=False)
            self.inspector.update_angle(0.0)
            self.inspector.update_crop(None)
            self.inspector.set_show_measurements_ui(True)
            self.inspector.set_show_annotations_ui(True)
        self.canvas.set_show_level_guide(False)
        self.canvas.set_scale_bar(*self.inspector.scale_bar_values(), preserve_custom_pos=True)
        self.canvas.set_measurement_options(*self.inspector.measurement_options(), apply_to_selected=False)
        self.canvas.set_annotation_options(*self.inspector.annotation_options(), apply_to_selected=False)
        self.canvas.set_eraser_options(*self.inspector.eraser_options())
        self.inspector.update_scale_bar_custom_pos(self.canvas.scale_bar_custom_pos())
        has_img = self.canvas.has_image()
        self._set_viewport_tools_enabled(has_img)
        self.btn_open_img.setEnabled(bool(full_p and os.path.isfile(full_p)))
        self.btn_open_dir.setEnabled(True)

        mp = res["canvas_w"] * res["canvas_h"] / 1e6
        self._m_res[1].setText(f"{res['canvas_w']:,} × {res['canvas_h']:,} ({mp:.1f} MP)")
        edges = res.get("edges")
        self._m_edges[1].setText(f"{edges} 条" if edges else "—")
        mean_e = res.get("mean_err_px")
        max_e = res.get("max_err_px")
        elap = res.get("elapsed_s")
        self._m_mean[1].setText(f"{mean_e:.2f} px" if mean_e is not None else "—")
        self._m_max[1].setText(f"{max_e:.2f} px" if max_e is not None else "—")
        self._m_time[1].setText(f"{elap:.1f} s" if elap is not None else "—")

    # ==================== FULL-RES ANNOTATED EXPORT ====================
    def on_export_edited(self):
        if self.selected_idx not in self.results or self._is_busy():
            return
        res = self.results[self.selected_idx]
        src_path = res["full_path"]
        if not os.path.isfile(src_path):
            QMessageBox.warning(self, "原图不存在", f"找不到全分辨率原图：{src_path}")
            return

        ext = self.fmt_control.value()
        default_dir = os.path.dirname(src_path)
        default_name = os.path.join(default_dir, f"{res['sample']}_edited.{ext}")
        ver = 2
        while os.path.exists(default_name):
            default_name = os.path.join(default_dir, f"{res['sample']}_edited_v{ver}.{ext}")
            ver += 1
        filter_map = {
            "jpg": "JPG 图像 (*.jpg)",
            "png": "PNG 无损 (*.png)",
            "tif": "TIFF 无损 (*.tif)",
        }
        all_filters = ";;".join(filter_map.values())
        init_filter = filter_map.get(ext, filter_map["jpg"])
        dst_path, selected_filter = QFileDialog.getSaveFileName(
            self, "导出高清编辑图", default_name, all_filters, init_filter
        )
        if not dst_path:
            return
        if os.path.splitext(dst_path)[1].lower() not in IMAGE_EXTS:
            if "png" in selected_filter.lower():
                dst_path += ".png"
            elif "tif" in selected_filter.lower():
                dst_path += ".tif"
            else:
                dst_path += ".jpg"

        b, c, s = self.inspector.adjustment_values()
        show_sb, um_px, bar_um, bar_pos, bar_style, bar_color = self.inspector.scale_bar_values()
        kwargs = {
            "src_path": src_path,
            "dst_path": dst_path,
            "brightness": b,
            "contrast": c,
            "sharpness": s,
            "rotation_deg": self.canvas.rotation_deg(),
            "crop_rect": self.canvas.crop_rect(),
            "measurements": self.canvas.measurements() if self.canvas.show_measurements() else [],
            "show_scale_bar": show_sb,
            "um_per_px": um_px,
            "scale_bar_um": bar_um,
            "scale_bar_pos": bar_pos,
            "scale_bar_style": bar_style,
            "scale_bar_color": bar_color,
            "scale_bar_custom_pos": self.canvas.scale_bar_custom_pos(),
            "eraser_strokes": self.canvas.eraser_strokes(),
            "annotations": self.canvas.annotations() if self.canvas.show_annotations() else [],
            "jpg_quality": 95,
        }

        self.inspector.btn_export.setEnabled(False)
        self.inspector.btn_export.setText("正在导出全分辨率图...")
        self.btn_start.setEnabled(False)
        self.btn_clear.setEnabled(False)
        self.drop_zone.setEnabled(False)
        self.btn_add_folder.setEnabled(False)
        self.btn_add_images.setEnabled(False)
        self.canvas.setEnabled(False)
        self.inspector.setEnabled(False)
        self.inspector.combo_eraser_mode.setEnabled(False)
        self._zoom_box.setEnabled(False)
        self._mode_box.setEnabled(False)
        self.edit_out.setEnabled(False)
        self.btn_browse_out.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.lbl_status.setText("正在烘焙导出高清编辑图")
        self._logo_box.set_busy(True)

        self.export_worker = ExportWorker(kwargs)
        self.export_worker.finished_ok.connect(self._on_export_done)
        self.export_worker.failed.connect(self._on_export_failed)
        self.export_worker.start()

    def _restore_after_export(self):
        self._logo_box.set_busy(self._is_stitching())
        self.inspector.btn_export.setText("导出高清编辑图")
        self.inspector.btn_export.setEnabled(self.canvas.has_image() and not self._is_stitching())
        self.btn_start.setEnabled(not self._is_stitching())
        self.btn_clear.setEnabled(len(self.folders) > 0 and not self._is_stitching())
        self.drop_zone.setEnabled(not self._is_stitching())
        self.btn_add_folder.setEnabled(not self._is_stitching())
        self.btn_add_images.setEnabled(not self._is_stitching())
        self.canvas.setEnabled(True)
        self.inspector.setEnabled(True)
        self.inspector.combo_eraser_mode.setEnabled(not self._is_stitching())
        self._zoom_box.setEnabled(True)
        self._mode_box.setEnabled(True)
        self.edit_out.setEnabled(not self._is_stitching())
        self.btn_browse_out.setEnabled(not self._is_stitching())
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

    def _on_export_done(self, dst_path, w, h):
        self._restore_after_export()
        self.lbl_status.setText(f"已导出：{os.path.basename(dst_path)} ({w:,}×{h:,})")
        ret = QMessageBox.question(
            self, "导出完成",
            f"高清编辑图已保存：\n{dst_path}\n尺寸：{w:,} × {h:,} px\n\n是否立即打开查看？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
        )
        if ret == QMessageBox.Yes and os.path.isfile(dst_path):
            self._safe_startfile(dst_path)

    def _on_export_failed(self, err):
        self._restore_after_export()
        self.lbl_status.setText("导出失败")
        QMessageBox.critical(self, "导出失败", err)

    def on_open_image(self):
        if self.selected_idx in self.results:
            path = self.results[self.selected_idx]["full_path"]
            if os.path.isfile(path):
                self._safe_startfile(path)

    def on_open_output_dir(self):
        out_dir = self.edit_out.text().strip()
        if not out_dir and self.selected_idx in self.results:
            out_dir = os.path.dirname(self.results[self.selected_idx]["full_path"])
        if not out_dir and self.results:
            first = next(iter(self.results.values()))
            out_dir = os.path.dirname(first["full_path"])
        if out_dir and os.path.isdir(out_dir):
            self._safe_startfile(out_dir)


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    icon_path = _find_asset("app_icon.ico") or _find_asset("app_icon.png")
    if icon_path:
        app.setWindowIcon(QIcon(icon_path))
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
