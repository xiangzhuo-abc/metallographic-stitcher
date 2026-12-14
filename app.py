"""
金相显微拼图工作台 — 原生 PyQt5 三主题（暖奶牛工坊 / 实验室浅色 / 工业暗房）+ 金相检视测量标注完整版
"""
import os
import sys
import math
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
from PyQt5.QtCore import Qt, QEvent, QThread, QTimer, QTranslator, QLibraryInfo, pyqtSignal, QSize, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton,
    QLineEdit, QComboBox, QSlider, QProgressBar, QScrollArea, QFileDialog, QMessageBox,
    QVBoxLayout, QHBoxLayout, QSizePolicy
)

from stitch_core import (
    IMAGE_EXTS, discover_sample_folders, list_images, stitch_folder,
    reblend_tiles_from_boxes, export_processed_fullres, format_length_um,
    get_image_display_size, get_rotated_bounds,
)
from analysis_core import build_measurements_table
import theme
import i18n
from i18n import tr
from widgets import (
    make_icon, CowMascotBadge, ToggleSwitch, SegmentedControl,
    DropZoneWidget, SpecimenRowWidget, OpticalCanvasWidget
)
from inspector import InspectorPanel
from updater import APP_VERSION, UpdateCheckWorker, UpdateDialog, load_ignored_version
from project_io import load_app_settings, save_app_settings, load_project, save_project, summarize_project
from batch_dialog import BatchExportDialog, ShortcutsDialog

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
    item_cancelled = pyqtSignal(int)
    item_failed = pyqtSignal(int, str)
    all_finished = pyqtSignal()

    def __init__(self, tasks, out_dir, out_format, crop_black, save_preview, flat_field=True):
        """tasks: list of (row_idx, folder_path) pairs to stitch."""
        super().__init__()
        self.tasks = list(tasks)
        self.out_dir = out_dir
        self.out_format = out_format
        self.crop_black = crop_black
        self.save_preview = save_preview
        self.flat_field = bool(flat_field)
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
                    flat_field=self.flat_field,
                    progress_cb=lambda pct, msg, r=idx: self.item_progress.emit(r, pct, msg),
                    cancel_check=lambda: self._cancelled,
                )
                self.item_finished.emit(idx, res)
            except InterruptedError:
                self.item_cancelled.emit(idx)
                break
            except Exception as e:
                traceback.print_exc()
                self.item_failed.emit(idx, str(e))
        self.all_finished.emit()


class ReblendWorker(QThread):
    progress = pyqtSignal(int, str)
    finished_ok = pyqtSignal(int, dict)
    cancelled = pyqtSignal(int)
    failed = pyqtSignal(int, str)

    def __init__(self, row_idx, folder_path, tile_boxes, out_dir, out_format, save_preview, flat_field):
        super().__init__()
        self.row_idx = int(row_idx)
        self.folder_path = folder_path
        self.tile_boxes = list(tile_boxes)
        self.out_dir = out_dir
        self.out_format = out_format
        self.save_preview = bool(save_preview)
        self.flat_field = bool(flat_field)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            res = reblend_tiles_from_boxes(
                folder_path=self.folder_path,
                tile_boxes=self.tile_boxes,
                out_dir=self.out_dir,
                out_format=self.out_format,
                save_preview=self.save_preview,
                flat_field=self.flat_field,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_check=lambda: self._cancelled,
            )
            self.finished_ok.emit(self.row_idx, res)
        except InterruptedError:
            self.cancelled.emit(self.row_idx)
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(self.row_idx, str(e))


class ExportWorker(QThread):
    progress = pyqtSignal(int, str)
    finished_ok = pyqtSignal(str, int, int)
    cancelled = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, kwargs):
        super().__init__()
        self.kwargs = dict(kwargs)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            dst = self.kwargs["dst_path"]
            if not os.path.splitext(dst)[1]:
                dst = dst + ".jpg"
                self.kwargs["dst_path"] = dst
            kw = dict(self.kwargs)
            kw["cancel_check"] = lambda: self._cancelled
            kw["progress_cb"] = lambda pct, msg: self.progress.emit(pct, msg)
            w, h = export_processed_fullres(**kw)
            self.finished_ok.emit(dst, w, h)
        except InterruptedError:
            self.cancelled.emit()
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
        self._prefs = load_app_settings()
        self._lang = i18n.set_lang(self._prefs.get("lang", "zh"), QApplication.instance())
        self.setWindowTitle(tr("app.title"))
        icon_path = _find_asset("app_icon.ico") or _find_asset("app_icon.png")
        if icon_path:
            self.setWindowIcon(QIcon(icon_path))
        self.resize(
            max(1040, int(self._prefs.get("window_w", 1360))),
            max(640, int(self._prefs.get("window_h", 790))),
        )
        self.setMinimumSize(1040, 640)
        self.setAcceptDrops(True)

        self.folders = []
        self.rows = []
        self.results = {}
        self.edit_states = {}  # folder_key -> canvas+scale_bar state dict (persists across switches & restarts)
        self._prompted_project_keys = set()  # tracks specimens already asked about restoring disk project this session
        self._dirty_project_keys = set()     # only overwrite disk project when user actually mutated state
        self.selected_idx = -1
        self.worker = None
        self.reblend_worker = None
        self.export_worker = None
        self._is_running = False
        self._ai_busy = False
        self._is_closing = False
        self._theme_mode = str(self._prefs.get("theme", "cow"))
        self._tool_mode = "pan"
        self._compact_toolbar = None
        self._ultra_toolbar = None
        self._update_worker = None
        self._pending_update = None
        self._update_check_manual = False

        # 800ms debounce timer for non-destructive project auto-save
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(800)
        self._autosave_timer.timeout.connect(self._flush_current_project)

        self._init_ui()
        self._apply_saved_preferences()
        # Prevent buttons, toggles, combos & sliders from stealing Spacebar/Arrow keyboard focus
        for w in self.findChildren((QPushButton, ToggleSwitch, QComboBox, QSlider)):
            w.setFocusPolicy(Qt.NoFocus)
        self.apply_theme(self._theme_mode)
        self.retranslate_ui()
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
        self._lbl_brand_title = QLabel(tr("app.title"))
        self._lbl_brand_title.setObjectName("BrandTitle")

        status_line = QHBoxLayout()
        status_line.setContentsMargins(0, 0, 0, 0)
        status_line.setSpacing(6)
        self._engine_dot = QLabel()
        self._engine_dot.setFixedSize(6, 6)
        self._engine_lbl = QLabel(tr("app.ready"))
        status_line.addWidget(self._engine_dot)
        status_line.addWidget(self._engine_lbl)
        status_line.addStretch()

        title_col.addWidget(self._lbl_brand_title)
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

        self._lbl_output_title = QLabel(tr("sb.output_settings"))
        self._lbl_output_title.setObjectName("SectionLabel")
        settings_block.addWidget(self._lbl_output_title)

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

        t3_row = QHBoxLayout()
        self._t3_lbl = QLabel("平场去暗角")
        self._t3_lbl.setToolTip("自动校正显微镜视野四周渐晕暗角，消除拼缝棋盘格明暗条纹")
        self.sw_flat_field = ToggleSwitch(checked=True)
        self.sw_flat_field.setToolTip("自动校正显微镜视野四周渐晕暗角，消除拼缝棋盘格明暗条纹")
        t3_row.addWidget(self._t3_lbl)
        t3_row.addStretch()
        t3_row.addWidget(self.sw_flat_field)
        settings_block.addLayout(t3_row)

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
        self._title_divider = _v_divider(16)
        tb.addWidget(self._title_divider)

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

        self.btn_undo = self._make_tool_btn("", "撤销 (Ctrl+Z)", 28)
        self.btn_undo.setProperty("compact", "true")
        self.btn_undo.setEnabled(False)
        self.btn_undo.clicked.connect(self.on_undo)

        self.btn_redo = self._make_tool_btn("", "重做 (Ctrl+Y)", 28)
        self.btn_redo.setProperty("compact", "true")
        self.btn_redo.setEnabled(False)
        self.btn_redo.clicked.connect(self.on_redo)

        mb.addWidget(self.btn_mode_pan)
        mb.addWidget(self.btn_mode_measure)
        mb.addWidget(self.btn_mode_annotate)
        mb.addWidget(self.btn_mode_eraser)
        mb.addWidget(self.btn_mode_level)
        mb.addWidget(self.btn_mode_crop)
        mb.addWidget(_v_divider(14))
        mb.addWidget(self.btn_toggle_grid)
        mb.addWidget(_v_divider(14))
        mb.addWidget(self.btn_undo)
        mb.addWidget(self.btn_redo)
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

        self.btn_lang = QPushButton(tr("app.lang_btn"))
        self.btn_lang.setObjectName("ThemeBtn")
        self.btn_lang.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.btn_lang.setCursor(Qt.PointingHandCursor)
        self.btn_lang.setToolTip(tr("app.lang_tooltip"))
        self.btn_lang.clicked.connect(self.on_toggle_lang)

        self.btn_help = QPushButton()
        self.btn_help.setObjectName("ThemeBtn")
        self.btn_help.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.btn_help.setIconSize(QSize(16, 16))
        self.btn_help.setCursor(Qt.PointingHandCursor)
        self.btn_help.setToolTip(tr("tb.help_tip"))
        self.btn_help.clicked.connect(self.on_show_shortcuts)

        self.btn_update = QPushButton()
        self.btn_update.setObjectName("ThemeBtn")
        self.btn_update.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.btn_update.setIconSize(QSize(16, 16))
        self.btn_update.setCursor(Qt.PointingHandCursor)
        self.btn_update.setToolTip(tr("tb.update_tip", ver=APP_VERSION))
        self.btn_update.clicked.connect(self.on_check_updates_manual)

        self.btn_theme = QPushButton()
        self.btn_theme.setObjectName("ThemeBtn")
        self.btn_theme.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.btn_theme.setIconSize(QSize(16, 16))
        self.btn_theme.setCursor(Qt.PointingHandCursor)
        self.btn_theme.clicked.connect(self.on_toggle_theme)

        self._responsive_buttons = [
            (self.btn_fit, "tb.fit"),
            (self.btn_mode_pan, "tb.pan"),
            (self.btn_mode_measure, "tb.measure"),
            (self.btn_mode_annotate, "tb.annotate"),
            (self.btn_mode_eraser, "tb.eraser"),
            (self.btn_mode_level, "tb.level"),
            (self.btn_mode_crop, "tb.crop"),
            (self.btn_toggle_grid, "tb.grid"),
            (self.btn_inspector, "tb.inspector"),
            (self.btn_open_img, "tb.open_img"),
            (self.btn_open_dir, "tb.open_dir"),
        ]
        self._topbar = topbar

        tb.addWidget(self.btn_inspector)
        tb.addWidget(self.btn_open_img)
        tb.addWidget(self.btn_open_dir)
        tb.addWidget(self.btn_lang)
        tb.addWidget(self.btn_help)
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
        self.canvas.reblend_tiles_requested.connect(self._on_reblend_tiles_requested)
        self.canvas.history_changed.connect(self._on_history_changed)
        self.canvas.history_restored.connect(self._on_history_restored)
        self.canvas.state_mutated.connect(self._schedule_project_save)
        self.canvas.ai_inpaint_busy.connect(self._on_ai_inpaint_busy)

        self.inspector = InspectorPanel()
        self.canvas.histogram_changed.connect(self.inspector.update_histogram)
        self.canvas.phase_result_changed.connect(self.inspector.update_phase_result)
        self.canvas.image_loaded.connect(self._on_canvas_image_loaded)
        self.canvas.image_load_failed.connect(self._on_canvas_image_load_failed)
        self.inspector.setMaximumWidth(0)
        self.inspector.setVisible(False)
        self._inspector_anim = QPropertyAnimation(self.inspector, b"maximumWidth", self)
        self._inspector_anim.setDuration(220)
        self._inspector_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._inspector_anim.finished.connect(self._on_inspector_anim_done)
        self.inspector.activate_tool_requested.connect(self._on_auto_activate_tool)
        self.inspector.scale_bar_changed.connect(self._on_inspector_scale_bar_changed)
        self.inspector.scale_bar_reset_pos_requested.connect(self.canvas.reset_scale_bar_pos)
        self.inspector.adjustments_changed.connect(self.canvas.set_adjustments)
        self.inspector.adjustments_committed.connect(self.canvas.commit_adjustment_history)
        self.inspector.compare_original_changed.connect(self.canvas.set_compare_original)
        self.inspector.split_compare_changed.connect(self.canvas.set_split_compare)
        self.inspector.angle_changed.connect(self._on_angle_changed)
        self.inspector.level_guide_changed.connect(self.canvas.set_show_level_guide)
        self.inspector.measurement_kind_changed.connect(self.canvas.set_measurement_kind)
        self.inspector.measurement_options_changed.connect(self.canvas.set_measurement_options)
        self.inspector.option_drag_started.connect(self.canvas.begin_option_drag)
        self.inspector.option_drag_finished.connect(self.canvas.commit_option_history)
        self.inspector.show_measurements_changed.connect(self.canvas.set_show_measurements)
        self.inspector.select_measurement_requested.connect(self._on_inspector_select_measurement)
        self.inspector.toggle_measurement_visible_requested.connect(self.canvas.toggle_measurement_visible)
        self.inspector.delete_measurement_requested.connect(self.canvas.delete_measurement)
        self.inspector.rename_measurement_requested.connect(self.canvas.rename_measurement)
        self.inspector.clear_measurements_requested.connect(self.canvas.clear_measurements)
        self.inspector.copy_measurements_requested.connect(self._on_copy_measurements)
        self.inspector.export_measurements_csv_requested.connect(self._on_export_measurements_csv)
        self.inspector.phase_analysis_changed.connect(self.canvas.set_phase_analysis)
        self.inspector.phase_otsu_requested.connect(self.canvas.run_otsu_phase)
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
        self.inspector.batch_export_requested.connect(self.on_open_batch_dialog)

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

    def _update_toolbar_compactness(self, force=False):
        """Auto-switch toolbar buttons between icon+text, compact, and ultra-compact so buttons NEVER overlap."""
        right_w = self.width() - 296
        # English labels are slightly wider than Chinese labels
        thresh = 1380 if i18n.is_en() else 1270
        want_compact = right_w < thresh
        want_ultra = right_w < 890
        if force or want_compact != self._compact_toolbar or want_ultra != self._ultra_toolbar:
            self._compact_toolbar = want_compact
            self._ultra_toolbar = want_ultra
            tb_lay = self._topbar.layout()
            if want_ultra:
                tb_lay.setContentsMargins(10, 0, 10, 0)
                tb_lay.setSpacing(5)
            elif want_compact:
                tb_lay.setContentsMargins(12, 0, 12, 0)
                tb_lay.setSpacing(8)
            else:
                tb_lay.setContentsMargins(16, 0, 16, 0)
                tb_lay.setSpacing(10)
            self.lbl_viewport_title.setVisible(not want_ultra)
            self._title_divider.setVisible(not want_ultra)

            icon_btn_w = 24 if want_ultra else 28
            for fixed_btn in (self.btn_zoom_out, self.btn_zoom_in, self.btn_undo, self.btn_redo):
                fixed_btn.setFixedWidth(icon_btn_w)

            tool_w = 26 if want_ultra else 30
            sec_w = 30 if want_ultra else 34
            for btn, key in self._responsive_buttons:
                btn.setText("" if want_compact else tr(key))
                btn.setProperty("compact", "true" if want_compact else "false")
                btn.style().unpolish(btn)
                btn.style().polish(btn)
                if want_compact:
                    btn.setFixedWidth(tool_w if btn.objectName() == "ToolBtn" else sec_w)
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
            self._inspector_anim.setEndValue(292)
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
            QMessageBox.warning(self, tr("msg.open_fail_title"), tr("msg.open_fail_body", path=path, err=e))

    def _on_open_tile_file(self, tile_name):
        if 0 <= self.selected_idx < len(self.folders):
            full_tile = os.path.join(self.folders[self.selected_idx], tile_name)
            if os.path.isfile(full_tile):
                self._safe_startfile(full_tile)

    def _is_stitching(self):
        return bool(
            (self.worker and self.worker.isRunning())
            or (self.reblend_worker and self.reblend_worker.isRunning())
        )

    def _is_exporting(self):
        return bool(self.export_worker and self.export_worker.isRunning())

    def _is_busy(self):
        return self._is_stitching() or self._is_exporting()

    def _apply_saved_preferences(self):
        p = self._prefs or {}
        out_dir = str(p.get("out_dir") or "").strip()
        if out_dir and os.path.isdir(out_dir):
            self.edit_out.setText(out_dir)
        fmt = str(p.get("out_format") or "jpg").lower()
        if fmt in ("jpg", "png", "tif"):
            self.fmt_control.set_value(fmt)
        self.sw_preview.setChecked(bool(p.get("save_preview", True)))
        self.sw_crop.setChecked(bool(p.get("crop_black", False)))
        self.sw_flat_field.setChecked(bool(p.get("flat_field", True)))
        self.inspector.apply_calibration_pref(
            str(p.get("last_preset") or ""),
            p.get("last_um_per_px"),
        )

    def _save_preferences(self):
        preset, um_val = self.inspector.calibration_pref()
        save_app_settings({
            "theme": self._theme_mode,
            "lang": self._lang,
            "window_w": int(self.width()),
            "window_h": int(self.height()),
            "out_dir": self.edit_out.text().strip(),
            "out_format": self.fmt_control.value(),
            "save_preview": self.sw_preview.isChecked(),
            "crop_black": self.sw_crop.isChecked(),
            "flat_field": self.sw_flat_field.isChecked(),
            "last_preset": preset,
            "last_um_per_px": um_val,
        })

    def _on_inspector_scale_bar_changed(self, show, um_per_px, bar_um, pos, style, color):
        self.canvas.set_scale_bar(show, um_per_px, bar_um, pos, style, color)
        self._schedule_project_save()

    def _on_history_changed(self, can_undo, can_redo):
        has_img = self.canvas.has_image() and not self._is_busy()
        self.btn_undo.setEnabled(bool(can_undo) and has_img)
        self.btn_redo.setEnabled(bool(can_redo) and has_img)

    def _on_history_restored(self, state):
        self.inspector.set_adjustments_ui(
            state.get("brightness", 0),
            state.get("contrast", 1.0),
            state.get("sharpness", 0.0),
            state.get("auto_wb", False),
            state.get("clahe", 0.0),
        )
        self.inspector.update_angle(state.get("rotation_deg", 0.0))
        self.inspector.update_crop(state.get("crop_rect", None))
        self.inspector.update_scale_bar_custom_pos(state.get("scale_bar_custom_pos", None))
        self._sync_grid_button_state()

    def _on_copy_measurements(self):
        meas = self.canvas.measurements()
        if not meas:
            return
        sample_name = self.results[self.selected_idx]["sample"] if self.selected_idx in self.results else ""
        _, um_px, *_ = self.inspector.scale_bar_values()
        tsv = build_measurements_table(meas, um_px, format_length_um, sample_name=sample_name, delimiter="\t")
        QApplication.clipboard().setText(tsv)
        if not self._is_busy():
            self.lbl_status.setText(tr("msg.copied_meas"))

    def _on_export_measurements_csv(self):
        meas = self.canvas.measurements()
        if not meas:
            return
        res = self.results.get(self.selected_idx)
        sample_name = res["sample"] if res else "measurements"
        default_dir = os.path.dirname(res["full_path"]) if (res and res.get("full_path")) else ""
        default_path = os.path.join(default_dir, f"{sample_name}_measurements.csv")
        dst, _ = QFileDialog.getSaveFileName(self, tr("msg.export_csv_title"), default_path, tr("msg.csv_filter"))
        if not dst:
            return
        if not dst.lower().endswith(".csv"):
            dst += ".csv"
        _, um_px, *_ = self.inspector.scale_bar_values()
        csv_text = build_measurements_table(meas, um_px, format_length_um, sample_name=sample_name, delimiter=",")
        try:
            with open(dst, "w", encoding="utf-8-sig", newline="") as f:
                f.write(csv_text)
            if not self._is_busy():
                self.lbl_status.setText(tr("msg.exported_file", name=os.path.basename(dst)))
        except Exception as e:
            QMessageBox.warning(self, tr("msg.export_failed"), str(e))

    def on_undo(self):
        if not self._is_busy():
            self.canvas.undo()

    def on_redo(self):
        if not self._is_busy():
            self.canvas.redo()

    def _on_canvas_image_loaded(self, ready):
        loading = self.canvas.is_loading_image()
        self.inspector.setEnabled(not loading)
        if not ready:
            self._set_viewport_tools_enabled(False)
            return
        self.canvas.set_scale_bar(*self.inspector.scale_bar_values(), preserve_custom_pos=True)
        self.canvas.set_measurement_kind(self.inspector.measurement_kind())
        self.canvas.set_measurement_options(*self.inspector.measurement_options(), apply_to_selected=False)
        self.canvas.set_annotation_options(*self.inspector.annotation_options(), apply_to_selected=False)
        self.canvas.set_eraser_options(*self.inspector.eraser_options())
        self.inspector.update_scale_bar_custom_pos(self.canvas.scale_bar_custom_pos())
        self._set_viewport_tools_enabled(self.canvas.has_image())

    def _on_canvas_image_load_failed(self, path):
        self.inspector.setEnabled(True)
        self._set_viewport_tools_enabled(False)
        fname = os.path.basename(path) if path else ""
        self.lbl_status.setText(tr("msg.img_load_fail_status", name=fname))
        QMessageBox.warning(self, tr("msg.img_load_fail_title"), tr("msg.img_load_fail_body", path=path))

    def _on_ai_inpaint_busy(self, busy):
        self._ai_busy = bool(busy)
        t = theme.current
        if not self._is_running:
            self._engine_dot.setStyleSheet(
                f"background-color: {t['ACCENT_AMBER'] if busy else t['SEMANTIC_OK']}; border-radius: 3px;"
            )
            self._engine_lbl.setText(tr("app.ai_busy") if busy else tr("app.ready"))
            self._logo_box.set_busy(busy)

    def _schedule_project_save(self):
        if self.selected_idx in self.results and self.canvas.has_image():
            key = self._folder_key(self.selected_idx)
            if key:
                self._dirty_project_keys.add(key)
            self._autosave_timer.start()

    def _flush_current_project(self):
        self._autosave_timer.stop()
        if self.selected_idx in self.results and self.canvas.has_image():
            key = self._folder_key(self.selected_idx)
            # Only cache/write project state when user actually edited this specimen in-session
            # (protects untouched disk projects and prevents unedited viewed specimens leaking scale_bar into batch export)
            if key and key in self._dirty_project_keys:
                state = self.canvas.export_state()
                state["scale_bar"] = self.inspector.scale_bar_state_dict()
                self.edit_states[key] = state
                save_project(self.results[self.selected_idx], state)

    def on_show_shortcuts(self):
        dlg = ShortcutsDialog(self)
        dlg.exec_()
        dlg.deleteLater()

    def on_open_batch_dialog(self):
        if self._is_busy() or not self.results:
            return
        self._flush_current_project()
        default_dir = self.edit_out.text().strip()
        dlg = BatchExportDialog(
            ready_count=len(self.results),
            default_out_dir=default_dir,
            default_fmt=self.fmt_control.value(),
            build_jobs_cb=self._build_batch_export_jobs,
            parent=self,
        )
        dlg.apply_only_requested.connect(self._apply_batch_settings_to_all)
        dlg.exec_()
        dlg.deleteLater()

    def _merge_batch_state_for(self, idx, opts):
        res = self.results[idx]
        key = self._folder_key(idx)
        # Only prefer in-memory edit_states if the user actually edited this specimen in-session;
        # otherwise preserve untouched disk project state (e.g. after viewing clean original via "打开原图")
        if key and key in self._dirty_project_keys and key in self.edit_states:
            base_st = dict(self.edit_states[key])
        else:
            base_st = dict(load_project(res) or self.edit_states.get(key) or {})
        if opts.get("apply_scale"):
            base_st["scale_bar"] = self.inspector.scale_bar_state_dict()
        if opts.get("apply_tone"):
            b, c, s, wb, cl = self.inspector.adjustment_values()
            base_st["brightness"] = b
            base_st["contrast"] = c
            base_st["sharpness"] = s
            base_st["auto_wb"] = wb
            base_st["clahe"] = cl
        return base_st

    def _apply_batch_settings_to_all(self, opts):
        count = 0
        for idx in sorted(self.results.keys()):
            key = self._folder_key(idx)
            merged = self._merge_batch_state_for(idx, opts)
            if key:
                self.edit_states[key] = merged
                self._prompted_project_keys.add(key)
                self._dirty_project_keys.add(key)
            save_project(self.results[idx], merged)
            count += 1
        if self.selected_idx in self.results:
            self._show_result(self.results[self.selected_idx])
        self.lbl_status.setText(tr("msg.batch_applied", n=count))

    def _build_batch_export_jobs(self, opts):
        jobs = []
        for idx in sorted(self.results.keys()):
            res = self.results[idx]
            merged = self._merge_batch_state_for(idx, opts)
            jobs.append((res["sample"], res["full_path"], merged))
        return jobs

    def _on_reblend_tiles_requested(self, nudged_boxes):
        if self._is_busy() or self.selected_idx not in self.results:
            return
        idx = self.selected_idx
        if self.rows[idx].is_single:
            return
        # Flush unsaved edits before reblending and lock canvas/inspector until reblend finishes
        self._flush_current_project()
        folder = self.folders[idx]
        old_res = self.results[idx]
        out_dir = os.path.dirname(os.path.abspath(old_res["full_path"]))
        self._reblend_ctx = {
            "row": idx,
            "key": self._folder_key(idx),
            "old_boxes": [dict(tb) for tb in nudged_boxes],
            "old_size": (int(old_res["canvas_w"]), int(old_res["canvas_h"])),
        }
        self._set_running(True)
        self.canvas.setEnabled(False)
        self.inspector.setEnabled(False)
        self.lbl_status.setText(tr("msg.reblending"))
        self.progress_bar.setValue(0)
        self.reblend_worker = ReblendWorker(
            row_idx=idx,
            folder_path=folder,
            tile_boxes=nudged_boxes,
            out_dir=out_dir,
            out_format=self.fmt_control.value(),
            save_preview=self.sw_preview.isChecked(),
            flat_field=self.sw_flat_field.isChecked(),
        )
        self.reblend_worker.progress.connect(lambda pct, msg, r=idx: self.on_item_progress(r, pct, msg))
        self.reblend_worker.finished_ok.connect(self._on_reblend_finished)
        self.reblend_worker.cancelled.connect(self._on_reblend_cancelled)
        self.reblend_worker.failed.connect(self._on_reblend_failed)
        self.reblend_worker.start()

    def _shift_state_after_reblend(self, st, dx, dy, new_w, new_h, old_w=None, old_h=None):
        """Translate overlays by exact origin shift in (possibly rotated) coordinates and clamp crop_rect."""
        if not isinstance(st, dict):
            return st
        out = dict(st)
        rot = float(out.get("rotation_deg", 0.0))
        if abs(rot) < 1e-3:
            ox, oy = float(dx), float(dy)
            bw, bh = int(new_w), int(new_h)
        else:
            ow = int(new_w if old_w is None else old_w)
            oh = int(new_h if old_h is None else old_h)
            old_rw, old_rh = get_rotated_bounds(ow, oh, rot)
            bw, bh = get_rotated_bounds(int(new_w), int(new_h), rot)
            du = float(dx) - (float(new_w) - float(ow)) * 0.5
            dv = float(dy) - (float(new_h) - float(oh)) * 0.5
            rad = math.radians(rot)
            cos_a, sin_a = math.cos(rad), math.sin(rad)
            ox = cos_a * du + sin_a * dv + (float(bw) - float(old_rw)) * 0.5
            oy = -sin_a * du + cos_a * dv + (float(bh) - float(old_rh)) * 0.5

        if abs(ox) > 1e-3 or abs(oy) > 1e-3:
            new_meas = []
            for m in (out.get("measurements") or []):
                nm = dict(m)
                nm["x1"] = float(nm.get("x1", 0.0)) + ox
                nm["y1"] = float(nm.get("y1", 0.0)) + oy
                nm["x2"] = float(nm.get("x2", 0.0)) + ox
                nm["y2"] = float(nm.get("y2", 0.0)) + oy
                if nm.get("points"):
                    nm["points"] = [(float(px) + ox, float(py) + oy) for (px, py) in nm["points"]]
                new_meas.append(nm)
            out["measurements"] = new_meas

            new_ann = []
            for a in (out.get("annotations") or []):
                na = dict(a)
                na["x"] = float(na.get("x", 0.0)) + ox
                na["y"] = float(na.get("y", 0.0)) + oy
                na["tx"] = float(na.get("tx", 0.0)) + ox
                na["ty"] = float(na.get("ty", 0.0)) + oy
                new_ann.append(na)
            out["annotations"] = new_ann

            new_er = []
            for er in (out.get("eraser_strokes") or []):
                ner = dict(er)
                ner["points"] = [(float(px) + ox, float(py) + oy) for (px, py) in (er.get("points") or [])]
                new_er.append(ner)
            out["eraser_strokes"] = new_er

        cr = out.get("crop_rect")
        if cr is not None and len(cr) == 4:
            cx1 = max(0.0, min(float(bw), float(cr[0]) + ox))
            cy1 = max(0.0, min(float(bh), float(cr[1]) + oy))
            cx2 = max(0.0, min(float(bw), float(cr[2]) + ox))
            cy2 = max(0.0, min(float(bh), float(cr[3]) + oy))
            out["crop_rect"] = (cx1, cy1, cx2, cy2) if (cx2 - cx1 > 20.0 and cy2 - cy1 > 20.0) else None
        return out

    def _on_reblend_finished(self, row, res):
        self.canvas.setEnabled(True)
        self.inspector.setEnabled(True)
        self._set_running(False)
        ctx = getattr(self, "_reblend_ctx", None) or {}
        self._reblend_ctx = None
        self.results[row] = res
        key = self._folder_key(row)
        if key and key in self.edit_states:
            old_boxes = ctx.get("old_boxes") or []
            old_w, old_h = ctx.get("old_size", (res["canvas_w"], res["canvas_h"]))
            dx = -min(float(tb["x"]) for tb in old_boxes) if old_boxes else 0.0
            dy = -min(float(tb["y"]) for tb in old_boxes) if old_boxes else 0.0
            shifted = self._shift_state_after_reblend(
                self.edit_states[key], dx, dy, res["canvas_w"], res["canvas_h"], old_w=old_w, old_h=old_h
            )
            self.edit_states[key] = shifted
            if key in self._dirty_project_keys:
                save_project(res, shifted)
        rw = self.rows[row]
        rw.set_state("done", tr("row.reblended"), tr("row.tiles_n", n=rw.tile_count), 100)
        self.lbl_status.setText(tr("msg.reblend_done", name=rw.name, s=res["elapsed_s"]))
        if self.selected_idx == row:
            self._show_result(res)

    def _on_reblend_cancelled(self, row):
        self.canvas.setEnabled(True)
        self.inspector.setEnabled(True)
        self._reblend_ctx = None
        self._set_running(False)
        if 0 <= row < len(self.rows):
            rw = self.rows[row]
            rw.set_state("done", tr("row.cancelled"), tr("row.tiles_n", n=rw.tile_count), 100)
        self.lbl_status.setText(tr("msg.reblend_cancelled"))

    def _on_reblend_failed(self, row, err):
        self.canvas.setEnabled(True)
        self.inspector.setEnabled(True)
        self._reblend_ctx = None
        self._set_running(False)
        self.lbl_status.setText(tr("msg.reblend_fail_status", err=err))
        QMessageBox.warning(self, tr("msg.reblend_fail_title"), err)

    def closeEvent(self, event):
        if self._is_busy():
            self._is_closing = True
            ret = QMessageBox.question(
                self, tr("msg.busy_exit_title"),
                tr("msg.busy_exit_body"),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if ret != QMessageBox.Yes:
                self._is_closing = False
                if not self._is_exporting() and self.inspector.btn_export.text() == tr("ins.exporting"):
                    self._restore_after_export()
                event.ignore()
                return
            still_running = False
            if self.worker and self.worker.isRunning():
                self.worker.cancel()
                if not self.worker.wait(15000):
                    still_running = True
            if self.reblend_worker and self.reblend_worker.isRunning():
                self.reblend_worker.cancel()
                if not self.reblend_worker.wait(15000):
                    still_running = True
            if self._is_exporting():
                self.export_worker.cancel()
                if not self.export_worker.wait(15000):
                    still_running = True
            if still_running:
                self._is_closing = False
                QMessageBox.information(self, tr("msg.busy_wait_title"), tr("msg.busy_wait_body"))
                event.ignore()
                return
        self._is_closing = True
        self._flush_current_project()
        self._save_preferences()
        self.canvas.shutdown_workers()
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
            self.btn_toggle_grid.setToolTip(tr("tb.grid_no_meta_tip"))
        else:
            self.btn_toggle_grid.setToolTip(tr("tb.grid_tip"))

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
        if self._is_busy():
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
        if (
            event.modifiers() == Qt.ControlModifier
            and event.key() == Qt.Key_Z
            and not self._is_text_input_focused()
        ):
            if self.canvas.undo():
                event.accept()
                return
        if (
            (
                (event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_Y)
                or (event.modifiers() == (Qt.ControlModifier | Qt.ShiftModifier) and event.key() == Qt.Key_Z)
            )
            and not self._is_text_input_focused()
        ):
            if self.canvas.redo():
                event.accept()
                return
        if event.key() == Qt.Key_F1:
            self.on_show_shortcuts()
            event.accept()
            return
        if not self._is_text_input_focused():
            if event.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
                step = 5.0 if (event.modifiers() & Qt.ShiftModifier) else 1.0
                dx = -step if event.key() == Qt.Key_Left else (step if event.key() == Qt.Key_Right else 0.0)
                dy = -step if event.key() == Qt.Key_Up else (step if event.key() == Qt.Key_Down else 0.0)
                if self.canvas.nudge_selected_tile(dx, dy):
                    if not self._is_busy():
                        self.lbl_status.setText(tr("msg.tile_nudged"))
                    event.accept()
                    return
            if event.key() in (Qt.Key_Return, Qt.Key_Enter) and self._tool_mode == "measure":
                if self.canvas._meas_kind == "polygon" and len(self.canvas._poly_pts) >= 3:
                    self.canvas._commit_new_polygon(list(self.canvas._poly_pts))
                    self.canvas._poly_pts = []
                    self.canvas._draw_curr_full = None
                    self.canvas.update()
                    event.accept()
                    return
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
            self.canvas.set_compare_original(False)
            if hasattr(self.inspector, "btn_compare"):
                self.inspector.btn_compare.setDown(False)
        super().changeEvent(event)

    # ==================== THEME & LANGUAGE SWITCHING ====================
    def on_toggle_lang(self):
        next_lang = "en" if self._lang == "zh" else "zh"
        self._lang = i18n.set_lang(next_lang, QApplication.instance())
        self.retranslate_ui()
        self._save_preferences()

    def retranslate_ui(self):
        """Hot-retranslate the entire workspace (sidebar, toolbar, inspector, canvas, rows, footer) without restart."""
        self.setWindowTitle(tr("app.title"))
        self._lbl_brand_title.setText(tr("app.title"))
        if self._is_running:
            self._engine_lbl.setText(tr("app.stitching"))
        elif self._is_exporting():
            self._engine_lbl.setText(tr("app.exporting"))
        elif self._ai_busy:
            self._engine_lbl.setText(tr("app.ai_busy"))
        else:
            self._engine_lbl.setText(tr("app.ready"))

        self.drop_zone.retranslate_ui()
        self.btn_add_folder.setText(tr("sb.add_folder"))
        self.btn_add_folder.setToolTip(tr("sb.add_folder_tip"))
        self.btn_add_images.setText(tr("sb.add_images"))
        self.btn_add_images.setToolTip(tr("sb.add_images_tip"))
        self.lbl_queue_title.setText(tr("sb.queue_title"))
        self.btn_clear.setText(tr("sb.clear"))
        self._update_queue_counter()
        self._lbl_output_title.setText(tr("sb.output_settings"))
        self.edit_out.setPlaceholderText(tr("sb.out_placeholder"))
        self.btn_browse_out.setText(tr("sb.browse"))
        self._t1_lbl.setText(tr("sb.preview_img"))
        self._t2_lbl.setText(tr("sb.crop_black"))
        self._t3_lbl.setText(tr("sb.flat_field"))
        self._t3_lbl.setToolTip(tr("sb.flat_field_tip"))
        self.sw_flat_field.setToolTip(tr("sb.flat_field_tip"))
        self.btn_start.setText(tr("sb.start_stitch"))
        self.btn_stop.setText(tr("sb.stop"))
        if not self._is_busy() and self.lbl_status.text() in ("就绪", "Ready", ""):
            self.lbl_status.setText(tr("app.ready"))
        self._logo_box.retranslate_ui()

        if self.selected_idx < 0 or self.selected_idx >= len(self.rows):
            self.lbl_viewport_title.setText(tr("app.no_specimen"))

        self.btn_zoom_out.setToolTip(tr("tb.zoom_out_tip"))
        self.btn_zoom_100.setToolTip(tr("tb.zoom_100_tip"))
        self.btn_zoom_in.setToolTip(tr("tb.zoom_in_tip"))
        self.btn_fit.setToolTip(tr("tb.fit_tip"))
        self.btn_mode_pan.setToolTip(tr("tb.pan_tip"))
        self.btn_mode_measure.setToolTip(tr("tb.measure_tip"))
        self.btn_mode_annotate.setToolTip(tr("tb.annotate_tip"))
        self.btn_mode_eraser.setToolTip(tr("tb.eraser_tip"))
        self.btn_mode_level.setToolTip(tr("tb.level_tip"))
        self.btn_mode_crop.setToolTip(tr("tb.crop_tip"))
        self.btn_undo.setToolTip(tr("tb.undo_tip"))
        self.btn_redo.setToolTip(tr("tb.redo_tip"))
        self.btn_inspector.setToolTip(tr("tb.inspector_tip"))
        self.btn_open_img.setToolTip(tr("tb.open_img_tip"))
        self.btn_open_dir.setToolTip(tr("tb.open_dir_tip"))
        self.btn_lang.setText(tr("app.lang_btn"))
        self.btn_lang.setToolTip(tr("app.lang_tooltip"))
        self.btn_help.setToolTip(tr("tb.help_tip"))
        self._refresh_update_button_badge()
        self._sync_grid_button_state()
        self._refresh_theme_tooltip()

        metric_keys = ("ft.res", "ft.edges", "ft.mean_err", "ft.max_err", "ft.elapsed")
        for (lbl, _val, _acc), k in zip(self._metric_items, metric_keys):
            lbl.setText(tr(k))
        if self.selected_idx in self.results:
            edges = self.results[self.selected_idx].get("edges")
            self._m_edges[1].setText(tr("ft.edges_val", n=edges) if edges else "—")

        self._update_toolbar_compactness(force=True)
        self.inspector.retranslate_ui()
        if self._is_exporting():
            self.inspector.btn_export.setText(tr("ins.exporting"))
        self.canvas.retranslate_ui()
        for rw in self.rows:
            rw.retranslate_ui()

    def _refresh_theme_tooltip(self):
        t_key = {"cow": "theme.cow", "light": "theme.light", "dark": "theme.dark"}.get(self._theme_mode, "theme.cow")
        self.btn_theme.setToolTip(tr("tb.theme_tip", name=tr(t_key)))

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
        busy_dot = self._is_running or self._ai_busy or self._is_exporting()
        self._engine_dot.setStyleSheet(
            f"background-color: {t['ACCENT_AMBER'] if busy_dot else t['SEMANTIC_OK']}; border-radius: 3px;"
        )
        self._engine_lbl.setStyleSheet(f"color: {t['TEXT_MUTED']}; font-size: 11px;")

        for lbl in (self._t1_lbl, self._t2_lbl, self._t3_lbl):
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
        self.btn_undo.setIcon(make_icon("undo", ink, 14))
        self.btn_redo.setIcon(make_icon("redo", ink, 14))
        self.btn_inspector.setIcon(make_icon("sliders", ink, 14))
        self.btn_open_img.setIcon(make_icon("external", ink, 14))
        self.btn_open_dir.setIcon(make_icon("folder_open", ink, 14))
        self.btn_help.setIcon(make_icon("help", ink, 16))
        self.btn_update.setIcon(make_icon("update", t["ACCENT_AMBER"] if self._pending_update else ink, 16))

        if mode == "cow":
            self.btn_theme.setIcon(make_icon("palette", t["ACCENT_AMBER"], 16))
        elif mode == "light":
            self.btn_theme.setIcon(make_icon("moon", ink, 16))
        else:
            self.btn_theme.setIcon(make_icon("sun", t["ACCENT_AMBER"], 16))
        self._refresh_theme_tooltip()
        self.btn_lang.setStyleSheet(f"color: {ink}; font-size: 11px; font-weight: 600;")

        for lbl, val, accent in self._metric_items:
            lbl.setStyleSheet(f"color: {t['TEXT_MUTED']}; font-size: 11px;")
            c = t["SEMANTIC_OK"] if accent else t["TEXT_PRIMARY"]
            val.setStyleSheet(f"color: {c}; font-family: {theme.FONT_MONO}; font-size: 12px; font-weight: 500;")

        self.drop_zone.apply_theme()
        self.fmt_control.apply_theme()
        self.sw_preview.apply_theme()
        self.sw_crop.apply_theme()
        self.sw_flat_field.apply_theme()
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
                    self.lbl_status.setText(tr("msg.upd_checking"))
            return
        self._update_check_manual = bool(manual)
        if manual and not self._is_busy():
            self.lbl_status.setText(tr("msg.upd_checking"))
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
            self.btn_update.setToolTip(tr("tb.update_avail_tip", tag=self._pending_update.get("tag", "")))
        else:
            self.btn_update.setToolTip(tr("tb.update_tip", ver=APP_VERSION))

    def _on_update_available(self, info):
        tag = info.get("tag", "")
        if not self._update_check_manual and tag and load_ignored_version() == tag:
            return
        self._pending_update = info
        self._refresh_update_button_badge()
        if not self._is_busy():
            self.lbl_status.setText(tr("msg.upd_avail_status", tag=tag))
        if self._update_check_manual:
            self._open_update_dialog(info)

    def _on_up_to_date(self, latest_tag):
        if self._update_check_manual:
            if not self._is_busy():
                self.lbl_status.setText(tr("app.ready"))
            QMessageBox.information(self, tr("msg.upd_latest_title"), tr("msg.upd_latest_body", ver=APP_VERSION))

    def _on_update_check_failed(self, err):
        if self._update_check_manual:
            if not self._is_busy():
                self.lbl_status.setText(tr("app.ready"))
            QMessageBox.warning(self, tr("msg.upd_fail_title"), tr("msg.upd_fail_body", err=err))

    def _open_update_dialog(self, info):
        dlg = UpdateDialog(info, can_restart_cb=lambda: not self._is_busy(), parent=self)
        ignored = []
        dlg.ignored_requested.connect(lambda tag: ignored.append(tag))
        dlg.restart_requested.connect(self.close)
        dlg.exec_()
        dlg.deleteLater()
        if ignored:
            self._pending_update = None
            self._refresh_update_button_badge()
            if not self._is_busy():
                self.lbl_status.setText(tr("app.ready"))

    def _set_viewport_tools_enabled(self, enabled):
        for btn in (
            self.btn_zoom_out, self.btn_zoom_100, self.btn_zoom_in, self.btn_fit,
            self.btn_mode_pan, self.btn_mode_measure, self.btn_mode_annotate,
            self.btn_mode_eraser, self.btn_mode_level, self.btn_mode_crop
        ):
            btn.setEnabled(enabled)
        self.btn_undo.setEnabled(enabled and self.canvas.can_undo() and not self._is_busy())
        self.btn_redo.setEnabled(enabled and self.canvas.can_redo() and not self._is_busy())
        self._sync_grid_button_state()
        self.inspector.btn_export.setEnabled(enabled and not self._is_busy())
        self.inspector.btn_batch.setEnabled(bool(self.results) and not self._is_busy())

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
                QMessageBox.information(self, tr("msg.drop_dup_title"), tr("msg.drop_dup_body"))
            else:
                QMessageBox.information(self, tr("msg.drop_empty_title"), tr("msg.drop_empty_body"))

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
                    cw, ch = get_image_display_size(full_path)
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
            cw, ch = get_image_display_size(norm)
        except Exception:
            return 0, 0
        existing_keys.add(key)
        idx = len(self.folders)
        self.folders.append(norm)
        sample_name = os.path.splitext(os.path.basename(norm))[0]
        row_w = SpecimenRowWidget(idx, sample_name, 1, norm, is_single=True)
        row_w.selected_signal.connect(self.on_select_row)
        row_w.reset_edits_requested.connect(self.on_reset_specimen_edits)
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
        row_w.set_state("done", tr("row.single"), f"{cw:,}×{ch:,}", 100)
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
                row_w.reset_edits_requested.connect(self.on_reset_specimen_edits)
                row_w.remove_requested.connect(self.on_remove_row)
                self.queue_layout.insertWidget(self.queue_layout.count() - 1, row_w)
                self.rows.append(row_w)
                added += 1

                check_out = self.edit_out.text().strip() or os.path.join(os.path.dirname(f), "stitched")
                existing = self._try_load_existing_result(f, check_out)
                if existing is not None:
                    self.results[idx] = existing
                    err = existing.get("mean_err_px")
                    err_str = f"{err:.2f} px" if err is not None else tr("row.done")
                    row_w.set_state("done", err_str, tr("row.tiles_n", n=cnt), 100)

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
            self.lbl_queue_count.setText(tr("sb.queue_groups", n=total))

    # ==================== ACTIONS ====================
    def on_add_folder(self):
        if self._is_busy():
            return
        folder = QFileDialog.getExistingDirectory(self, tr("msg.pick_folder_title"))
        if folder:
            added, dup = self._add_path(folder, return_dup=True)
            if added == 0:
                if dup > 0:
                    QMessageBox.information(self, tr("msg.drop_dup_title"), tr("msg.folder_dup_body"))
                else:
                    QMessageBox.information(self, tr("msg.drop_empty_title"), tr("msg.folder_empty_body"))

    def on_add_images(self):
        if self._is_busy():
            return
        files, _ = QFileDialog.getOpenFileNames(
            self, tr("msg.pick_images_title"), "",
            tr("msg.img_filter")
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
                QMessageBox.information(self, tr("msg.drop_dup_title"), tr("msg.img_dup_body"))
            else:
                QMessageBox.information(self, tr("msg.img_unsup_title"), tr("msg.img_unsup_body"))

    def on_reset_specimen_edits(self, idx):
        if self._is_busy() or not (0 <= idx < len(self.folders)) or idx not in self.results:
            return
        key = self._folder_key(idx)
        if key:
            self.edit_states.pop(key, None)
            self._dirty_project_keys.discard(key)
            self._prompted_project_keys.add(key)
        save_project(self.results[idx], {})
        if self.selected_idx == idx:
            self.inspector.apply_scale_bar_state({"show": False})
            self._show_result(self.results[idx])
        s_name = self.rows[idx].name if idx < len(self.rows) else self.results[idx].get("sample", "")
        self.lbl_status.setText(tr("msg.reset_done", name=s_name))

    def on_remove_row(self, idx):
        if self._is_busy():
            return
        if 0 <= idx < len(self.folders):
            self._save_current_edit_state()
            key = self._folder_key(idx)
            if key:
                self.edit_states.pop(key, None)
                self._prompted_project_keys.discard(key)
                self._dirty_project_keys.discard(key)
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
                self.btn_open_dir.setEnabled(bool(self.results))
            else:
                self._reset_viewport()
            self._update_queue_counter()

    def on_clear(self):
        if self._is_busy():
            return
        self._flush_current_project()
        for w in self.rows:
            self.queue_layout.removeWidget(w)
            w.deleteLater()
        self.rows.clear()
        self.folders.clear()
        self.results.clear()
        self.edit_states.clear()
        self._prompted_project_keys.clear()
        self._dirty_project_keys.clear()
        self.selected_idx = -1
        self.progress_bar.setValue(0)
        self.lbl_status.setText(tr("app.ready"))
        self.lbl_progress_count.setText("")
        self._reset_viewport()
        self._update_queue_counter()

    def _reset_viewport(self):
        self.lbl_viewport_title.setText(tr("app.no_specimen"))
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
        self.inspector.set_split_compare_ui(False)
        self.canvas.set_split_compare(False)
        self.inspector.set_phase_ui_off()
        self.canvas.set_phase_analysis(False)
        self._set_viewport_tools_enabled(False)
        self.btn_open_img.setEnabled(False)
        self.btn_open_dir.setEnabled(bool(self.results))
        for _, val in (self._m_res, self._m_edges, self._m_mean, self._m_max, self._m_time):
            val.setText("—")

    def on_browse_out(self):
        folder = QFileDialog.getExistingDirectory(self, tr("msg.pick_out_dir"))
        if folder:
            self.edit_out.setText(folder)

    def _folder_key(self, idx):
        if 0 <= idx < len(self.folders):
            return os.path.normcase(os.path.abspath(self.folders[idx]))
        return None

    def _save_current_edit_state(self):
        self._flush_current_project()

    def on_select_row(self, idx):
        if self._is_exporting() or (self.reblend_worker and self.reblend_worker.isRunning()) or not (0 <= idx < len(self.rows)):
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
            self.inspector.set_split_compare_ui(False)
            self.canvas.set_split_compare(False)
            self.inspector.set_phase_ui_off()
            self.canvas.set_phase_analysis(False)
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
            self._dirty_project_keys.discard(key)
            self._prompted_project_keys.discard(key)
        old_res = self.results.pop(idx, None)
        if old_res is not None:
            save_project(old_res, {})
        rw = self.rows[idx]
        rw.set_state("pending", tr("row.pending"), tr("row.tiles_n", n=rw.tile_count), 0)
        self._launch_stitch_tasks([(idx, self.folders[idx])])

    def on_start(self):
        if self._is_busy():
            return
        if not self.folders:
            QMessageBox.warning(self, tr("msg.queue_empty_title"), tr("msg.queue_empty_body"))
            return

        # Skip single-image items and already-completed samples by default
        multi_indices = [i for i in range(len(self.folders)) if not self.rows[i].is_single]
        if not multi_indices:
            QMessageBox.information(
                self, tr("msg.single_no_stitch_title"),
                tr("msg.single_no_stitch_body")
            )
            return

        pending_tasks = [(i, self.folders[i]) for i in multi_indices if i not in self.results]
        if not pending_tasks:
            ret = QMessageBox.question(
                self, tr("msg.all_done_title"),
                tr("msg.all_done_body"),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if ret != QMessageBox.Yes:
                return
            for i in multi_indices:
                old_r = self.results.pop(i, None)
                if old_r is not None:
                    save_project(old_r, {})
                k = self._folder_key(i)
                if k:
                    self.edit_states.pop(k, None)
                    self._dirty_project_keys.discard(k)
                    self._prompted_project_keys.discard(k)
            if self.selected_idx in multi_indices:
                self.canvas.clear_image()
                self._set_viewport_tools_enabled(False)
            pending_tasks = [(i, self.folders[i]) for i in multi_indices]

        for idx, _ in pending_tasks:
            rw = self.rows[idx]
            rw.set_state("pending", tr("row.pending"), tr("row.tiles_n", n=rw.tile_count), 0)
        self._launch_stitch_tasks(pending_tasks)

    def _launch_stitch_tasks(self, tasks):
        self._set_running(True)
        self.worker = StitchWorker(
            tasks=tasks,
            out_dir=self.edit_out.text().strip(),
            out_format=self.fmt_control.value(),
            crop_black=self.sw_crop.isChecked(),
            save_preview=self.sw_preview.isChecked(),
            flat_field=self.sw_flat_field.isChecked(),
        )
        self.worker.item_started.connect(self.on_item_started)
        self.worker.item_progress.connect(self.on_item_progress)
        self.worker.item_finished.connect(self.on_item_finished)
        self.worker.item_cancelled.connect(self.on_item_cancelled)
        self.worker.item_failed.connect(self.on_item_failed)
        self.worker.all_finished.connect(self.on_all_finished)
        self.worker.start()

    def on_stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.lbl_status.setText(tr("app.stopping"))
            self.btn_stop.setEnabled(False)
        elif self.reblend_worker and self.reblend_worker.isRunning():
            self.reblend_worker.cancel()
            self.lbl_status.setText(tr("app.stopping"))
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
        self.sw_flat_field.setEnabled(not running)
        self.edit_out.setEnabled(not running)
        self.btn_browse_out.setEnabled(not running)
        self.btn_lang.setEnabled(not running)
        self.inspector.combo_eraser_mode.setEnabled(not running)
        self._engine_dot.setStyleSheet(
            f"background-color: {t['ACCENT_AMBER'] if running else t['SEMANTIC_OK']}; border-radius: 3px;"
        )
        self._engine_lbl.setText(tr("app.stitching") if running else tr("app.ready"))
        self.inspector.btn_export.setEnabled((not running) and self.canvas.has_image())
        self.inspector.btn_batch.setEnabled((not running) and bool(self.results))
        can_hist = (not running) and self.canvas.has_image() and not self._is_exporting()
        self.btn_undo.setEnabled(can_hist and self.canvas.can_undo())
        self.btn_redo.setEnabled(can_hist and self.canvas.can_redo())
        self._logo_box.set_busy(running)

    # ==================== WORKER CALLBACKS ====================
    def on_item_started(self, row):
        rw = self.rows[row]
        rw.set_state("running", "0%", tr("row.loading_tiles", n=rw.tile_count), 0)
        self.on_select_row(row)
        self.progress_bar.setValue(0)
        self.lbl_progress_count.setText(f"{len(self.results)} / {len(self.folders)}")

    def on_item_progress(self, row, pct, msg):
        short = msg.split("] ", 1)[1] if "] " in msg else msg
        rw = self.rows[row]
        rw.set_state("running", f"{pct}%", f"{tr('row.tiles_n', n=rw.tile_count)} · {short}", pct)
        self.progress_bar.setValue(pct)
        self.lbl_status.setText(short)

    def on_item_finished(self, row, res):
        self.results[row] = res
        rw = self.rows[row]
        rw.set_state("done", f"{res['mean_err_px']:.2f} px", tr("row.tiles_n", n=rw.tile_count), 100)
        self._update_queue_counter()
        self.lbl_progress_count.setText(f"{len(self.results)} / {len(self.folders)}")
        if self.selected_idx == row:
            self._show_result(res)

    def on_item_cancelled(self, row):
        rw = self.rows[row]
        rw.set_state("pending", tr("row.stopped"), tr("row.tiles_n", n=rw.tile_count), 0)
        self.lbl_status.setText(f"{rw.name}: {tr('row.stopped')}")

    def on_item_failed(self, row, err_msg):
        rw = self.rows[row]
        rw.set_state("error", tr("row.failed"), err_msg[:18], 0)
        self.lbl_status.setText(f"{rw.name}: {err_msg}")

    def on_all_finished(self):
        self._set_running(False)
        self.inspector.btn_export.setEnabled(self.canvas.has_image() and not self._is_busy())
        ok = len(self.results)
        total = len(self.folders)
        self.lbl_status.setText(tr("msg.all_finished", ok=ok, total=total))
        self.lbl_progress_count.setText(f"{ok} / {total}")
        if ok > 0:
            self.btn_open_dir.setEnabled(True)

    def _show_result(self, res):
        prev_p = res.get("preview_path")
        full_p = res.get("full_path")
        show_path = prev_p if (prev_p and os.path.isfile(prev_p)) else (full_p if (full_p and os.path.isfile(full_p)) else None)

        key = self._folder_key(self.selected_idx)
        saved_state = self.edit_states.get(key) if key else None
        if saved_state is None and key and key not in self._prompted_project_keys:
            disk_state = load_project(res)
            self._prompted_project_keys.add(key)
            if disk_state is not None:
                summary = summarize_project(disk_state)
                box = QMessageBox(self)
                box.setWindowTitle(tr("msg.restore_title"))
                box.setText(tr("msg.restore_body", name=res.get("sample", ""), summary=summary))
                btn_restore = box.addButton(tr("msg.restore_yes"), QMessageBox.AcceptRole)
                btn_clean = box.addButton(tr("msg.restore_no"), QMessageBox.RejectRole)
                box.setDefaultButton(btn_restore)
                box.exec_()
                if box.clickedButton() == btn_restore:
                    saved_state = disk_state
                    self.edit_states[key] = saved_state
                    self._dirty_project_keys.add(key)
                else:
                    saved_state = None
                    self._dirty_project_keys.discard(key)

        self.canvas.set_image(
            show_path,
            full_size=(res["canvas_w"], res["canvas_h"]),
            tile_boxes=res.get("tile_boxes", []),
            saved_state=saved_state,
            full_path=full_p,
        )
        if saved_state:
            self.inspector.set_adjustments_ui(
                saved_state.get("brightness", 0),
                saved_state.get("contrast", 1.0),
                saved_state.get("sharpness", 0.0),
                saved_state.get("auto_wb", False),
                saved_state.get("clahe", 0.0),
            )
            self.inspector.update_angle(saved_state.get("rotation_deg", 0.0))
            self.inspector.update_crop(saved_state.get("crop_rect", None))
            self.inspector.set_show_measurements_ui(saved_state.get("show_measurements", True))
            self.inspector.set_show_annotations_ui(saved_state.get("show_annotations", True))
            if isinstance(saved_state.get("scale_bar"), dict):
                self.inspector.apply_scale_bar_state(saved_state["scale_bar"])
        else:
            self.inspector.reset_adjustments(emit=False)
            self.inspector.update_angle(0.0)
            self.inspector.update_crop(None)
            self.inspector.set_show_measurements_ui(True)
            self.inspector.set_show_annotations_ui(True)
        self.inspector.set_split_compare_ui(False)
        self.canvas.set_split_compare(False)
        self.inspector.set_phase_ui_off()
        self.canvas.set_phase_analysis(False)
        self.canvas.set_show_level_guide(False)
        self.canvas.set_scale_bar(*self.inspector.scale_bar_values(), preserve_custom_pos=True)
        self.canvas.set_measurement_kind(self.inspector.measurement_kind())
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
        self._m_edges[1].setText(tr("ft.edges_val", n=edges) if edges else "—")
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
        self._flush_current_project()
        res = self.results[self.selected_idx]
        src_path = res["full_path"]
        if not os.path.isfile(src_path):
            QMessageBox.warning(self, tr("msg.src_missing_title"), tr("msg.src_missing_body", path=src_path))
            return

        ext = self.fmt_control.value()
        default_dir = os.path.dirname(src_path)
        default_name = os.path.join(default_dir, f"{res['sample']}_edited.{ext}")
        ver = 2
        while os.path.exists(default_name):
            default_name = os.path.join(default_dir, f"{res['sample']}_edited_v{ver}.{ext}")
            ver += 1
        filter_map = {
            "jpg": "JPG (*.jpg)",
            "png": "PNG (*.png)",
            "tif": "TIFF (*.tif)",
        }
        all_filters = ";;".join(filter_map.values())
        init_filter = filter_map.get(ext, filter_map["jpg"])
        dst_path, selected_filter = QFileDialog.getSaveFileName(
            self, tr("msg.export_save_title"), default_name, all_filters, init_filter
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

        b, c, s, auto_wb, clahe = self.inspector.adjustment_values()
        show_sb, um_px, bar_um, bar_pos, bar_style, bar_color = self.inspector.scale_bar_values()
        kwargs = {
            "src_path": src_path,
            "dst_path": dst_path,
            "brightness": b,
            "contrast": c,
            "sharpness": s,
            "auto_wb": auto_wb,
            "wb_gains": self.canvas.wb_gains(),
            "clahe_strength": clahe,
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
        self.inspector.btn_batch.setEnabled(False)
        self.inspector.btn_export.setText(tr("ins.exporting"))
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
        self.btn_lang.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(2)
        self.lbl_status.setText(tr("msg.export_baking"))
        t = theme.current
        self._engine_dot.setStyleSheet(f"background-color: {t['ACCENT_AMBER']}; border-radius: 3px;")
        self._engine_lbl.setText(tr("app.exporting"))
        self._logo_box.set_busy(True)

        self.export_worker = ExportWorker(kwargs)
        self.export_worker.progress.connect(self._on_export_progress)
        self.export_worker.finished_ok.connect(self._on_export_done)
        self.export_worker.cancelled.connect(self._on_export_cancelled)
        self.export_worker.failed.connect(self._on_export_failed)
        self.export_worker.start()

    def _on_export_progress(self, pct, msg):
        if self._is_closing:
            return
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(int(pct))
        if msg:
            self.lbl_status.setText(msg)

    def _restore_after_export(self):
        busy = self._is_stitching() or self._ai_busy
        t = theme.current
        self._engine_dot.setStyleSheet(
            f"background-color: {t['ACCENT_AMBER'] if busy else t['SEMANTIC_OK']}; border-radius: 3px;"
        )
        if self._is_stitching():
            self._engine_lbl.setText(tr("app.stitching"))
        elif self._ai_busy:
            self._engine_lbl.setText(tr("app.ai_busy"))
        else:
            self._engine_lbl.setText(tr("app.ready"))
        self._logo_box.set_busy(busy)
        self.inspector.btn_export.setText(tr("ins.export_hd"))
        self.inspector.btn_export.setEnabled(self.canvas.has_image() and not self._is_stitching())
        self.inspector.btn_batch.setEnabled(bool(self.results) and not self._is_stitching())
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
        self.btn_lang.setEnabled(not self._is_stitching())
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

    def _on_export_done(self, dst_path, w, h):
        self._restore_after_export()
        self.lbl_status.setText(tr("msg.export_done_status", name=os.path.basename(dst_path), w=w, h=h))
        if self._is_closing:
            return
        ret = QMessageBox.question(
            self, tr("msg.export_done_title"),
            tr("msg.export_done_body", path=dst_path, w=w, h=h),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
        )
        if ret == QMessageBox.Yes and os.path.isfile(dst_path):
            self._safe_startfile(dst_path)

    def _on_export_cancelled(self):
        self._restore_after_export()
        self.lbl_status.setText(tr("row.cancelled"))

    def _on_export_failed(self, err):
        self._restore_after_export()
        self.lbl_status.setText(tr("msg.export_failed"))
        if self._is_closing:
            return
        QMessageBox.critical(self, tr("msg.export_failed"), err)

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
