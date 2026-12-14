"""
Batch Apply / Batch High-Res Export Dialog & Keyboard Shortcuts Reference Dialog.
Strict minimal-copy UI synced with the Triple-Theme System.
"""
import os
import traceback
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QCheckBox,
    QLineEdit, QComboBox, QProgressBar, QFileDialog, QMessageBox, QFrame, QGridLayout
)

import theme
from i18n import tr
from stitch_core import export_processed_fullres


class BatchExportWorker(QThread):
    item_progress = pyqtSignal(int, int, str)  # done_idx, total, sample_name
    finished_all = pyqtSignal(int, int, list, bool)  # ok_count, total, errors, was_cancelled

    def __init__(self, jobs, out_dir, out_format, auto_crop=False, parent=None):
        """jobs: list of (sample_name, full_path, merged_state_dict)."""
        super().__init__(parent)
        self.jobs = list(jobs)
        self.out_dir = str(out_dir or "").strip()
        self.out_format = str(out_format or "jpg").lower().lstrip(".")
        self.auto_crop = bool(auto_crop)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        total = len(self.jobs)
        ok_cnt = 0
        errors = []
        ext = self.out_format if self.out_format in ("jpg", "png", "tif") else "jpg"
        used_paths = set()

        for idx, (sample_name, src_path, st) in enumerate(self.jobs):
            if self._cancelled:
                break
            self.item_progress.emit(idx, total, sample_name)
            try:
                if not src_path or not os.path.isfile(src_path):
                    raise FileNotFoundError(tr("err.src_missing", path=src_path))
                dst_dir = self.out_dir if self.out_dir else os.path.dirname(os.path.abspath(src_path))
                os.makedirs(dst_dir, exist_ok=True)
                base_stem = f"{sample_name}_edited"
                dst_path = os.path.join(dst_dir, f"{base_stem}.{ext}")
                norm_dst = os.path.normcase(os.path.abspath(dst_path))
                dup_i = 2
                while norm_dst in used_paths:
                    dst_path = os.path.join(dst_dir, f"{base_stem}_{dup_i}.{ext}")
                    norm_dst = os.path.normcase(os.path.abspath(dst_path))
                    dup_i += 1
                used_paths.add(norm_dst)

                rot = float(st.get("rotation_deg", 0.0))
                crop_rect = st.get("crop_rect")
                sb = st.get("scale_bar") if isinstance(st.get("scale_bar"), dict) else {}
                auto_wb = bool(st.get("auto_wb", False))

                export_processed_fullres(
                    src_path=src_path,
                    dst_path=dst_path,
                    brightness=int(st.get("brightness", 0)),
                    contrast=float(st.get("contrast", 1.0)),
                    sharpness=float(st.get("sharpness", 0.0)),
                    auto_wb=auto_wb,
                    wb_gains=None,
                    clahe_strength=float(st.get("clahe", 0.0)),
                    rotation_deg=rot,
                    crop_rect=crop_rect,
                    auto_crop=(crop_rect is None and self.auto_crop),
                    measurements=st.get("measurements", []) if st.get("show_measurements", True) else [],
                    show_scale_bar=bool(sb.get("show", False)),
                    um_per_px=float(sb.get("um_per_px", 0.0)),
                    scale_bar_um=int(sb.get("bar_um", 0)),
                    scale_bar_pos=str(sb.get("pos", "br")),
                    scale_bar_style=str(sb.get("style", "card")),
                    scale_bar_color=sb.get("color"),
                    scale_bar_custom_pos=st.get("scale_bar_custom_pos"),
                    eraser_strokes=st.get("eraser_strokes", []),
                    annotations=st.get("annotations", []) if st.get("show_annotations", True) else [],
                    jpg_quality=95,
                    cancel_check=lambda: self._cancelled,
                )
                ok_cnt += 1
            except InterruptedError:
                break
            except Exception as e:
                traceback.print_exc()
                errors.append(f"{sample_name}: {e}")
        self.item_progress.emit(ok_cnt if self._cancelled else total, total, "")
        self.finished_all.emit(ok_cnt, total, errors, self._cancelled)


class BatchExportDialog(QDialog):
    """Minimal-copy dialog for batch applying current parameters and batch exporting specimens."""
    apply_only_requested = pyqtSignal(dict)  # options dict

    def __init__(self, ready_count, default_out_dir="", default_fmt="jpg", build_jobs_cb=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("batch.title"))
        self.setMinimumWidth(420)
        self.setModal(True)
        self._build_jobs_cb = build_jobs_cb
        self._worker = None
        self._last_out_dir = default_out_dir

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        hdr = QHBoxLayout()
        lbl_t = QLabel(tr("batch.header"), self)
        lbl_t.setObjectName("BrandTitle")
        lbl_cnt = QLabel(tr("batch.ready_n", n=ready_count), self)
        lbl_cnt.setObjectName("MonoMeta")
        hdr.addWidget(lbl_t)
        hdr.addStretch()
        hdr.addWidget(lbl_cnt)
        lay.addLayout(hdr)

        self.chk_scale = QCheckBox(tr("batch.apply_scale"), self)
        self.chk_scale.setChecked(True)
        self.chk_tone = QCheckBox(tr("batch.apply_tone"), self)
        self.chk_tone.setChecked(True)
        self.chk_crop = QCheckBox(tr("batch.auto_crop"), self)
        self.chk_crop.setChecked(False)
        lay.addWidget(self.chk_scale)
        lay.addWidget(self.chk_tone)
        lay.addWidget(self.chk_crop)

        dir_row = QHBoxLayout()
        dir_row.setSpacing(6)
        self.edit_dir = QLineEdit(default_out_dir or "", self)
        self.edit_dir.setPlaceholderText(tr("batch.dir_placeholder"))
        self.btn_browse = QPushButton(tr("batch.dir_btn"), self)
        self.btn_browse.setObjectName("SecondaryBtn")
        self.btn_browse.setFixedHeight(30)
        self.btn_browse.setCursor(Qt.PointingHandCursor)
        self.btn_browse.clicked.connect(self._on_browse)
        dir_row.addWidget(self.edit_dir, 1)
        dir_row.addWidget(self.btn_browse)
        lay.addLayout(dir_row)

        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(8)
        lbl_fmt = QLabel(tr("batch.format"), self)
        self.combo_fmt = QComboBox(self)
        for txt, val in [("JPG 95%", "jpg"), ("PNG", "png"), ("TIFF", "tif")]:
            self.combo_fmt.addItem(txt, val)
        idx = self.combo_fmt.findData(default_fmt)
        if idx >= 0:
            self.combo_fmt.setCurrentIndex(idx)
        fmt_row.addWidget(lbl_fmt)
        fmt_row.addWidget(self.combo_fmt, 1)
        lay.addLayout(fmt_row)

        self._progress = QProgressBar(self)
        self._progress.setObjectName("SlimProgress")
        self._progress.setRange(0, max(1, ready_count))
        self._progress.setValue(0)
        self._progress.setTextVisible(False)
        self._progress.setVisible(False)
        lay.addWidget(self._progress)

        self._lbl_status = QLabel("", self)
        self._lbl_status.setObjectName("MonoMeta")
        self._lbl_status.setVisible(False)
        lay.addWidget(self._lbl_status)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_apply = QPushButton(tr("batch.apply_only"), self)
        self.btn_apply.setObjectName("SecondaryBtn")
        self.btn_apply.setCursor(Qt.PointingHandCursor)
        self.btn_apply.setToolTip(tr("batch.apply_only_tip"))
        self.btn_apply.clicked.connect(self._on_apply_only)

        self.btn_cancel = QPushButton(tr("batch.close"), self)
        self.btn_cancel.setObjectName("SecondaryBtn")
        self.btn_cancel.setCursor(Qt.PointingHandCursor)
        self.btn_cancel.clicked.connect(self._on_cancel_or_close)

        self.btn_export = QPushButton(tr("batch.start"), self)
        self.btn_export.setObjectName("PrimaryBtn")
        self.btn_export.setCursor(Qt.PointingHandCursor)
        self.btn_export.clicked.connect(self._on_start_export)

        btn_row.addWidget(self.btn_apply)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_export)
        lay.addLayout(btn_row)

        self.apply_theme()

    def apply_theme(self):
        t = theme.current
        self.setStyleSheet(theme.build_stylesheet(t))
        theme.enable_windows_titlebar_theme(self.winId(), dark=t["is_dark"])

    def options(self):
        return {
            "apply_scale": self.chk_scale.isChecked(),
            "apply_tone": self.chk_tone.isChecked(),
            "auto_crop": self.chk_crop.isChecked(),
            "out_dir": self.edit_dir.text().strip(),
            "out_format": str(self.combo_fmt.currentData() or "jpg"),
        }

    def _on_browse(self):
        d = QFileDialog.getExistingDirectory(self, tr("batch.dir_pick"), self.edit_dir.text().strip())
        if d:
            self.edit_dir.setText(d)

    def _on_apply_only(self):
        self.apply_only_requested.emit(self.options())
        self.accept()

    def _on_start_export(self):
        if self._build_jobs_cb is None:
            return
        opts = self.options()
        jobs = self._build_jobs_cb(opts)
        if not jobs:
            QMessageBox.information(self, tr("batch.none_title"), tr("batch.none_msg"))
            return
        self._last_out_dir = opts["out_dir"] or os.path.dirname(os.path.abspath(jobs[0][1]))
        self._set_running(True)
        self._progress.setRange(0, len(jobs))
        self._progress.setValue(0)
        self._progress.setVisible(True)
        self._lbl_status.setVisible(True)
        self._lbl_status.setText(tr("batch.prep", total=len(jobs)))

        self._worker = BatchExportWorker(
            jobs=jobs,
            out_dir=opts["out_dir"],
            out_format=opts["out_format"],
            auto_crop=opts["auto_crop"],
            parent=self,
        )
        self._worker.item_progress.connect(self._on_progress)
        self._worker.finished_all.connect(self._on_finished)
        self._worker.start()

    def _set_running(self, running):
        for w in (self.chk_scale, self.chk_tone, self.chk_crop, self.edit_dir, self.btn_browse, self.combo_fmt, self.btn_apply, self.btn_export):
            w.setEnabled(not running)
        self.btn_cancel.setText(tr("sb.stop") if running else tr("batch.close"))
        self.btn_cancel.setEnabled(True)

    def _on_progress(self, done_i, total, sample_name):
        self._progress.setValue(done_i)
        if sample_name:
            self._lbl_status.setText(tr("batch.exporting_item", cur=done_i + 1, total=total, name=sample_name))
        else:
            self._lbl_status.setText(tr("batch.done_cnt", done=done_i, total=total))

    def _on_finished(self, ok_cnt, total, errors, was_cancelled=False):
        self._set_running(False)
        if was_cancelled:
            self._lbl_status.setText(tr("batch.stopped_cnt", ok=ok_cnt, total=total))
            return
        msg = tr("batch.done_msg", ok=ok_cnt, total=total)
        if errors:
            msg += tr("batch.failed_hdr") + "\n".join(errors[:6])
        ret = QMessageBox.question(
            self, tr("batch.done_title"), msg + tr("batch.open_dir_q"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes if ok_cnt > 0 else QMessageBox.No
        )
        if ret == QMessageBox.Yes and self._last_out_dir and os.path.isdir(self._last_out_dir):
            try:
                os.startfile(self._last_out_dir)
            except OSError:
                pass
        if not errors:
            self.accept()

    def _on_cancel_or_close(self):
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._lbl_status.setText(tr("app.stopping_dots"))
            self.btn_cancel.setEnabled(False)
            return
        self.reject()

    def reject(self):
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._lbl_status.setText(tr("app.stopping_dots"))
            self.btn_cancel.setEnabled(False)
            if not self._worker.wait(5000):
                return
        super().reject()

    def closeEvent(self, event):
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._lbl_status.setText(tr("app.stopping_dots"))
            self.btn_cancel.setEnabled(False)
            if not self._worker.wait(5000):
                event.ignore()
                return
        super().closeEvent(event)


class ShortcutsDialog(QDialog):
    """Clean, minimal keyboard shortcut reference sheet (F1)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("sc.title"))
        self.setMinimumWidth(420)
        self.setModal(True)

        shortcuts = [
            (tr("sc.wheel"), tr("sc.wheel_d")),
            (tr("sc.pan"), tr("sc.pan_d")),
            (tr("sc.fit"), tr("sc.fit_d")),
            ("Ctrl + Z", tr("sc.undo_d")),
            ("Ctrl + Y / Ctrl+Shift+Z", tr("sc.redo_d")),
            ("Shift", tr("sc.shift_d")),
            (tr("sc.poly"), tr("sc.poly_d")),
            ("[ / ]", tr("sc.brush_d")),
            (tr("sc.nudge"), tr("sc.nudge_d")),
            ("Esc", tr("sc.esc_d")),
            ("F1", tr("sc.f1_d")),
        ]

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        lbl_h = QLabel(tr("sc.header"), self)
        lbl_h.setObjectName("BrandTitle")
        lay.addWidget(lbl_h)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        t = theme.current
        for row, (key_txt, desc_txt) in enumerate(shortcuts):
            k_lbl = QLabel(key_txt, self)
            k_lbl.setStyleSheet(
                f"font-family: {theme.FONT_MONO}; font-size: 11px; font-weight: 600; "
                f"color: {t['ACCENT_AMBER']}; background-color: {t['BG_SURFACE']}; "
                f"border: 1px solid {t['BORDER_HAIRLINE']}; border-radius: 4px; padding: 3px 7px;"
            )
            d_lbl = QLabel(desc_txt, self)
            d_lbl.setStyleSheet(f"color: {t['TEXT_PRIMARY']}; font-size: 12px;")
            grid.addWidget(k_lbl, row, 0, Qt.AlignLeft)
            grid.addWidget(d_lbl, row, 1, Qt.AlignLeft)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_ok = QPushButton(tr("batch.close"), self)
        btn_ok.setObjectName("SecondaryBtn")
        btn_ok.setCursor(Qt.PointingHandCursor)
        btn_ok.clicked.connect(self.accept)
        btn_row.addWidget(btn_ok)
        lay.addLayout(btn_row)

        self.setStyleSheet(theme.build_stylesheet(t))
        theme.enable_windows_titlebar_theme(self.winId(), dark=t["is_dark"])
