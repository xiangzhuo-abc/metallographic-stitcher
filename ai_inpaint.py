"""
Local AI Inpainting backend (ONNX Runtime CPU/GPU + optional PyTorch CUDA TorchScript).
Models are stored outside the repository in %APPDATA%\\金相显微拼图工作台\\models\\
so packaged releases stay lightweight while natively supporting AI inpainting.
"""
import os
import sys
import time
import uuid
import hashlib
import threading
import importlib
import importlib.util
import urllib.parse
import urllib.request
import urllib.error

import numpy as np
import cv2

_APPDATA_ROOT = os.environ.get("APPDATA") or os.path.expanduser("~")
MODEL_DIR = os.path.join(_APPDATA_ROOT, "金相显微拼图工作台", "models")
LAMA_MODEL_PATH = os.path.join(MODEL_DIR, "big-lama.pt")
LAMA_ONNX_PATH = os.path.join(MODEL_DIR, "lama_fp32.onnx")

LAMA_ONNX_URLS = [
    "https://hf-mirror.com/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
    "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
]
LAMA_ONNX_SIZE = 208044816
LAMA_ONNX_SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"

_LOCK = threading.Lock()
_BACKEND = None          # "torch" | "onnx"
_MODEL = None
_DEVICE = None
_OUTPUT_SCALE = None
_ONNX_INPUTS = ("image", "mask")
_WARMUP_RUNNING = False


def _get_user_agent():
    ver = "1.3.1"
    up_mod = sys.modules.get("updater")
    if up_mod is not None:
        try:
            ver = str(getattr(up_mod, "APP_VERSION", "") or ver)
        except Exception:
            pass
    return f"MetallographicStitcher/{ver}"


def _has_spec(mod_name):
    try:
        return importlib.util.find_spec(mod_name) is not None
    except Exception:
        return False


def has_onnx_runtime():
    """Zero-cold-start check whether onnxruntime is installed/bundled."""
    return _has_spec("onnxruntime")


def has_ai_runtime():
    """Zero-cold-start check whether onnxruntime or torch is installed."""
    return has_onnx_runtime() or _has_spec("torch")


def is_lama_model_ready():
    """Zero-cold-start check whether at least one usable (runtime + non-empty model file) pair exists."""
    try:
        if os.path.isfile(LAMA_ONNX_PATH) and os.path.getsize(LAMA_ONNX_PATH) > 0 and has_onnx_runtime():
            return True
    except OSError:
        pass
    try:
        if os.path.isfile(LAMA_MODEL_PATH) and os.path.getsize(LAMA_MODEL_PATH) > 0 and _has_spec("torch"):
            return True
    except OSError:
        pass
    return False


def is_lama_available():
    """Zero-cost check without importing torch or onnxruntime at startup."""
    return is_lama_model_ready()


def can_use_ai_eraser():
    """True when AI eraser can run now or download the ONNX model."""
    return is_lama_model_ready() or has_onnx_runtime()


def needs_model_download():
    """True when ONNX Runtime is available for in-app download but no usable model is ready."""
    return has_onnx_runtime() and not is_lama_model_ready()


def _reset_cached_model():
    global _BACKEND, _MODEL, _DEVICE, _OUTPUT_SCALE, _ONNX_INPUTS
    with _LOCK:
        _MODEL = None
        _BACKEND = None
        _DEVICE = None
        _OUTPUT_SCALE = None
        _ONNX_INPUTS = ("image", "mask")


def _load_torch_model(torch_mod, target_dev):
    m = torch_mod.jit.load(LAMA_MODEL_PATH, map_location=target_dev)
    m.eval()
    with torch_mod.inference_mode():
        probe_img = torch_mod.full((1, 3, 64, 64), 0.5, dtype=torch_mod.float32, device=target_dev)
        probe_msk = torch_mod.zeros((1, 1, 64, 64), dtype=torch_mod.float32, device=target_dev)
        probe_out = m(probe_img, probe_msk)
        sc = 255.0 if float(probe_out.mean().item()) <= 2.0 else 1.0
    return m, target_dev, sc


def _load_onnx_session():
    ort = importlib.import_module("onnxruntime")
    sess = ort.InferenceSession(LAMA_ONNX_PATH, providers=["CPUExecutionProvider"])

    ins = sess.get_inputs()
    in_names = (ins[0].name, ins[1].name) if len(ins) >= 2 else ("image", "mask")
    # Standard verified Carve/LaMa-ONNX model outputs [0, 255]; skip ~1.2s dummy probe when size matches
    try:
        is_std = os.path.getsize(LAMA_ONNX_PATH) == LAMA_ONNX_SIZE
    except OSError:
        is_std = False
    if is_std:
        sc = 1.0
    else:
        probe_img = np.full((1, 3, 512, 512), 0.5, dtype=np.float32)
        probe_msk = np.zeros((1, 1, 512, 512), dtype=np.float32)
        probe_out = sess.run(None, {in_names[0]: probe_img, in_names[1]: probe_msk})[0]
        sc = 255.0 if float(np.mean(probe_out)) <= 2.0 else 1.0
    return sess, "onnx", sc, in_names


def _ensure_model_locked():
    """Caller MUST hold _LOCK. Loads and caches CUDA TorchScript -> ONNX Runtime -> CPU TorchScript."""
    global _BACKEND, _MODEL, _DEVICE, _OUTPUT_SCALE, _ONNX_INPUTS
    if _MODEL is not None:
        return _BACKEND, _MODEL, _DEVICE, _OUTPUT_SCALE, _ONNX_INPUTS

    has_pt = False
    has_onnx = False
    try:
        has_pt = os.path.isfile(LAMA_MODEL_PATH) and os.path.getsize(LAMA_MODEL_PATH) > 0 and _has_spec("torch")
    except OSError:
        pass
    try:
        has_onnx = os.path.isfile(LAMA_ONNX_PATH) and os.path.getsize(LAMA_ONNX_PATH) > 0 and has_onnx_runtime()
    except OSError:
        pass

    if has_pt:
        torch_mod = None
        try:
            torch_mod = importlib.import_module("torch")
            if torch_mod.cuda.is_available():
                model, dev, scale = _load_torch_model(torch_mod, torch_mod.device("cuda"))
                _BACKEND = "torch"
                _DEVICE = dev
                _OUTPUT_SCALE = scale
                _MODEL = model
                return _BACKEND, _MODEL, _DEVICE, _OUTPUT_SCALE, _ONNX_INPUTS
        except Exception:
            if torch_mod is not None:
                try:
                    torch_mod.cuda.empty_cache()
                except Exception:
                    pass

    if has_onnx:
        try:
            sess, dev, scale, in_names = _load_onnx_session()
            _BACKEND = "onnx"
            _DEVICE = dev
            _OUTPUT_SCALE = scale
            _ONNX_INPUTS = in_names
            _MODEL = sess
            return _BACKEND, _MODEL, _DEVICE, _OUTPUT_SCALE, _ONNX_INPUTS
        except Exception:
            if not has_pt:
                raise

    if has_pt:
        torch_mod = importlib.import_module("torch")
        model, dev, scale = _load_torch_model(torch_mod, torch_mod.device("cpu"))
        _BACKEND = "torch"
        _DEVICE = dev
        _OUTPUT_SCALE = scale
        _MODEL = model
        return _BACKEND, _MODEL, _DEVICE, _OUTPUT_SCALE, _ONNX_INPUTS

    raise RuntimeError("AI 修补模型尚未下载")


def _get_model():
    """Thread-safe lazy loader preferring CUDA TorchScript -> ONNX Runtime -> CPU TorchScript."""
    with _LOCK:
        return _ensure_model_locked()


def warmup_model_async():
    """Warm up the AI model in a background daemon thread so first stroke avoids cold session load."""
    global _WARMUP_RUNNING
    if not is_lama_model_ready():
        return
    with _LOCK:
        if _MODEL is not None or _WARMUP_RUNNING:
            return
        _WARMUP_RUNNING = True

    def _bg():
        global _WARMUP_RUNNING
        try:
            _get_model()
        except Exception:
            pass
        finally:
            with _LOCK:
                _WARMUP_RUNNING = False

    threading.Thread(target=_bg, daemon=True).start()


def lama_inpaint_roi(roi_bgr, mask_u8):
    """
    Thread-safe local LaMa inpainting at fixed 512x512 tensor shape.
    Supports both ONNX Runtime and PyTorch backends, grayscale/BGRA inputs,
    CUDA OOM fallback to CPU, and preserves unmasked pixels 100% untouched.
    """
    global _MODEL, _DEVICE

    orig_ndim = roi_bgr.ndim
    orig_alpha = None
    if orig_ndim == 2:
        bgr = cv2.cvtColor(roi_bgr, cv2.COLOR_GRAY2BGR)
    elif roi_bgr.shape[2] == 4:
        orig_alpha = roi_bgr[:, :, 3]
        bgr = roi_bgr[:, :, :3]
    else:
        bgr = roi_bgr

    rh, rw = bgr.shape[:2]
    max_side = max(rh, rw)

    work_bgr = bgr
    work_mask = mask_u8
    scaled = False
    if max_side > 512:
        s = 512.0 / max_side
        sw = min(512, max(16, int(round(rw * s))))
        sh = min(512, max(16, int(round(rh * s))))
        work_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        work_mask = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
        scaled = True

    wh, ww = work_bgr.shape[:2]
    pad_b = 512 - wh
    pad_r = 512 - ww
    if pad_b > 0 or pad_r > 0:
        # Use BORDER_REPLICATE (never reflect masked dirt/scale bars into unmasked reference border)
        work_bgr_p = cv2.copyMakeBorder(work_bgr, 0, pad_b, 0, pad_r, cv2.BORDER_REPLICATE)
        work_mask_p = cv2.copyMakeBorder(work_mask, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0)
    else:
        work_bgr_p = work_bgr
        work_mask_p = work_mask

    rgb = cv2.cvtColor(work_bgr_p, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb_chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    m_bin = np.ascontiguousarray((work_mask_p > 0).astype(np.float32))

    with _LOCK:
        backend, model, dev, out_scale, in_names = _ensure_model_locked()
        if backend == "onnx":
            img_in = np.expand_dims(rgb_chw, axis=0)
            msk_in = np.expand_dims(np.expand_dims(m_bin, axis=0), axis=0)
            out_chw = model.run(None, {in_names[0]: img_in, in_names[1]: msk_in})[0][0]
        else:
            torch_mod = importlib.import_module("torch")

            def _run_on(target_model, target_dev):
                img_t = torch_mod.from_numpy(rgb_chw).unsqueeze(0).to(target_dev)
                msk_t = torch_mod.from_numpy(m_bin).unsqueeze(0).unsqueeze(0).to(target_dev)
                with torch_mod.inference_mode():
                    return target_model(img_t, msk_t)[0].detach().cpu().numpy()

            try:
                out_chw = _run_on(model, dev)
            except RuntimeError:
                if getattr(dev, "type", "") == "cuda":
                    torch_mod.cuda.empty_cache()
                    cpu_dev = torch_mod.device("cpu")
                    model = model.to(cpu_dev)
                    _MODEL = model
                    _DEVICE = cpu_dev
                    out_chw = _run_on(model, cpu_dev)
                else:
                    raise

    out_np = np.clip(out_chw.transpose(1, 2, 0) * out_scale, 0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out_np[:wh, :ww], cv2.COLOR_RGB2BGR)

    if scaled:
        out_bgr = cv2.resize(out_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)

    # Strictly replace ONLY masked pixels (0% dirt bleed inside, 0% pixel modification outside)
    hard = (mask_u8 > 0)[:, :, None]
    res_bgr = np.where(hard, out_bgr, bgr)

    if orig_ndim == 2:
        return cv2.cvtColor(res_bgr, cv2.COLOR_BGR2GRAY)
    if orig_alpha is not None:
        return np.dstack([res_bgr, orig_alpha])
    return res_bgr


# ==================== IN-APP MODEL DOWNLOADER (LAZY QT IMPORTS) ====================

def _is_safe_model_url(url):
    try:
        parsed = urllib.parse.urlparse(str(url or "").strip())
    except Exception:
        return False
    scheme = parsed.scheme.lower()
    if scheme == "https" and bool(parsed.netloc):
        return True
    if scheme == "http" and (parsed.hostname or "").lower() in ("127.0.0.1", "localhost"):
        return True
    return False


class _SafeModelRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _is_safe_model_url(newurl):
            raise urllib.error.URLError("重定向目标协议不受支持")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_SAFE_MODEL_OPENER = urllib.request.build_opener(_SafeModelRedirectHandler)


def create_model_download_worker(urls=None, dest_path=LAMA_ONNX_PATH, expected_sha256=LAMA_ONNX_SHA256, timeout=25, parent=None):
    """Create a daemon-thread ModelDownloadWorker lazily so ai_inpaint stays Qt-free until needed."""
    from PyQt5.QtCore import QObject, pyqtSignal

    class _ModelDownloadWorker(QObject):
        progress = pyqtSignal(int, int)
        finished_ok = pyqtSignal(str)
        failed = pyqtSignal(str)

        def __init__(self, url_list, target_path, sha256_hex, req_timeout, q_parent=None):
            super().__init__(q_parent)
            self.urls = list(url_list)
            self.dest_path = str(target_path)
            self.expected_sha256 = str(sha256_hex or "").strip().lower()
            self.timeout = int(req_timeout)
            self._thread = None
            self._cancelled = False

        def isRunning(self):
            return bool(self._thread is not None and self._thread.is_alive())

        def cancel(self):
            self._cancelled = True

        def start(self):
            if self.isRunning():
                return
            self._cancelled = False
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

        def _safe_emit(self, sig, *args):
            if self._cancelled:
                return
            try:
                sig.emit(*args)
            except RuntimeError:
                pass

        def _run(self):
            dest_abs = os.path.abspath(self.dest_path)
            part_path = f"{dest_abs}.{uuid.uuid4().hex[:8]}.part"
            last_err = None
            try:
                os.makedirs(os.path.dirname(dest_abs), exist_ok=True)
                for url in self.urls:
                    if self._cancelled:
                        raise InterruptedError("已取消下载")
                    try:
                        if not _is_safe_model_url(url):
                            raise ValueError("不支持的下载地址协议")
                        req = urllib.request.Request(url, headers={"User-Agent": _get_user_agent()})
                        hasher = hashlib.sha256()
                        downloaded = 0
                        with _SAFE_MODEL_OPENER.open(req, timeout=self.timeout) as resp:
                            if not _is_safe_model_url(resp.geturl()):
                                raise ValueError("重定向目标协议不受支持")
                            total = int(resp.headers.get("Content-Length") or 0)
                            last_emit = 0.0
                            with open(part_path, "wb") as f:
                                while True:
                                    if self._cancelled:
                                        raise InterruptedError("已取消下载")
                                    chunk = resp.read(65536)
                                    if not chunk:
                                        break
                                    f.write(chunk)
                                    hasher.update(chunk)
                                    downloaded += len(chunk)
                                    now = time.monotonic()
                                    if (now - last_emit >= 0.05) or (total > 0 and downloaded >= total):
                                        last_emit = now
                                        self._safe_emit(self.progress, downloaded, total)
                            if downloaded > 0 and not self._cancelled:
                                self._safe_emit(self.progress, downloaded, total)

                        if self._cancelled:
                            raise InterruptedError("已取消下载")
                        if total > 0 and downloaded != total:
                            raise RuntimeError(f"模型下载不完整 ({downloaded}/{total} 字节)")
                        if self.expected_sha256:
                            actual = hasher.hexdigest().lower()
                            if actual != self.expected_sha256:
                                raise RuntimeError("模型 SHA-256 校验失败")

                        os.replace(part_path, dest_abs)
                        _reset_cached_model()
                        self._safe_emit(self.finished_ok, dest_abs)
                        return
                    except InterruptedError:
                        raise
                    except Exception as e:
                        last_err = e
                        try:
                            if os.path.isfile(part_path):
                                os.remove(part_path)
                        except Exception:
                            pass
                raise RuntimeError(str(last_err or "模型下载失败"))
            except Exception as e:
                try:
                    if os.path.isfile(part_path):
                        os.remove(part_path)
                except Exception:
                    pass
                self._safe_emit(self.failed, str(e))

    return _ModelDownloadWorker(urls or LAMA_ONNX_URLS, dest_path, expected_sha256, timeout, q_parent=parent)


def open_model_download_dialog(parent=None, urls=None, dest_path=LAMA_ONNX_PATH, expected_sha256=LAMA_ONNX_SHA256):
    """Show minimal-copy modal dialog to download the offline LaMa ONNX model. Returns True if ready."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QProgressBar, QMessageBox
    import theme

    class _ModelDownloadDialog(QDialog):
        def __init__(self, q_parent=None):
            super().__init__(q_parent)
            self._worker = None
            self._closing = False
            self._succeeded = False

            self.setWindowTitle("下载 AI 修补模型")
            self.setMinimumWidth(400)
            self.setModal(True)

            lay = QVBoxLayout(self)
            lay.setContentsMargins(18, 16, 18, 16)
            lay.setSpacing(12)

            hdr = QHBoxLayout()
            hdr.setSpacing(8)
            lbl_title = QLabel("LaMa 离线修补模型", self)
            lbl_title.setObjectName("BrandTitle")
            lbl_sz = QLabel(f"{LAMA_ONNX_SIZE / (1024 * 1024):.1f} MB", self)
            lbl_sz.setObjectName("MonoMeta")
            hdr.addWidget(lbl_title)
            hdr.addStretch()
            hdr.addWidget(lbl_sz)
            lay.addLayout(hdr)

            self._progress = QProgressBar(self)
            self._progress.setObjectName("SlimProgress")
            self._progress.setRange(0, 100)
            self._progress.setValue(0)
            self._progress.setTextVisible(False)
            self._progress.setVisible(False)
            lay.addWidget(self._progress)

            self._lbl_prog = QLabel("", self)
            self._lbl_prog.setObjectName("MonoMeta")
            self._lbl_prog.setWordWrap(True)
            self._lbl_prog.setVisible(False)
            lay.addWidget(self._lbl_prog)

            btn_row = QHBoxLayout()
            btn_row.setSpacing(8)
            self.btn_cancel = QPushButton("取消", self)
            self.btn_cancel.setObjectName("SecondaryBtn")
            self.btn_cancel.setCursor(Qt.PointingHandCursor)
            self.btn_cancel.setAutoDefault(False)
            self.btn_cancel.setDefault(False)
            self.btn_cancel.clicked.connect(self.reject)

            self.btn_start = QPushButton("开始下载", self)
            self.btn_start.setObjectName("PrimaryBtn")
            self.btn_start.setCursor(Qt.PointingHandCursor)
            self.btn_start.setAutoDefault(True)
            self.btn_start.setDefault(True)
            self.btn_start.clicked.connect(self._on_start)

            btn_row.addStretch()
            btn_row.addWidget(self.btn_cancel)
            btn_row.addWidget(self.btn_start)
            lay.addLayout(btn_row)

            self.apply_theme()

        def apply_theme(self):
            t = theme.current
            self.setStyleSheet(theme.build_stylesheet(t))
            theme.enable_windows_titlebar_theme(self.winId(), dark=t["is_dark"])

        def _on_start(self):
            self._closing = False
            self.btn_start.setEnabled(False)
            self._progress.setVisible(True)
            self._progress.setRange(0, 0)
            self._lbl_prog.setVisible(True)
            self._lbl_prog.setText("连接中")

            self._worker = create_model_download_worker(
                urls=urls, dest_path=dest_path, expected_sha256=expected_sha256, parent=self
            )
            self._worker.progress.connect(self._on_progress)
            self._worker.finished_ok.connect(self._on_finished)
            self._worker.failed.connect(self._on_failed)
            self._worker.start()

        def _on_progress(self, done, total):
            if self._closing:
                return
            if total > 0:
                pct = int(max(0, min(100, done * 100 // total)))
                self._progress.setRange(0, 100)
                self._progress.setValue(pct)
                self._lbl_prog.setText(f"下载中 {pct}%  ({done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB)")
            else:
                self._progress.setRange(0, 0)
                self._lbl_prog.setText(f"下载中 {done / (1024 * 1024):.1f} MB")

        def _on_finished(self, _path):
            if self._closing:
                return
            self._succeeded = True
            self.accept()

        def _on_failed(self, err):
            if self._closing:
                return
            self.btn_start.setEnabled(True)
            self._progress.setVisible(False)
            self._lbl_prog.setText(err)
            QMessageBox.warning(self, "下载失败", err)

        def reject(self):
            self._closing = True
            if self._worker and self._worker.isRunning():
                self._worker.cancel()
            super().reject()

        def closeEvent(self, event):
            self._closing = True
            if self._worker and self._worker.isRunning():
                self._worker.cancel()
            super().closeEvent(event)

    dlg = _ModelDownloadDialog(parent)
    dlg.exec_()
    ok = dlg._succeeded
    dlg.deleteLater()
    return ok
