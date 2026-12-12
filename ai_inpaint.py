"""
Optional local AI Inpainting backend (LaMa TorchScript, GPU-accelerated when CUDA is available).
Model is stored outside the repository in %APPDATA%\\金相显微拼图工作台\\models\\big-lama.pt
so the core app stays lightweight and zero-dependency when the model is absent.
"""
import os
import threading
import importlib
import importlib.util
import numpy as np
import cv2

_APPDATA_ROOT = os.environ.get("APPDATA") or os.path.expanduser("~")
LAMA_MODEL_PATH = os.path.join(_APPDATA_ROOT, "金相显微拼图工作台", "models", "big-lama.pt")

_LOCK = threading.Lock()
_MODEL = None
_DEVICE = None
_OUTPUT_SCALE = None


def is_lama_available():
    """Zero-cost check without importing torch at startup."""
    if not os.path.isfile(LAMA_MODEL_PATH):
        return False
    try:
        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def _get_model():
    """Thread-safe lazy loader with one-time output range calibration and CUDA init fallback."""
    global _MODEL, _DEVICE, _OUTPUT_SCALE
    if _MODEL is not None:
        return _MODEL, _DEVICE, _OUTPUT_SCALE
    with _LOCK:
        if _MODEL is not None:
            return _MODEL, _DEVICE, _OUTPUT_SCALE
        torch = importlib.import_module("torch")

        def _load_and_calibrate(target_dev):
            m = torch.jit.load(LAMA_MODEL_PATH, map_location=target_dev)
            m.eval()
            with torch.inference_mode():
                probe_img = torch.full((1, 3, 64, 64), 0.5, dtype=torch.float32, device=target_dev)
                probe_msk = torch.zeros((1, 1, 64, 64), dtype=torch.float32, device=target_dev)
                probe_out = m(probe_img, probe_msk)
                sc = 255.0 if float(probe_out.mean().item()) <= 2.0 else 1.0
            return m, target_dev, sc

        if torch.cuda.is_available():
            try:
                model, dev, scale = _load_and_calibrate(torch.device("cuda"))
            except RuntimeError:
                torch.cuda.empty_cache()
                model, dev, scale = _load_and_calibrate(torch.device("cpu"))
        else:
            model, dev, scale = _load_and_calibrate(torch.device("cpu"))

        # Publish device & scale BEFORE _MODEL so lock-free readers never observe (_MODEL, None, None)
        _DEVICE = dev
        _OUTPUT_SCALE = scale
        _MODEL = model
        return _MODEL, _DEVICE, _OUTPUT_SCALE


def lama_inpaint_roi(roi_bgr, mask_u8):
    """
    Thread-safe local LaMa inpainting at fixed 512x512 tensor shape.
    Handles grayscale/BGRA inputs, CUDA OOM fallback to CPU, and preserves unmasked pixels 100% untouched.
    """
    global _MODEL, _DEVICE
    torch = importlib.import_module("torch")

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
        sw = max(16, int(round(rw * s)))
        sh = max(16, int(round(rh * s)))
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

    _, _, out_scale = _get_model()

    with _LOCK:
        model, dev = _MODEL, _DEVICE

        def _run_on(target_model, target_dev):
            img_t = torch.from_numpy(rgb_chw).unsqueeze(0).to(target_dev)
            msk_t = torch.from_numpy(m_bin).unsqueeze(0).unsqueeze(0).to(target_dev)
            with torch.inference_mode():
                return target_model(img_t, msk_t)[0].detach().cpu().numpy()

        try:
            out_chw = _run_on(model, dev)
        except RuntimeError:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                cpu_dev = torch.device("cpu")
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
