"""
Non-destructive Project Sidecar & User Preferences Persistence.
- Saves/restores per-specimen edits (rotation, adjustments, calibration, scale bar,
  measurements, annotations, eraser strokes, crop) via atomic JSON writes.
- Persists user UI preferences (theme, window size, output settings, last objective preset).
"""
import os
import json
import uuid
import hashlib

from i18n import tr

_APPDATA_ROOT = os.environ.get("APPDATA") or os.path.expanduser("~")
APP_CFG_DIR = os.path.join(_APPDATA_ROOT, "金相显微拼图工作台")
SETTINGS_PATH = os.path.join(APP_CFG_DIR, "settings.json")
PROJECTS_CACHE_DIR = os.path.join(APP_CFG_DIR, "projects")

PROJECT_SCHEMA_VERSION = 1


def _atomic_write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
        return True
    except Exception:
        try:
            if os.path.isfile(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        return False


def _read_json_safe(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


# ==================== APP SETTINGS ====================

DEFAULT_SETTINGS = {
    "theme": "cow",
    "lang": "zh",
    "window_w": 1360,
    "window_h": 790,
    "out_dir": "",
    "out_format": "jpg",
    "save_preview": True,
    "crop_black": False,
    "flat_field": True,
    "last_preset": "5X 物镜",
    "last_um_per_px": 0.90,
}


def load_app_settings():
    cfg = dict(DEFAULT_SETTINGS)
    raw = _read_json_safe(SETTINGS_PATH)
    if raw:
        for k, default_v in DEFAULT_SETTINGS.items():
            if k in raw:
                try:
                    if isinstance(default_v, bool):
                        cfg[k] = bool(raw[k])
                    elif isinstance(default_v, int):
                        cfg[k] = int(raw[k])
                    elif isinstance(default_v, float):
                        cfg[k] = float(raw[k])
                    else:
                        cfg[k] = str(raw[k])
                except Exception:
                    pass
    return cfg


def save_app_settings(settings_dict):
    payload = dict(DEFAULT_SETTINGS)
    if isinstance(settings_dict, dict):
        payload.update(settings_dict)
    return _atomic_write_json(SETTINGS_PATH, payload)


# ==================== PER-SPECIMEN PROJECT SIDECAR ====================

def _fallback_project_path(full_path):
    norm = os.path.normcase(os.path.abspath(str(full_path or "")))
    digest = hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return os.path.join(PROJECTS_CACHE_DIR, f"proj_{digest}.json")


def _primary_project_path(res):
    if not isinstance(res, dict):
        return None
    full_path = res.get("full_path") or ""
    if not full_path:
        return None
    if res.get("is_single"):
        # Never clutter the user's single-image source folder
        return _fallback_project_path(full_path)
    out_dir = os.path.dirname(os.path.abspath(full_path))
    sample = str(res.get("sample") or os.path.splitext(os.path.basename(full_path))[0])
    return os.path.join(out_dir, f"{sample}_project.json")


def _sanitize_state_for_disk(state):
    """Ensure every field in canvas+inspector edit state is clean JSON."""
    if not isinstance(state, dict):
        return {}
    crop = state.get("crop_rect")
    if crop is not None and len(crop) == 4:
        crop = [float(v) for v in crop]
    else:
        crop = None

    sb_pos = state.get("scale_bar_custom_pos")
    if sb_pos is not None and len(sb_pos) == 2:
        sb_pos = [float(sb_pos[0]), float(sb_pos[1])]
    else:
        sb_pos = None

    strokes = []
    for st in state.get("eraser_strokes", []):
        pts = [[float(p[0]), float(p[1])] for p in st.get("points", []) if len(p) >= 2]
        if not pts:
            continue
        strokes.append({
            "mode": str(st.get("mode", "inpaint")),
            "radius": float(st.get("radius", 30.0)),
            "color": str(st.get("color", "#FFFFFF")),
            "points": pts,
        })

    meas = []
    for m in state.get("measurements", []):
        if isinstance(m, dict):
            nm = {k: v for k, v in m.items() if k != "_uid"}
            if isinstance(nm.get("points"), (list, tuple)):
                nm["points"] = [[float(p[0]), float(p[1])] for p in nm["points"] if len(p) >= 2]
            meas.append(nm)

    annots = []
    for a in state.get("annotations", []):
        if isinstance(a, dict):
            na = {k: v for k, v in a.items() if k != "_uid"}
            annots.append(na)

    out = {
        "rotation_deg": float(state.get("rotation_deg", 0.0)),
        "brightness": int(state.get("brightness", 0)),
        "contrast": float(state.get("contrast", 1.0)),
        "sharpness": float(state.get("sharpness", 0.0)),
        "auto_wb": bool(state.get("auto_wb", False)),
        "clahe": float(state.get("clahe", 0.0)),
        "measurements": meas,
        "show_measurements": bool(state.get("show_measurements", True)),
        "annotations": annots,
        "show_annotations": bool(state.get("show_annotations", True)),
        "eraser_strokes": strokes,
        "scale_bar_custom_pos": sb_pos,
        "crop_rect": crop,
    }
    if "scale_bar" in state and isinstance(state["scale_bar"], dict):
        sb = state["scale_bar"]
        out["scale_bar"] = {
            "show": bool(sb.get("show", False)),
            "um_per_px": float(sb.get("um_per_px", 0.0)),
            "bar_um": int(sb.get("bar_um", 0)),
            "pos": str(sb.get("pos", "br")),
            "style": str(sb.get("style", "card")),
            "color": str(sb.get("color", "#141416")),
            "preset": str(sb.get("preset", "")),
        }
    return out


def is_state_meaningful(state):
    """True when the user has made at least one non-default edit worth saving."""
    if not isinstance(state, dict):
        return False
    if abs(float(state.get("rotation_deg", 0.0))) > 1e-3:
        return True
    if int(state.get("brightness", 0)) != 0:
        return True
    if abs(float(state.get("contrast", 1.0)) - 1.0) > 1e-3:
        return True
    if abs(float(state.get("sharpness", 0.0))) > 1e-3:
        return True
    if bool(state.get("auto_wb", False)) or abs(float(state.get("clahe", 0.0))) > 1e-3:
        return True
    if state.get("measurements") or state.get("annotations") or state.get("eraser_strokes"):
        return True
    if state.get("crop_rect") is not None or state.get("scale_bar_custom_pos") is not None:
        return True
    sb = state.get("scale_bar")
    if isinstance(sb, dict) and sb.get("show"):
        return True
    return False


def summarize_project(state):
    """Return a concise single-line summary of saved edits for the opt-in restore prompt."""
    if not isinstance(state, dict):
        return ""
    parts = []
    n_er = len(state.get("eraser_strokes") or [])
    if n_er:
        parts.append(tr("proj.strokes", n=n_er))
    n_m = len(state.get("measurements") or [])
    if n_m:
        parts.append(tr("proj.meas", n=n_m))
    n_a = len(state.get("annotations") or [])
    if n_a:
        parts.append(tr("proj.annots", n=n_a))
    rot = float(state.get("rotation_deg", 0.0))
    if abs(rot) > 1e-3:
        parts.append(tr("proj.rot", rot=rot))
    if state.get("crop_rect") is not None:
        parts.append(tr("proj.crop"))
    if (
        int(state.get("brightness", 0)) != 0
        or abs(float(state.get("contrast", 1.0)) - 1.0) > 1e-3
        or abs(float(state.get("sharpness", 0.0))) > 1e-3
        or bool(state.get("auto_wb", False))
        or abs(float(state.get("clahe", 0.0))) > 1e-3
    ):
        parts.append(tr("proj.tone"))
    sb = state.get("scale_bar")
    if isinstance(sb, dict) and sb.get("show"):
        parts.append(tr("proj.sb"))
    return " · ".join(parts) if parts else tr("proj.default")


def save_project(res, state):
    """Persist per-specimen edit state atomically. Falls back to %APPDATA% if sidecar dir is read-only."""
    if not isinstance(res, dict) or not res.get("full_path"):
        return False
    primary = _primary_project_path(res)
    fallback = _fallback_project_path(res["full_path"])

    # If user cleared all edits back to clean defaults, remove existing stale project file
    if not is_state_meaningful(state):
        for p in (primary, fallback):
            try:
                if p and os.path.isfile(p):
                    os.remove(p)
            except Exception:
                pass
        return True

    payload = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "sample": str(res.get("sample", "")),
        "full_path": os.path.abspath(str(res["full_path"])),
        "canvas_w": int(res.get("canvas_w", 0)),
        "canvas_h": int(res.get("canvas_h", 0)),
        "state": _sanitize_state_for_disk(state),
    }
    if primary and _atomic_write_json(primary, payload):
        return True
    if fallback and fallback != primary:
        return _atomic_write_json(fallback, payload)
    return False


def load_project(res):
    """Load saved edit state for `res` if dimensions match. Returns normalized state dict or None."""
    if not isinstance(res, dict) or not res.get("full_path"):
        return None
    primary = _primary_project_path(res)
    fallback = _fallback_project_path(res["full_path"])
    raw_cands = [primary] if primary == fallback else [primary, fallback]
    existing = []
    for p in raw_cands:
        if p and os.path.isfile(p):
            try:
                mt = os.path.getmtime(p)
            except OSError:
                mt = 0.0
            existing.append((mt, p))
    existing.sort(key=lambda x: x[0], reverse=True)
    candidates = [p for _, p in existing]

    cw = int(res.get("canvas_w", 0))
    ch = int(res.get("canvas_h", 0))

    for p in candidates:
        data = _read_json_safe(p)
        if not data or not isinstance(data.get("state"), dict):
            continue
        try:
            saved_w = int(data.get("canvas_w", 0))
            saved_h = int(data.get("canvas_h", 0))
            if cw > 0 and ch > 0 and saved_w > 0 and saved_h > 0:
                if saved_w != cw or saved_h != ch:
                    continue
            st = dict(data["state"])
            # Restore tuples for crop_rect and scale_bar_custom_pos
            if isinstance(st.get("crop_rect"), list) and len(st["crop_rect"]) == 4:
                st["crop_rect"] = tuple(float(v) for v in st["crop_rect"])
            else:
                st["crop_rect"] = None
            if isinstance(st.get("scale_bar_custom_pos"), list) and len(st["scale_bar_custom_pos"]) == 2:
                st["scale_bar_custom_pos"] = (float(st["scale_bar_custom_pos"][0]), float(st["scale_bar_custom_pos"][1]))
            else:
                st["scale_bar_custom_pos"] = None
            st["measurements"] = [m for m in (st.get("measurements") or []) if isinstance(m, dict)]
            st["annotations"] = [a for a in (st.get("annotations") or []) if isinstance(a, dict)]
            clean_strokes = []
            for er in (st.get("eraser_strokes") or []):
                if not isinstance(er, dict):
                    continue
                pts = [
                    (float(pt[0]), float(pt[1]))
                    for pt in (er.get("points") or [])
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2
                ]
                if pts:
                    ner = dict(er)
                    ner["points"] = pts
                    clean_strokes.append(ner)
            st["eraser_strokes"] = clean_strokes
            return st
        except (TypeError, ValueError):
            continue
    return None
