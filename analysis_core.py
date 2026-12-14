"""
Quantitative Metallography & Optical Enhancement Core.
Pure OpenCV + NumPy (zero extra dependencies):
- Illumination-safe Gray-World Auto White Balance (deterministic gains shared by preview & full-res export)
- LAB-space CLAHE local grain-boundary contrast enhancement
- Real-time luminance histogram
- Multi-shape geometry calculations (line, 3-point angle, circle D/area, polygon area/perimeter)
- Porosity / Phase Area Fraction thresholding (manual & Otsu) with connected-component stats
- CSV / TSV clipboard measurement report generator
"""
import math
import csv
import io
import numpy as np
import cv2


# ==================== OPTICAL ENHANCEMENTS ====================

def compute_wb_gains(img_bgr):
    """
    Compute robust 3-channel Gray-World white-balance gains (B, G, R) ignoring pure black borders
    and saturated specular highlights. Clamped safely to [0.72, 1.38] to preserve metallic fidelity.
    """
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] < 3:
        return (1.0, 1.0, 1.0)
    h, w = img_bgr.shape[:2]
    step = max(1, min(h, w) // 240)
    sample = img_bgr[::step, ::step, :3].reshape(-1, 3).astype(np.float32)
    luma = 0.114 * sample[:, 0] + 0.587 * sample[:, 1] + 0.299 * sample[:, 2]
    valid = (luma > 20.0) & (luma < 245.0)
    if int(np.sum(valid)) < 64:
        return (1.0, 1.0, 1.0)
    means = sample[valid].mean(axis=0)
    if np.any(means < 5.0):
        return (1.0, 1.0, 1.0)
    avg = float(np.mean(means))
    gains = np.clip(avg / means, 0.72, 1.38)
    return (float(gains[0]), float(gains[1]), float(gains[2]))


def apply_wb_and_clahe(img_bgr, auto_wb=False, wb_gains=None, clahe_strength=0.0):
    """
    Apply optional Auto White Balance and LAB-space CLAHE local contrast enhancement.
    `wb_gains`: optional precomputed (gB, gG, gR) tuple so cropped full-res export matches preview 100%.
    `clahe_strength`: 0.0 (off) .. 1.0 (strong grain-boundary reveal).
    """
    out = img_bgr
    if auto_wb:
        gb, gg, gr = wb_gains if (wb_gains is not None and len(wb_gains) == 3) else compute_wb_gains(out)
        if abs(gb - 1.0) > 1e-3 or abs(gg - 1.0) > 1e-3 or abs(gr - 1.0) > 1e-3:
            lut_b = np.clip(np.round(np.arange(256, dtype=np.float32) * gb), 0, 255).astype(np.uint8)
            lut_g = np.clip(np.round(np.arange(256, dtype=np.float32) * gg), 0, 255).astype(np.uint8)
            lut_r = np.clip(np.round(np.arange(256, dtype=np.float32) * gr), 0, 255).astype(np.uint8)
            b_ch, g_ch, r_ch = cv2.split(out)
            out = cv2.merge((cv2.LUT(b_ch, lut_b), cv2.LUT(g_ch, lut_g), cv2.LUT(r_ch, lut_r)))

    cs = max(0.0, min(1.0, float(clahe_strength)))
    if cs > 1e-3:
        h, w = out.shape[:2]
        # Scale tile grid gently with image resolution so preview & full-res look visually consistent
        grid_n = max(8, min(32, int(round(min(h, w) / 220.0))))
        clip_limit = 1.2 + cs * 3.8
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_n, grid_n))
        l_enh = clahe.apply(l_ch)
        if cs < 0.99:
            l_blend = cv2.addWeighted(l_enh, cs, l_ch, 1.0 - cs, 0)
        else:
            l_blend = l_enh
        out = cv2.cvtColor(cv2.merge((l_blend, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return out


def compute_luma_histogram(img_bgr, bins=64):
    """Return normalized 64-bin luminance histogram (list of floats in [0, 1]) ignoring pure black borders."""
    if img_bgr is None or img_bgr.size == 0:
        return [0.0] * bins
    h, w = img_bgr.shape[:2]
    step = max(1, min(h, w) // 256)
    sub = img_bgr[::step, ::step]
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub
    hist = cv2.calcHist([gray], [0], None, [bins], [0, 256]).flatten()
    # Damp bin 0 if outer black border dominates
    if bins >= 8 and hist[0] > np.sum(hist[1:]) * 0.4:
        hist[0] = min(hist[0], float(np.max(hist[1:]) if np.max(hist[1:]) > 0 else 1.0))
    mx = float(hist.max())
    if mx <= 0:
        return [0.0] * bins
    return (hist / mx).tolist()


# ==================== MULTI-SHAPE GEOMETRY & FORMATTING ====================

def format_area_um2(area_um2, ascii_only=False):
    u2 = "um^2" if ascii_only else "μm²"
    mm2 = "mm^2" if ascii_only else "mm²"
    if area_um2 >= 1e6:
        val = area_um2 / 1e6
        return f"{val:.3f} {mm2}" if val < 10.0 else f"{val:.2f} {mm2}"
    if area_um2 >= 1000.0:
        return f"{area_um2:,.0f} {u2}"
    return f"{area_um2:.1f} {u2}"


def calc_angle_deg(p1, vertex, p3):
    """Interior angle in degrees [0, 180] at `vertex` between rays vertex->p1 and vertex->p3."""
    v1x, v1y = p1[0] - vertex[0], p1[1] - vertex[1]
    v2x, v2y = p3[0] - vertex[0], p3[1] - vertex[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def calc_polygon_metrics(points):
    """Return (area_px2, perimeter_px, centroid_xy) for a polygon with >= 3 vertices."""
    n = len(points)
    if n < 3:
        return 0.0, 0.0, (points[0] if points else (0.0, 0.0))
    area2 = 0.0
    perim = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        cross = x1 * y2 - x2 * y1
        area2 += cross
        perim += math.hypot(x2 - x1, y2 - y1)
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    area = abs(area2) * 0.5
    if abs(area2) > 1e-6:
        cent = (cx / (3.0 * area2), cy / (3.0 * area2))
    else:
        cent = (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n)
    return float(area), float(perim), (float(cent[0]), float(cent[1]))


def measure_display_value(m, um_per_px, format_len_fn, ascii_only=False):
    """Return concise formatted primary value string for any measurement shape."""
    kind = str(m.get("kind", "line"))
    if kind == "angle":
        pts = m.get("points") or []
        if len(pts) >= 3:
            ang = calc_angle_deg(pts[0], pts[1], pts[2])
            deg_sym = " deg" if ascii_only else "°"
            return f"{ang:.1f}{deg_sym}"
        return "0.0°"
    if kind == "circle":
        r_px = math.hypot(m["x2"] - m["x1"], m["y2"] - m["y1"])
        d_px = r_px * 2.0
        if um_per_px > 0:
            return f"D {format_len_fn(d_px * um_per_px, ascii_only=ascii_only)}"
        return f"D {d_px:.1f} px"
    if kind == "polygon":
        pts = m.get("points") or []
        area_px2, _, _ = calc_polygon_metrics(pts)
        if um_per_px > 0:
            return format_area_um2(area_px2 * (um_per_px ** 2), ascii_only=ascii_only)
        px2 = "px^2" if ascii_only else "px²"
        return f"{area_px2:,.0f} {px2}"
    # Default: line
    dist_px = math.hypot(m["x2"] - m["x1"], m["y2"] - m["y1"])
    if um_per_px > 0:
        return format_len_fn(dist_px * um_per_px, ascii_only=ascii_only)
    return f"{dist_px:.1f} px"


def build_measurements_table(measurements, um_per_px, format_len_fn, sample_name="", delimiter=","):
    """
    Generate a clean CSV (or TSV for Excel clipboard paste) report with per-item metrics
    and summary statistics (count, mean, std, min, max) grouped by shape kind.
    """
    from i18n import tr
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
    unit_len = "μm" if um_per_px > 0 else "px"
    unit_area = "μm²" if um_per_px > 0 else "px²"
    writer.writerow([
        tr("tbl.specimen"), tr("tbl.name"), tr("tbl.type"), tr("tbl.display"),
        tr("tbl.len_diam", u=unit_len), tr("tbl.area", u=unit_area), tr("tbl.angle")
    ])

    kind_lbl = {
        "line": tr("tbl.kind_line"),
        "angle": tr("tbl.kind_angle"),
        "circle": tr("tbl.kind_circle"),
        "polygon": tr("tbl.kind_polygon"),
    }
    line_vals = []
    circle_vals = []
    area_vals = []
    angle_vals = []

    for idx, m in enumerate(measurements, 1):
        if not m.get("visible", True):
            continue
        kind = str(m.get("kind", "line"))
        label = str(m.get("label") or f"L{idx}")
        disp = measure_display_value(m, um_per_px, format_len_fn, ascii_only=False)
        len_v = ""
        area_v = ""
        ang_v = ""
        if kind == "line":
            d = math.hypot(m["x2"] - m["x1"], m["y2"] - m["y1"]) * (um_per_px if um_per_px > 0 else 1.0)
            len_v = f"{d:.2f}"
            line_vals.append(d)
        elif kind == "circle":
            r = math.hypot(m["x2"] - m["x1"], m["y2"] - m["y1"]) * (um_per_px if um_per_px > 0 else 1.0)
            d = 2.0 * r
            a = math.pi * r * r
            len_v = f"{d:.2f}"
            area_v = f"{a:.2f}"
            circle_vals.append(d)
            area_vals.append(a)
        elif kind == "polygon":
            pts = m.get("points") or []
            a_px, p_px, _ = calc_polygon_metrics(pts)
            sc = um_per_px if um_per_px > 0 else 1.0
            a = a_px * sc * sc
            p = p_px * sc
            len_v = f"{p:.2f}"
            area_v = f"{a:.2f}"
            area_vals.append(a)
        elif kind == "angle":
            pts = m.get("points") or []
            if len(pts) >= 3:
                ang = calc_angle_deg(pts[0], pts[1], pts[2])
                ang_v = f"{ang:.2f}"
                angle_vals.append(ang)
        writer.writerow([sample_name, label, kind_lbl.get(kind, kind), disp, len_v, area_v, ang_v])

    def _write_stats(title, vals, unit):
        if len(vals) < 2:
            return
        arr = np.array(vals, dtype=np.float64)
        writer.writerow([
            sample_name, tr("tbl.stats", t=title), f"n={len(vals)}",
            tr("tbl.mean_std", mean=arr.mean(), std=arr.std(ddof=1), u=unit),
            tr("tbl.min", v=arr.min()), tr("tbl.max", v=arr.max()), ""
        ])

    _write_stats(tr("tbl.stat_line"), line_vals, unit_len)
    _write_stats(tr("tbl.stat_circle"), circle_vals, unit_len)
    _write_stats(tr("tbl.stat_area"), area_vals, unit_area)
    _write_stats(tr("tbl.stat_angle"), angle_vals, "°")
    return buf.getvalue()


# ==================== POROSITY / PHASE AREA FRACTION ====================

def compute_valid_specimen_mask(gray_u8):
    """Exclude border-connected pure black canvas/rotation margins while keeping internal dark pores."""
    dark_bg = (gray_u8 <= 6).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(dark_bg, connectivity=4)
    if num_labels > 1:
        border_lut = np.zeros(num_labels, dtype=bool)
        border_lut[labels[0, :]] = True
        border_lut[labels[-1, :]] = True
        border_lut[labels[:, 0]] = True
        border_lut[labels[:, -1]] = True
        border_lut[0] = False
        return ~border_lut[labels]
    return np.ones(gray_u8.shape, dtype=bool)


def analyze_phase_fraction(
    img_bgr,
    threshold=None,
    mode="dark",
    roi_px=None,
    um_per_px=0.0,
    full_scale=1.0,
    min_blob_px=4,
):
    """
    Compute phase / porosity area fraction inside `roi_px=(x1, y1, x2, y2)` (in `img_bgr` coords)
    or entire valid specimen area.
    mode: 'dark' (pores/graphite/dark phase <= thresh) | 'bright' (bright precipitates >= thresh)
    threshold: int 0..255 or None for automatic Otsu threshold.
    Returns dict: {
        'threshold': int, 'fraction_pct': float, 'count': int,
        'mean_equiv_diam_um': float, 'mean_equiv_diam_px': float,
        'mask_u8': uint8 (H, W) with 255 on detected phase pixels,
        'roi_px': (x1, y1, x2, y2),
    }
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr

    if roi_px is not None:
        x1 = max(0, min(w - 1, int(round(roi_px[0]))))
        y1 = max(0, min(h - 1, int(round(roi_px[1]))))
        x2 = max(x1 + 1, min(w, int(round(roi_px[2]))))
        y2 = max(y1 + 1, min(h, int(round(roi_px[3]))))
    else:
        x1, y1, x2, y2 = 0, 0, w, h

    valid_full = compute_valid_specimen_mask(gray)
    sub_gray = gray[y1:y2, x1:x2]
    valid_roi = valid_full[y1:y2, x1:x2]
    valid_pixels = sub_gray[valid_roi]
    total_valid = int(valid_pixels.size)

    mask_full = np.zeros((h, w), dtype=np.uint8)
    if total_valid < 16:
        return {
            "threshold": int(threshold if threshold is not None else 128),
            "fraction_pct": 0.0,
            "count": 0,
            "mean_equiv_diam_um": 0.0,
            "mean_equiv_diam_px": 0.0,
            "mask_u8": mask_full,
            "roi_px": (x1, y1, x2, y2),
        }

    if threshold is None:
        t_otsu, _ = cv2.threshold(valid_pixels.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t_val = int(round(t_otsu))
    else:
        t_val = max(0, min(255, int(threshold)))

    if mode == "bright":
        phase_roi = (sub_gray >= t_val) & valid_roi
    else:
        phase_roi = (sub_gray <= t_val) & valid_roi

    phase_u8 = phase_roi.astype(np.uint8) * 255
    n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(phase_u8, connectivity=8)

    # Filter out single-pixel noise blobs via O(N) boolean LUT
    kept_areas = []
    if n_cc > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep_ids = np.where(areas >= int(min_blob_px))[0] + 1
        if len(keep_ids) > 0:
            keep_lut = np.zeros(n_cc, dtype=bool)
            keep_lut[keep_ids] = True
            kept_mask = keep_lut[cc_labels]
            phase_u8 = kept_mask.astype(np.uint8) * 255
            kept_areas = areas[areas >= int(min_blob_px)]
        else:
            phase_u8.fill(0)

    mask_full[y1:y2, x1:x2] = phase_u8
    phase_px = int(np.sum(kept_areas)) if len(kept_areas) > 0 else 0
    frac_pct = (100.0 * phase_px / float(total_valid)) if total_valid > 0 else 0.0

    count = int(len(kept_areas))
    if count > 0:
        # Equivalent circular diameter in preview pixels, scaled to full-res pixels
        eq_diams_prev = 2.0 * np.sqrt(kept_areas.astype(np.float64) / math.pi)
        mean_diam_full_px = float(np.mean(eq_diams_prev)) * float(full_scale)
    else:
        mean_diam_full_px = 0.0
    mean_diam_um = mean_diam_full_px * float(um_per_px) if um_per_px > 0 else 0.0

    return {
        "threshold": t_val,
        "fraction_pct": frac_pct,
        "count": count,
        "mean_equiv_diam_um": mean_diam_um,
        "mean_equiv_diam_px": mean_diam_full_px,
        "mask_u8": mask_full,
        "roi_px": (x1, y1, x2, y2),
    }
