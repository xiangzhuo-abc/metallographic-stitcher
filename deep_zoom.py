"""
On-Demand 1:1 Full-Resolution Deep-Zoom Viewport Engine.
- Lazy-loads the full-resolution stitched image ONLY when the user zooms beyond preview resolution.
- Uses latest-wins background rendering so rapid panning/zooming never queues stale frames.
- Handles arbitrary rotation angles via inverse-affine local ROI extraction (zero full-canvas rotation RAM!).
- Applies eraser strokes in FULL-CONTEXT connected stroke clusters (identical to full-res export)
  and caches the repaired cluster patches so HD deep-zoom is 100% WYSIWYG with export and fast to pan!
"""
import os
import math
import json
import hashlib
import threading
from collections import OrderedDict
import numpy as np
import cv2
from PIL import Image, ImageOps
from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtGui import QImage

from stitch_core import (
    imread_unicode,
    get_image_display_size,
    get_rotated_bounds,
    apply_image_adjustments,
    apply_eraser_strokes_on_bgr,
    compute_stroke_context_pad,
)

Image.MAX_IMAGE_PIXELS = None
_MAX_CACHED_PIXELS = 280_000_000        # ~840MB RGB ceiling for RAM cache; larger files use PIL crop
_MAX_STROKE_CACHE_BYTES = 192 * 1024 * 1024   # 192MB LRU ceiling for repaired cluster patches
_MAX_SINGLE_PATCH_BYTES = 96 * 1024 * 1024    # Skip caching individual patches >96MB


def _file_fingerprint(path):
    """Return (abs_path, mtime_ns, size) so overwritten files invalidate all caches immediately."""
    if not path:
        return None
    try:
        ap = os.path.abspath(path)
        st = os.stat(ap)
        return (ap, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def _build_forward_rot_matrix(base_w, base_h, angle_deg):
    """Exact 2x3 affine matrix mapping unrotated base coords -> rotated canvas coords (matching rotate_image_bound)."""
    a_mod = round(angle_deg) % 360
    if abs(angle_deg - round(angle_deg)) < 1e-3 and a_mod in (0, 90, 180, 270):
        if a_mod == 0:
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        if a_mod == 90:
            return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, float(base_w - 1)]], dtype=np.float64)
        if a_mod == 180:
            return np.array([[-1.0, 0.0, float(base_w - 1)], [0.0, -1.0, float(base_h - 1)]], dtype=np.float64)
        return np.array([[0.0, -1.0, float(base_h - 1)], [1.0, 0.0, 0.0]], dtype=np.float64)

    cx, cy = base_w / 2.0, base_h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    nw, nh = get_rotated_bounds(base_w, base_h, angle_deg)
    M[0, 2] += (nw / 2.0) - cx
    M[1, 2] += (nh / 2.0) - cy
    return M


def _bgr_to_qimage(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


def _stroke_bbox_full(st, fw, fh):
    pts = st.get("points") or []
    if not pts:
        return None
    r_f = int(math.ceil(float(st.get("radius", 30.0))))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    # Tight stroke mask bbox and full-context bbox
    mx1 = max(0, int(math.floor(min(xs))) - r_f - 2)
    my1 = max(0, int(math.floor(min(ys))) - r_f - 2)
    mx2 = min(fw, int(math.ceil(max(xs))) + r_f + 2)
    my2 = min(fh, int(math.ceil(max(ys))) + r_f + 2)
    pad = compute_stroke_context_pad(pts, r_f, str(st.get("mode", "inpaint")), fw, fh)
    cx1 = max(0, mx1 - pad)
    cy1 = max(0, my1 - pad)
    cx2 = min(fw, mx2 + pad)
    cy2 = min(fh, my2 + pad)
    return (mx1, my1, mx2, my2), (cx1, cy1, cx2, cy2)


def _group_stroke_clusters(strokes, fw, fh):
    """
    Partition strokes into spatially independent connected clusters (preserving stroke order inside each cluster).
    Two strokes belong to the same cluster if their context boxes overlap, guaranteeing identical
    sequential results to applying them on the full canvas while keeping per-cluster RAM tiny.
    Returns list of (mask_bbox, context_bbox, cluster_strokes).
    """
    items = []
    for idx, st in enumerate(strokes):
        bb = _stroke_bbox_full(st, fw, fh)
        if bb is not None:
            items.append((idx, bb[0], bb[1], st))
    if not items:
        return []

    n = len(items)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        _, _, ci, _ = items[i]
        for j in range(i + 1, n):
            _, _, cj, _ = items[j]
            if not (ci[2] < cj[0] or cj[2] < ci[0] or ci[3] < cj[1] or cj[3] < ci[1]):
                union(i, j)

    groups = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(items[i])

    clusters = []
    for grp in groups.values():
        grp.sort(key=lambda x: x[0])
        mx1 = min(x[1][0] for x in grp)
        my1 = min(x[1][1] for x in grp)
        mx2 = max(x[1][2] for x in grp)
        my2 = max(x[1][3] for x in grp)
        cx1 = min(x[2][0] for x in grp)
        cy1 = min(x[2][1] for x in grp)
        cx2 = max(x[2][2] for x in grp)
        cy2 = max(x[2][3] for x in grp)
        clusters.append(((mx1, my1, mx2, my2), (cx1, cy1, cx2, cy2), [x[3] for x in grp]))
    return clusters


def _cluster_signature(src_sig, rot_deg, cluster_strokes):
    payload = {
        "p": list(src_sig) if src_sig else None,
        "r": round(float(rot_deg), 4),
        "s": [
            {
                "m": str(st.get("mode", "")),
                "r": round(float(st.get("radius", 0.0)), 2),
                "c": str(st.get("color", "")),
                "pts": [(round(float(p[0]), 1), round(float(p[1]), 1)) for p in (st.get("points") or [])],
            }
            for st in cluster_strokes
        ],
    }
    return hashlib.sha1(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


class FullResTileEngine(QObject):
    """
    Latest-wins asynchronous full-resolution viewport renderer.
    Emits: tile_ready(generation, roi_full_tuple, qimg_display, qimg_clean_or_none)
    """
    tile_ready = pyqtSignal(int, object, object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cond = threading.Condition()
        self._gen = 0
        self._stopped = False
        self._pending_req = None

        # Source & stroke-cluster caches owned exclusively by worker thread
        self._src_path = None
        self._src_sig = None
        self._cached_sig = None
        self._cached_bgr = None
        self._stroke_patch_cache = OrderedDict()  # sig -> (mx1, my1, mx2, my2, patched_bgr_crop)
        self._stroke_cache_bytes = 0

        self._thread = threading.Thread(target=self._loop, name="FullResTileEngine", daemon=True)
        self._thread.start()

    def set_source(self, full_path):
        fp = _file_fingerprint(full_path) if (full_path and os.path.isfile(full_path)) else None
        with self._cond:
            self._gen += 1
            self._src_path = fp[0] if fp else None
            self._src_sig = fp
            self._pending_req = None
            self._cond.notify_all()
        return self._gen

    def invalidate(self):
        with self._cond:
            self._gen += 1
            self._pending_req = None
            self._cond.notify_all()
        return self._gen

    def current_generation(self):
        with self._cond:
            return self._gen

    def request_viewport(
        self,
        generation,
        roi_full,
        out_size,
        rotation_deg,
        full_size,
        adjustments,
        eraser_strokes,
        need_clean=False,
    ):
        with self._cond:
            if self._stopped or not self._src_path or int(generation) != self._gen:
                return
            self._pending_req = (
                int(generation),
                str(self._src_path),
                self._src_sig,
                tuple(float(v) for v in roi_full),
                (int(out_size[0]), int(out_size[1])),
                float(rotation_deg),
                (int(full_size[0]), int(full_size[1])),
                dict(adjustments),
                list(eraser_strokes or []),
                bool(need_clean),
            )
            self._cond.notify()

    def shutdown(self):
        with self._cond:
            self._stopped = True
            self._gen += 1
            self._pending_req = None
            self._src_path = None
            self._src_sig = None
            self._cond.notify_all()

    def _clear_worker_caches(self):
        self._cached_bgr = None
        self._cached_sig = None
        self._stroke_patch_cache.clear()
        self._stroke_cache_bytes = 0

    def _ensure_loaded_or_crop(self, path, src_sig, bx1, by1, bx2, by2):
        """Return BGR patch for unrotated box [bx1:bx2, by1:by2] and (base_w, base_h)."""
        if self._cached_sig != src_sig:
            self._clear_worker_caches()
            try:
                bw, bh = get_image_display_size(path)
            except Exception:
                return None, (0, 0)
            if bw * bh <= _MAX_CACHED_PIXELS:
                img = imread_unicode(path)
                if img is not None:
                    self._cached_bgr = img
                    self._cached_sig = src_sig

        if self._cached_bgr is not None and self._cached_sig == src_sig:
            bh, bw = self._cached_bgr.shape[:2]
            cx1, cx2 = max(0, min(bw, int(bx1))), max(0, min(bw, int(bx2)))
            cy1, cy2 = max(0, min(bh, int(by1))), max(0, min(bh, int(by2)))
            if cx2 <= cx1 or cy2 <= cy1:
                return None, (bw, bh)
            return self._cached_bgr[cy1:cy2, cx1:cx2].copy(), (bw, bh)

        try:
            with Image.open(path) as im_raw:
                try:
                    orient = im_raw.getexif().get(274, 1)
                except Exception:
                    orient = 1
                im = ImageOps.exif_transpose(im_raw) if orient not in (None, 1) else im_raw
                bw, bh = im.size
                cx1, cx2 = max(0, min(bw, int(bx1))), max(0, min(bw, int(bx2)))
                cy1, cy2 = max(0, min(bh, int(by1))), max(0, min(bh, int(by2)))
                if cx2 <= cx1 or cy2 <= cy1:
                    return None, (bw, bh)
                cropped = im.crop((cx1, cy1, cx2, cy2))
                if cropped.mode.startswith("I;16"):
                    arr = np.array(cropped, dtype=np.float32)
                    u8 = np.clip(arr * (255.0 / 65535.0), 0, 255).astype(np.uint8)
                    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (bw, bh)
                if cropped.mode in ("I", "F"):
                    arr = np.array(cropped, dtype=np.float32)
                    max_v = float(arr.max()) if arr.size else 1.0
                    scale = 255.0 / 65535.0 if max_v > 255.0 else (255.0 if max_v <= 1.0 else 1.0)
                    u8 = np.clip(arr * scale, 0, 255).astype(np.uint8)
                    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (bw, bh)
                crop_rgb = np.array(cropped.convert("RGB"))
                return cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), (bw, bh)
        except Exception:
            return None, (0, 0)

    def _get_base_dims(self, path, src_sig):
        if self._cached_bgr is not None and self._cached_sig == src_sig:
            bh, bw = self._cached_bgr.shape[:2]
            return bw, bh
        try:
            return get_image_display_size(path)
        except Exception:
            return 0, 0

    def _extract_rotated_rect_1to1(self, path, src_sig, bw, bh, rot_deg, rx1, ry1, rx2, ry2):
        """Extract exact 1:1 full-resolution BGR patch for post-rotation rect [rx1:rx2, ry1:ry2]."""
        w_out = int(rx2 - rx1)
        h_out = int(ry2 - ry1)
        if w_out <= 0 or h_out <= 0:
            return None
        if abs(rot_deg) < 1e-3:
            patch, _ = self._ensure_loaded_or_crop(path, src_sig, rx1, ry1, rx2, ry2)
            return patch

        M_fwd = _build_forward_rot_matrix(bw, bh, rot_deg)
        M_inv = cv2.invertAffineTransform(M_fwd)
        corners_rot = np.array([
            [rx1, ry1, 1.0], [rx2, ry1, 1.0], [rx2, ry2, 1.0], [rx1, ry2, 1.0]
        ], dtype=np.float64)
        corners_base = corners_rot @ M_inv.T
        bx1 = int(math.floor(max(0.0, float(corners_base[:, 0].min()) - 4.0)))
        by1 = int(math.floor(max(0.0, float(corners_base[:, 1].min()) - 4.0)))
        bx2 = int(math.ceil(min(float(bw), float(corners_base[:, 0].max()) + 4.0)))
        by2 = int(math.ceil(min(float(bh), float(corners_base[:, 1].max()) + 4.0)))
        src_patch, _ = self._ensure_loaded_or_crop(path, src_sig, bx1, by1, bx2, by2)
        if src_patch is None:
            return None
        T_base = np.array([[1.0, 0.0, float(bx1)], [0.0, 1.0, float(by1)], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_rot = np.vstack([M_fwd, [0.0, 0.0, 1.0]])
        T_shift = np.array([[1.0, 0.0, -float(rx1)], [0.0, 1.0, -float(ry1)], [0.0, 0.0, 1.0]], dtype=np.float64)
        M_total = (T_shift @ T_rot @ T_base)[:2, :]
        return cv2.warpAffine(
            src_patch, M_total, (w_out, h_out), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
        )

    def _get_or_compute_cluster_patch(self, path, src_sig, bw, bh, rot_deg, mask_bbox, ctx_bbox, cluster_strokes):
        """Compute (or fetch cached) 1:1 full-context repaired patch for one connected stroke cluster."""
        sig = _cluster_signature(src_sig, rot_deg, cluster_strokes)
        cached = self._stroke_patch_cache.get(sig)
        if cached is not None:
            self._stroke_patch_cache.move_to_end(sig)
            return cached

        mx1, my1, mx2, my2 = mask_bbox
        cx1, cy1, cx2, cy2 = ctx_bbox
        ctx_patch = self._extract_rotated_rect_1to1(path, src_sig, bw, bh, rot_deg, cx1, cy1, cx2, cy2)
        if ctx_patch is None:
            return None
        # Apply strokes at true 1:1 full resolution with complete surrounding context (identical to export!)
        repaired_ctx = apply_eraser_strokes_on_bgr(ctx_patch, cluster_strokes, full_size=None, offset=(cx1, cy1))
        del ctx_patch
        # Crop tightly to the modified mask_bbox so cache stays tiny (~few MB)
        rh_c, rw_c = repaired_ctx.shape[:2]
        ty1 = max(0, min(rh_c, my1 - cy1))
        ty2 = max(ty1, min(rh_c, my2 - cy1))
        tx1 = max(0, min(rw_c, mx1 - cx1))
        tx2 = max(tx1, min(rw_c, mx2 - cx1))
        if ty2 <= ty1 or tx2 <= tx1:
            del repaired_ctx
            return None
        tight = np.ascontiguousarray(repaired_ctx[ty1:ty2, tx1:tx2])
        del repaired_ctx
        entry = (cx1 + tx1, cy1 + ty1, cx1 + tx2, cy1 + ty2, tight)

        # Enforce strict byte budget (192MB LRU) so giant diagonal strokes can never OOM a 16GB PC
        nbytes = int(tight.nbytes)
        if nbytes <= _MAX_SINGLE_PATCH_BYTES:
            while self._stroke_patch_cache and (
                len(self._stroke_patch_cache) >= 16
                or self._stroke_cache_bytes + nbytes > _MAX_STROKE_CACHE_BYTES
            ):
                _, old_entry = self._stroke_patch_cache.popitem(last=False)
                self._stroke_cache_bytes = max(0, self._stroke_cache_bytes - int(old_entry[4].nbytes))
            self._stroke_patch_cache[sig] = entry
            self._stroke_cache_bytes += nbytes
        return entry

    def _render_req(self, req):
        gen, path, src_sig, roi_full, (ow, oh), rot_deg, full_size, adj, strokes, need_clean = req
        if ow < 8 or oh < 8:
            return None
        x1, y1, x2, y2 = roi_full
        rw_f = x2 - x1
        rh_f = y2 - y1
        if rw_f < 2.0 or rh_f < 2.0:
            return None

        bw, bh = self._get_base_dims(path, src_sig)
        if bw <= 0 or bh <= 0:
            return None

        fw, fh = int(full_size[0]), int(full_size[1])
        sx_out = ow / rw_f
        sy_out = oh / rh_f
        pad_out = 16 if adj.get("sharpness", 0.0) > 1e-3 else 4
        pad_fx = pad_out / max(1e-4, sx_out)
        pad_fy = pad_out / max(1e-4, sy_out)

        px1 = x1 - pad_fx
        py1 = y1 - pad_fy
        px2 = x2 + pad_fx
        py2 = y2 + pad_fy
        p_ow = ow + 2 * pad_out
        p_oh = oh + 2 * pad_out

        # Extract base clean viewport patch AND composite cached 1:1 stroke patches with 0.0px distortion
        clusters = _group_stroke_clusters(strokes, fw, fh) if strokes else []
        if abs(rot_deg) < 1e-3:
            bx1 = int(math.floor(max(0.0, px1)))
            by1 = int(math.floor(max(0.0, py1)))
            bx2 = int(math.ceil(min(float(bw), px2)))
            by2 = int(math.ceil(min(float(bh), py2)))
            src_patch, _ = self._ensure_loaded_or_crop(path, src_sig, bx1, by1, bx2, by2)
            if src_patch is None:
                return None
            M_sub = np.array([
                [sx_out, 0.0, (bx1 - px1) * sx_out],
                [0.0, sy_out, (by1 - py1) * sy_out],
            ], dtype=np.float64)
            interp = cv2.INTER_AREA if sx_out < 0.85 else cv2.INTER_LINEAR

            clean_qimg = None
            if need_clean:
                clean_full = cv2.warpAffine(
                    src_patch, M_sub, (p_ow, p_oh), flags=interp,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
                )
                clean_qimg = _bgr_to_qimage(clean_full[pad_out:pad_out + oh, pad_out:pad_out + ow])
                del clean_full

            # Composite 1:1 repaired clusters directly into 1:1 src_patch BEFORE resampling (0.0px distortion!)
            if clusters:
                sp_h, sp_w = src_patch.shape[:2]
                for mask_bbox, ctx_bbox, cl_strokes in clusters:
                    mx1, my1, mx2, my2 = mask_bbox
                    if mx2 <= bx1 or mx1 >= bx2 or my2 <= by1 or my1 >= by2:
                        continue
                    entry = self._get_or_compute_cluster_patch(
                        path, src_sig, bw, bh, rot_deg, mask_bbox, ctx_bbox, cl_strokes
                    )
                    if entry is None:
                        continue
                    ex1, ey1, ex2, ey2, tight = entry
                    ix1, iy1 = max(ex1, bx1), max(ey1, by1)
                    ix2, iy2 = min(ex2, bx1 + sp_w), min(ey2, by1 + sp_h)
                    th_i, tw_i = iy2 - iy1, ix2 - ix1
                    if tw_i > 0 and th_i > 0:
                        sub_t = tight[iy1 - ey1:iy2 - ey1, ix1 - ex1:ix2 - ex1]
                        if sub_t.shape[0] == th_i and sub_t.shape[1] == tw_i:
                            src_patch[iy1 - by1:iy2 - by1, ix1 - bx1:ix2 - bx1] = sub_t
                    with self._cond:
                        if self._stopped or gen != self._gen or self._pending_req is not None:
                            return None

            work = cv2.warpAffine(
                src_patch, M_sub, (p_ow, p_oh), flags=interp,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
            )
            del src_patch
        else:
            M_fwd = _build_forward_rot_matrix(bw, bh, rot_deg)
            M_inv = cv2.invertAffineTransform(M_fwd)
            corners_rot = np.array([
                [px1, py1, 1.0], [px2, py1, 1.0], [px2, py2, 1.0], [px1, py2, 1.0]
            ], dtype=np.float64)
            corners_base = corners_rot @ M_inv.T
            bx1 = int(math.floor(max(0.0, float(corners_base[:, 0].min()) - 4.0)))
            by1 = int(math.floor(max(0.0, float(corners_base[:, 1].min()) - 4.0)))
            bx2 = int(math.ceil(min(float(bw), float(corners_base[:, 0].max()) + 4.0)))
            by2 = int(math.ceil(min(float(bh), float(corners_base[:, 1].max()) + 4.0)))
            src_patch, _ = self._ensure_loaded_or_crop(path, src_sig, bx1, by1, bx2, by2)
            if src_patch is None:
                return None
            T_base = np.array([[1.0, 0.0, float(bx1)], [0.0, 1.0, float(by1)], [0.0, 0.0, 1.0]], dtype=np.float64)
            T_rot = np.vstack([M_fwd, [0.0, 0.0, 1.0]])
            T_view = np.array([
                [sx_out, 0.0, -px1 * sx_out],
                [0.0, sy_out, -py1 * sy_out],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            M_total = (T_view @ T_rot @ T_base)[:2, :]
            interp = cv2.INTER_AREA if sx_out < 0.85 else cv2.INTER_LINEAR
            work = cv2.warpAffine(
                src_patch, M_total, (p_ow, p_oh), flags=interp,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
            )
            del src_patch

            with self._cond:
                if self._stopped or gen != self._gen or self._pending_req is not None:
                    return None

            clean_qimg = None
            if need_clean:
                clean_qimg = _bgr_to_qimage(work[pad_out:pad_out + oh, pad_out:pad_out + ow])

            if clusters:
                # Exact affine warp of each 1:1 cluster patch into rotated viewport (BORDER_REPLICATE avoids 1px black seam!)
                for mask_bbox, ctx_bbox, cl_strokes in clusters:
                    mx1, my1, mx2, my2 = mask_bbox
                    if mx2 <= px1 or mx1 >= px2 or my2 <= py1 or my1 >= py2:
                        continue
                    entry = self._get_or_compute_cluster_patch(
                        path, src_sig, bw, bh, rot_deg, mask_bbox, ctx_bbox, cl_strokes
                    )
                    if entry is None:
                        continue
                    ex1, ey1, ex2, ey2, tight = entry
                    M_cl = np.array([
                        [sx_out, 0.0, (ex1 - px1) * sx_out],
                        [0.0, sy_out, (ey1 - py1) * sy_out],
                    ], dtype=np.float64)
                    warped_cl = cv2.warpAffine(
                        tight, M_cl, (p_ow, p_oh), flags=interp,
                        borderMode=cv2.BORDER_REPLICATE
                    )
                    ones_m = np.full(tight.shape[:2], 255, dtype=np.uint8)
                    warped_m = cv2.warpAffine(
                        ones_m, M_cl, (p_ow, p_oh), flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0
                    )
                    work[warped_m > 0] = warped_cl[warped_m > 0]
                    with self._cond:
                        if self._stopped or gen != self._gen or self._pending_req is not None:
                            return None

        sharp_sigma = max(0.8, min(6.0, 1.5 * max(0.6, sx_out * max(full_size) / 2400.0)))
        work = apply_image_adjustments(
            work,
            brightness=int(adj.get("brightness", 0)),
            contrast=float(adj.get("contrast", 1.0)),
            sharpness=float(adj.get("sharpness", 0.0)),
            sharp_sigma=sharp_sigma,
            auto_wb=bool(adj.get("auto_wb", False)),
            wb_gains=adj.get("wb_gains"),
            clahe_strength=float(adj.get("clahe", 0.0)),
        )

        final_crop = work[pad_out:pad_out + oh, pad_out:pad_out + ow]
        disp_qimg = _bgr_to_qimage(final_crop)
        return (gen, roi_full, disp_qimg, clean_qimg)

    def _loop(self):
        while True:
            with self._cond:
                while not self._stopped and self._pending_req is None:
                    # Release stale full-res cache immediately when user switches or clears specimen
                    if self._cached_sig is not None and self._cached_sig != self._src_sig:
                        self._clear_worker_caches()
                    self._cond.wait()
                if self._stopped:
                    self._clear_worker_caches()
                    return
                req = self._pending_req
                self._pending_req = None

            try:
                res = self._render_req(req)
            except Exception:
                res = None

            if res is not None:
                gen, roi_full, disp_qimg, clean_qimg = res
                with self._cond:
                    valid = (not self._stopped) and (gen == self._gen)
                if valid:
                    try:
                        self.tile_ready.emit(gen, roi_full, disp_qimg, clean_qimg)
                    except RuntimeError:
                        return
