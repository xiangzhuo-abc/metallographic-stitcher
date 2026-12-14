import os
import time
import math
import json
import importlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import cv2
from PIL import Image
from stitch_blend import (
    estimate_flat_field,
    compute_tile_gains_from_thumbs,
    blend_tiles_streaming,
)
from analysis_core import (
    apply_wb_and_clahe,
    calc_angle_deg,
    calc_polygon_metrics,
    measure_display_value,
)
from i18n import tr

Image.MAX_IMAGE_PIXELS = None

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
STANDARD_BAR_UM = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]


def list_images(folder_path):
    files = []
    for name in sorted(os.listdir(folder_path)):
        ext = os.path.splitext(name)[1].lower()
        if ext in IMAGE_EXTS:
            full = os.path.join(folder_path, name)
            if os.path.isfile(full):
                files.append(full)
    return files


def discover_sample_folders(path):
    """
    If `path` directly contains >= 2 images, return [path].
    Otherwise, look one level down for subfolders that contain >= 2 images.
    """
    if not os.path.isdir(path):
        return []
    direct = list_images(path)
    if len(direct) >= 2:
        return [os.path.normpath(path)]
    subfolders = []
    for name in sorted(os.listdir(path)):
        sub = os.path.join(path, name)
        if os.path.isdir(sub) and name.lower() not in ('stitched', 'output', '__pycache__'):
            if len(list_images(sub)) >= 2:
                subfolders.append(os.path.normpath(sub))
    return subfolders


def get_image_display_size(path):
    """Return (width, height) matching cv2.imdecode / EXIF-transposed orientation without full pixel decode."""
    with Image.open(path) as im:
        w, h = im.size
        try:
            exif = im.getexif()
            orient = exif.get(274, 1) if exif else 1
            if orient in (5, 6, 7, 8):
                return h, w
        except Exception:
            pass
        return w, h


def imread_unicode(path):
    if not path or not os.path.isfile(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img, quality=95):
    ext = os.path.splitext(path)[1].lower()
    if ext not in IMAGE_EXTS:
        path = path + '.jpg'
        ext = '.jpg'
    h, w = img.shape[:2]
    if ext in ('.jpg', '.jpeg') and (w > 65500 or h > 65500):
        raise RuntimeError(tr("err.jpeg_limit", w=w, h=h))
    if ext in ('.tif', '.tiff'):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(path, compression='tiff_lzw')
        return path
    params = []
    if ext in ('.jpg', '.jpeg'):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    elif ext == '.png':
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(tr("err.save_fail", path=path))
    buf.tofile(path)
    return path


def make_highpass(gray, sigma=25.0):
    g = gray.astype(np.float32)
    h, w = g.shape
    small = cv2.resize(g, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    blur_small = cv2.GaussianBlur(small, (0, 0), sigma / 4.0)
    blur = cv2.resize(blur_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return g - blur


def make_highpass_scaled(gray, scale=0.5, sigma=12.5):
    """Build a compact scaled highpass float32 image (75% less RAM & 4x faster NCC than full-res)."""
    h, w = gray.shape[:2]
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    tiny = cv2.resize(small, (max(1, sw // 4), max(1, sh // 4)), interpolation=cv2.INTER_AREA)
    blur_tiny = cv2.GaussianBlur(tiny, (0, 0), sigma / 4.0)
    blur = cv2.resize(blur_tiny, (sw, sh), interpolation=cv2.INTER_LINEAR)
    return small - blur


def refine_translation_ncc_scaled(hp1, hp2, init_dx_full, init_dy_full, scale=0.5, search_radius_full=24):
    """Run sub-pixel NCC refinement on scaled highpass maps and project offset back to full-res."""
    sr = max(4, int(round(search_radius_full * scale)))
    dx_s, dy_s, ncc = refine_translation_ncc(
        hp1, hp2, init_dx_full * scale, init_dy_full * scale, search_radius=sr
    )
    if ncc <= 0.0:
        return float(init_dx_full), float(init_dy_full), 0.0
    inv = 1.0 / float(scale)
    return float(dx_s * inv), float(dy_s * inv), float(ncc)


def match_pair_phase_correlate(hp1, hp2, scale, w, h):
    """
    FFT phase-correlation fallback for low-texture microscope tiles when SIFT fails to connect components.
    Tests standard phase correlation at 1/2-of-hp resolution and validates strictly via NCC.
    """
    sh, sw = hp1.shape[:2]
    tw = max(64, sw // 2)
    th = max(64, sh // 2)
    a = cv2.resize(hp1, (tw, th), interpolation=cv2.INTER_AREA)
    b = cv2.resize(hp2, (tw, th), interpolation=cv2.INTER_AREA)
    win = cv2.createHanningWindow((tw, th), cv2.CV_32F)
    (shift_x, shift_y), response = cv2.phaseCorrelate(a * win, b * win)
    if response < 0.04:
        return None

    # phaseCorrelate returns (dx, dy) where b shifted by (-dx, -dy) aligns with a; test both signs & cyclic wraps
    base_scale = scale * 0.5
    cands = []
    for sx_s in (shift_x, -shift_x):
        for sy_s in (shift_y, -shift_y):
            for wx in (0.0, -tw if sx_s > 0 else tw):
                for wy in (0.0, -th if sy_s > 0 else th):
                    dx_f = (sx_s + wx) / base_scale
                    dy_f = (sy_s + wy) / base_scale
                    ow = w - abs(dx_f)
                    oh = h - abs(dy_f)
                    if ow > 0.12 * w and oh > 0.12 * h and math.hypot(dx_f, dy_f) > 0.08 * min(w, h):
                        cands.append((dx_f, dy_f))

    best = None
    seen = set()
    for dx_f, dy_f in cands:
        key = (int(round(dx_f / 20.0)), int(round(dy_f / 20.0)))
        if key in seen:
            continue
        seen.add(key)
        dx_r, dy_r, ncc = refine_translation_ncc_scaled(hp1, hp2, dx_f, dy_f, scale=scale, search_radius_full=40)
        if ncc >= 0.35 and (best is None or ncc > best[2]):
            best = (dx_r, dy_r, ncc)
    return best


def extract_sift_clahe(gray, scale=0.25, nfeatures=6000, contrast_thresh=0.015):
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16))
    enh = clahe.apply(small)
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=contrast_thresh)
    kps, desc = sift.detectAndCompute(enh, None)
    pts = np.array([kp.pt for kp in kps], dtype=np.float32) if kps else np.zeros((0, 2), dtype=np.float32)
    return pts, desc


def ransac_translation(pts1, pts2, thresh=4.0, n_iter=600):
    if len(pts1) < 4:
        return None, 0, np.zeros(len(pts1), dtype=bool)
    diffs = pts1 - pts2
    n = len(diffs)
    best_inliers = None
    best_count = 0

    if n <= n_iter:
        indices = np.arange(n)
    else:
        rng = np.random.default_rng(42)
        indices = rng.choice(n, size=n_iter, replace=False)

    t2 = thresh * thresh
    for idx in indices:
        d = diffs[idx]
        dist2 = np.sum((diffs - d) ** 2, axis=1)
        mask = dist2 < t2
        cnt = int(np.sum(mask))
        if cnt > best_count:
            best_count = cnt
            best_inliers = mask

    if best_inliers is None or best_count < 4:
        return None, 0, np.zeros(n, dtype=bool)

    inlier_diffs = diffs[best_inliers]
    est = np.median(inlier_diffs, axis=0)
    dist2 = np.sum((diffs - est) ** 2, axis=1)
    best_inliers = dist2 < t2
    best_count = int(np.sum(best_inliers))
    if best_count >= 4:
        est = np.mean(diffs[best_inliers], axis=0)
    return est, best_count, best_inliers


def refine_translation_ncc(hp1, hp2, init_dx, init_dy, search_radius=24):
    h1, w1 = hp1.shape[:2]
    h2, w2 = hp2.shape[:2]
    dx0 = int(round(init_dx))
    dy0 = int(round(init_dy))

    x1_start = max(0, dx0)
    y1_start = max(0, dy0)
    x1_end = min(w1, dx0 + w2)
    y1_end = min(h1, dy0 + h2)

    ow = x1_end - x1_start
    oh = y1_end - y1_start
    if ow < 2 * search_radius + 64 or oh < 2 * search_radius + 64:
        return float(init_dx), float(init_dy), 0.0

    t_x1_start = x1_start + search_radius
    t_y1_start = y1_start + search_radius
    t_x1_end = x1_end - search_radius
    t_y1_end = y1_end - search_radius

    t_x2_start = t_x1_start - dx0
    t_y2_start = t_y1_start - dy0
    t_x2_end = t_x1_end - dx0
    t_y2_end = t_y1_end - dy0

    if t_x2_start < 0 or t_y2_start < 0 or t_x2_end > w2 or t_y2_end > h2:
        return float(init_dx), float(init_dy), 0.0

    s_x1_start = t_x1_start - search_radius
    s_y1_start = t_y1_start - search_radius
    s_x1_end = t_x1_end + search_radius
    s_y1_end = t_y1_end + search_radius

    templ = hp2[t_y2_start:t_y2_end, t_x2_start:t_x2_end]
    search = hp1[s_y1_start:s_y1_end, s_x1_start:s_x1_end]

    res = cv2.matchTemplate(search, templ, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    mx, my = max_loc

    sub_x, sub_y = float(mx), float(my)
    rh, rw = res.shape
    if 0 < mx < rw - 1:
        v_l, v_c, v_r = res[my, mx - 1], res[my, mx], res[my, mx + 1]
        denom = (v_l - 2 * v_c + v_r)
        if abs(denom) > 1e-9:
            sub_x += 0.5 * (v_l - v_r) / denom
    if 0 < my < rh - 1:
        v_u, v_c, v_d = res[my - 1, mx], res[my, mx], res[my + 1, mx]
        denom = (v_u - 2 * v_c + v_d)
        if abs(denom) > 1e-9:
            sub_y += 0.5 * (v_u - v_d) / denom

    refined_dx = dx0 + (sub_x - search_radius)
    refined_dy = dy0 + (sub_y - search_radius)
    return float(refined_dx), float(refined_dy), float(max_val)


def is_connected(n, edges):
    adj = {i: [] for i in range(n)}
    for e in edges:
        i, j = e[0], e[1]
        adj[i].append(j)
        adj[j].append(i)
    visited = set()
    stack = [0]
    while stack:
        u = stack.pop()
        if u not in visited:
            visited.add(u)
            stack.extend(adj[u])
    return len(visited) == n, visited


def get_components(n, edges):
    adj = {i: [] for i in range(n)}
    for e in edges:
        i, j = e[0], e[1]
        adj[i].append(j)
        adj[j].append(i)
    visited = set()
    comps = []
    for start in range(n):
        if start not in visited:
            comp = []
            stack = [start]
            while stack:
                u = stack.pop()
                if u not in visited:
                    visited.add(u)
                    comp.append(u)
                    stack.extend(adj[u])
            comps.append(comp)
    return comps


def solve_global_positions(n_tiles, edges):
    m = len(edges)
    A = np.zeros((m, n_tiles - 1), dtype=np.float64)
    bx = np.zeros(m, dtype=np.float64)
    by = np.zeros(m, dtype=np.float64)

    for k, (i, j, dx, dy, w) in enumerate(edges):
        sw = math.sqrt(max(w, 1e-6))
        if i > 0:
            A[k, i - 1] = -sw
        if j > 0:
            A[k, j - 1] = sw
        bx[k] = dx * sw
        by[k] = dy * sw

    px, _, _, _ = np.linalg.lstsq(A, bx, rcond=None)
    py, _, _, _ = np.linalg.lstsq(A, by, rcond=None)

    pos = np.zeros((n_tiles, 2), dtype=np.float64)
    pos[1:, 0] = px
    pos[1:, 1] = py

    residuals = []
    for i, j, dx, dy, w in edges:
        ex = (pos[j, 0] - pos[i, 0]) - dx
        ey = (pos[j, 1] - pos[i, 1]) - dy
        residuals.append(math.hypot(ex, ey))

    return pos, residuals


def compute_tile_gains(imgs, pos, edges):
    n = len(imgs)
    h, w = imgs[0].shape[:2]
    gains = np.ones((n, 3), dtype=np.float64)

    obs = []
    observed_tiles = set()
    for i, j, _, _, _ in edges:
        dx = int(round(pos[j, 0] - pos[i, 0]))
        dy = int(round(pos[j, 1] - pos[i, 1]))
        x1_s, y1_s = max(0, dx), max(0, dy)
        x1_e, y1_e = min(w, dx + w), min(h, dy + h)
        if x1_e - x1_s < 50 or y1_e - y1_s < 50:
            continue
        roi1 = imgs[i][y1_s:y1_e:4, x1_s:x1_e:4]
        roi2 = imgs[j][y1_s - dy:y1_e - dy:4, x1_s - dx:x1_e - dx:4]
        m1 = roi1.mean(axis=(0, 1))
        m2 = roi2.mean(axis=(0, 1))
        if np.all(m1 > 10) and np.all(m2 > 10):
            obs.append((i, j, m1, m2))
            observed_tiles.add(i)
            observed_tiles.add(j)

    if not obs:
        return gains

    unobserved = [i for i in range(n) if i not in observed_tiles]
    extra_rows = 1 + len(unobserved)

    for c in range(3):
        A = np.zeros((len(obs) + extra_rows, n), dtype=np.float64)
        b = np.zeros(len(obs) + extra_rows, dtype=np.float64)
        for k, (i, j, m1, m2) in enumerate(obs):
            A[k, i] = -1.0
            A[k, j] = 1.0
            b[k] = math.log(m1[c] / m2[c])
        row_idx = len(obs)
        # Anchor unobserved dark tiles to log(g) = 0
        for u in unobserved:
            A[row_idx, u] = 1.0
            b[row_idx] = 0.0
            row_idx += 1
        # Zero-sum constraint over observed tiles
        for o in observed_tiles:
            A[row_idx, o] = 1.0
        b[row_idx] = 0.0
        log_g, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        g = np.exp(log_g)
        gains[:, c] = np.clip(g, 0.85, 1.15)

    return gains


def make_feather_weight(h, w, power=2.0):
    y = np.minimum(np.arange(h, dtype=np.float32) + 1.0, np.arange(h, 0, -1, dtype=np.float32))
    x = np.minimum(np.arange(w, dtype=np.float32) + 1.0, np.arange(w, 0, -1, dtype=np.float32))
    dist = np.minimum(y[:, None], x[None, :])
    dist = dist / dist.max()
    wmap = np.power(dist, power) + 1e-4
    return wmap.astype(np.float32)


def find_largest_inscribed_rect(valid_mask, step=16):
    """Find largest axis-aligned rectangle strictly inside valid_mask (True)."""
    H, W = valid_mask.shape
    if H < step or W < step:
        return (0, 0, W, H)
    sh = H // step
    sw = W // step
    trimmed = valid_mask[:sh * step, :sw * step]
    small = trimmed.reshape(sh, step, sw, step).all(axis=(1, 3))

    heights = np.zeros(sw, dtype=np.int32)
    best_area = 0
    best_rect = (0, 0, W, H)

    for r in range(sh):
        row = small[r]
        heights = np.where(row, heights + 1, 0)
        stack = []
        for c in range(sw + 1):
            cur_h = int(heights[c]) if c < sw else 0
            start = c
            while stack and stack[-1][1] > cur_h:
                idx, hh = stack.pop()
                area = hh * (c - idx)
                if area > best_area:
                    best_area = area
                    x1 = idx * step
                    x2 = c * step
                    y1 = (r - hh + 1) * step
                    y2 = (r + 1) * step
                    best_rect = (x1, y1, x2, y2)
                start = idx
            stack.append((start, cur_h))

    return best_rect


def match_pair_sift(pts1, desc1, pts2, desc2, scale, w, h, ratio=0.75, min_inliers=8, thresh=4.0):
    if desc1 is None or desc2 is None or len(pts1) < min_inliers or len(pts2) < min_inliers:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for m_pair in matches:
        if len(m_pair) == 2 and m_pair[0].distance < ratio * m_pair[1].distance:
            good.append(m_pair[0])
    if len(good) < min_inliers:
        return None
    p1 = np.array([pts1[m.queryIdx] for m in good], dtype=np.float32)
    p2 = np.array([pts2[m.trainIdx] for m in good], dtype=np.float32)
    est, cnt, _ = ransac_translation(p1, p2, thresh=thresh)
    if est is None or cnt < min_inliers:
        return None
    dx_full = float(est[0] / scale)
    dy_full = float(est[1] / scale)
    ow = w - abs(dx_full)
    oh = h - abs(dy_full)
    if ow <= 0.05 * w or oh <= 0.05 * h:
        return None
    if math.hypot(dx_full, dy_full) < 0.05 * min(w, h):
        return None
    return dx_full, dy_full, cnt


def stitch_folder(
    folder_path,
    out_dir,
    out_format='jpg',
    jpg_quality=95,
    crop_black=False,
    save_preview=True,
    preview_max_dim=2400,
    flat_field=True,
    anti_ghost=True,
    progress_cb=None,
    cancel_check=None,
):
    def emit(pct, msg):
        if progress_cb:
            progress_cb(pct, msg)

    def check_cancel():
        if cancel_check and cancel_check():
            raise InterruptedError(tr("err.cancelled"))

    t0 = time.time()
    files = list_images(folder_path)
    n = len(files)
    if n < 2:
        raise RuntimeError(tr("err.few_imgs", path=folder_path))

    sample_name = os.path.basename(os.path.normpath(folder_path))
    max_workers = min(4, max(2, os.cpu_count() or 4))
    hp_scale = 0.5
    emit(4, f"[{sample_name}] {tr('st.load_feat', n=n)}")

    # Stage 1: Multi-threaded streaming feature extraction (raw full-res images freed immediately!)
    thumbs = [None] * n
    hps = [None] * n
    sift1 = [None] * n
    shapes = [None] * n

    def _extract_one(idx, fp):
        check_cancel()
        img = imread_unicode(fp)
        if img is None:
            raise RuntimeError(tr("err.read_corrupt", name=os.path.basename(fp)))
        ih, iw = img.shape[:2]
        tw = max(64, iw // 8)
        th = max(64, ih // 8)
        thumb = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        del img
        hp = make_highpass_scaled(gray, scale=hp_scale, sigma=12.5)
        s1 = extract_sift_clahe(gray, scale=0.25, nfeatures=2800, contrast_thresh=0.015)
        del gray
        return idx, (ih, iw), thumb, hp, s1

    done_feat = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_extract_one, idx, fp) for idx, fp in enumerate(files)]
        for fut in as_completed(futs):
            check_cancel()
            idx, shp, thumb, hp, s1 = fut.result()
            shapes[idx] = shp
            thumbs[idx] = thumb
            hps[idx] = hp
            sift1[idx] = s1
            done_feat += 1
            emit(4 + int(26 * done_feat / n), f"[{sample_name}] {tr('st.feat_prog', done=done_feat, n=n)}")

    expected_shape = shapes[0]
    for idx, shp in enumerate(shapes):
        if shp != expected_shape:
            eh, ew = expected_shape
            ih, iw = shp
            raise RuntimeError(
                tr("err.size_mismatch", name=os.path.basename(files[idx]), iw=iw, ih=ih, ew=ew, eh=eh)
            )
    h, w = expected_shape

    # Stage 2: Multi-threaded pair matching + sub-pixel NCC refinement
    emit(32, f"[{sample_name}] {tr('st.match_overlap')}")
    refined_map = {}

    def _match_and_refine(pair, sift_src, s_scale, ratio, min_inliers, thresh, ncc_hi, ncc_lo, cnt_lo, sr_full):
        i, j = pair
        check_cancel()
        res = match_pair_sift(
            sift_src[i][0], sift_src[i][1], sift_src[j][0], sift_src[j][1],
            scale=s_scale, w=w, h=h, ratio=ratio, min_inliers=min_inliers, thresh=thresh,
        )
        if res is None:
            return None
        dx_init, dy_init, cnt = res
        dx_ref, dy_ref, ncc = refine_translation_ncc_scaled(
            hps[i], hps[j], dx_init, dy_init, scale=hp_scale, search_radius_full=sr_full
        )
        if ncc >= ncc_hi or (ncc >= ncc_lo and cnt >= cnt_lo):
            weight = max(ncc, 0.1) ** 2 * math.sqrt(cnt)
            return (i, j, dx_ref, dy_ref, weight, ncc, cnt)
        return None

    def _run_pair_batch(pairs, sift_src, s_scale, ratio, min_inliers, thresh, ncc_hi, ncc_lo, cnt_lo, sr_full, p_start, p_span, label):
        total = len(pairs)
        if total == 0:
            return
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(_match_and_refine, pr, sift_src, s_scale, ratio, min_inliers, thresh, ncc_hi, ncc_lo, cnt_lo, sr_full)
                for pr in pairs
            ]
            for fut in as_completed(futs):
                check_cancel()
                r = fut.result()
                if r is not None:
                    i, j, dx_r, dy_r, wt, ncc, cnt = r
                    refined_map[(i, j)] = (dx_r, dy_r, wt, ncc, cnt)
                done += 1
                if done == total or done % max(1, total // 20) == 0:
                    emit(p_start + int(p_span * done / total), f"[{sample_name}] {label} ({done}/{total})")

    # For large scans (n > 28), try sequential-neighbor band first to avoid O(N^2) blowup
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if n > 28:
        near_pairs = [(i, j) for (i, j) in all_pairs if (j - i) <= 12]
        _run_pair_batch(near_pairs, sift1, 0.25, 0.75, 10, 4.0, 0.45, 0.28, 25, 24, 32, 18, tr("st.stage_near"))
        conn_near, _ = is_connected(n, list(refined_map.keys()))
        if conn_near:
            # Estimate coarse positions and only match spatially overlapping candidate pairs
            coarse_edges = [(i, j, v[0], v[1], v[2]) for (i, j), v in refined_map.items()]
            coarse_pos, _ = solve_global_positions(n, coarse_edges)
            spatial_pairs = []
            for (i, j) in all_pairs:
                if (i, j) in refined_map:
                    continue
                if abs(coarse_pos[j, 0] - coarse_pos[i, 0]) < w * 1.15 and abs(coarse_pos[j, 1] - coarse_pos[i, 1]) < h * 1.15:
                    spatial_pairs.append((i, j))
            _run_pair_batch(spatial_pairs, sift1, 0.25, 0.75, 10, 4.0, 0.45, 0.28, 25, 24, 50, 10, tr("st.stage_spatial"))
        else:
            rem_pairs = [pr for pr in all_pairs if pr not in refined_map]
            _run_pair_batch(rem_pairs, sift1, 0.25, 0.75, 10, 4.0, 0.45, 0.28, 25, 24, 50, 10, tr("st.stage_global"))
    else:
        _run_pair_batch(all_pairs, sift1, 0.25, 0.75, 10, 4.0, 0.45, 0.28, 25, 24, 32, 28, tr("st.stage_all"))

    del sift1

    deg = [0] * n
    for (i, j) in refined_map:
        deg[i] += 1
        deg[j] += 1
    connected, _ = is_connected(n, list(refined_map.keys()))
    weak_tiles = {i for i in range(n) if deg[i] < 2}

    if not connected or weak_tiles:
        emit(62, f"[{sample_name}] {tr('st.low_tex_retry')}")
        sift2 = {}

        def _extract_sift2(idx):
            check_cancel()
            img = imread_unicode(files[idx])
            if img is None:
                return idx, (np.zeros((0, 2), dtype=np.float32), None)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            del img
            return idx, extract_sift_clahe(gray, scale=0.5, nfeatures=10000, contrast_thresh=0.008)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for fut in as_completed([pool.submit(_extract_sift2, i) for i in range(n)]):
                check_cancel()
                idx_s, s2 = fut.result()
                sift2[idx_s] = s2

        retry_pairs = [
            (i, j) for (i, j) in all_pairs
            if (i, j) not in refined_map and (not connected or i in weak_tiles or j in weak_tiles)
        ]
        _run_pair_batch(retry_pairs, sift2, 0.5, 0.78, 6, 5.0, 0.35, 0.20, 15, 28, 63, 5, tr("st.stage_retry"))
        del sift2

    # FFT phase-correlation fallback if components remain disconnected
    connected, _ = is_connected(n, list(refined_map.keys()))
    if not connected:
        emit(68, f"[{sample_name}] {tr('st.fft_fallback')}")
        comps = get_components(n, list(refined_map.keys()))
        comp_id = {}
        for cid, comp in enumerate(comps):
            for u in comp:
                comp_id[u] = cid
        cross_pairs = [(i, j) for (i, j) in all_pairs if comp_id[i] != comp_id[j]]

        def _phase_one(pair):
            i, j = pair
            check_cancel()
            res = match_pair_phase_correlate(hps[i], hps[j], hp_scale, w, h)
            if res is None:
                return None
            dx_r, dy_r, ncc = res
            weight = max(ncc, 0.1) ** 2 * 3.0
            return (i, j, dx_r, dy_r, weight, ncc, 10)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for fut in as_completed([pool.submit(_phase_one, pr) for pr in cross_pairs]):
                check_cancel()
                r = fut.result()
                if r is not None:
                    i, j, dx_r, dy_r, wt, ncc, cnt = r
                    if (i, j) not in refined_map or ncc > refined_map[(i, j)][3]:
                        refined_map[(i, j)] = (dx_r, dy_r, wt, ncc, cnt)

    # Release registration highpass buffers early
    del hps

    refined_edges = [(i, j, *vals) for (i, j), vals in sorted(refined_map.items())]
    connected, _ = is_connected(n, refined_edges)
    if not connected:
        comps = get_components(n, refined_edges)
        raise RuntimeError(tr("err.disconnected", n=len(comps)))

    emit(70, f"[{sample_name}] {tr('st.bundle_opt')}")
    active_edges = [(i, j, dx, dy, wt) for (i, j, dx, dy, wt, ncc, cnt) in refined_edges]
    pos, residuals = solve_global_positions(n, active_edges)

    while len(active_edges) > n - 1:
        order = np.argsort(residuals)[::-1]
        pruned = False
        for idx_e in order:
            if residuals[idx_e] <= 5.0:
                break
            test_edges = active_edges[:idx_e] + active_edges[idx_e + 1:]
            ok, _ = is_connected(n, test_edges)
            if ok:
                active_edges = test_edges
                pos, residuals = solve_global_positions(n, active_edges)
                pruned = True
                break
        if not pruned:
            break

    mean_res = float(np.mean(residuals))
    max_res = float(np.max(residuals))
    med_res = float(np.median(residuals))

    min_x = float(np.min(pos[:, 0]))
    min_y = float(np.min(pos[:, 1]))
    pos[:, 0] -= min_x
    pos[:, 1] -= min_y

    canvas_w = int(math.ceil(np.max(pos[:, 0]) + w))
    canvas_h = int(math.ceil(np.max(pos[:, 1]) + h))

    # Stage 3: Flat-field shading correction + low-RAM anti-ghosting streaming blend
    flat_small = None
    if flat_field:
        emit(72, f"[{sample_name}] {tr('st.flat_field')}")
        flat_small = estimate_flat_field(thumbs, min_tiles=4)

    emit(74, f"[{sample_name}] {tr('st.blend_start', w=canvas_w, h=canvas_h)}")
    gains = compute_tile_gains_from_thumbs(thumbs, pos, active_edges, w, h, flat_field_small=flat_small)
    del thumbs

    out, valid = blend_tiles_streaming(
        files=files,
        pos=pos,
        gains=gains,
        h=h,
        w=w,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        imread_fn=imread_unicode,
        flat_field_small=flat_small,
        anti_ghost=anti_ghost,
        progress_cb=lambda done_i, tot_i: emit(74 + int(16 * done_i / max(1, tot_i)), f"[{sample_name}] {tr('st.blend_prog', done=done_i, tot=tot_i)}"),
        cancel_check=check_cancel,
    )
    del flat_small

    tile_boxes = []
    for idx in range(n):
        tile_boxes.append({
            "name": os.path.basename(files[idx]),
            "x": float(pos[idx, 0]),
            "y": float(pos[idx, 1]),
            "w": float(w),
            "h": float(h),
        })

    if crop_black:
        emit(92, f"[{sample_name}] {tr('st.auto_crop')}")
        x1, y1, x2, y2 = find_largest_inscribed_rect(valid, step=16)
        if x2 - x1 > 100 and y2 - y1 > 100:
            out = out[y1:y2, x1:x2]
            canvas_h, canvas_w = out.shape[:2]
            for tb in tile_boxes:
                tb["x"] -= x1
                tb["y"] -= y1
    del valid

    os.makedirs(out_dir, exist_ok=True)
    ext = out_format.lower().lstrip('.')
    if ext not in ('jpg', 'png', 'tif'):
        ext = 'jpg'

    emit(95, f"[{sample_name}] {tr('st.saving')}")
    full_path = os.path.join(out_dir, f"{sample_name}_stitched.{ext}")
    imwrite_unicode(full_path, out, quality=jpg_quality)

    prev_path = None
    if save_preview:
        scale_prev = min(1.0, preview_max_dim / max(canvas_w, canvas_h))
        prev = cv2.resize(out, (max(1, int(canvas_w * scale_prev)), max(1, int(canvas_h * scale_prev))), interpolation=cv2.INTER_AREA)
        prev_path = os.path.join(out_dir, f"{sample_name}_preview.jpg")
        imwrite_unicode(prev_path, prev, quality=90)

    elapsed = time.time() - t0
    emit(100, f"[{sample_name}] {tr('st.done', err=mean_res, s=elapsed)}")

    meta_dict = {
        "sample": sample_name,
        "tiles": n,
        "edges": len(active_edges),
        "mean_err_px": round(mean_res, 3),
        "median_err_px": round(med_res, 3),
        "max_err_px": round(max_res, 3),
        "canvas_w": canvas_w,
        "canvas_h": canvas_h,
        "full_path": full_path,
        "preview_path": prev_path,
        "elapsed_s": round(elapsed, 1),
        "flat_field": bool(flat_field),
        "anti_ghost": bool(anti_ghost),
        "tile_boxes": tile_boxes,
    }
    try:
        meta_path = os.path.join(out_dir, f"{sample_name}_meta.json")
        with open(meta_path, 'w', encoding='utf-8') as mf:
            json.dump(meta_dict, mf, ensure_ascii=False, indent=2)
    except Exception:
        pass
    return meta_dict


def reblend_tiles_from_boxes(
    folder_path,
    tile_boxes,
    out_dir,
    out_format='jpg',
    jpg_quality=95,
    save_preview=True,
    preview_max_dim=2400,
    flat_field=True,
    anti_ghost=True,
    progress_cb=None,
    cancel_check=None,
):
    """
    Fast re-blending using manually nudged tile_boxes coordinates (skips SIFT/NCC registration).
    """
    def emit(pct, msg):
        if progress_cb:
            progress_cb(pct, msg)

    def check_cancel():
        if cancel_check and cancel_check():
            raise InterruptedError(tr("err.cancelled"))

    t0 = time.time()
    sample_name = os.path.basename(os.path.normpath(folder_path))
    files = []
    pos_list = []
    for tb in tile_boxes:
        fp = os.path.join(folder_path, tb["name"])
        if not os.path.isfile(fp):
            raise RuntimeError(tr("err.tile_missing", name=tb['name']))
        files.append(fp)
        pos_list.append([float(tb["x"]), float(tb["y"])])
    n = len(files)
    if n < 2:
        raise RuntimeError(tr("err.reblend_few"))

    pos = np.array(pos_list, dtype=np.float64)
    pos[:, 0] -= float(np.min(pos[:, 0]))
    pos[:, 1] -= float(np.min(pos[:, 1]))

    emit(10, f"[{sample_name}] {tr('st.reblend_thumbs')}")
    thumbs = [None] * n
    shapes = [None] * n

    def _read_thumb(idx, fp):
        check_cancel()
        im = imread_unicode(fp)
        if im is None:
            raise RuntimeError(tr("err.tile_read", name=os.path.basename(fp)))
        ih, iw = im.shape[:2]
        th = cv2.resize(im, (max(64, iw // 8), max(64, ih // 8)), interpolation=cv2.INTER_AREA)
        return idx, (ih, iw), th

    with ThreadPoolExecutor(max_workers=min(4, n)) as pool:
        for fut in as_completed([pool.submit(_read_thumb, i, fp) for i, fp in enumerate(files)]):
            idx_t, shp, th = fut.result()
            shapes[idx_t] = shp
            thumbs[idx_t] = th

    h, w = shapes[0]
    if any(s != (h, w) for s in shapes):
        raise RuntimeError(tr("err.reblend_mismatch"))
    canvas_w = int(math.ceil(np.max(pos[:, 0]) + w))
    canvas_h = int(math.ceil(np.max(pos[:, 1]) + h))

    # Build spatial overlap edges for gain balancing
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = abs(pos[j, 0] - pos[i, 0])
            dy = abs(pos[j, 1] - pos[i, 1])
            if dx < w * 0.95 and dy < h * 0.95:
                edges.append((i, j, pos[j, 0] - pos[i, 0], pos[j, 1] - pos[i, 1], 1.0))

    flat_small = estimate_flat_field(thumbs, min_tiles=4) if flat_field else None
    gains = compute_tile_gains_from_thumbs(thumbs, pos, edges, w, h, flat_field_small=flat_small)
    del thumbs

    emit(25, f"[{sample_name}] {tr('st.reblend_start', w=canvas_w, h=canvas_h)}")
    out, valid = blend_tiles_streaming(
        files=files,
        pos=pos,
        gains=gains,
        h=h,
        w=w,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        imread_fn=imread_unicode,
        flat_field_small=flat_small,
        anti_ghost=anti_ghost,
        progress_cb=lambda di, ti: emit(25 + int(65 * di / max(1, ti)), f"[{sample_name}] {tr('st.reblend_prog', done=di, tot=ti)}"),
        cancel_check=check_cancel,
    )
    del valid, flat_small

    os.makedirs(out_dir, exist_ok=True)
    ext = out_format.lower().lstrip('.')
    if ext not in ('jpg', 'png', 'tif'):
        ext = 'jpg'
    emit(93, f"[{sample_name}] {tr('st.reblend_save')}")
    full_path = os.path.join(out_dir, f"{sample_name}_stitched.{ext}")
    imwrite_unicode(full_path, out, quality=jpg_quality)

    prev_path = None
    if save_preview:
        scale_prev = min(1.0, preview_max_dim / max(canvas_w, canvas_h))
        prev = cv2.resize(out, (max(1, int(canvas_w * scale_prev)), max(1, int(canvas_h * scale_prev))), interpolation=cv2.INTER_AREA)
        prev_path = os.path.join(out_dir, f"{sample_name}_preview.jpg")
        imwrite_unicode(prev_path, prev, quality=90)

    new_boxes = [
        {"name": os.path.basename(files[i]), "x": float(pos[i, 0]), "y": float(pos[i, 1]), "w": float(w), "h": float(h)}
        for i in range(n)
    ]
    elapsed = time.time() - t0
    emit(100, f"[{sample_name}] {tr('st.reblend_done', s=elapsed)}")

    meta_dict = {
        "sample": sample_name,
        "tiles": n,
        "edges": len(edges),
        "mean_err_px": 0.0,
        "median_err_px": 0.0,
        "max_err_px": 0.0,
        "canvas_w": canvas_w,
        "canvas_h": canvas_h,
        "full_path": full_path,
        "preview_path": prev_path,
        "elapsed_s": round(elapsed, 1),
        "flat_field": bool(flat_field),
        "anti_ghost": bool(anti_ghost),
        "tile_boxes": new_boxes,
    }
    try:
        meta_path = os.path.join(out_dir, f"{sample_name}_meta.json")
        with open(meta_path, 'w', encoding='utf-8') as mf:
            json.dump(meta_dict, mf, ensure_ascii=False, indent=2)
    except Exception:
        pass
    return meta_dict


# ==================== POST-PROCESSING & EXPORT HELPERS ====================

def apply_image_adjustments(
    img_bgr,
    brightness=0,
    contrast=1.0,
    sharpness=0.0,
    sharp_sigma=1.5,
    auto_wb=False,
    wb_gains=None,
    clahe_strength=0.0,
):
    """Non-destructive Auto-WB, LAB-CLAHE, brightness (-50..50), contrast (0.5..2.0), sharpness (0..2.0)."""
    out = img_bgr
    if auto_wb or float(clahe_strength) > 1e-3:
        out = apply_wb_and_clahe(out, auto_wb=bool(auto_wb), wb_gains=wb_gains, clahe_strength=float(clahe_strength))
    if brightness != 0 or abs(contrast - 1.0) > 1e-3:
        beta = brightness + 128.0 * (1.0 - contrast)
        lut = np.clip(np.round(np.arange(256, dtype=np.float32) * contrast + beta), 0, 255).astype(np.uint8)
        out = cv2.LUT(out, lut)
    if sharpness > 1e-3:
        blur = cv2.GaussianBlur(out, (0, 0), max(0.8, float(sharp_sigma)))
        out = cv2.addWeighted(out, 1.0 + sharpness, blur, -sharpness, 0)
    return out


def get_rotated_bounds(w, h, angle_deg):
    """
    Exact output (nw, nh) matching rotate_image_bound for any angle including 0/90/180/270.
    Shared by preview coordinate mapping and full-res export to guarantee 0px discrepancy.
    """
    a_mod = round(angle_deg) % 360
    if abs(angle_deg - round(angle_deg)) < 1e-3 and a_mod in (0, 90, 180, 270):
        if a_mod in (0, 180):
            return int(w), int(h)
        return int(h), int(w)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    nw = int(math.ceil(h * sin_a + w * cos_a))
    nh = int(math.ceil(h * cos_a + w * sin_a))
    return nw, nh


def rotate_image_bound(img_bgr, angle_deg, keep_size=False):
    """Rotate image by angle_deg (counter-clockwise positive). Clean black fill for borders."""
    h, w = img_bgr.shape[:2]
    a_mod = round(angle_deg) % 360
    if abs(angle_deg - round(angle_deg)) < 1e-3 and a_mod in (0, 90, 180, 270):
        if a_mod == 0:
            return img_bgr
        if a_mod == 90:
            return cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if a_mod == 180:
            return cv2.rotate(img_bgr, cv2.ROTATE_180)
        return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)

    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    if not keep_size:
        nw, nh = get_rotated_bounds(w, h, angle_deg)
        M[0, 2] += (nw / 2.0) - cx
        M[1, 2] += (nh / 2.0) - cy
    else:
        nw, nh = w, h
    return cv2.warpAffine(img_bgr, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def choose_auto_scale_bar_um(img_width_px, um_per_px):
    """Pick a standard metallographic scale bar length (~14% of image width)."""
    target_um = img_width_px * um_per_px * 0.14
    return min(STANDARD_BAR_UM, key=lambda c: abs(c - target_um))


def resolve_scale_bar_um(img_width_px, um_per_px, requested_um=0):
    """
    Resolve an accurate physical bar length (um) that fits strictly within [20px, 0.45 * img_width_px].
    Never silently clamps bar pixel width without updating the physical label.
    Returns (bar_um, bar_px_float) or (0, 0.0) if invalid.
    """
    if um_per_px <= 0 or img_width_px <= 0:
        return 0, 0.0
    min_px = 20.0
    max_px = img_width_px * 0.45

    if requested_um > 0:
        px = requested_um / um_per_px
        if min_px <= px <= max_px:
            return requested_um, px

    # Auto-pick best standard candidate that fits strictly within [min_px, max_px]
    valid_cands = [c for c in STANDARD_BAR_UM if min_px <= (c / um_per_px) <= max_px]
    if valid_cands:
        target_um = requested_um if requested_um > 0 else (img_width_px * um_per_px * 0.14)
        best = min(valid_cands, key=lambda c: abs(c - target_um))
        return best, best / um_per_px

    # Fallback: pick nearest standard value even for extreme magnifications, keeping true ratio
    best = choose_auto_scale_bar_um(img_width_px, um_per_px)
    return best, best / um_per_px


def format_length_um(length_um, ascii_only=False):
    unit_um = "um" if ascii_only else "μm"
    if length_um >= 1000.0:
        val = length_um / 1000.0
        return f"{val:.2f} mm" if abs(val - round(val)) > 0.01 else f"{int(round(val))} mm"
    return f"{length_um:.1f} {unit_um}" if length_um < 100 and abs(length_um - round(length_um)) > 0.05 else f"{int(round(length_um))} {unit_um}"


def hex_to_rgb(hex_color, default=(20, 20, 22)):
    """Parse '#RRGGBB' into (R, G, B) tuple."""
    if not isinstance(hex_color, str):
        return default
    s = hex_color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return default
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return default


def hex_to_bgr(hex_color, default=(22, 20, 20)):
    r, g, b = hex_to_rgb(hex_color, (default[2], default[1], default[0]))
    return (b, g, r)


def is_light_rgb(rgb):
    r, g, b = rgb
    return (0.299 * r + 0.587 * g + 0.114 * b) > 145.0


def draw_scale_bar_on_bgr(
    img_bgr,
    um_per_px,
    bar_um=0,
    position="br",
    style="card",
    color=None,
    custom_pos=None,
):
    """
    Burn an accurate publication-grade metallographic scale bar in-place onto BGR image.
    position:   'br' | 'bl' | 'tr' | 'tl' (used when custom_pos is None)
    style:      'card' (plate + ink) | 'dark' | 'light' | 'nobg' (ink + auto-contrast halo)
    color:      optional '#RRGGBB' hex ink color (overrides default black/white ink)
    custom_pos: optional (rx, ry) normalized top-left anchor in [0, 1] relative to (w - box_w, h - box_h)
    """
    if um_per_px <= 0:
        return img_bgr
    h, w = img_bgr.shape[:2]
    resolved_um, bar_px_f = resolve_scale_bar_um(w, um_per_px, bar_um)
    if resolved_um <= 0 or bar_px_f < 8 or bar_px_f > w * 0.85:
        return img_bgr
    bar_px = int(round(bar_px_f))

    margin = max(16, int(min(w, h) * 0.025))
    bar_h = max(6, int(min(w, h) * 0.006))
    font_scale = max(0.55, min(w, h) / 1600.0)
    thickness = max(1, int(round(font_scale * 2.0)))

    label = format_length_um(resolved_um, ascii_only=False)
    font = _load_cjk_font(int(round(font_scale * 26)))
    if font is not None:
        from PIL import ImageDraw
        dummy = Image.new("RGB", (4, 4))
        d0 = ImageDraw.Draw(dummy)
        bbox = d0.textbbox((0, 0), label, font=font)
        tw = max(1, bbox[2] - bbox[0])
        th = max(1, bbox[3] - bbox[1])
    else:
        label = format_length_um(resolved_um, ascii_only=True)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

    pad_x = max(12, int(margin * 0.55))
    pad_y = max(8, int(margin * 0.42))
    box_w = max(bar_px, tw) + pad_x * 2
    box_h = th + bar_h + pad_y * 3
    if box_w > w - 4 or box_h > h - 4:
        return img_bgr

    if custom_pos is not None and len(custom_pos) == 2:
        rx = max(0.0, min(1.0, float(custom_pos[0])))
        ry = max(0.0, min(1.0, float(custom_pos[1])))
        x1 = int(round(rx * max(0, w - box_w)))
        y1 = int(round(ry * max(0, h - box_h)))
    else:
        if "l" in position:
            x1 = min(w - box_w, margin)
        else:
            x1 = max(0, w - margin - box_w)
        if "t" in position:
            y1 = min(h - box_h, margin)
        else:
            y1 = max(0, h - margin - box_h)
    x1 = max(0, min(w - box_w, x1))
    y1 = max(0, min(h - box_h, y1))
    x2 = x1 + box_w
    y2 = y1 + box_h

    bx1 = x1 + (box_w - bar_px) // 2
    by2 = y2 - pad_y
    by1 = by2 - bar_h
    tx = x1 + (box_w - tw) // 2
    ty = by1 - pad_y

    if color:
        fg_rgb = hex_to_rgb(color)
        fg_bgr = (fg_rgb[2], fg_rgb[1], fg_rgb[0])
        fg_is_light = is_light_rgb(fg_rgb)
    else:
        fg_rgb = (248, 248, 246) if style == "light" else (20, 20, 22)
        fg_bgr = (fg_rgb[2], fg_rgb[1], fg_rgb[0])
        fg_is_light = (style == "light")

    def _put_sb_text(target_bgr):
        if font is not None:
            from PIL import ImageDraw
            text_y_top = by1 - pad_y - th
            stroke_w = max(2, thickness)
            halo_pad = (stroke_w + 2) if style != "card" else 4
            px1_t = max(0, tx - halo_pad)
            py1_t = max(0, text_y_top - halo_pad)
            px2_t = min(w, tx + tw + halo_pad)
            py2_t = min(h, text_y_top + th + halo_pad)
            if px2_t > px1_t and py2_t > py1_t:
                patch = Image.fromarray(cv2.cvtColor(target_bgr[py1_t:py2_t, px1_t:px2_t], cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(patch)
                draw_x = tx - px1_t - bbox[0]
                draw_y = text_y_top - py1_t - bbox[1]
                if style == "card":
                    draw.text((draw_x, draw_y), label, font=font, fill=fg_rgb)
                else:
                    halo_rgb = (20, 20, 22) if fg_is_light else (248, 248, 246)
                    draw.text(
                        (draw_x, draw_y), label, font=font, fill=fg_rgb,
                        stroke_width=stroke_w, stroke_fill=halo_rgb,
                    )
                target_bgr[py1_t:py2_t, px1_t:px2_t] = cv2.cvtColor(np.array(patch), cv2.COLOR_RGB2BGR)
        else:
            if style != "card":
                halo_bgr = (20, 20, 22) if fg_is_light else (248, 248, 246)
                cv2.putText(target_bgr, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, halo_bgr, max(2, thickness + 2), cv2.LINE_AA)
            cv2.putText(target_bgr, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, fg_bgr, thickness, cv2.LINE_AA)

    if style == "card":
        roi = img_bgr[y1:y2, x1:x2]
        # Use dark plate automatically if ink is very light (e.g. white/yellow), otherwise crisp lab-white plate
        plate_bgr = (24, 24, 28) if fg_is_light else (252, 252, 250)
        border_bgr = (210, 210, 215) if fg_is_light else (35, 35, 35)
        plate = np.full_like(roi, plate_bgr)
        cv2.addWeighted(plate, 0.90, roi, 0.10, 0, roi)
        cv2.rectangle(img_bgr, (x1, y1), (x2 - 1, y2 - 1), border_bgr, max(1, thickness // 2))
        cv2.rectangle(img_bgr, (bx1, by1), (bx1 + bar_px, by2), fg_bgr, -1)
        _put_sb_text(img_bgr)
    else:
        halo = (20, 20, 22) if fg_is_light else (248, 248, 246)
        bar_halo = max(1, thickness // 4)
        cv2.rectangle(img_bgr, (bx1 - bar_halo, by1 - bar_halo), (bx1 + bar_px + bar_halo, by2 + bar_halo), halo, -1)
        cv2.rectangle(img_bgr, (bx1, by1), (bx1 + bar_px, by2), fg_bgr, -1)
        _put_sb_text(img_bgr)
    return img_bgr


def transform_point_on_rotate(x, y, w, h, delta_deg, dst_size=None):
    """
    Transform a point (x, y) from an image of size (w, h) rotated by delta_deg (CCW positive)
    into a target canvas of size dst_size=(nw, nh) (defaults to get_rotated_bounds(w, h, delta_deg)).
    Passing the true target bounds from the unrotated base size guarantees 0.0px cumulative drift!
    """
    nw, nh = dst_size if dst_size is not None else get_rotated_bounds(w, h, delta_deg)
    a_mod = round(delta_deg) % 360
    if abs(delta_deg - round(delta_deg)) < 1e-3 and a_mod in (0, 90, 180, 270) and dst_size is None:
        if a_mod == 0:
            return float(x), float(y)
        if a_mod == 90:
            return float(y), float(w - x)
        if a_mod == 180:
            return float(w - x), float(h - y)
        return float(h - y), float(x)

    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), delta_deg, 1.0)
    M[0, 2] += (nw / 2.0) - cx
    M[1, 2] += (nh / 2.0) - cy
    nx = M[0, 0] * x + M[0, 1] * y + M[0, 2]
    ny = M[1, 0] * x + M[1, 1] * y + M[1, 2]
    return float(nx), float(ny)


def normalize_measurement(m, default_idx=1):
    """Normalize a dict or 4-tuple into a full measurement dict (supports line | angle | circle | polygon)."""
    if isinstance(m, dict):
        kind = str(m.get("kind") or "line")
        pts_raw = m.get("points")
        pts = [(float(p[0]), float(p[1])) for p in pts_raw if len(p) >= 2] if isinstance(pts_raw, (list, tuple)) else []
        x1 = float(m.get("x1", pts[0][0] if pts else 0.0))
        y1 = float(m.get("y1", pts[0][1] if pts else 0.0))
        x2 = float(m.get("x2", pts[-1][0] if pts else x1))
        y2 = float(m.get("y2", pts[-1][1] if pts else y1))
        prefix = {"angle": "∠", "circle": "C", "polygon": "S"}.get(kind, "L")
        out = {
            "kind": kind,
            "x1": x1, "y1": y1,
            "x2": x2, "y2": y2,
            "points": pts,
            "label": str(m.get("label") or f"{prefix}{default_idx}"),
            "color": str(m.get("color") or "#B8661B"),
            "style": str(m.get("style") or "ticks"),       # ticks | arrows | dots | dashed
            "width": max(0.5, min(3.0, float(m.get("width", 1.0)))),
            "visible": bool(m.get("visible", True)),
            "show_name": bool(m.get("show_name", True)),
        }
        return out
    x1, y1, x2, y2 = m
    return {
        "kind": "line",
        "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
        "points": [],
        "label": f"L{default_idx}",
        "color": "#B8661B",
        "style": "ticks",
        "width": 1.0,
        "visible": True,
        "show_name": True,
    }


_FONT_CACHE = {}


def _load_cjk_font(pixel_size, weight="normal"):
    """Load a crisp Windows CJK TrueType font via Pillow (cached by size and weight: light | normal | bold)."""
    sz = max(12, int(pixel_size))
    w_key = str(weight or "normal").lower()
    if w_key not in ("light", "normal", "bold"):
        w_key = "normal"
    cache_key = (sz, w_key)
    if cache_key in _FONT_CACHE:
        return _FONT_CACHE[cache_key]
    from PIL import ImageFont
    if w_key == "light":
        candidates = [
            r"C:\Windows\Fonts\msyhl.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simsun.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
        ]
    elif w_key == "bold":
        candidates = [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simsun.ttc",
        ]
    else:
        candidates = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simsun.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\msyhbd.ttc",
        ]
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                font = ImageFont.truetype(fp, sz)
                _FONT_CACHE[cache_key] = font
                return font
            except Exception:
                pass
    _FONT_CACHE[cache_key] = None
    return None


def _draw_unicode_label_box(img_bgr, text, mx, my, line_t, font_scale, text_t, border_rgb=(184, 102, 27)):
    """Render a crisp dark-plated label box onto img_bgr in-place, uniformly using Pillow TrueType when available."""
    h, w = img_bgr.shape[:2]
    pad = max(5, line_t * 3)
    border_bgr = (border_rgb[2], border_rgb[1], border_rgb[0])

    font = _load_cjk_font(int(round(font_scale * 24)))
    if font is not None:
        from PIL import ImageDraw
        dummy = Image.new("RGB", (4, 4))
        d0 = ImageDraw.Draw(dummy)
        bbox = d0.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        box_w = tw + pad * 2
        box_h = th + pad * 2
        rx1 = max(2, min(max(2, w - box_w - 2), mx - box_w // 2))
        ry1 = max(2, min(max(2, h - box_h - 2), my - box_h - pad // 2))
        rx2 = min(w - 1, rx1 + box_w)
        ry2 = min(h - 1, ry1 + box_h)
        bw, bh = rx2 - rx1, ry2 - ry1
        if bw > 4 and bh > 4:
            patch = Image.new("RGB", (bw, bh), (26, 24, 24))
            draw = ImageDraw.Draw(patch)
            draw.rectangle([0, 0, bw - 1, bh - 1], outline=border_rgb, width=max(1, line_t // 2))
            draw.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=(245, 242, 236))
            img_bgr[ry1:ry2, rx1:rx2] = cv2.cvtColor(np.array(patch), cv2.COLOR_RGB2BGR)
            return

    # Fallback ASCII OpenCV path if no TrueType font installed
    safe_text = text.replace("μm", "um")
    if not safe_text.isascii():
        safe_text = safe_text.encode("ascii", "ignore").decode("ascii") or "L"
    (tw, th), _ = cv2.getTextSize(safe_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_t)
    box_w = tw + pad * 2
    box_h = th + pad * 2
    rx1 = max(2, min(max(2, w - box_w - 2), mx - box_w // 2))
    ry1 = max(2, min(max(2, h - box_h - 2), my - box_h - pad // 2))
    rx2 = min(w - 1, rx1 + box_w)
    ry2 = min(h - 1, ry1 + box_h)
    cv2.rectangle(img_bgr, (rx1, ry1), (rx2, ry2), (24, 24, 26), -1)
    cv2.rectangle(img_bgr, (rx1, ry1), (rx2, ry2), border_bgr, max(1, line_t // 2))
    cv2.putText(img_bgr, safe_text, (rx1 + pad, ry2 - pad), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (245, 242, 236), text_t, cv2.LINE_AA)


def _draw_dashed_line_bgr(img_bgr, p1, p2, color, thickness, dash_len=14, gap_len=10):
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1.0:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    pos = 0.0
    step = max(2.0, float(dash_len + gap_len))
    while pos < dist:
        seg_end = min(dist, pos + dash_len)
        a = (int(round(x1 + ux * pos)), int(round(y1 + uy * pos)))
        b = (int(round(x1 + ux * seg_end)), int(round(y1 + uy * seg_end)))
        cv2.line(img_bgr, a, b, color, thickness, cv2.LINE_AA)
        pos += step


def _draw_arrowhead_bgr(img_bgr, tail_pt, tip_pt, color, halo, lt, style="solid"):
    tx, ty = float(tail_pt[0]), float(tail_pt[1])
    x, y = float(tip_pt[0]), float(tip_pt[1])
    dist = math.hypot(x - tx, y - ty)
    if dist < 3.0:
        return
    ux, uy = (x - tx) / dist, (y - ty) / dist
    head_len = max(10.0, min(dist * 0.4, lt * 6.0 + 6.0))
    head_w = head_len * 0.36
    bx, by = x - ux * head_len, y - uy * head_len
    px, py = -uy * head_w, ux * head_w
    p_tip = (int(round(x)), int(round(y)))
    p_l = (int(round(bx + px)), int(round(by + py)))
    p_r = (int(round(bx - px)), int(round(by - py)))
    if style == "open":
        cv2.line(img_bgr, p_tip, p_l, halo, lt + 2, cv2.LINE_AA)
        cv2.line(img_bgr, p_tip, p_r, halo, lt + 2, cv2.LINE_AA)
        cv2.line(img_bgr, p_tip, p_l, color, lt, cv2.LINE_AA)
        cv2.line(img_bgr, p_tip, p_r, color, lt, cv2.LINE_AA)
    else:
        pts = np.array([p_tip, p_l, p_r], dtype=np.int32)
        cv2.polylines(img_bgr, [pts], True, halo, max(1, lt), cv2.LINE_AA)
        cv2.fillConvexPoly(img_bgr, pts, color, cv2.LINE_AA)


def draw_measurements_on_bgr(img_bgr, measurements, um_per_px=0.0):
    """Burn visible measurements (line | angle | circle | polygon) onto BGR image in-place at full resolution."""
    if not measurements:
        return img_bgr
    h, w = img_bgr.shape[:2]
    base_lt = max(1.2, min(w, h) / 1050.0)
    font_scale = max(0.50, min(w, h) / 1750.0)
    text_t = max(1, int(round(font_scale * 1.9)))

    for idx, raw_m in enumerate(measurements, 1):
        m = normalize_measurement(raw_m, idx)
        if not m["visible"]:
            continue
        kind = m["kind"]
        rgb = hex_to_rgb(m["color"], (184, 102, 27))
        bgr = (rgb[2], rgb[1], rgb[0])
        halo = (18, 18, 20) if is_light_rgb(rgb) else (245, 245, 243)
        line_t = max(1, int(round(base_lt * m["width"])))
        tag = m["label"]
        show_name = m.get("show_name", True)
        val_part = measure_display_value(m, um_per_px, format_length_um, ascii_only=False)
        lbl = f"{tag}: {val_part}" if show_name else val_part

        if kind == "angle":
            pts = m.get("points") or []
            if len(pts) < 3:
                continue
            xs_a = [p[0] for p in pts[:3]]
            ys_a = [p[1] for p in pts[:3]]
            if max(xs_a) < 0 or min(xs_a) > w or max(ys_a) < 0 or min(ys_a) > h:
                continue
            p1 = (int(round(pts[0][0])), int(round(pts[0][1])))
            pv = (int(round(pts[1][0])), int(round(pts[1][1])))
            p3 = (int(round(pts[2][0])), int(round(pts[2][1])))
            for a_pt, b_pt in ((pv, p1), (pv, p3)):
                cv2.line(img_bgr, a_pt, b_pt, halo, line_t + 2, cv2.LINE_AA)
                cv2.line(img_bgr, a_pt, b_pt, bgr, line_t, cv2.LINE_AA)
            r_dot = max(3, int(round(line_t * 2.0 + 1)))
            for pt_v in (p1, pv, p3):
                cv2.circle(img_bgr, pt_v, r_dot + 1, halo, -1, cv2.LINE_AA)
                cv2.circle(img_bgr, pt_v, r_dot, bgr, -1, cv2.LINE_AA)
            # Draw interior angle arc
            a1 = math.degrees(math.atan2(pts[0][1] - pts[1][1], pts[0][0] - pts[1][0]))
            a2 = math.degrees(math.atan2(pts[2][1] - pts[1][1], pts[2][0] - pts[1][0]))
            diff = (a2 - a1) % 360.0
            if diff > 180.0:
                a1, a2 = a2, a1
                diff = 360.0 - diff
            arc_r = int(round(max(16.0, min(
                math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]),
                math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]),
            ) * 0.28)))
            cv2.ellipse(img_bgr, pv, (arc_r, arc_r), 0.0, a1, a1 + diff, halo, line_t + 2, cv2.LINE_AA)
            cv2.ellipse(img_bgr, pv, (arc_r, arc_r), 0.0, a1, a1 + diff, bgr, line_t, cv2.LINE_AA)
            mid_ang = math.radians(a1 + diff * 0.5)
            lx = int(round(pts[1][0] + math.cos(mid_ang) * (arc_r + max(24, line_t * 14))))
            ly = int(round(pts[1][1] + math.sin(mid_ang) * (arc_r + max(24, line_t * 14))))
            _draw_unicode_label_box(img_bgr, lbl, lx, ly, line_t, font_scale, text_t, border_rgb=rgb)
            continue

        if kind == "circle":
            cx, cy = m["x1"], m["y1"]
            r_px = math.hypot(m["x2"] - cx, m["y2"] - cy)
            if r_px < 2.0 or cx + r_px < 0 or cx - r_px > w or cy + r_px < 0 or cy - r_px > h:
                continue
            pc = (int(round(cx)), int(round(cy)))
            ri = max(2, int(round(r_px)))
            cv2.circle(img_bgr, pc, ri, halo, line_t + 2, cv2.LINE_AA)
            cv2.circle(img_bgr, pc, ri, bgr, line_t, cv2.LINE_AA)
            # Subtle crosshair at center
            cr = max(4, line_t * 4)
            cv2.line(img_bgr, (pc[0] - cr, pc[1]), (pc[0] + cr, pc[1]), bgr, max(1, line_t), cv2.LINE_AA)
            cv2.line(img_bgr, (pc[0], pc[1] - cr), (pc[0], pc[1] + cr), bgr, max(1, line_t), cv2.LINE_AA)
            _draw_unicode_label_box(img_bgr, lbl, pc[0], max(4, pc[1] - ri - 6), line_t, font_scale, text_t, border_rgb=rgb)
            continue

        if kind == "polygon":
            pts = m.get("points") or []
            if len(pts) < 3:
                continue
            arr = np.array([(int(round(px)), int(round(py))) for (px, py) in pts], dtype=np.int32)
            # Soft translucent polygon fill
            bx1, by1 = max(0, int(arr[:, 0].min())), max(0, int(arr[:, 1].min()))
            bx2, by2 = min(w, int(arr[:, 0].max()) + 1), min(h, int(arr[:, 1].max()) + 1)
            if bx2 <= bx1 or by2 <= by1:
                continue
            sub = img_bgr[by1:by2, bx1:bx2]
            overlay = sub.copy()
            rel_arr = arr - np.array([[bx1, by1]], dtype=np.int32)
            cv2.fillPoly(overlay, [rel_arr], bgr)
            cv2.addWeighted(overlay, 0.16, sub, 0.84, 0, sub)
            cv2.polylines(img_bgr, [arr], True, halo, line_t + 2, cv2.LINE_AA)
            cv2.polylines(img_bgr, [arr], True, bgr, line_t, cv2.LINE_AA)
            _, _, (cent_x, cent_y) = calc_polygon_metrics(pts)
            _draw_unicode_label_box(img_bgr, lbl, int(round(cent_x)), int(round(cent_y)), line_t, font_scale, text_t, border_rgb=rgb)
            continue

        # Default: line
        x1, y1, x2, y2 = m["x1"], m["y1"], m["x2"], m["y2"]
        if max(x1, x2) < 0 or min(x1, x2) > w or max(y1, y2) < 0 or min(y1, y2) > h:
            continue

        tick_len = max(6, int(round(line_t * 4.5 + 3)))
        style = m["style"]
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        dist_px = math.hypot(x2 - x1, y2 - y1)

        if style == "dashed":
            d_len = max(8, line_t * 6)
            g_len = max(6, line_t * 4)
            _draw_dashed_line_bgr(img_bgr, p1, p2, halo, line_t + 2, d_len, g_len)
            _draw_dashed_line_bgr(img_bgr, p1, p2, bgr, line_t, d_len, g_len)
        else:
            cv2.line(img_bgr, p1, p2, halo, line_t + 2, cv2.LINE_AA)
            cv2.line(img_bgr, p1, p2, bgr, line_t, cv2.LINE_AA)

        if dist_px > 2:
            if style == "arrows":
                _draw_arrowhead_bgr(img_bgr, p2, p1, bgr, halo, line_t, style="solid")
                _draw_arrowhead_bgr(img_bgr, p1, p2, bgr, halo, line_t, style="solid")
            elif style == "dots":
                r_dot = max(3, int(round(line_t * 2.2 + 1)))
                for pt in (p1, p2):
                    cv2.circle(img_bgr, pt, r_dot + 1, halo, -1, cv2.LINE_AA)
                    cv2.circle(img_bgr, pt, r_dot, bgr, -1, cv2.LINE_AA)
            else:
                nx, ny = -(y2 - y1) / dist_px * tick_len, (x2 - x1) / dist_px * tick_len
                for (px, py) in ((x1, y1), (x2, y2)):
                    a = (int(round(px - nx)), int(round(py - ny)))
                    b = (int(round(px + nx)), int(round(py + ny)))
                    cv2.line(img_bgr, a, b, halo, line_t + 2, cv2.LINE_AA)
                    cv2.line(img_bgr, a, b, bgr, line_t, cv2.LINE_AA)

        mx, my = int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0))
        _draw_unicode_label_box(img_bgr, lbl, mx, my, line_t, font_scale, text_t, border_rgb=rgb)

    return img_bgr


def normalize_annotation(a):
    """Normalize an annotation dict into a full annotation dict."""
    kind = str(a.get("kind", "text"))
    x = float(a.get("x", 0.0))
    y = float(a.get("y", 0.0))
    fw = str(a.get("font_weight", "normal")).lower()
    if fw not in ("light", "normal", "bold"):
        fw = "normal"
    return {
        "kind": kind,
        "x": x,
        "y": y,
        "tx": float(a.get("tx", x)),
        "ty": float(a.get("ty", y)),
        "text": str(a.get("text", "")),
        "color": str(a.get("color", "#F5C518")),
        "font_scale": max(0.4, min(4.0, float(a.get("font_scale", 1.0)))),
        "font_weight": fw,
        "scale_x": max(0.3, min(4.0, float(a.get("scale_x", 1.0)))),
        "scale_y": max(0.3, min(4.0, float(a.get("scale_y", 1.0)))),
        "bg": bool(a.get("bg", True)),
        "arrow_style": str(a.get("arrow_style", "solid")),   # solid | open | dashed | dot
        "line_width": max(0.5, min(3.0, float(a.get("line_width", 1.0)))),
        "visible": bool(a.get("visible", True)),
    }


def _inpaint_roi_with_texture(roi, mask, r_px):
    """
    Scheme A (Vectorized): Texture-detail-preserving inpainting (pure OpenCV + NumPy).
    1. Reconstruct smooth low-frequency illumination/color via Telea inpainting.
    2. Harvest real high-frequency grain/microstructure texture from the clean surrounding ring.
    3. Synthesize seamless high-frequency detail via fast vectorized tiled shift-sampling + feathered blend.
    """
    orig_alpha = None
    if roi.ndim == 3 and roi.shape[2] == 4:
        orig_alpha = roi[:, :, 3]
        roi = roi[:, :, :3]
    rh, rw = roi.shape[:2]
    inp_r = max(3, min(15, int(round(r_px * 0.45)) + 3))
    base = cv2.inpaint(roi, mask, inp_r, cv2.INPAINT_TELEA)

    ring_rad = max(5, min(41, int(round(r_px * 1.4)) | 1))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_rad, ring_rad))
    dilated = cv2.dilate(mask, k_dil)
    ring_mask = (dilated > 0) & (mask == 0)
    ring_ys, ring_xs = np.where(ring_mask)
    if len(ring_ys) < 24:
        return np.dstack([base, orig_alpha]) if orig_alpha is not None else base

    blur_sigma = max(1.5, min(6.0, r_px * 0.22))
    roi_f = roi.astype(np.float32)
    low_f = cv2.GaussianBlur(roi_f, (0, 0), blur_sigma)
    hf_src = roi_f - low_f

    mask_ys, mask_xs = np.where(mask > 0)
    n_mask = len(mask_ys)
    if n_mask == 0:
        return np.dstack([base, orig_alpha]) if orig_alpha is not None else base

    rng = np.random.default_rng((rw * 73856093) ^ (rh * 19349663) ^ (n_mask * 83492791))
    hf_patch = np.zeros_like(roi_f)

    # Vectorized high-frequency grain sampling + subtle micro-correlation smoothing (50x faster than nested Python loops!)
    sel = rng.integers(0, len(ring_ys), size=n_mask)
    hf_patch[mask_ys, mask_xs] = hf_src[ring_ys[sel], ring_xs[sel]]
    # Light 3x3 smoothing gives natural micro-grain spatial coherence without blurring
    hf_patch = cv2.GaussianBlur(hf_patch, (3, 3), 0.75) * 1.25

    feath_k = max(3, min(15, int(round(r_px * 0.25)) | 1))
    alpha = cv2.GaussianBlur((mask > 0).astype(np.float32), (feath_k, feath_k), 0)
    if roi_f.ndim == 3:
        alpha = alpha[:, :, None]
        hard_m = (mask > 0)[:, :, None]
    else:
        hard_m = (mask > 0)

    out_f = base.astype(np.float32) + hf_patch * alpha * 0.85
    blended = np.where(hard_m, out_f, roi_f)
    res_u8 = np.clip(blended, 0, 255).astype(np.uint8)
    return np.dstack([res_u8, orig_alpha]) if orig_alpha is not None else res_u8


def _split_polyline_chunks(pts, max_span):
    """Split a long polyline into overlapping sub-polylines whose bounding box span <= max_span."""
    if len(pts) <= 1:
        return [pts]
    dense = [pts[0]]
    for p1 in pts[1:]:
        p0 = dense[-1]
        seg_span = max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]))
        if seg_span > max_span:
            n_sub = int(math.ceil(seg_span / float(max_span)))
            for k in range(1, n_sub + 1):
                dense.append((
                    int(round(p0[0] + (p1[0] - p0[0]) * k / n_sub)),
                    int(round(p0[1] + (p1[1] - p0[1]) * k / n_sub)),
                ))
        else:
            dense.append(p1)

    chunks = []
    cur = [dense[0]]
    min_x = max_x = dense[0][0]
    min_y = max_y = dense[0][1]
    for pt in dense[1:]:
        nmin_x, nmax_x = min(min_x, pt[0]), max(max_x, pt[0])
        nmin_y, nmax_y = min(min_y, pt[1]), max(max_y, pt[1])
        if max(nmax_x - nmin_x, nmax_y - nmin_y) > max_span and len(cur) >= 2:
            chunks.append(cur)
            # Overlap last point so segments stay seamlessly connected
            cur = [cur[-1], pt]
            min_x, max_x = min(cur[0][0], pt[0]), max(cur[0][0], pt[0])
            min_y, max_y = min(cur[0][1], pt[1]), max(cur[0][1], pt[1])
        else:
            cur.append(pt)
            min_x, max_x, min_y, max_y = nmin_x, nmax_x, nmin_y, nmax_y
    if cur:
        chunks.append(cur)
    return chunks


def compute_stroke_context_pad(pts, r_px, mode, img_w, img_h):
    """
    Scale-invariant context padding so preview (2400px), deep-zoom HD, and full-res export (15000px+)
    feed LaMa/inpaint the exact same surrounding-context-to-mask ratio.
    """
    if not pts:
        return 64
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span_w = (max(xs) - min(xs)) + 2 * r_px
    span_h = (max(ys) - min(ys)) + 2 * r_px
    max_box = max(span_w, span_h)
    if mode == "lama":
        pad = max(64, int(round(r_px * 3.5)) + 32, int(round(max_box * 0.55)))
        return min(pad, max(64, max(img_w, img_h) // 2))
    pad = max(16, int(round(r_px * 2.0)) + 12)
    return min(pad, max(32, max(img_w, img_h) // 3))


def _rasterize_stroke_on_mask(mask, rel_pts, r_px):
    if len(rel_pts) == 1:
        cv2.circle(mask, rel_pts[0], r_px, 255, -1)
    else:
        arr = np.array(rel_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(mask, [arr], False, 255, max(1, r_px * 2))
        cv2.circle(mask, rel_pts[0], r_px, 255, -1)
        cv2.circle(mask, rel_pts[-1], r_px, 255, -1)


def _apply_coalesced_lama_run(out, run_items, w, h, ai_mod, use_lama, cancel_check=None, progress_cb=None):
    """
    Coalesce consecutive LaMa strokes into spatially connected mask components and tiled active windows.
    Eliminates redundant multi-pass 512x512 inference on overlapping brush dabs (6-15x faster, sharper grain)
    while preventing adjacent un-erased pixels from bleeding into LaMa context.
    """
    n = len(run_items)
    if n == 0:
        return

    # 1. Union-find tight spatial connected components
    boxes = []
    for pts, r_px in run_items:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        boxes.append((min(xs) - r_px, min(ys) - r_px, max(xs) + r_px, max(ys) + r_px, r_px))

    parent = list(range(n))

    def _find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        ai = boxes[i]
        for j in range(i + 1, n):
            aj = boxes[j]
            prox = max(64, ai[4], aj[4])
            if not (ai[2] + prox < aj[0] or aj[2] + prox < ai[0] or ai[3] + prox < aj[1] or aj[3] + prox < ai[1]):
                ra, rb = _find(i), _find(j)
                if ra != rb:
                    parent[rb] = ra

    comp_map = {}
    for i in range(n):
        comp_map.setdefault(_find(i), []).append(i)

    # 2. Prepare rasterized masks & active tile lists upfront for accurate progress
    comp_plans = []
    total_tiles = 0
    for idxs in comp_map.values():
        if cancel_check and cancel_check():
            raise InterruptedError(tr("err.cancelled"))
        cx1 = max(0, min(boxes[i][0] for i in idxs) - 2)
        cy1 = max(0, min(boxes[i][1] for i in idxs) - 2)
        cx2 = min(w, max(boxes[i][2] for i in idxs) + 2)
        cy2 = min(h, max(boxes[i][3] for i in idxs) + 2)
        cw, ch = cx2 - cx1, cy2 - cy1
        if cw <= 0 or ch <= 0:
            continue
        max_r = max(boxes[i][4] for i in idxs)
        comp_mask = np.zeros((ch, cw), dtype=np.uint8)
        for i in idxs:
            pts, r_px = run_items[i]
            rel_pts = [(px - cx1, py - cy1) for (px, py) in pts]
            _rasterize_stroke_on_mask(comp_mask, rel_pts, r_px)
        if not np.any(comp_mask):
            continue

        tile_core = max(960, min(1600, int(round(max_r * 6.5))))
        if cw <= tile_core and ch <= tile_core:
            active_cells = [(0, 0, cw, ch)]
            overlap_w = 0
        else:
            step = max(640, int(round(tile_core * 0.88)))
            overlap_w = min(72, max(28, (tile_core - step) // 2))
            active_cells = []
            y_pos = 0
            while y_pos < ch:
                gy2 = min(ch, y_pos + tile_core)
                gy1 = max(0, gy2 - tile_core)
                x_pos = 0
                while x_pos < cw:
                    gx2 = min(cw, x_pos + tile_core)
                    gx1 = max(0, gx2 - tile_core)
                    if np.any(comp_mask[gy1:gy2, gx1:gx2]):
                        active_cells.append((gx1, gy1, gx2, gy2))
                    if gx2 >= cw:
                        break
                    x_pos += step
                if gy2 >= ch:
                    break
                y_pos += step
        if active_cells:
            comp_plans.append((cx1, cy1, cx2, cy2, max_r, overlap_w, comp_mask, active_cells))
            total_tiles += len(active_cells)

    done_tiles = 0
    for cx1, cy1, cx2, cy2, max_r, overlap_w, comp_mask, active_cells in comp_plans:
        ch, cw = comp_mask.shape[:2]
        done_mask = np.zeros((ch, cw), dtype=np.uint8) if overlap_w > 0 else None
        for gx1, gy1, gx2, gy2 in active_cells:
            if cancel_check and cancel_check():
                raise InterruptedError(tr("err.cancelled"))
            done_tiles += 1
            if progress_cb and total_tiles > 0:
                progress_cb(done_tiles, total_tiles)

            cell_m = comp_mask[gy1:gy2, gx1:gx2]
            ys, xs = np.where(cell_m > 0)
            if ys.size == 0:
                continue

            tx1 = cx1 + gx1 + int(xs.min())
            tx2 = cx1 + gx1 + int(xs.max()) + 1
            ty1 = cy1 + gy1 + int(ys.min())
            ty2 = cy1 + gy1 + int(ys.max()) + 1
            box_span = max(tx2 - tx1, ty2 - ty1)
            pad = min(
                max(64, int(round(max_r * 3.0)) + 32, int(round(box_span * 0.45))),
                max(64, max(w, h) // 3),
            )
            rx1 = max(0, tx1 - pad)
            ry1 = max(0, ty1 - pad)
            rx2 = min(w, tx2 + pad)
            ry2 = min(h, ty2 + pad)
            rw, rh = rx2 - rx1, ry2 - ry1
            if rw <= 8 or rh <= 8:
                comp_mask[gy1:gy2, gx1:gx2] = 0
                continue

            # Copy all remaining un-inpainted comp_mask pixels inside ROI so dirty neighbor cells never bleed in
            roi_mask = np.zeros((rh, rw), dtype=np.uint8)
            ix1, iy1 = max(rx1, cx1), max(ry1, cy1)
            ix2, iy2 = min(rx2, cx2), min(ry2, cy2)
            if ix2 > ix1 and iy2 > iy1:
                roi_mask[iy1 - ry1:iy2 - ry1, ix1 - rx1:ix2 - rx1] = comp_mask[iy1 - cy1:iy2 - cy1, ix1 - cx1:ix2 - cx1]
            if not np.any(roi_mask):
                comp_mask[gy1:gy2, gx1:gx2] = 0
                continue

            roi = out[ry1:ry2, rx1:rx2]
            if use_lama and ai_mod is not None:
                try:
                    repaired = ai_mod.lama_inpaint_roi(roi, roi_mask)
                except Exception as e:
                    print(f"[AI Inpaint fallback -> Scheme A]: {e}")
                    repaired = _inpaint_roi_with_texture(roi, roi_mask, max_r)
            else:
                repaired = _inpaint_roi_with_texture(roi, roi_mask, max_r)

            # Commit core cell pixels, cross-fading smoothly across any overlap band already repaired by prior tiles
            core_m = (comp_mask[ty1 - cy1:ty2 - cy1, tx1 - cx1:tx2 - cx1] > 0)
            rep_core = repaired[ty1 - ry1:ty2 - ry1, tx1 - rx1:tx2 - rx1]
            dst_core = out[ty1:ty2, tx1:tx2]
            if done_mask is not None:
                done_core = done_mask[ty1 - cy1:ty2 - cy1, tx1 - cx1:tx2 - cx1]
                ov_m = core_m & (done_core > 0)
                if np.any(ov_m):
                    new_m = core_m & (done_core == 0)
                    if np.any(new_m):
                        dist_new = cv2.distanceTransform((~new_m).astype(np.uint8), cv2.DIST_L2, 3)
                        w_new = np.clip(1.0 - dist_new / float(max(1, overlap_w)), 0.0, 1.0)
                        if dst_core.ndim == 3:
                            w_new = w_new[:, :, None]
                        blended = np.clip(
                            rep_core.astype(np.float32) * w_new + dst_core.astype(np.float32) * (1.0 - w_new),
                            0, 255,
                        ).astype(np.uint8)
                        dst_core[core_m] = blended[core_m]
                    # If cell only contained overlap pixels, keep already-repaired pixels untouched
                else:
                    dst_core[core_m] = rep_core[core_m]
                done_core[core_m] = 255
                # Retain an overlap_w feather strip along non-boundary right/bottom tile cuts for next neighbor tile
                clear_x2 = (gx2 - overlap_w) if gx2 < cw else gx2
                clear_y2 = (gy2 - overlap_w) if gy2 < ch else gy2
                if clear_x2 > gx1 and clear_y2 > gy1:
                    comp_mask[gy1:clear_y2, gx1:clear_x2] = 0
            else:
                dst_core[core_m] = rep_core[core_m]
                comp_mask[gy1:gy2, gx1:gx2] = 0


def apply_eraser_strokes_on_bgr(img_bgr, strokes, full_size=None, offset=(0.0, 0.0), cancel_check=None, progress_cb=None):
    """
    Apply non-destructive eraser strokes onto img_bgr (returns a modified copy if strokes exist).
    Each stroke: {'mode': 'inpaint'|'lama'|'color', 'radius': float_full_px, 'color': '#RRGGBB', 'points': [(fx, fy), ...]}
    full_size: (full_w, full_h) when img_bgr is a downscaled preview; None for 1:1 full-res.
    offset: (ox, oy) crop offset in full-res coords to subtract from stroke points.
    """
    if not strokes:
        return img_bgr
    out = img_bgr.copy()
    h, w = out.shape[:2]
    ox, oy = float(offset[0]), float(offset[1])
    if full_size is not None and full_size[0] > 0 and full_size[1] > 0:
        sx = w / float(full_size[0])
        sy = h / float(full_size[1])
        sr = (sx + sy) * 0.5
    else:
        sx = sy = sr = 1.0

    # Probe optional AI inpaint module once before iterating strokes
    ai_mod = None
    use_lama = False
    if any(str(st.get("mode", "")) == "lama" for st in strokes):
        try:
            ai_mod = importlib.import_module("ai_inpaint")
            use_lama = ai_mod.is_lama_available()
        except Exception:
            ai_mod = None
            use_lama = False

    # Pre-filter visible strokes and group consecutive 'lama' runs for coalesced batching
    parsed = []
    for st in strokes:
        pts_raw = st.get("points") or []
        if not pts_raw:
            continue
        mode = str(st.get("mode", "inpaint"))
        r_px = max(1, int(round(float(st.get("radius", 30.0)) * sr)))
        pts = [(int(round((px - ox) * sx)), int(round((py - oy) * sy))) for (px, py) in pts_raw]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if max(xs) + r_px < 0 or min(xs) - r_px >= w or max(ys) + r_px < 0 or min(ys) - r_px >= h:
            continue
        parsed.append((mode, st, pts, r_px))

    idx = 0
    total_parsed = len(parsed)
    while idx < total_parsed:
        if cancel_check and cancel_check():
            raise InterruptedError(tr("err.cancelled"))
        mode, st, pts, r_px = parsed[idx]

        # Coalesce runs of >= 2 consecutive LaMa strokes into spatial tiled batches (6-15x faster!)
        if mode == "lama":
            run_end = idx + 1
            while run_end < total_parsed and parsed[run_end][0] == "lama":
                run_end += 1
            if run_end - idx >= 2:
                run_items = [(parsed[k][2], parsed[k][3]) for k in range(idx, run_end)]
                if progress_cb is not None and not (idx == 0 and run_end == total_parsed):
                    run_start = idx
                    run_span = run_end - idx
                    sub_cb = lambda dt, tt, s=run_start, sp=run_span, tp=total_parsed: progress_cb(
                        min(s + sp, s + max(1, int(round(sp * float(dt) / float(max(1, tt)))))), tp
                    )
                else:
                    sub_cb = progress_cb
                _apply_coalesced_lama_run(
                    out, run_items, w, h, ai_mod, use_lama,
                    cancel_check=cancel_check, progress_cb=sub_cb,
                )
                idx = run_end
                continue

        idx += 1
        if progress_cb and total_parsed > 0:
            progress_cb(idx, total_parsed)

        if mode == "color":
            bgr = hex_to_bgr(st.get("color", "#FFFFFF"), (255, 255, 255))
            if len(pts) == 1:
                cv2.circle(out, pts[0], r_px, bgr, -1, cv2.LINE_AA)
            else:
                arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(out, [arr], False, bgr, max(1, r_px * 2), cv2.LINE_AA)
                cv2.circle(out, pts[0], r_px, bgr, -1, cv2.LINE_AA)
                cv2.circle(out, pts[-1], r_px, bgr, -1, cv2.LINE_AA)
        elif mode == "lama":
            # Scale-invariant LaMa inpainting: never shatter a local blob stroke into tiny chunks at full-res!
            max_span = max(640, int(round(r_px * 14.0)))
            for chunk in _split_polyline_chunks(pts, max_span=max_span):
                if cancel_check and cancel_check():
                    raise InterruptedError(tr("err.cancelled"))
                cxs = [p[0] for p in chunk]
                cys = [p[1] for p in chunk]
                pad = compute_stroke_context_pad(chunk, r_px, "lama", w, h)
                rx1 = max(0, min(cxs) - r_px - pad)
                ry1 = max(0, min(cys) - r_px - pad)
                rx2 = min(w, max(cxs) + r_px + pad)
                ry2 = min(h, max(cys) + r_px + pad)
                rw, rh = rx2 - rx1, ry2 - ry1
                if rw <= 8 or rh <= 8:
                    continue

                roi = out[ry1:ry2, rx1:rx2]
                mask = np.zeros((rh, rw), dtype=np.uint8)
                rel_pts = [(px - rx1, py - ry1) for (px, py) in chunk]
                _rasterize_stroke_on_mask(mask, rel_pts, r_px)

                if not np.any(mask):
                    continue
                if use_lama and ai_mod is not None:
                    try:
                        out[ry1:ry2, rx1:rx2] = ai_mod.lama_inpaint_roi(roi, mask)
                    except Exception as e:
                        print(f"[AI Inpaint fallback -> Scheme A]: {e}")
                        out[ry1:ry2, rx1:rx2] = _inpaint_roi_with_texture(roi, mask, r_px)
                else:
                    out[ry1:ry2, rx1:rx2] = _inpaint_roi_with_texture(roi, mask, r_px)
        else:
            # Scale-invariant native-resolution texture-inpaint
            max_span = max(760, int(round(r_px * 14.0)))
            for chunk in _split_polyline_chunks(pts, max_span=max_span):
                if cancel_check and cancel_check():
                    raise InterruptedError(tr("err.cancelled"))
                cxs = [p[0] for p in chunk]
                cys = [p[1] for p in chunk]
                pad = compute_stroke_context_pad(chunk, r_px, "inpaint", w, h)
                rx1 = max(0, min(cxs) - r_px - pad)
                ry1 = max(0, min(cys) - r_px - pad)
                rx2 = min(w, max(cxs) + r_px + pad)
                ry2 = min(h, max(cys) + r_px + pad)
                rw, rh = rx2 - rx1, ry2 - ry1
                if rw <= 2 or rh <= 2:
                    continue

                roi = out[ry1:ry2, rx1:rx2]
                mask = np.zeros((rh, rw), dtype=np.uint8)
                rel_pts = [(px - rx1, py - ry1) for (px, py) in chunk]
                _rasterize_stroke_on_mask(mask, rel_pts, r_px)

                if not np.any(mask):
                    continue
                out[ry1:ry2, rx1:rx2] = _inpaint_roi_with_texture(roi, mask, r_px)
    return out


def _draw_pillow_text_badge(img_bgr, text, cx, cy, rgb_color, pixel_size, with_bg=True, circle_badge=False, scale_x=1.0, scale_y=1.0, font_weight="normal"):
    """Draw crisp Unicode text (or circular number/letter badge) onto img_bgr in-place via Pillow, supporting X/Y scaling and weight."""
    if not text:
        return
    h, w = img_bgr.shape[:2]
    sx = max(0.3, min(4.0, float(scale_x)))
    sy = max(0.3, min(4.0, float(scale_y)))
    font = _load_cjk_font(pixel_size, weight=font_weight)
    if font is None:
        # Fallback to OpenCV ASCII
        safe = text if text.isascii() else text.encode("ascii", "ignore").decode("ascii") or "?"
        fs = max(0.5, pixel_size / 26.0)
        w_mult = 0.7 if font_weight == "light" else (1.45 if font_weight == "bold" else 1.0)
        thk = max(1, int(round(fs * 1.6 * w_mult)))
        (tw, th), _ = cv2.getTextSize(safe, cv2.FONT_HERSHEY_SIMPLEX, fs, thk)
        bgr = (rgb_color[2], rgb_color[1], rgb_color[0])
        halo = (20, 20, 22) if is_light_rgb(rgb_color) else (248, 248, 246)
        tx = max(2, min(w - tw - 2, int(round(cx - tw / 2.0))))
        ty = max(th + 2, min(h - 2, int(round(cy + th / 2.0))))
        cv2.putText(img_bgr, safe, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, halo, thk + 2, cv2.LINE_AA)
        cv2.putText(img_bgr, safe, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, bgr, thk, cv2.LINE_AA)
        return

    from PIL import ImageDraw
    dummy = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    d0 = ImageDraw.Draw(dummy)
    bbox = d0.textbbox((0, 0), text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])

    light_fg = is_light_rgb(rgb_color)
    stroke_w = max(1, int(round(pixel_size / 18.0)))
    halo_rgb = (20, 20, 22) if light_fg else (248, 248, 246)

    if circle_badge and with_bg:
        rad = max(int(round(max(tw, th) * 0.72)) + 4, int(round(pixel_size * 0.78)))
        bw = bh = rad * 2 + 6
        patch = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(patch)
        fill_rgba = (rgb_color[0], rgb_color[1], rgb_color[2], 235)
        border_rgba = (halo_rgb[0], halo_rgb[1], halo_rgb[2], 240)
        text_rgb = (20, 20, 22) if light_fg else (250, 250, 248)
        draw.ellipse([2, 2, bw - 3, bh - 3], fill=fill_rgba, outline=border_rgba, width=max(2, stroke_w))
        tx = (bw - tw) / 2.0 - bbox[0]
        ty = (bh - th) / 2.0 - bbox[1]
        draw.text((tx, ty), text, font=font, fill=text_rgb + (255,))
    else:
        pad_x = max(8, int(round(pixel_size * 0.42)))
        pad_y = max(5, int(round(pixel_size * 0.28)))
        bw = tw + pad_x * 2 + stroke_w * 2
        bh = th + pad_y * 2 + stroke_w * 2
        patch = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(patch)
        if with_bg:
            bg_rgba = (22, 22, 26, 212) if light_fg else (250, 250, 248, 222)
            bd_rgba = (rgb_color[0], rgb_color[1], rgb_color[2], 235)
            r_corner = max(4, int(round(pixel_size * 0.22)))
            draw.rounded_rectangle([1, 1, bw - 2, bh - 2], radius=r_corner, fill=bg_rgba, outline=bd_rgba, width=max(1, stroke_w))
            tx = pad_x + stroke_w - bbox[0]
            ty = pad_y + stroke_w - bbox[1]
            draw.text((tx, ty), text, font=font, fill=rgb_color + (255,))
        else:
            tx = pad_x + stroke_w - bbox[0]
            ty = pad_y + stroke_w - bbox[1]
            draw.text(
                (tx, ty), text, font=font, fill=rgb_color + (255,),
                stroke_width=max(1, stroke_w), stroke_fill=halo_rgb + (225,),
            )

    if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
        bw = max(4, int(round(bw * sx)))
        bh = max(4, int(round(bh * sy)))
        patch = patch.resize((bw, bh), Image.Resampling.LANCZOS)

    rx1 = int(round(cx - bw / 2.0))
    ry1 = int(round(cy - bh / 2.0))
    rx2, ry2 = rx1 + bw, ry1 + bh
    cx1, cy1 = max(0, rx1), max(0, ry1)
    cx2, cy2 = min(w, rx2), min(h, ry2)
    if cx2 <= cx1 or cy2 <= cy1:
        return

    # Alpha-composite clipped patch onto img_bgr
    arr = np.array(patch)[(cy1 - ry1):(cy2 - ry1), (cx1 - rx1):(cx2 - rx1)]
    alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
    fg_bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
    roi = img_bgr[cy1:cy2, cx1:cx2].astype(np.float32)
    img_bgr[cy1:cy2, cx1:cx2] = np.clip(fg_bgr * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)


def draw_annotations_on_bgr(img_bgr, annotations):
    """Burn visible vector annotations (text, number, letter, arrow) onto BGR image in-place at full resolution."""
    if not annotations:
        return img_bgr
    h, w = img_bgr.shape[:2]
    base_px = max(16, int(round(min(w, h) / 46.0)))
    base_line = max(1.2, min(w, h) / 1050.0)

    for raw_a in annotations:
        a = normalize_annotation(raw_a)
        if not a["visible"]:
            continue
        kind = a["kind"]
        x, y = a["x"], a["y"]
        tx, ty = a["tx"], a["ty"]
        px_size = max(13, int(round(base_px * a["font_scale"])))
        cull_pad = max(200.0, float(px_size) * max(a["scale_x"], a["scale_y"]) * 4.0)
        if max(x, tx) < -cull_pad or min(x, tx) > w + cull_pad or max(y, ty) < -cull_pad or min(y, ty) > h + cull_pad:
            continue

        rgb = hex_to_rgb(a["color"], (245, 197, 24))
        bgr = (rgb[2], rgb[1], rgb[0])
        halo = (20, 20, 22) if is_light_rgb(rgb) else (248, 248, 246)

        if kind == "arrow":
            lt = max(1, int(round(base_line * a["line_width"])))
            astyle = a["arrow_style"]
            p_tail = (int(round(tx)), int(round(ty)))
            p_tip = (int(round(x)), int(round(y)))
            dist = math.hypot(x - tx, y - ty)
            if dist > 4.0:
                if astyle == "dashed":
                    d_len = max(8, lt * 6)
                    g_len = max(6, lt * 4)
                    _draw_dashed_line_bgr(img_bgr, p_tail, p_tip, halo, lt + 2, d_len, g_len)
                    _draw_dashed_line_bgr(img_bgr, p_tail, p_tip, bgr, lt, d_len, g_len)
                    _draw_arrowhead_bgr(img_bgr, p_tail, p_tip, bgr, halo, lt, style="solid")
                elif astyle == "dot":
                    cv2.line(img_bgr, p_tail, p_tip, halo, lt + 2, cv2.LINE_AA)
                    cv2.line(img_bgr, p_tail, p_tip, bgr, lt, cv2.LINE_AA)
                    r_dot = max(3, int(round(lt * 2.4 + 2)))
                    cv2.circle(img_bgr, p_tip, r_dot + 1, halo, -1, cv2.LINE_AA)
                    cv2.circle(img_bgr, p_tip, r_dot, bgr, -1, cv2.LINE_AA)
                else:
                    cv2.line(img_bgr, p_tail, p_tip, halo, lt + 2, cv2.LINE_AA)
                    cv2.line(img_bgr, p_tail, p_tip, bgr, lt, cv2.LINE_AA)
                    _draw_arrowhead_bgr(img_bgr, p_tail, p_tip, bgr, halo, lt, style=astyle)
            if a["text"]:
                _draw_pillow_text_badge(
                    img_bgr, a["text"], tx, ty, rgb, px_size,
                    with_bg=a["bg"], circle_badge=False,
                    scale_x=a["scale_x"], scale_y=a["scale_y"],
                    font_weight=a["font_weight"],
                )
        elif kind in ("number", "letter"):
            _draw_pillow_text_badge(
                img_bgr, a["text"], x, y, rgb, px_size,
                with_bg=a["bg"], circle_badge=True,
                scale_x=a["scale_x"], scale_y=a["scale_y"],
                font_weight=a["font_weight"],
            )
        else:
            _draw_pillow_text_badge(
                img_bgr, a["text"], x, y, rgb, px_size,
                with_bg=a["bg"], circle_badge=False,
                scale_x=a["scale_x"], scale_y=a["scale_y"],
                font_weight=a["font_weight"],
            )
    return img_bgr


def _detect_valid_crop_on_bgr(img_bgr):
    """Fast auto-valid crop rectangle (x1, y1, x2, y2) directly on an already-loaded (and rotated) BGR image."""
    fh, fw = img_bgr.shape[:2]
    max_d = max(fw, fh)
    if max_d > 1600:
        sc = 1600.0 / max_d
        small = cv2.resize(img_bgr, (max(1, int(round(fw * sc))), max(1, int(round(fh * sc)))), interpolation=cv2.INTER_AREA)
    else:
        small = img_bgr
    dark = (np.sum(small.astype(np.int16), axis=2) <= 18).astype(np.uint8)
    ph, pw = dark.shape
    num_labels, labels = cv2.connectedComponents(dark, connectivity=4)
    if num_labels > 1:
        border_lut = np.zeros(num_labels, dtype=bool)
        border_lut[labels[0, :]] = True
        border_lut[labels[-1, :]] = True
        border_lut[labels[:, 0]] = True
        border_lut[labels[:, -1]] = True
        border_lut[0] = False
        valid = ~border_lut[labels]
    else:
        valid = np.ones((ph, pw), dtype=bool)
    x1, y1, x2, y2 = find_largest_inscribed_rect(valid, step=8)
    if x2 - x1 > 20 and y2 - y1 > 20:
        sx, sy = float(fw) / max(1.0, float(pw)), float(fh) / max(1.0, float(ph))
        return (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
    return None


def export_processed_fullres(
    src_path,
    dst_path,
    brightness=0,
    contrast=1.0,
    sharpness=0.0,
    auto_wb=False,
    wb_gains=None,
    clahe_strength=0.0,
    rotation_deg=0.0,
    crop_rect=None,
    auto_crop=False,
    measurements=None,
    show_scale_bar=False,
    um_per_px=0.0,
    scale_bar_um=0,
    scale_bar_pos="br",
    scale_bar_style="card",
    scale_bar_color=None,
    scale_bar_custom_pos=None,
    eraser_strokes=None,
    annotations=None,
    jpg_quality=95,
    cancel_check=None,
    progress_cb=None,
):
    """Apply all non-destructive edits, eraser strokes & annotations to full-res image and save efficiently."""
    def _chk():
        if cancel_check and cancel_check():
            raise InterruptedError(tr("err.cancelled"))

    def _prog(pct, msg):
        if progress_cb:
            try:
                progress_cb(int(max(0, min(100, pct))), str(msg))
            except Exception:
                pass

    _chk()
    _prog(5, tr("exp.stage_read"))
    img = imread_unicode(src_path)
    if img is None:
        raise RuntimeError(tr("err.src_missing", path=src_path))
    _chk()

    if abs(rotation_deg) > 1e-3:
        _prog(12, tr("exp.stage_adjust"))
        img = rotate_image_bound(img, rotation_deg)
        _chk()

    # Single-pass auto-WB gains & auto-valid crop directly on loaded full-res image (avoids 3x PNG decode!)
    if auto_wb and wb_gains is None:
        from analysis_core import compute_wb_gains
        wb_gains = compute_wb_gains(img)
    if crop_rect is None and auto_crop:
        crop_rect = _detect_valid_crop_on_bgr(img)
        _chk()

    # Scale-compensate sharpness sigma so 200MP export visually matches 2400px preview
    full_max = max(img.shape[:2])
    sharp_sigma = min(6.0, 1.5 * max(1.0, full_max / 2400.0))

    adj_meas_orig = list(measurements or [])
    adj_meas = list(adj_meas_orig)
    adj_annots_orig = list(annotations or [])
    adj_annots = [normalize_annotation(a) for a in adj_annots_orig]
    strokes = list(eraser_strokes or [])

    def _inpaint_prog(cur, tot):
        pct = 18 + int(round(52.0 * float(cur) / float(max(1, tot))))
        _prog(pct, tr("exp.stage_inpaint", cur=cur, tot=tot))

    if crop_rect is not None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in crop_rect]
        x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
        y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
        if x2 - x1 > 10 and y2 - y1 > 10:
            pad = int(math.ceil(sharp_sigma * 3)) + 4
            px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
            px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
            if strokes:
                # Expand sub-image to include complete context boxes of any strokes intersecting the crop
                for st in strokes:
                    spts = st.get("points") or []
                    if not spts:
                        continue
                    r_f = int(math.ceil(float(st.get("radius", 30.0))))
                    sxs = [p[0] for p in spts]
                    sys_ = [p[1] for p in spts]
                    if max(sxs) + r_f < x1 or min(sxs) - r_f > x2 or max(sys_) + r_f < y1 or min(sys_) - r_f > y2:
                        continue
                    spad = compute_stroke_context_pad(spts, r_f, str(st.get("mode", "inpaint")), w, h)
                    px1 = min(px1, max(0, int(math.floor(min(sxs))) - r_f - spad))
                    py1 = min(py1, max(0, int(math.floor(min(sys_))) - r_f - spad))
                    px2 = max(px2, min(w, int(math.ceil(max(sxs))) + r_f + spad))
                    py2 = max(py2, min(h, int(math.ceil(max(sys_))) + r_f + spad))
            # .copy() detaches view so `del img` immediately releases the full 600MB+ source array!
            sub = img[py1:py2, px1:px2].copy()
            del img
            if strokes:
                sub = apply_eraser_strokes_on_bgr(
                    sub, strokes, full_size=None, offset=(px1, py1),
                    cancel_check=cancel_check, progress_cb=_inpaint_prog,
                )
            _chk()
            _prog(74, tr("exp.stage_adjust"))
            sub = apply_image_adjustments(
                sub, brightness=brightness, contrast=contrast, sharpness=sharpness,
                sharp_sigma=sharp_sigma, auto_wb=auto_wb, wb_gains=wb_gains, clahe_strength=clahe_strength,
            )
            img = np.ascontiguousarray(sub[y1 - py1:y2 - py1, x1 - px1:x2 - px1])
            del sub
            adj_meas = []
            for idx_m, raw_m in enumerate(adj_meas_orig, 1):
                m = normalize_measurement(raw_m, idx_m)
                m["x1"] -= x1
                m["y1"] -= y1
                m["x2"] -= x1
                m["y2"] -= y1
                if m.get("points"):
                    m["points"] = [(px - x1, py - y1) for (px, py) in m["points"]]
                adj_meas.append(m)
            adj_annots = []
            for raw_a in adj_annots_orig:
                a = normalize_annotation(raw_a)
                a["x"] -= x1
                a["y"] -= y1
                a["tx"] -= x1
                a["ty"] -= y1
                adj_annots.append(a)
        else:
            if strokes:
                img = apply_eraser_strokes_on_bgr(
                    img, strokes, full_size=None, cancel_check=cancel_check, progress_cb=_inpaint_prog
                )
            _chk()
            _prog(74, tr("exp.stage_adjust"))
            img = apply_image_adjustments(
                img, brightness=brightness, contrast=contrast, sharpness=sharpness,
                sharp_sigma=sharp_sigma, auto_wb=auto_wb, wb_gains=wb_gains, clahe_strength=clahe_strength,
            )
    else:
        if strokes:
            img = apply_eraser_strokes_on_bgr(
                img, strokes, full_size=None, cancel_check=cancel_check, progress_cb=_inpaint_prog
            )
        _chk()
        _prog(74, tr("exp.stage_adjust"))
        img = apply_image_adjustments(
            img, brightness=brightness, contrast=contrast, sharpness=sharpness,
            sharp_sigma=sharp_sigma, auto_wb=auto_wb, wb_gains=wb_gains, clahe_strength=clahe_strength,
        )

    _chk()
    _prog(82, tr("exp.stage_adjust"))
    if adj_meas:
        img = draw_measurements_on_bgr(img, adj_meas, um_per_px=um_per_px)

    if adj_annots:
        img = draw_annotations_on_bgr(img, adj_annots)

    if show_scale_bar and um_per_px > 0:
        img = draw_scale_bar_on_bgr(
            img,
            um_per_px=um_per_px,
            bar_um=scale_bar_um,
            position=scale_bar_pos,
            style=scale_bar_style,
            color=scale_bar_color,
            custom_pos=scale_bar_custom_pos,
        )

    _chk()
    _prog(88, tr("exp.stage_save"))
    imwrite_unicode(dst_path, img, quality=jpg_quality)
    _prog(100, tr("exp.stage_save"))
    return img.shape[1], img.shape[0]
