import os
import time
import math
import json
import importlib
import numpy as np
import cv2
from PIL import Image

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
        raise RuntimeError(f"图像尺寸 ({w}×{h}) 超过 JPEG 65500 px 上限，请改用 PNG 或 TIFF 格式保存。")
    if ext in ('.tif', '.tiff'):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(path, compression='tiff_lzw')
        return path
    params = []
    if ext in ('.jpg', '.jpeg'):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    elif ext == '.png':
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"编码保存图片失败: {path}")
    buf.tofile(path)
    return path


def make_highpass(gray, sigma=25.0):
    g = gray.astype(np.float32)
    h, w = g.shape
    small = cv2.resize(g, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    blur_small = cv2.GaussianBlur(small, (0, 0), sigma / 4.0)
    blur = cv2.resize(blur_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return g - blur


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
    progress_cb=None,
    cancel_check=None,
):
    def emit(pct, msg):
        if progress_cb:
            progress_cb(pct, msg)

    def check_cancel():
        if cancel_check and cancel_check():
            raise InterruptedError("用户已取消拼接")

    t0 = time.time()
    files = list_images(folder_path)
    n = len(files)
    if n < 2:
        raise RuntimeError(f"文件夹中有效图片少于 2 张: {folder_path}")

    sample_name = os.path.basename(os.path.normpath(folder_path))
    emit(5, f"[{sample_name}] 正在读取 {n} 张原图并提取特征...")

    imgs = []
    grays = []
    hps = []
    sift1 = []
    expected_shape = None
    for idx, f in enumerate(files):
        check_cancel()
        img = imread_unicode(f)
        if img is None:
            raise RuntimeError(f"无法读取或图片已损坏: {os.path.basename(f)}")
        if expected_shape is None:
            expected_shape = img.shape[:2]
        elif img.shape[:2] != expected_shape:
            eh, ew = expected_shape
            ih, iw = img.shape[:2]
            raise RuntimeError(
                f"图片尺寸不一致: {os.path.basename(f)} 为 {iw}×{ih}，与首张图 {ew}×{eh} 不同。"
            )
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        imgs.append(img)
        grays.append(gray)
        hps.append(make_highpass(gray, sigma=25.0))
        sift1.append(extract_sift_clahe(gray, scale=0.25, nfeatures=6000, contrast_thresh=0.015))
        emit(5 + int(25 * (idx + 1) / n), f"[{sample_name}] 特征提取 ({idx + 1}/{n})")

    h, w = expected_shape

    emit(32, f"[{sample_name}] 正在匹配相邻图像重叠区域...")
    refined_map = {}
    total_pairs = n * (n - 1) // 2
    pair_done = 0
    for i in range(n):
        for j in range(i + 1, n):
            check_cancel()
            pair_done += 1
            res = match_pair_sift(
                sift1[i][0], sift1[i][1], sift1[j][0], sift1[j][1],
                scale=0.25, w=w, h=h, ratio=0.75, min_inliers=10, thresh=4.0
            )
            if res is not None:
                dx_init, dy_init, cnt = res
                dx_ref, dy_ref, ncc = refine_translation_ncc(hps[i], hps[j], dx_init, dy_init, search_radius=24)
                if ncc >= 0.45 or (ncc >= 0.28 and cnt >= 25):
                    weight = max(ncc, 0.1) ** 2 * math.sqrt(cnt)
                    refined_map[(i, j)] = (dx_ref, dy_ref, weight, ncc, cnt)
        emit(32 + int(28 * pair_done / max(1, total_pairs)), f"[{sample_name}] 亚像素配准 ({pair_done}/{total_pairs})")

    del sift1

    deg = [0] * n
    for (i, j) in refined_map:
        deg[i] += 1
        deg[j] += 1
    connected, _ = is_connected(n, list(refined_map.keys()))
    weak_tiles = {i for i in range(n) if deg[i] < 2}

    if not connected or weak_tiles:
        emit(62, f"[{sample_name}] 检测到低纹理区域，启动高灵敏度二次匹配...")
        sift2 = {}
        for i in range(n):
            check_cancel()
            sift2[i] = extract_sift_clahe(grays[i], scale=0.5, nfeatures=10000, contrast_thresh=0.008)
        for i in range(n):
            for j in range(i + 1, n):
                check_cancel()
                if (i, j) in refined_map:
                    continue
                if connected and (i not in weak_tiles and j not in weak_tiles):
                    continue
                res = match_pair_sift(
                    sift2[i][0], sift2[i][1], sift2[j][0], sift2[j][1],
                    scale=0.5, w=w, h=h, ratio=0.78, min_inliers=6, thresh=5.0
                )
                if res is None:
                    continue
                dx_init, dy_init, cnt = res
                dx_ref, dy_ref, ncc = refine_translation_ncc(hps[i], hps[j], dx_init, dy_init, search_radius=28)
                if ncc >= 0.35 or (ncc >= 0.20 and cnt >= 15):
                    weight = max(ncc, 0.1) ** 2 * math.sqrt(cnt)
                    refined_map[(i, j)] = (dx_ref, dy_ref, weight, ncc, cnt)
        del sift2

    # Release registration scratch buffers early to keep peak RAM low
    del grays, hps

    refined_edges = [(i, j, *vals) for (i, j), vals in sorted(refined_map.items())]
    connected, _ = is_connected(n, refined_edges)
    if not connected:
        comps = get_components(n, refined_edges)
        raise RuntimeError(f"部分图片无法自动连通（连通分组数: {len(comps)}），请检查图片是否有重叠区域。")

    emit(70, f"[{sample_name}] 正在全局平差优化坐标...")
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

    emit(74, f"[{sample_name}] 正在亮度均衡与无缝融合 ({canvas_w}×{canvas_h})...")
    gains = compute_tile_gains(imgs, pos, active_edges)
    wmap = make_feather_weight(h, w, power=2.0)

    acc = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    w_acc = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    for idx in range(n):
        check_cancel()
        x0 = pos[idx, 0]
        y0 = pos[idx, 1]
        xi = int(math.floor(x0))
        yi = int(math.floor(y0))
        fx = x0 - xi
        fy = y0 - yi

        tile = imgs[idx].astype(np.float32)
        # Release raw tile immediately after converting to float32
        imgs[idx] = None
        tile *= gains[idx][None, None, :]

        if fx > 1e-3 or fy > 1e-3:
            M = np.array([[1.0, 0.0, fx], [0.0, 1.0, fy]], dtype=np.float32)
            tile_shifted = cv2.warpAffine(tile, M, (w + 1, h + 1), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_shifted = cv2.warpAffine(wmap, M, (w + 1, h + 1), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            th, tw = h + 1, w + 1
        else:
            tile_shifted = tile
            w_shifted = wmap
            th, tw = h, w

        y_end = min(canvas_h, yi + th)
        x_end = min(canvas_w, xi + tw)
        th_c = y_end - yi
        tw_c = x_end - xi

        w_crop = w_shifted[:th_c, :tw_c]
        acc[yi:y_end, xi:x_end, :] += tile_shifted[:th_c, :tw_c, :] * w_crop[:, :, None]
        w_acc[yi:y_end, xi:x_end] += w_crop
        emit(74 + int(16 * (idx + 1) / n), f"[{sample_name}] 融合画布 ({idx + 1}/{n})")

    del imgs, wmap

    valid = w_acc > 1e-6
    out = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    # In-place normalization per channel to avoid allocating extra float32 canvas
    for c in range(3):
        ch_view = acc[:, :, c]
        ch_view[valid] /= w_acc[valid]
        np.clip(ch_view, 0, 255, out=ch_view)
        out[:, :, c] = np.rint(ch_view).astype(np.uint8)
    del acc, w_acc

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
        emit(92, f"[{sample_name}] 正在自动裁切外圈黑边...")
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

    emit(95, f"[{sample_name}] 正在保存输出文件...")
    full_path = os.path.join(out_dir, f"{sample_name}_stitched.{ext}")
    imwrite_unicode(full_path, out, quality=jpg_quality)

    prev_path = None
    if save_preview:
        scale_prev = min(1.0, preview_max_dim / max(canvas_w, canvas_h))
        prev = cv2.resize(out, (max(1, int(canvas_w * scale_prev)), max(1, int(canvas_h * scale_prev))), interpolation=cv2.INTER_AREA)
        prev_path = os.path.join(out_dir, f"{sample_name}_preview.jpg")
        imwrite_unicode(prev_path, prev, quality=90)

    elapsed = time.time() - t0
    emit(100, f"[{sample_name}] 完成，误差 {mean_res:.2f} px，耗时 {elapsed:.1f} s")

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
        "tile_boxes": tile_boxes,
    }
    try:
        meta_path = os.path.join(out_dir, f"{sample_name}_meta.json")
        with open(meta_path, 'w', encoding='utf-8') as mf:
            json.dump(meta_dict, mf, ensure_ascii=False, indent=2)
    except Exception:
        pass
    return meta_dict


# ==================== POST-PROCESSING & EXPORT HELPERS ====================

def apply_image_adjustments(img_bgr, brightness=0, contrast=1.0, sharpness=0.0, sharp_sigma=1.5):
    """Non-destructive brightness (-50..50), contrast (0.5..2.0), sharpness (0..2.0)."""
    out = img_bgr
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
    """Normalize either a dict or a 4-tuple into a full measurement dict."""
    if isinstance(m, dict):
        return {
            "x1": float(m["x1"]), "y1": float(m["y1"]),
            "x2": float(m["x2"]), "y2": float(m["y2"]),
            "label": str(m.get("label") or f"L{default_idx}"),
            "color": str(m.get("color") or "#B8661B"),
            "style": str(m.get("style") or "ticks"),       # ticks | arrows | dots | dashed
            "width": max(0.5, min(3.0, float(m.get("width", 1.0)))),
            "visible": bool(m.get("visible", True)),
            "show_name": bool(m.get("show_name", True)),
        }
    x1, y1, x2, y2 = m
    return {
        "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
        "label": f"L{default_idx}",
        "color": "#B8661B",
        "style": "ticks",
        "width": 1.0,
        "visible": True,
        "show_name": True,
    }


_FONT_CACHE = {}


def _load_cjk_font(pixel_size):
    """Load a crisp Windows CJK TrueType font via Pillow (cached by size)."""
    sz = max(12, int(pixel_size))
    if sz in _FONT_CACHE:
        return _FONT_CACHE[sz]
    from PIL import ImageFont
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                font = ImageFont.truetype(fp, sz)
                _FONT_CACHE[sz] = font
                return font
            except Exception:
                pass
    _FONT_CACHE[sz] = None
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
    """Burn visible measurement lines onto BGR image in-place with custom color, style, width & CJK labels."""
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
        x1, y1, x2, y2 = m["x1"], m["y1"], m["x2"], m["y2"]
        if max(x1, x2) < 0 or min(x1, x2) > w or max(y1, y2) < 0 or min(y1, y2) > h:
            continue

        rgb = hex_to_rgb(m["color"], (184, 102, 27))
        bgr = (rgb[2], rgb[1], rgb[0])
        halo = (18, 18, 20) if is_light_rgb(rgb) else (245, 245, 243)
        line_t = max(1, int(round(base_lt * m["width"])))
        tick_len = max(6, int(round(line_t * 4.5 + 3)))
        style = m["style"]

        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        dist_px = math.hypot(x2 - x1, y2 - y1)
        tag = m["label"]
        show_name = m.get("show_name", True)
        if um_per_px > 0:
            val_part = format_length_um(dist_px * um_per_px, ascii_only=False)
        else:
            val_part = f"{dist_px:.1f} px"
        lbl = f"{tag}: {val_part}" if show_name else val_part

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
    return {
        "kind": kind,
        "x": x,
        "y": y,
        "tx": float(a.get("tx", x)),
        "ty": float(a.get("ty", y)),
        "text": str(a.get("text", "")),
        "color": str(a.get("color", "#F5C518")),
        "font_scale": max(0.4, min(4.0, float(a.get("font_scale", 1.0)))),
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
    rh, rw = roi.shape[:2]
    inp_r = max(3, min(15, int(round(r_px * 0.45)) + 3))
    base = cv2.inpaint(roi, mask, inp_r, cv2.INPAINT_TELEA)

    ring_rad = max(5, min(41, int(round(r_px * 1.4)) | 1))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_rad, ring_rad))
    dilated = cv2.dilate(mask, k_dil)
    ring_mask = (dilated > 0) & (mask == 0)
    ring_ys, ring_xs = np.where(ring_mask)
    if len(ring_ys) < 24:
        return base

    blur_sigma = max(1.5, min(6.0, r_px * 0.22))
    roi_f = roi.astype(np.float32)
    low_f = cv2.GaussianBlur(roi_f, (0, 0), blur_sigma)
    hf_src = roi_f - low_f

    mask_ys, mask_xs = np.where(mask > 0)
    n_mask = len(mask_ys)
    if n_mask == 0:
        return base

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
    return np.clip(blended, 0, 255).astype(np.uint8)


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


def apply_eraser_strokes_on_bgr(img_bgr, strokes, full_size=None, offset=(0.0, 0.0)):
    """
    Apply non-destructive eraser strokes onto img_bgr (returns a modified copy if strokes exist).
    Each stroke: {'mode': 'inpaint'|'color', 'radius': float_full_px, 'color': '#RRGGBB', 'points': [(fx, fy), ...]}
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
            # Optional Scheme B: Local LaMa AI inpainting with adaptive context window & safe Scheme A fallback
            pad = max(64, min(220, int(r_px * 3.5 + 32)))
            max_span = max(320, min(520, int(r_px * 10)))
            for chunk in _split_polyline_chunks(pts, max_span=max_span):
                cxs = [p[0] for p in chunk]
                cys = [p[1] for p in chunk]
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
                if len(rel_pts) == 1:
                    cv2.circle(mask, rel_pts[0], r_px, 255, -1)
                else:
                    arr = np.array(rel_pts, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(mask, [arr], False, 255, max(1, r_px * 2))
                    cv2.circle(mask, rel_pts[0], r_px, 255, -1)
                    cv2.circle(mask, rel_pts[-1], r_px, 255, -1)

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
            # Native-resolution segmented local ROI texture-inpaint (no blurry full-box downscale!)
            pad = max(16, min(160, r_px * 2 + 12))
            for chunk in _split_polyline_chunks(pts, max_span=760):
                cxs = [p[0] for p in chunk]
                cys = [p[1] for p in chunk]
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
                if len(rel_pts) == 1:
                    cv2.circle(mask, rel_pts[0], r_px, 255, -1)
                else:
                    arr = np.array(rel_pts, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(mask, [arr], False, 255, max(1, r_px * 2))
                    cv2.circle(mask, rel_pts[0], r_px, 255, -1)
                    cv2.circle(mask, rel_pts[-1], r_px, 255, -1)

                if not np.any(mask):
                    continue
                out[ry1:ry2, rx1:rx2] = _inpaint_roi_with_texture(roi, mask, r_px)
    return out


def _draw_pillow_text_badge(img_bgr, text, cx, cy, rgb_color, pixel_size, with_bg=True, circle_badge=False, scale_x=1.0, scale_y=1.0):
    """Draw crisp Unicode text (or circular number/letter badge) onto img_bgr in-place via Pillow, supporting X/Y scaling."""
    if not text:
        return
    h, w = img_bgr.shape[:2]
    sx = max(0.3, min(4.0, float(scale_x)))
    sy = max(0.3, min(4.0, float(scale_y)))
    font = _load_cjk_font(pixel_size)
    if font is None:
        # Fallback to OpenCV ASCII
        safe = text if text.isascii() else text.encode("ascii", "ignore").decode("ascii") or "?"
        fs = max(0.5, pixel_size / 26.0)
        thk = max(1, int(round(fs * 2.0)))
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
    stroke_w = max(1, int(round(pixel_size / 14.0)))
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
                stroke_width=max(2, stroke_w), stroke_fill=halo_rgb + (235,),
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
        if max(x, tx) < -200 or min(x, tx) > w + 200 or max(y, ty) < -200 or min(y, ty) > h + 200:
            continue

        rgb = hex_to_rgb(a["color"], (245, 197, 24))
        bgr = (rgb[2], rgb[1], rgb[0])
        halo = (20, 20, 22) if is_light_rgb(rgb) else (248, 248, 246)
        px_size = max(13, int(round(base_px * a["font_scale"])))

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
                )
        elif kind in ("number", "letter"):
            _draw_pillow_text_badge(
                img_bgr, a["text"], x, y, rgb, px_size,
                with_bg=a["bg"], circle_badge=True,
                scale_x=a["scale_x"], scale_y=a["scale_y"],
            )
        else:
            _draw_pillow_text_badge(
                img_bgr, a["text"], x, y, rgb, px_size,
                with_bg=a["bg"], circle_badge=False,
                scale_x=a["scale_x"], scale_y=a["scale_y"],
            )
    return img_bgr


def export_processed_fullres(
    src_path,
    dst_path,
    brightness=0,
    contrast=1.0,
    sharpness=0.0,
    rotation_deg=0.0,
    crop_rect=None,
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
):
    """Apply all non-destructive edits, eraser strokes & annotations to full-res image and save efficiently."""
    img = imread_unicode(src_path)
    if img is None:
        raise RuntimeError(f"无法读取原图: {src_path}")

    if abs(rotation_deg) > 1e-3:
        img = rotate_image_bound(img, rotation_deg)

    # Scale-compensate sharpness sigma so 200MP export visually matches 2400px preview
    full_max = max(img.shape[:2])
    sharp_sigma = min(6.0, 1.5 * max(1.0, full_max / 2400.0))

    adj_meas_orig = list(measurements or [])
    adj_meas = list(adj_meas_orig)
    adj_annots_orig = list(annotations or [])
    adj_annots = [normalize_annotation(a) for a in adj_annots_orig]
    strokes = list(eraser_strokes or [])

    if crop_rect is not None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in crop_rect]
        x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
        y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
        if x2 - x1 > 10 and y2 - y1 > 10:
            pad = int(math.ceil(sharp_sigma * 3)) + 4
            if strokes:
                has_lama = any(str(st.get("mode", "")) == "lama" for st in strokes)
                max_r = max((int(math.ceil(float(st.get("radius", 30.0)))) for st in strokes), default=0)
                pad = max(pad, max_r * 2 + (220 if has_lama else 160))
            px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
            px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
            sub = img[py1:py2, px1:px2]
            del img
            if strokes:
                sub = apply_eraser_strokes_on_bgr(sub, strokes, full_size=None, offset=(px1, py1))
            sub = apply_image_adjustments(sub, brightness=brightness, contrast=contrast, sharpness=sharpness, sharp_sigma=sharp_sigma)
            img = np.ascontiguousarray(sub[y1 - py1:y2 - py1, x1 - px1:x2 - px1])
            del sub
            adj_meas = []
            for idx_m, raw_m in enumerate(adj_meas_orig, 1):
                m = normalize_measurement(raw_m, idx_m)
                m["x1"] -= x1
                m["y1"] -= y1
                m["x2"] -= x1
                m["y2"] -= y1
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
                img = apply_eraser_strokes_on_bgr(img, strokes, full_size=None)
            img = apply_image_adjustments(img, brightness=brightness, contrast=contrast, sharpness=sharpness, sharp_sigma=sharp_sigma)
    else:
        if strokes:
            img = apply_eraser_strokes_on_bgr(img, strokes, full_size=None)
        img = apply_image_adjustments(img, brightness=brightness, contrast=contrast, sharpness=sharpness, sharp_sigma=sharp_sigma)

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

    imwrite_unicode(dst_path, img, quality=jpg_quality)
    return img.shape[1], img.shape[0]
