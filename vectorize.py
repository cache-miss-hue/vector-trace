#!/usr/bin/env python3
"""位图 -> SVG 矢量化描摹工具。

流程
  1 预处理   双边滤波去纸纹；把抗锯齿过渡像素吸附到边缘两侧的颜色，避免描出“夹边碎条”
  2 分割     Lab 空间 k-means 过分割 -> 连通域 -> 区域邻接图上按 Mumford-Shah 代价合并
  3 精修     在 2 倍网格上逐像素重新判定边界归属，得到亚像素精度的边缘
  4 叠放     轮廓贯穿交汇点的色块在上；下层伸进上层底下一点，相邻色块之间不会露缝
  5 描边     沿像素裂缝走轮廓 -> 按边缘剖面移到亚像素位置 -> 找角点 -> 平滑 -> 最小二乘拟合三次贝塞尔
  6 输出     每个色块一条 <path>，填充色按像素覆盖率最小二乘反解；可选线性渐变填充

用法
  python vectorize.py 图.png                     输出 图.svg
  python vectorize.py 整图 -o output --compare      批量，并输出对比图和 PSNR
  python vectorize.py 图.png --detail high --gradient
"""
import argparse
import heapq
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

SCALE = 2          # 边界精修网格倍率
PAD = 4            # 画布外延（精修网格像素），保证贴边色块盖满画布
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# lam: 合并阈值，越大色块越少；min_area: 最小色块（原图像素）；tol: 曲线允许误差（原图像素）
PRESETS = {
    "low":    dict(lam=400.0, min_area=24.0, tol=0.6),
    "medium": dict(lam=120.0, min_area=8.0, tol=0.4),
    "high":   dict(lam=40.0, min_area=4.0, tol=0.3),
    "ultra":  dict(lam=12.0, min_area=2.0, tol=0.25),
}


# ---------------------------------------------------------------- 图像读写

def read_image(path):
    """返回 (BGR uint8, 不透明掩码或 None)。支持中文路径、灰度、16 位、透明通道。"""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"无法读取图像: {path}")
    if img.dtype == np.uint8 and (img.ndim == 2 or img.shape[2] == 3):
        # IMREAD_UNCHANGED 会忽略 EXIF 旋转标记（手机竖拍），无透明通道的图改用会自动转正的模式
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img.dtype == np.uint16:
        img = (img / 257).round().astype(np.uint8)
    elif img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        opaque = img[:, :, 3] >= 128
        bgr = img[:, :, :3].copy()
        if opaque.all():
            return bgr, None
        if opaque.any():  # 透明处填最近的不透明颜色，避免隐藏的底色污染边缘
            iy, ix = ndimage.distance_transform_edt(~opaque, return_distances=False, return_indices=True)
            bgr = bgr[iy, ix]
        return bgr, opaque
    return img, None


def write_image(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if not ok:
        raise ValueError(f"无法编码图像: {path}")
    buf.tofile(str(path))


def to_lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)


# ---------------------------------------------------------------- 1 预处理

def snap_edges(lab, bgr, k, iters, min_contrast=10.0):
    """若像素颜色落在相距 2k 的两侧颜色连线之间，就吸附到较近一侧。

    真正的细线比两侧都深或都浅，不在连线上，因此不受影响。
    """
    h, w = lab.shape[:2]
    for _ in range(iters):
        p = cv2.copyMakeBorder(lab, k, k, k, k, cv2.BORDER_REPLICATE)
        q = cv2.copyMakeBorder(bgr, k, k, k, k, cv2.BORDER_REPLICATE)
        best = np.full((h, w), min_contrast, np.float32)
        out_l, out_b = lab.copy(), bgr.copy()
        for dy, dx in ((0, k), (k, 0), (k, k), (k, -k)):
            sa = np.s_[k - dy:k - dy + h, k - dx:k - dx + w]
            sb = np.s_[k + dy:k + dy + h, k + dx:k + dx + w]
            a, b = p[sa], p[sb]
            dab = np.sqrt(((a - b) ** 2).sum(2))
            da = np.sqrt(((lab - a) ** 2).sum(2))
            db = np.sqrt(((lab - b) ** 2).sum(2))
            hit = (dab > best) & (da + db < 1.08 * dab)
            best[hit] = dab[hit]
            ta, tb = hit & (da <= db), hit & (da > db)
            out_l[ta], out_l[tb] = a[ta], b[tb]
            out_b[ta], out_b[tb] = q[sa][ta], q[sb][tb]
        lab, bgr = out_l, out_b
    return lab, bgr


# ---------------------------------------------------------------- 2 分割

def quantize(lab, k, seed=0):
    flat = lab.reshape(-1, 3)
    rng = np.random.default_rng(seed)
    sample = flat[rng.choice(len(flat), min(len(flat), 50000), replace=False)]
    k = min(k, len(np.unique(sample, axis=0)))
    if k < 2:
        return np.zeros(lab.shape[:2], np.int32)
    cv2.setRNGSeed(seed + 1)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.1)
    _, _, centers = cv2.kmeans(sample, k, None, crit, 1, cv2.KMEANS_PP_CENTERS)
    return cKDTree(centers).query(flat, workers=-1)[1].reshape(lab.shape[:2]).astype(np.int32)


def label_components(lbl):
    """同值 4 邻接连通域编号。"""
    ids = np.arange(lbl.size).reshape(lbl.shape)
    eh, ev = lbl[:, 1:] == lbl[:, :-1], lbl[1:] == lbl[:-1]
    r = np.concatenate([ids[:, 1:][eh], ids[1:][ev]])
    c = np.concatenate([ids[:, :-1][eh], ids[:-1][ev]])
    g = coo_matrix((np.ones(len(r), np.bool_), (r, c)), shape=(lbl.size, lbl.size))
    n, comp = connected_components(g, directed=False)
    return n, comp.reshape(lbl.shape).astype(np.int32)


def merge_regions(comp, n, lab, lam, min_area, void):
    """贪心合并相邻区域。代价 = A1*A2/(A1+A2) * |c1-c2|^2 / 公共边长，小于 lam 即合并；

    随后把小于 min_area 的碎块并入颜色最接近的邻居。void 为透明区域编号集合，不参与。
    """
    f = comp.ravel()
    area = np.bincount(f, minlength=n).astype(float)
    mean = np.stack([np.bincount(f, lab[:, :, i].ravel(), n) for i in range(3)], 1) / area[:, None]
    a = np.concatenate([comp[:, 1:].ravel(), comp[1:].ravel()])
    b = np.concatenate([comp[:, :-1].ravel(), comp[:-1].ravel()])
    m = a != b
    key = np.minimum(a, b)[m].astype(np.int64) * n + np.maximum(a, b)[m]
    key, length = np.unique(key, return_counts=True)
    ia, ib = key // n, key % n

    area, mean = area.tolist(), [tuple(x) for x in mean.tolist()]
    nbr = [{} for _ in range(n)]
    parent, stamp = list(range(n)), [0] * n

    def dist2(i, j):
        p, q = mean[i], mean[j]
        return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2

    def cost(i, j):
        return area[i] * area[j] / (area[i] + area[j]) * dist2(i, j) / nbr[i][j]

    for i, j, l in zip(ia.tolist(), ib.tolist(), length.tolist()):
        if i not in void and j not in void:
            nbr[i][j] = nbr[j][i] = l

    def join(i, j):
        """把 j 并入 i（保留邻居多的一方），返回存活编号。"""
        if len(nbr[i]) < len(nbr[j]):
            i, j = j, i
        ai, aj = area[i], area[j]
        t = ai + aj
        mean[i] = tuple((x * ai + y * aj) / t for x, y in zip(mean[i], mean[j]))
        area[i] = t
        for x, l in nbr[j].items():
            del nbr[x][j]
            if x != i:
                nbr[i][x] = nbr[x][i] = nbr[i].get(x, 0) + l
        nbr[j] = {}
        parent[j] = i
        stamp[i] += 1
        stamp[j] = -1
        return i

    if lam > 0:
        # 惰性更新：合并后只重算受影响的边，某块面积累计增长 5% 才刷新它的全部邻边。
        # 否则大背景每吞一个小块就要重排几千条边，耗时会涨到几十秒。
        fresh = area[:]
        heap = []
        for i in range(n):
            for j in nbr[i]:
                if i < j:
                    c = cost(i, j)
                    if c < lam:
                        heap.append((c, i, j))
        heapq.heapify(heap)
        while heap:
            c, i, j = heapq.heappop(heap)
            if j not in nbr[i]:
                continue
            now = cost(i, j)
            if now > c * 1.0001 + 1e-9:                      # 记录已过时，按现值放回
                if now < lam:
                    heapq.heappush(heap, (now, i, j))
                continue
            moved = nbr[i] if len(nbr[i]) < len(nbr[j]) else nbr[j]   # 即将并入另一方的那份邻边
            k = join(i, j)
            if area[k] > 1.05 * fresh[k]:
                fresh[k] = area[k]
                moved = nbr[k]
            for x in moved:
                if x == k:
                    continue
                c = cost(k, x)
                if c < lam:
                    heapq.heappush(heap, (c, k, x))

    small = [(area[i], i) for i in range(n) if stamp[i] >= 0 and area[i] < min_area and nbr[i]]
    heapq.heapify(small)
    while small:
        s, i = heapq.heappop(small)
        if stamp[i] < 0 or area[i] != s or not nbr[i]:
            continue
        i = join(i, min(nbr[i], key=lambda x: dist2(i, x)))
        if area[i] < min_area:
            heapq.heappush(small, (area[i], i))

    for i in range(n):
        r = i
        while parent[r] != r:
            r = parent[r]
        while parent[i] != r:
            parent[i], i = r, parent[i]
    _, inv = np.unique(np.array(parent), return_inverse=True)
    return inv.reshape(-1)[comp].astype(np.int32)


def segment(lab, lam, min_area, colors, opaque):
    lbl = quantize(lab, colors)
    if opaque is not None:
        lbl[~opaque] = -1
    n, comp = label_components(lbl)
    void = set() if opaque is None else set(np.unique(comp[~opaque]).tolist())
    return merge_regions(comp, n, lab, lam, min_area, void)


# ---------------------------------------------------------------- 3 边界精修

def region_means(lbl, img):
    f = lbl.ravel()
    n = int(f.max()) + 1
    cnt = np.maximum(np.bincount(f, minlength=n), 1)
    return np.stack([np.bincount(f, img[:, :, i].ravel(), n) for i in range(3)], 1) / cnt[:, None]


def solve_colors(lbl, bgr, base, ridge=4.0):
    """最小二乘反解填充色：原图像素 = 各色块按覆盖面积混合。细线的真实深色由此还原。

    ridge 把结果拉向区域均值 base，防止极小色块过冲。
    """
    h, w = bgr.shape[:2]
    n = len(base)
    px = np.arange(h * w).reshape(h, w).repeat(SCALE, 0).repeat(SCALE, 1).ravel()
    a = coo_matrix((np.full(px.size, 1.0 / SCALE ** 2), (px, lbl.ravel())), shape=(h * w, n)).tocsr()
    lhs = (a.T @ a + ridge * identity(n)).tocsc()
    rhs = a.T @ bgr.reshape(-1, 3).astype(float) + ridge * base
    return np.clip(splu(lhs).solve(rhs), 0, 255)


def refine_labels(lbl, lab, frozen, iters=4, beta=25.0):
    """只看边界像素：在自己与 4 邻域的标签中，选颜色最近且边界最平滑的那个。"""
    mean = region_means(lbl, lab).astype(np.float32)
    h, w = lbl.shape
    void = None if frozen is None else np.unique(lbl[frozen])
    shifts8 = [(y, x) for y in (0, 1, 2) for x in (0, 1, 2) if (y, x) != (1, 1)]
    for it in range(iters * 2):
        p = np.pad(lbl, 1, mode="edge")
        c = p[1:-1, 1:-1]
        edge = (c != p[:-2, 1:-1]) | (c != p[2:, 1:-1]) | (c != p[1:-1, :-2]) | (c != p[1:-1, 2:])
        if frozen is not None:
            edge &= ~frozen
        ys, xs = np.nonzero(edge)
        sel = (ys + xs) % 2 == it % 2          # 棋盘交替更新，避免相邻像素来回振荡
        ys, xs = ys[sel], xs[sel]
        if not len(ys):
            continue
        around = np.stack([p[ys + dy, xs + dx] for dy, dx in shifts8])
        px = lab[ys, xs]
        best, cur = None, None
        for cand in (p[ys + 1, xs + 1], p[ys, xs + 1], p[ys + 2, xs + 1], p[ys + 1, xs], p[ys + 1, xs + 2]):
            e = ((px - mean[cand]) ** 2).sum(1) + beta * (around != cand).sum(0)
            if frozen is not None:
                e[np.isin(cand, void)] = np.inf
            if best is None:
                best, cur = e, cand.copy()
            else:
                t = e < best
                best[t], cur[t] = e[t], cand[t]
        lbl[ys, xs] = cur
    return lbl


# ---------------------------------------------------------------- 4 叠放顺序

def stacking_order(lbl, area, void, radius=5):
    """返回自下而上的色块编号。

    三块交汇处，轮廓直穿而过的那块（约占 180 度）应在最上层：长轮廓由它一笔画成，
    其余碎块的端头藏到它底下，不会在边缘上留下崩口，细线也不会断成珠串。
    没有交汇约束时，小块在上。按加权约束做贪心排序（Eades 反馈弧集启发式）。
    """
    n = len(area)
    votes = {}

    def add(hi, lo, w):
        for a, b, x in zip(hi.tolist(), lo.tolist(), w.tolist()):
            k, x = ((a, b), x) if a < b else ((b, a), -x)
            votes[k] = votes.get(k, 0.0) + x

    # 先验：小块压大块；只有一个邻居（被完全包围）的必须在上
    a = np.concatenate([lbl[:, 1:].ravel(), lbl[1:].ravel()])
    b = np.concatenate([lbl[:, :-1].ravel(), lbl[:-1].ravel()])
    m = a != b
    key = np.unique(np.minimum(a, b)[m].astype(np.int64) * n + np.maximum(a, b)[m])
    a, b = key // n, key % n
    degree = np.bincount(np.concatenate([a, b]), minlength=n)
    swap = (area[a] > area[b]) | ((area[a] == area[b]) & (a > b))
    hi, lo = np.where(swap, b, a), np.where(swap, a, b)
    add(hi, lo, np.where(degree[hi] == 1, 1e3, 0.2))

    # 交汇点投票
    q = np.sort(np.stack([lbl[:-1, :-1], lbl[:-1, 1:], lbl[1:, :-1], lbl[1:, 1:]]).reshape(4, -1), 0)
    at = np.nonzero((np.diff(q, axis=0) != 0).sum(0) >= 2)[0]
    if len(at):
        ys, xs = np.divmod(at, lbl.shape[1] - 1)
        oy, ox = np.mgrid[-radius + 1:radius + 1, -radius + 1:radius + 1]
        keep = (oy - 0.5) ** 2 + (ox - 0.5) ** 2 <= radius ** 2
        oy, ox = oy[keep], ox[keep]
        win = lbl[np.clip(ys[:, None] + oy, 0, lbl.shape[0] - 1), np.clip(xs[:, None] + ox, 0, lbl.shape[1] - 1)]
        quad = q[:, at]
        frac = np.stack([(win == c[:, None]).mean(1) for c in quad])
        for i in range(4):
            through = np.exp(-((frac[i] - 0.5) / 0.12) ** 2)
            for j in range(4):
                w = (frac[i] - frac[j]) * through
                ok = (quad[i] != quad[j]) & (w > 0.02)
                add(quad[i][ok], quad[j][ok], w[ok])

    over, under = [{} for _ in range(n)], [{} for _ in range(n)]   # over[i]: 应在 i 之下的块
    for (a, b), w in votes.items():
        if w < 0:
            a, b, w = b, a, -w
        if w > 0:
            over[a][b] = w
            under[b][a] = w
    s_over = [sum(d.values()) for d in over]
    s_under = [sum(d.values()) for d in under]

    def key_of(i):
        return (0 if not over[i] else 1, s_over[i] - s_under[i], -area[i])

    skip = set(void.tolist())
    done = bytearray(n)
    heap = [(key_of(i), i) for i in range(n)]
    heapq.heapify(heap)
    order = []
    while heap:
        k, i = heapq.heappop(heap)
        if done[i] or k != key_of(i):
            continue
        done[i] = 1
        if i not in skip:
            order.append(i)
        for j, w in under[i].items():
            s_over[j] -= w
            del over[j][i]
            heapq.heappush(heap, (key_of(j), j))
        for j, w in over[i].items():
            s_under[j] -= w
            del under[j][i]
            heapq.heappush(heap, (key_of(j), j))
    return order


# ---------------------------------------------------------------- 5 轮廓与曲线

DIRS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])  # 右 下 左 上（x, y）


def trace_cracks(mask, shift=None):
    """沿像素裂缝提取全部闭合轮廓（外圈与孔洞方向相反），返回裂缝中点序列列表。

    shift(y, x, ny, nx) 给出每条裂缝沿外法线的亚像素位移；(y, x) 为内侧像素。
    """
    m = np.pad(mask, 1)
    h, w = m.shape
    c = m[1:-1, 1:-1]
    starts = []
    for d, (nb, oy, ox) in enumerate((
            (m[:-2, 1:-1], 1, 1),     # 上边缘，向右
            (m[1:-1, 2:], 1, 2),      # 右边缘，向下
            (m[2:, 1:-1], 2, 2),      # 下边缘，向左
            (m[1:-1, :-2], 2, 1))):   # 左边缘，向上
        y, x = np.nonzero(c & ~nb)
        starts.append(np.stack([x + ox, y + oy], 1))
    sizes = [len(s) for s in starts]
    pts = np.concatenate(starts)
    dirs = np.repeat(np.arange(4), sizes)
    index = np.full((4, h + 1, w + 1), -1, np.int32)
    index[dirs, pts[:, 1], pts[:, 0]] = np.arange(len(pts))
    end = pts + DIRS[dirs]
    nxt = np.full(len(pts), -1, np.int64)
    for turn in (1, 0, 3):  # 先向内转，使对角相接的像素保持分离
        cand = index[(dirs + turn) % 4, end[:, 1], end[:, 0]]
        nxt = np.where(nxt < 0, cand, nxt)
    mid = pts + 0.5 * DIRS[dirs] - 1.0
    if shift is not None:
        out = -DIRS[(dirs + 1) % 4]                          # 外法线（x, y）
        inner = np.floor(mid - 0.5 * out).astype(int)
        mid = mid + out * shift(inner[:, 1], inner[:, 0], out[:, 1], out[:, 0])[:, None]
    nxt = nxt.tolist()
    seen = bytearray(len(nxt))
    loops = []
    for s in range(len(nxt)):
        if seen[s]:
            continue
        loop, i = [], s
        while not seen[i]:
            seen[i] = 1
            loop.append(i)
            i = nxt[i]
        loops.append(mid[loop])
    return loops


def smooth_open(p, sigma):
    """平滑开放折线，端点保持不动。"""
    n = len(p)
    if n < 4:
        return p
    r = min(int(3 * sigma + 0.5), n - 1)
    ext = np.concatenate([2 * p[0] - p[r:0:-1], p, 2 * p[-1] - p[-2:-r - 2:-1]])
    return ndimage.gaussian_filter1d(ext, sigma, axis=0, truncate=3.0)[r:r + n]


def find_corners(p, k=5, angle=50.0):
    """返回角点下标及其位置（由两侧直线求交还原被裂缝中点削掉的尖角）。"""
    n = len(p)
    if n < 4 * k:
        k = max(2, n // 5)
    s = ndimage.gaussian_filter1d(p, 1.0, axis=0, mode="wrap")
    u, v = s - np.roll(s, k, 0), np.roll(s, -k, 0) - s
    ang = np.degrees(np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))))
    peak = (ang > angle) & (ang >= ndimage.maximum_filter1d(ang, 2 * k + 1, mode="wrap"))
    idx = []
    for i in np.nonzero(peak)[0].tolist():
        if not idx or i - idx[-1] > k:
            idx.append(i)
    if len(idx) > 1 and idx[0] + n - idx[-1] <= k:
        idx.pop()
    pos = []
    for i in idx:
        a0, a1 = s[(i - k - 1) % n], s[(i - 2) % n]
        b0, b1 = s[(i + k + 1) % n], s[(i + 2) % n]
        da, db = a1 - a0, b1 - b0
        det = da[0] * db[1] - da[1] * db[0]
        c = p[i]
        if abs(det) > 1e-6:
            t = ((b0[0] - a0[0]) * db[1] - (b0[1] - a0[1]) * db[0]) / det
            x = a0 + t * da
            if np.hypot(*(x - c)) < 2.0:
                c = x
        pos.append(c)
    return idx, pos


def unit(v):
    l = np.hypot(v[0], v[1])
    return v / l if l > 1e-9 else np.zeros(2)


def bezier_fit(p, u, t1, t2):
    """固定端点和端切线方向，最小二乘求两个控制柄长度（Schneider 1990）。"""
    s = 1 - u
    b0, b1, b2, b3 = s * s * s, 3 * u * s * s, 3 * u * u * s, u * u * u
    r = p - np.outer(b0 + b1, p[0]) - np.outer(b2 + b3, p[-1])
    c00, c11 = b1 @ b1, b2 @ b2
    c01 = (b1 @ b2) * (t1 @ t2)
    x0, x1 = b1 @ (r @ t1), b2 @ (r @ t2)
    det = c00 * c11 - c01 * c01
    chord = np.hypot(*(p[-1] - p[0]))
    if abs(det) > 1e-9:
        a1, a2 = (x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det
    else:
        a1 = a2 = 0.0
    arc = 3 * chord + 1
    if not (1e-3 * chord < a1 < arc and 1e-3 * chord < a2 < arc):
        a1 = a2 = chord / 3
    c1, c2 = p[0] + a1 * t1, p[-1] + a2 * t2
    q = np.outer(b0, p[0]) + np.outer(b1, c1) + np.outer(b2, c2) + np.outer(b3, p[-1])
    return c1, c2, q


def fit_curve(p, t1, t2, tol, line_tol, out):
    """把折线 p 拟合为若干段，追加到 out：(c1, c2, 终点)，直线段为 (None, None, 终点)。"""
    stack = [(0, len(p) - 1, t1, t2)]
    while stack:
        i, j, t1, t2 = stack.pop()
        q = p[i:j + 1]
        chord = q[-1] - q[0]
        cl = np.hypot(*chord)
        if j - i < 2:
            out.append((None, None, q[-1]))
            continue
        if cl > 1e-6:
            off = np.abs((q[:, 0] - q[0, 0]) * chord[1] - (q[:, 1] - q[0, 1]) * chord[0]) / cl
            along = (q - q[0]) @ chord / cl
            if off.max() < line_tol and along.min() > -line_tol and along.max() < cl + line_tol:
                out.append((None, None, q[-1]))
                continue
        d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        u = d / max(d[-1], 1e-9)
        best = None
        for _ in range(4):
            c1, c2, b = bezier_fit(q, u, t1, t2)
            e = ((b - q) ** 2).sum(1)
            k = int(e.argmax())
            if best is None or e[k] < best[0]:
                best = (e[k], k, c1, c2)
            if e[k] < tol * tol or e[k] > 16 * tol * tol:
                break
            # 牛顿法重新参数化
            s = 1 - u
            d1 = 3 * (np.outer(s * s, c1 - q[0]) + np.outer(2 * s * u, c2 - c1) + np.outer(u * u, q[-1] - c2))
            d2 = 6 * (np.outer(s, c2 - 2 * c1 + q[0]) + np.outer(u, q[-1] - 2 * c2 + c1))
            num = ((b - q) * d1).sum(1)
            den = (d1 * d1).sum(1) + ((b - q) * d2).sum(1)
            u = np.clip(u - np.where(np.abs(den) > 1e-9, num / np.where(den == 0, 1, den), 0), 0, 1)
            u = np.maximum.accumulate(u)
        err, k, c1, c2 = best
        if err < tol * tol:
            out.append((c1, c2, q[-1]))
            continue
        k = min(max(k, 1), len(q) - 2)
        g = min(3, k, len(q) - 1 - k)
        t = unit(q[k + g] - q[k - g])
        if not t.any():
            t = unit(q[k + 1] - q[k])
        stack.append((i + k, j, t, t2))     # 后半段后处理
        stack.append((i, i + k, t1, -t))


def fit_loop(p, tol, sigma):
    """闭合轮廓 -> (起点, 段列表)。"""
    n = len(p)
    idx, pos = find_corners(p)
    segs = []
    line_tol = tol * 0.6
    if not idx:
        s = ndimage.gaussian_filter1d(p, min(sigma, n / 12), axis=0, mode="wrap")
        s = np.concatenate([s, s[:1]])
        t = unit(s[1] - s[-2])
        fit_curve(s, t, -t, tol, line_tol, segs)
        return s[0], segs
    for a in range(len(idx)):
        i, j = idx[a], idx[(a + 1) % len(idx)]
        if j <= i:
            j += n
        # 角点两侧第一个裂缝中点已被削角，跳过以免拉弯曲线
        inner = p[np.arange(i + 2, j - 1) % n] if j - i > 4 else p[:0]
        q = np.concatenate([[pos[a]], inner, [pos[(a + 1) % len(idx)]]])
        q = smooth_open(q, sigma)
        g = min(3, len(q) - 1)
        fit_curve(q, unit(q[g] - q[0]), unit(q[-1 - g] - q[-1]), tol, line_tol, segs)
    return np.asarray(pos[0]), segs


# ---------------------------------------------------------------- 6 路径输出

def fmt(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        return "0"
    return s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s


def join_nums(vals):
    out = ""
    for v in vals:
        s = fmt(v)
        out += s if not out or s[0] == "-" else " " + s
    return out


def path_data(loops, offset):
    """相对坐标输出；以舍入后的当前点为基准，误差不累积。"""
    parts = []
    for start, segs in loops:
        cur = np.round((start - offset) / SCALE, 2)
        parts.append("M" + join_nums(cur))
        for c1, c2, end in segs:
            e = np.round((end - offset) / SCALE, 2)
            if c1 is None:
                if (e != cur).any():
                    parts.append("l" + join_nums(e - cur))
            else:
                a, b = (c1 - offset) / SCALE - cur, (c2 - offset) / SCALE - cur
                parts.append("c" + join_nums([*a, *b, *(e - cur)]))
            cur = e
        parts.append("z")
    return "".join(parts)


_RANK = _IMAGE = _COLOR = None


def _init_worker(folder):
    global _RANK, _IMAGE, _COLOR
    _RANK, _IMAGE, _COLOR = (np.load(os.path.join(folder, f), mmap_mode="r")
                             for f in ("rank.npy", "image.npy", "color.npy"))
    cv2.setNumThreads(1)


def subpixel_shift(win, img, r):
    """边缘剖面积分：把裂缝内外各 2 像素投影到“外色 -> 内色”轴上得到覆盖率，

    总覆盖率与 2 的差就是真实边缘相对裂缝的位移。只处理露在外面的边。
    """
    H, W = win.shape
    ci = _COLOR[r].astype(float)

    def shift(y, x, ny, nx):
        def at(k):
            yy, xx = y + k * ny, x + k * nx
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            yy, xx = np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)
            return win[yy, xx], img[yy, xx].astype(float), ok
        ro, po, ok = at(1)
        ok &= (ro < r) & (ro > 0)
        co = _COLOR[ro].astype(float)
        axis = ci - co
        den = (axis ** 2).sum(1)
        def cover(p):
            return np.clip(((p - co) * axis).sum(1) / np.maximum(den, 1e-6), 0, 1)
        r2, p2, ok2 = at(2)
        ri, pi, oki = at(-1)
        r0, p0, _ = at(0)
        total = (cover(p0) + cover(po)
                 + np.where(ok2 & (r2 == ro), cover(p2), 0) + np.where(oki & (ri == r), cover(pi), 1))
        trust = np.clip((np.sqrt(den) - 12) / 24, 0, 1)       # 低反差边缘不可靠，逐渐退回裂缝位置
        return np.where(ok & (r0 == r), np.clip(total - 2, -1, 1) * trust, 0)
    return shift


def trace_region(job):
    """描一个色块。rank 图中数值大的在上层；可以放心伸进上层像素底下。"""
    r, (y0, y1, x0, x1), tol, sigma = job
    H, W = _RANK.shape
    y0, x0, y1, x1 = max(y0 - 8, 0), max(x0 - 8, 0), min(y1 + 8, H), min(x1 + 8, W)
    win = np.asarray(_RANK[y0:y1, x0:x1])
    mask, below = win == r, win < r
    k3 = np.ones((3, 3), np.uint8)
    # 被上层完全覆盖的孔洞直接填实，下层因此更简单也不会漏底
    holes, cnt = ndimage.label(~mask)
    if cnt:
        solid = np.bincount(holes.ravel(), below.ravel(), cnt + 1) == 0
        rim = np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]])
        solid[rim] = False
        solid[0] = False
        base = mask | solid[holes]
    else:
        base = mask
    # 向上层底下外扩 3 个原图像素（上层尖角磨圆后仍盖得住），但不贴近下层，避免从另一侧露色
    grow = cv2.dilate(base.astype(np.uint8), k3, iterations=6).astype(bool)
    near_below = cv2.dilate(below.astype(np.uint8), k3).astype(bool)
    shape = base | (grow & (win > r) & ~near_below)
    loops = [fit_loop(p, tol, sigma) for p in trace_cracks(shape, subpixel_shift(win, _IMAGE[y0:y1, x0:x1], r))
             if len(p) >= 4]
    return path_data(loops, np.array([PAD - x0, PAD - y0], float))


# ---------------------------------------------------------------- 渐变

def fit_gradients(lbl, img, base, boxes, area, min_gain=6.0, min_area=300):
    """大色块内部若有明显线性变化，返回 {编号: (x1, y1, x2, y2, 颜色1, 颜色2)}（原图坐标）。"""
    out = {}
    for i in np.nonzero(area >= min_area * SCALE ** 2)[0]:
        y0, y1, x0, x1 = boxes[i]
        ys, xs = np.nonzero(lbl[y0:y1, x0:x1] == i)
        step = max(1, len(ys) // 20000)
        ys, xs = ys[::step] + y0, xs[::step] + x0
        c = img[ys, xs].astype(float) - base[i]
        q = np.stack([xs - xs.mean(), ys - ys.mean()], 1)
        cov = q.T @ q
        if np.linalg.matrix_rank(cov) < 2:
            continue
        g = np.linalg.solve(cov, q.T @ c)                    # 2x3 颜色梯度
        w, v = np.linalg.eigh(g @ g.T)
        axis = v[:, 1]                                       # 颜色变化最快的方向
        t = q @ axis
        slope = (t @ c) / (t @ t)
        if (slope ** 2).sum() * (t @ t) / len(t) < min_gain:  # 每像素平方误差的下降量
            continue
        lo, hi = np.percentile(t, [1, 99])
        o = np.array([xs.mean(), ys.mean()])
        a, b = ((o + axis * s + 0.5 - PAD) / SCALE for s in (lo, hi))
        out[int(i)] = (*a, *b, base[i] + slope * lo, base[i] + slope * hi)
    return out


def hex_color(bgr):
    b, g, r = np.clip(np.round(bgr), 0, 255).astype(int)
    return f"#{r:02X}{g:02X}{b:02X}"


# ---------------------------------------------------------------- 主流程

def vectorize(bgr, opaque=None, *, lam=120.0, min_area=8.0, tol=0.4, colors=255,
              denoise=12.0, palette=0, gradient=False, workers=None, log=lambda *_: None):
    """位图数组 -> SVG 字符串。"""
    h, w = bgr.shape[:2]
    head = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
    if opaque is not None and not opaque.any():
        return head + "</svg>\n"

    smooth = cv2.bilateralFilter(bgr, 7, denoise, 2.0) if denoise > 0 else bgr
    lab, _ = snap_edges(to_lab(smooth), smooth, 1, 2)
    lbl = segment(lab, lam, min_area, colors, opaque)
    log(f"分割 {lbl.max() + 1} 块")

    # 2 倍网格精修
    big = cv2.resize(smooth, (w * SCALE, h * SCALE), interpolation=cv2.INTER_CUBIC)
    blab, bbgr = snap_edges(to_lab(big), big, 2, 2)
    lbl = lbl.repeat(SCALE, 0).repeat(SCALE, 1)
    frozen = None if opaque is None else ~opaque.repeat(SCALE, 0).repeat(SCALE, 1)
    lbl = refine_labels(lbl, blab, frozen)
    n, comp = label_components(np.where(frozen, -1, lbl) if frozen is not None else lbl)
    void = set() if frozen is None else set(np.unique(comp[frozen]).tolist())
    lbl = merge_regions(comp, n, blab, 0.0, min_area * SCALE ** 2, void)
    void = np.zeros(0, int) if frozen is None else np.unique(lbl[frozen])

    base = solve_colors(lbl, bgr, region_means(lbl, bbgr))
    if palette:
        area = np.bincount(lbl.ravel()).astype(float)
        k = min(palette, len(np.unique(base, axis=0)))
        rng = np.random.default_rng(0)
        pick = rng.choice(len(base), 20000, p=np.sqrt(area) / np.sqrt(area).sum())
        k = min(k, len(np.unique(base[pick], axis=0)))
        cv2.setRNGSeed(1)
        _, _, cen = cv2.kmeans(base[pick].astype(np.float32), k, None,
                               (cv2.TERM_CRITERIA_MAX_ITER, 30, 0), 2, cv2.KMEANS_PP_CENTERS)
        base = cen[cKDTree(cen).query(base)[1]].astype(float)

    lbl = np.pad(lbl, PAD, mode="edge")
    area = np.bincount(lbl.ravel())
    order = stacking_order(lbl, area, void)
    rank = np.zeros(len(area), np.int32)                 # rank 0 留给透明区
    rank[order] = np.arange(1, len(order) + 1)
    boxes = [(s[0].start, s[0].stop, s[1].start, s[1].stop) for s in ndimage.find_objects(lbl + 1)]
    grads = {}
    if gradient and not palette:
        grads = fit_gradients(lbl, np.pad(bbgr, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="edge"), base, boxes, area)
    log(f"精修后 {len(order)} 块")

    jobs = [(int(rank[i]), boxes[i], tol * SCALE, 1.5) for i in order]
    workers = workers or min(os.cpu_count() or 1, 12)
    with tempfile.TemporaryDirectory() as tmp:
        color = np.zeros((len(order) + 1, 3), np.float32)
        color[1:] = base[order]
        big = np.pad(big, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="edge")
        for name, arr in (("rank", rank[lbl]), ("image", big), ("color", color)):
            np.save(os.path.join(tmp, name + ".npy"), arr)
        if workers == 1 or len(jobs) < 200:
            _init_worker(tmp)
            paths = [trace_region(j) for j in jobs]
            release_rank()
        else:
            with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(tmp,)) as ex:
                paths = list(ex.map(trace_region, jobs, chunksize=16))

    defs, body = [], []
    for i, d in zip(order, paths):
        if not d:
            continue
        fill = hex_color(base[i])
        if i in grads:
            x1, y1, x2, y2, c1, c2 = grads[i]
            gid = f"g{len(defs)}"
            defs.append(f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{x1:.1f}" y1="{y1:.1f}" '
                        f'x2="{x2:.1f}" y2="{y2:.1f}"><stop stop-color="{hex_color(c1)}"/>'
                        f'<stop offset="1" stop-color="{hex_color(c2)}"/></linearGradient>')
            fill = f"url(#{gid})"
        body.append(f'<path fill="{fill}" d="{d}"/>')
    d = "<defs>\n" + "\n".join(defs) + "\n</defs>\n" if defs else ""
    return head + d + "\n".join(body) + "\n</svg>\n"


def release_rank():
    """释放内存映射，否则 Windows 无法删除临时文件。"""
    global _RANK, _IMAGE, _COLOR
    _RANK = _IMAGE = _COLOR = None


# ---------------------------------------------------------------- 渲染对比

def render_svg(data, w, h, scale=1, background=0xFFFFFFFF):
    import skia
    dom = skia.SVGDOM.MakeFromStream(skia.MemoryStream(data, True))
    if dom is None:
        raise ValueError("SVG 解析失败")
    surf = skia.Surface(w * scale, h * scale)
    canvas = surf.getCanvas()
    canvas.clear(background)
    canvas.scale(scale, scale)
    dom.setContainerSize(skia.Size(w, h))
    dom.render(canvas)
    return surf.toarray(colorType=skia.kBGRA_8888_ColorType)[:, :, :3].copy()


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / max(np.mean((a.astype(float) - b) ** 2), 1e-9))


def collect(inputs):
    files = []
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"找不到输入: {s}")
    return files


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace") if hasattr(s, "reconfigure") else None
    ap = argparse.ArgumentParser(description="位图转 SVG 矢量化描摹")
    ap.add_argument("inputs", nargs="+", help="图像文件或文件夹，可多个")
    ap.add_argument("-o", "--output", help="输出 .svg（单张时）或输出文件夹；默认与原图同目录")
    ap.add_argument("--detail", choices=PRESETS, default="medium", help="精细度预设，默认 medium")
    ap.add_argument("--lam", type=float, help="色块合并阈值，越大越概括（覆盖预设）")
    ap.add_argument("--min-area", type=float, help="最小色块面积，原图像素（覆盖预设）")
    ap.add_argument("--tol", type=float, help="曲线拟合误差，原图像素（覆盖预设）")
    ap.add_argument("--denoise", type=float, default=12.0, help="去纹理强度，0 关闭，默认 12")
    ap.add_argument("--palette", type=int, default=0, help="限制最终颜色数，0 不限（开启后不生成渐变）")
    ap.add_argument("--gradient", action="store_true", help="大色块使用线性渐变填充")
    ap.add_argument("--workers", type=int, help="并行进程数")
    ap.add_argument("--compare", action="store_true", help="另存“原图|SVG 渲染”对比图并报告 PSNR（需要 skia-python）")
    a = ap.parse_args()

    files = collect(a.inputs)
    if not files:
        sys.exit("没有找到图像文件")
    single = a.output and a.output.lower().endswith(".svg")
    if single and len(files) > 1:
        sys.exit("多个输入时 -o 必须是文件夹")
    opts = dict(PRESETS[a.detail])
    opts.update({k: v for k, v in (("lam", a.lam), ("min_area", a.min_area), ("tol", a.tol)) if v is not None})

    failed = 0
    for f in files:
        t = time.time()
        try:
            out = Path(a.output) if single else Path(a.output or f.parent) / (f.stem + ".svg")
            out.parent.mkdir(parents=True, exist_ok=True)
            img, opaque = read_image(f)
            svg = vectorize(img, opaque, denoise=a.denoise, palette=a.palette,
                            gradient=a.gradient, workers=a.workers, **opts)
            data = svg.encode("utf-8")
            out.write_bytes(data)
            msg = (f"{f.name} -> {out}  {svg.count('<path')} 条路径  {len(data) / 1024:.0f} KB  "
                   f"{len(set(re.findall(r'#[0-9A-F]{6}', svg)))} 色")
            if a.compare:
                h, w = img.shape[:2]
                ren = render_svg(data, w, h)
                ref = img if opaque is None else np.where(opaque[:, :, None], img, 255).astype(np.uint8)
                write_image(out.with_name(out.stem + "_对比.png"), np.hstack([ref, ren]))
                msg += f"  PSNR {psnr(ref, ren):.2f} dB"
            print(f"{msg}  {time.time() - t:.1f}s", flush=True)
        except Exception as e:  # 批处理中单张失败不影响其余
            failed += 1
            print(f"{f.name} 失败: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
