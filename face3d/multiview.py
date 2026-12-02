"""Dựng mô hình 3D của một VẬT bất kỳ từ nhiều ảnh chụp tự do quanh vật (1 điện thoại).

Mỗi ảnh có tờ marker ArUco (tools/make_marker_sheet.py) nằm phẳng quanh vật, nên:
  Bước 2  solvePnP trên marker -> vị trí máy (R, t, mm) của TỪNG ảnh, chung một hệ toạ độ gắn với tờ giấy
          (gốc ở tâm giấy, x phải, y lên, z ra khỏi mặt giấy);
  Bước 3  mặt nạ vật (trừ màu giấy / ngưỡng HSV / GrabCut);
  Bước 4  Visual Hull: đục voxel theo mặt nạ của mọi ảnh (thô -> mịn);
  Bước 6  marching cubes -> lưới kín -> STL (mm).
Không phụ thuộc loại vật: đổi vật chỉ đổi cấu hình (mask, bbox, step) trong session.yaml.
Giới hạn: visual hull lồi theo silhouette, nên KHÔNG dựng được chỗ lõm không thấy trong đường viền.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import measure

from .io_utils import ROOT, save_json
from .meshing import save_solid_stl

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ----------------------------------------------------------------------------
# Bước 2 - vị trí máy từ marker
# ----------------------------------------------------------------------------
def load_layout(path):
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    j = json.load(open(p, "r", encoding="utf-8"))
    markers = {int(k): np.asarray(v, np.float32) for k, v in j["markers"].items()}
    return {"markers": markers, "inner_free_mm": tuple(j["inner_free_mm"]), "marker_mm": j["marker_mm"],
            "paper_mm": tuple(j["paper_mm"]),
            "dictionary": j.get("dictionary", "DICT_4X4_250")}


def scale_K(K, calib_size, img_size):
    """K của ảnh calib (w,h) -> K của ảnh (w,h) khác độ phân giải, cùng tỉ lệ và không crop."""
    (cw, ch), (w, h) = calib_size, img_size
    if abs(cw / ch - w / h) > 0.01:
        raise ValueError(f"Ảnh {w}x{h} khác tỉ lệ ảnh hiệu chỉnh {cw}x{ch} (đổi hướng máy hoặc crop?)")
    s = w / cw
    K2 = K.copy().astype(np.float64)
    K2[:2] *= s
    return K2


def _detector(layout):
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, layout["dictionary"]))
    prm = cv2.aruco.DetectorParameters()
    prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dic, prm)


def view_pose(und, K, layout, min_markers=6, max_err=1.5, detector=None):
    """Ảnh ĐÃ KHỬ MÉO -> dict(R, t, n_markers, err_px, corners) hoặc dict(error=...)."""
    det = detector or _detector(layout)
    corners, ids, _ = det.detectMarkers(und)
    if ids is None:
        return {"error": "không thấy marker nào"}
    obj, pts, mids, quads = [], [], [], []
    for c, i in zip(corners, ids.ravel()):
        if int(i) in layout["markers"]:
            obj.append(layout["markers"][int(i)])
            pts.append(c.reshape(4, 2))
            mids.append(int(i))
            quads.append(c.reshape(4, 2))
    if len(obj) < min_markers:
        return {"error": f"chỉ {len(obj)} marker (cần ≥ {min_markers})"}
    obj, pts = np.concatenate(obj).astype(np.float64), np.concatenate(pts).astype(np.float64)
    keep = np.ones(len(obj), bool)
    for _ in range(2):                      # vòng 2: bỏ marker có sai số lớn
        ok, rv, tv = cv2.solvePnP(obj[keep], pts[keep], K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return {"error": "solvePnP thất bại"}
        rv, tv = cv2.solvePnPRefineLM(obj[keep], pts[keep], K, None, rv, tv)
        proj = cv2.projectPoints(obj, rv, tv, K, None)[0].reshape(-1, 2)
        e = np.linalg.norm(proj - pts, axis=1)
        per_marker = e.reshape(-1, 4).mean(1)
        bad = per_marker > max(3 * np.median(per_marker), 1.0)
        keep = np.repeat(~bad, 4)
        if not bad.any():
            break
    err = float(e[keep].mean())
    if keep.sum() < 4 * min_markers:
        return {"error": f"sau khi bỏ marker lỗi còn {keep.sum() // 4} marker"}
    if err > max_err:
        return {"error": f"sai số tái chiếu {err:.2f}px > {max_err}px"}
    R = cv2.Rodrigues(rv)[0]
    return {"R": R, "t": tv.ravel(), "n_markers": int(keep.sum() // 4), "err_px": err,
            "quads": [q for q, b in zip(quads, ~bad) if b]}


def project(P, R, t, K):
    """P (N,3) mm -> (u, v, z_cam)."""
    c = P @ R.T + t
    z = c[:, 2]
    zz = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return K[0, 0] * c[:, 0] / zz + K[0, 2], K[1, 1] * c[:, 1] / zz + K[1, 2], z


# ----------------------------------------------------------------------------
# Bước 3 - mặt nạ vật
# ----------------------------------------------------------------------------
def _roi_polygon(zone, z_max, R, t, K, shape, dilate=6):
    hx, hy = zone[0] / 2, zone[1] / 2
    P = np.array([(x, y, z) for x in (-hx, hx) for y in (-hy, hy) for z in (0, z_max)], np.float64)
    u, v, _ = project(P, R, t, K)
    hull = cv2.convexHull(np.stack([u, v], 1).astype(np.float32)).astype(np.int32)
    roi = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(roi, hull, 1)
    return cv2.dilate(roi, np.ones((2 * dilate + 1,) * 2, np.uint8)) > 0


def _footprint_mask(zone, R, t, K, shape):
    hx, hy = zone[0] / 2, zone[1] / 2
    P = np.array([(-hx, -hy, 0), (hx, -hy, 0), (hx, hy, 0), (-hx, hy, 0)], np.float64)
    u, v, _ = project(P, R, t, K)
    f = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(f, np.round(np.stack([u, v], 1)).astype(np.int32), 1)
    return f > 0


def _paper_polygon_mask(paper_mm, R, t, K, shape):
    hx, hy = paper_mm[0] / 2, paper_mm[1] / 2
    P = np.array([(-hx, -hy, 0), (hx, -hy, 0), (hx, hy, 0), (-hx, hy, 0)], np.float64)
    u, v, _ = project(P, R, t, K)
    f = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(f, np.round(np.stack([u, v], 1)).astype(np.int32), 1)
    return f > 0


def _table_foreground(lab, on_paper, roi, thr, rng=np.random.default_rng(0)):
    """Nền bàn (ngoài tờ giấy): mô hình màu từ pixel xa vật; trả về mask 'khác màu bàn'."""
    # dải nền ngay sát mép giấy (nền gần, đồng nhất hơn cả căn phòng phía sau)
    pp = on_paper.astype(np.uint8)
    w = max(40, lab.shape[1] // 18)
    band = cv2.dilate(pp, np.ones((2 * w + 1,) * 2, np.uint8)).astype(bool) & ~cv2.dilate(pp, np.ones((25, 25), np.uint8)).astype(bool)
    far = band & ~roi
    if far.sum() < 2000:
        far = ~cv2.dilate((on_paper | roi).astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
    ys, xs = np.nonzero(far)
    if len(ys) < 2000:
        return np.ones(lab.shape[:2], bool)          # không thấy nền bàn: không phân biệt được
    sel = rng.choice(len(ys), min(20000, len(ys)), replace=False)
    vals = lab[ys[sel], xs[sel]].astype(np.float32)
    med, sd = np.median(vals, axis=0), vals.std(axis=0)
    d = np.linalg.norm(lab.astype(np.float32) - med, axis=2)
    mad = 1.4826 * np.median(np.abs(vals - med), axis=0)
    return d > max(thr, 3.0 * float(np.linalg.norm(mad)))


def _paper_stats(lab, zone, R, t, K, inset=8.0, step=5.0):
    """Màu giấy: lấy mẫu trên vành sát marker của vùng trống (xa vật)."""
    hx, hy = zone[0] / 2 - inset, zone[1] / 2 - inset
    xs = np.arange(-hx, hx + 1e-6, step)
    ys = np.arange(-hy, hy + 1e-6, step)
    ring = [(x, -hy, 0) for x in xs] + [(x, hy, 0) for x in xs] + [(-hx, y, 0) for y in ys] + [(hx, y, 0) for y in ys]
    u, v, z = project(np.array(ring, np.float64), R, t, K)
    ok = (u >= 0) & (v >= 0) & (u < lab.shape[1] - 1) & (v < lab.shape[0] - 1) & (z > 0)
    vals = lab[v[ok].astype(int), u[ok].astype(int)].astype(np.float32)
    if len(vals) < 10:
        raise RuntimeError("Không lấy được mẫu màu giấy (vùng trống ngoài khung ảnh?)")
    return np.median(vals, axis=0)


def object_mask(und, pose, K, layout, mcfg, z_max):
    """Mặt nạ vật trong ảnh đã khử méo. Trả về (mask uint8 0/255, roi bool)."""
    zone = layout["inner_free_mm"]
    roi = _roi_polygon(zone, z_max, pose["R"], pose["t"], K, und.shape)
    method = mcfg.get("method", "paper")
    if method == "paper":
        lab = cv2.cvtColor(cv2.GaussianBlur(und, (5, 5), 0), cv2.COLOR_BGR2LAB)
        ref = _paper_stats(lab, zone, pose["R"], pose["t"], K)
        d = lab.astype(np.float32) - ref
        chroma = np.hypot(d[..., 1], d[..., 2])
        m = (chroma > mcfg.get("chroma_thr", 14)) | (-d[..., 0] > mcfg.get("light_thr", 70))
        # pixel nằm ngoài tờ giấy (nền bàn) chỉ tính là vật nếu cũng khác màu bàn
        on_paper = _paper_polygon_mask(layout["paper_mm"], pose["R"], pose["t"], K, und.shape)
        m &= on_paper | _table_foreground(lab, on_paper, roi, mcfg.get("table_thr", 25))
    elif method == "hsv":
        hsv = cv2.cvtColor(cv2.GaussianBlur(und, (5, 5), 0), cv2.COLOR_BGR2HSV)
        lo, hi = np.array(mcfg["hsv_lo"], np.uint8), np.array(mcfg["hsv_hi"], np.uint8)
        m = cv2.inRange(hsv, lo, hi) > 0
    elif method == "grabcut":
        ys, xs = np.nonzero(roi)
        rect = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min()))
        gm = np.zeros(und.shape[:2], np.uint8)
        s = 0.5
        small = cv2.resize(und, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        gms = np.zeros(small.shape[:2], np.uint8)
        r2 = tuple(int(v * s) for v in rect)
        cv2.grabCut(small, gms, r2, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
        m = cv2.resize(((gms == 1) | (gms == 3)).astype(np.uint8), und.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    else:
        raise ValueError(f"mask.method không hợp lệ: {method}")
    m = (m & roi).astype(np.uint8)
    mk = np.zeros_like(m)
    for q in pose["quads"]:                     # marker không phải vật (nới 1/2 cạnh marker cho viền trắng)
        c = q.mean(0)
        cv2.fillConvexPoly(mk, np.round(c + (q - c) * 1.35).astype(np.int32), 1)
    m[mk > 0] = 0
    o, c = mcfg.get("open_px", 3), mcfg.get("close_px", 7)
    if o:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (o, o)))
    if c:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c, c)))
    # vật nằm trên giấy: chỉ giữ thành phần chồng lên nhiều nhất vùng đặt vật (z = 0) -> bỏ nền bàn trong ROI
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros_like(m), roi
    foot = _footprint_mask(zone, pose["R"], pose["t"], K, und.shape)
    ov = np.bincount(lab_[foot].ravel(), minlength=n)[1:]
    if ov.max() == 0:
        return np.zeros_like(m), roi
    m = (lab_ == 1 + int(np.argmax(ov)))
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    if mcfg.get("convex", False):               # vật lồi (rubik, hộp): lấp mặt trắng trùng màu giấy bằng bao lồi
        cnt = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        m = cv2.fillConvexPoly(np.zeros_like(m), cv2.convexHull(np.vstack(cnt)), 1)
    e = mcfg.get("erode_px", 0)
    if e > 0:
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1,) * 2))
    return m * 255, roi


# ----------------------------------------------------------------------------
# Bước 4 - Visual Hull
# ----------------------------------------------------------------------------
def _grid(bbox, step):
    x0, x1, y0, y1, z0, z1 = bbox
    xs = np.arange(x0, x1 + 1e-6, step)
    ys = np.arange(y0, y1 + 1e-6, step)
    zs = np.arange(z0, z1 + 1e-6, step)
    return xs, ys, zs


def carve(masks, poses, K, bbox, step, min_vote=0.98, min_views=3, verbose=False):
    """Voxel được giữ nếu trong ≥ min_vote số ảnh nhìn thấy nó, voxel nằm trong mặt nạ.
    Trả về (occ bool [nx,ny,nz], (xs,ys,zs))."""
    xs, ys, zs = _grid(bbox, step)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    vis = np.zeros(len(P), np.int16)
    inn = np.zeros(len(P), np.int16)
    for m, pz in zip(masks, poses):
        u, v, z = project(P, pz["R"], pz["t"], K)
        ui, vi = np.round(u).astype(np.int32), np.round(v).astype(np.int32)
        ok = (z > 0) & (ui >= 0) & (vi >= 0) & (ui < m.shape[1]) & (vi < m.shape[0])
        hit = np.zeros(len(P), bool)
        hit[ok] = m[vi[ok], ui[ok]] > 0
        vis += ok
        inn += hit
    occ = (vis >= min_views) & (inn >= np.ceil(min_vote * vis))
    return occ.reshape(X.shape), (xs, ys, zs)


def hull_two_stage(masks, poses, K, zone, z_max, coarse_step, step, min_vote, bbox=None, margin=3.0, say=print):
    if bbox is None:
        bbox = (-zone[0] / 2, zone[0] / 2, -zone[1] / 2, zone[1] / 2, 0.0, z_max)
    occ, (xs, ys, zs) = carve(masks, poses, K, bbox, coarse_step, min_vote)
    if not occ.any():
        raise RuntimeError("Hull rỗng ở bước thô: kiểm tra mặt nạ và vị trí máy")
    ix, iy, iz = (np.nonzero(occ.any(axis=tuple(a for a in range(3) if a != k)))[0] for k in range(3))
    b2 = (xs[ix.min()] - margin, xs[ix.max()] + margin, ys[iy.min()] - margin, ys[iy.max()] + margin,
          0.0, zs[iz.max()] + margin)
    say(f"[Hull] thô {coarse_step} mm: hộp bao {b2[1] - b2[0]:.0f} x {b2[3] - b2[2]:.0f} x {b2[5]:.0f} mm")
    occ, ax = carve(masks, poses, K, b2, step, min_vote)
    lab, n = ndi.label(occ)
    if n > 1:                                   # giữ khối lớn nhất (bỏ đốm do mặt nạ nhiễu)
        sizes = ndi.sum(occ, lab, range(1, n + 1))
        occ = lab == 1 + int(np.argmax(sizes))
    return occ, ax, b2



def photo_refine(occ, axes, imgs, masks, poses, K, scale=0.5, iters=12, thr=28.0, min_views=4, edge_px=4, say=print):
    """Space carving theo màu: voxel bề mặt mà màu nhìn thấy ở các ảnh khác nhau nhiều thì bị cắt.
    imgs: ảnh BGR đã thu nhỏ `scale`; chỉ lấy mẫu màu ở pixel cách biên mặt nạ >= edge_px."""
    xs, ys, zs = axes
    step = float(xs[1] - xs[0])
    occ = occ.copy()
    Ks = K.copy()
    Ks[:2] *= scale
    dts = [cv2.distanceTransform(cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST),
                                 cv2.DIST_L2, 3) for m in masks]
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1)
    for it in range(iters):
        surf = occ & ~ndi.binary_erosion(occ, iterations=1)
        idx = np.argwhere(surf)
        P = grid[surf]
        cols = np.zeros((len(P), len(imgs), 3), np.float32)
        valid = np.zeros((len(P), len(imgs)), bool)
        for j, (im, dt, pz) in enumerate(zip(imgs, dts, poses)):
            u, v, z = project(P, pz["R"], pz["t"], Ks)
            ui, vi = np.round(u).astype(np.int32), np.round(v).astype(np.int32)
            ok = (z > 0) & (ui >= 1) & (vi >= 1) & (ui < im.shape[1] - 1) & (vi < im.shape[0] - 1)
            zb = np.full(im.shape[:2], np.inf, np.float32)           # z-buffer từ các voxel bề mặt
            np.minimum.at(zb, (vi[ok], ui[ok]), z[ok].astype(np.float32))
            zb = cv2.erode(zb, np.ones((3, 3), np.uint8))            # lấp khe giữa các voxel (min 3x3)
            vis = ok.copy()
            vis[ok] = z[ok] <= zb[vi[ok], ui[ok]] + 1.5 * step + 0.7
            vis[ok] &= dt[vi[ok], ui[ok]] >= edge_px
            valid[:, j] = vis
            cols[vis, j] = im[vi[vis], ui[vis]]
        n = valid.sum(1)
        w = valid[..., None]
        mean = (cols * w).sum(1) / np.maximum(n, 1)[:, None]
        var = (((cols - mean[:, None]) ** 2) * w).sum((1, 2)) / np.maximum(n, 1) / 3
        bad = (n >= min_views) & (np.sqrt(var) > thr)
        if not bad.any():
            break
        b = idx[bad]
        occ[b[:, 0], b[:, 1], b[:, 2]] = False
        lab, nl = ndi.label(occ)
        if nl > 1:
            occ = lab == 1 + int(np.argmax(ndi.sum(occ, lab, range(1, nl + 1))))
        say(f"   [photo] vòng {it + 1}: cắt {int(bad.sum())} voxel / {len(P)} voxel bề mặt")
    return occ


def top_plane_cut(occ, axes, imgs, poses, K, scale=0.5, say=print):
    """Vật có mặt trên phẳng (rubik, hộp): ảnh nhìn từ trên không cắt được đỉnh nên hull bị dài lên.
    Quét mặt phẳng z = const trên vùng giữa đỉnh hull: độ cao đúng là nơi màu giữa các ảnh khớp nhất
    (độ lệch chuẩn nhỏ nhất); cắt phần hull nằm trên mặt phẳng đó."""
    xs, ys, zs = axes
    Ks = K.copy()
    Ks[:2] *= scale
    ix, iy, iz = (np.nonzero(occ.any(axis=tuple(a for a in range(3) if a != k)))[0] for k in range(3))
    cx, cy = 0.5 * (xs[ix.min()] + xs[ix.max()]), 0.5 * (ys[iy.min()] + ys[iy.max()])
    hx, hy = 0.3 * (xs[ix.max()] - xs[ix.min()]), 0.3 * (ys[iy.max()] - ys[iy.min()])
    gx, gy = np.meshgrid(np.arange(cx - hx, cx + hx, 0.7), np.arange(cy - hy, cy + hy, 0.7))
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for im in imgs]
    zc = np.arange(zs[iz.max()] * 0.5, zs[iz.max()] + 0.01, 1.0)
    score = []
    for z in zc:
        Q = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], 1)
        A = np.full((len(poses), len(Q)), np.nan, np.float32)
        for j, (g, pz) in enumerate(zip(grays, poses)):
            u, v, zz = project(Q, pz["R"], pz["t"], Ks)
            ui, vi = np.round(u).astype(int), np.round(v).astype(int)
            ok = (zz > 0) & (ui >= 0) & (ui < g.shape[1]) & (vi >= 0) & (vi < g.shape[0])
            A[j, ok] = g[vi[ok], ui[ok]]
        score.append(np.nanmean(np.nanstd(A, 0)))
    score = np.convolve(np.array(score), np.ones(3) / 3, mode="same")
    score[0] = score[-1] = np.inf
    z_top = float(zc[int(np.argmin(score))])
    out = occ.copy()
    out[:, :, zs > z_top + 0.5] = False
    say(f"   [mặt trên] độ cao mặt phẳng đỉnh ước lượng {z_top:.1f} mm (hull gốc {zs[iz.max()]:.1f} mm)")
    return out


def _silhouette(occ, axes, pose, K, shape):
    surf = occ & ~ndi.binary_erosion(occ)
    xs, ys, zs = axes
    P = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1)[surf]
    u, v, z = project(P, pose["R"], pose["t"], K)
    ok = (z > 0) & (u >= 0) & (v >= 0) & (u < shape[1]) & (v < shape[0])
    sil = np.zeros(shape[:2], np.uint8)
    sil[np.round(v[ok]).astype(int), np.round(u[ok]).astype(int)] = 1
    sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return ndi.binary_fill_holes(sil).astype(np.uint8)


def refine_mask_with_prior(und, sil, scale=0.5, margin=22, core=10):
    """GrabCut khởi tạo từ bóng của hull sơ bộ: chắc chắn là vật ở lõi, chắc chắn nền ngoài vành `margin` px."""
    small = cv2.resize(und, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sl = cv2.resize(sil, small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    m = int(margin * scale)
    c = max(1, int(core * scale))
    gc = np.full(sl.shape, cv2.GC_BGD, np.uint8)
    gc[cv2.dilate(sl, np.ones((2 * m + 1,) * 2, np.uint8)) > 0] = cv2.GC_PR_BGD
    gc[sl > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(sl, np.ones((2 * c + 1,) * 2, np.uint8)) > 0] = cv2.GC_FGD
    if not (gc == cv2.GC_FGD).any():
        return None
    cv2.grabCut(small, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    r = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    r = cv2.resize(r, und.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    r = cv2.morphologyEx(r, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(r, 8)
    if n <= 1:
        return None
    ov = np.bincount(lab_[sil > 0].ravel(), minlength=n)[1:]
    r = (lab_ == 1 + int(np.argmax(ov)))
    return ndi.binary_fill_holes(r).astype(np.uint8) * 255

# ----------------------------------------------------------------------------
# Bước 6 - lưới, STL
# ----------------------------------------------------------------------------
def occupancy_to_mesh(occ, axes, sigma=0.8):
    xs, ys, zs = axes
    step = float(xs[1] - xs[0])
    vol = np.pad(occ.astype(np.float32), 2)
    if sigma > 0:
        vol = ndi.gaussian_filter(vol, sigma)
    V, F, _, _ = measure.marching_cubes(vol, level=0.5, spacing=(step,) * 3)
    V = V + np.array([xs[0] - 2 * step, ys[0] - 2 * step, zs[0] - 2 * step])
    tri = V[F]
    vol_signed = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
    if vol_signed < 0:
        F = F[:, ::-1]
    return V, F


def mesh_dims(V):
    d = V.max(0) - V.min(0)
    return {"x_mm": float(d[0]), "y_mm": float(d[1]), "z_mm": float(d[2])}


# ----------------------------------------------------------------------------
# Toàn bộ quy trình
# ----------------------------------------------------------------------------
def list_images(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT)


def run_multiview(session, out_dir, cfg, images_dir=None, verbose=True, save=True):
    session, out = Path(session), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)
    mv = cfg["multiview"]
    t0 = time.time()
    cp = np.load(session / "camera_params.npz")
    K0, D0, csize = cp["K"], cp["D"], tuple(int(v) for v in cp["image_size"])
    layout = load_layout(mv["marker_layout"])
    files = list_images(images_dir or (session / "views_mv"))
    if not files:
        raise ValueError(f"Không có ảnh trong {images_dir or session / 'views_mv'}")
    say(f"[Bước 2-3] {len(files)} ảnh, marker {layout['marker_mm']:.0f} mm, vùng trống "
        f"{layout['inner_free_mm'][0]:.0f} x {layout['inner_free_mm'][1]:.0f} mm")
    det = _detector(layout)
    masks, poses, rows, K = [], [], [], None
    imgs_small, unds = [], []
    z_max = float(mv["z_max_mm"])
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            rows.append({"file": f.name, "status": "không đọc được"})
            continue
        K = scale_K(K0, csize, (img.shape[1], img.shape[0]))
        if mv.get("focal_px"):                                   # ghi đè tiêu cự (px, theo cỡ ảnh đang xử lý)
            K = K.copy()
            K[0, 0] = K[1, 1] = float(mv["focal_px"])
        und = cv2.undistort(img, K, D0) if mv.get("use_distortion", True) else img
        pz = view_pose(und, K, layout, mv["min_markers"], mv["max_reproj_px"], det)
        if "error" in pz:
            rows.append({"file": f.name, "status": "BỎ: " + pz["error"]})
            say(f"   {f.name}: BỎ ({pz['error']})")
            continue
        m, _ = object_mask(und, pz, K, layout, mv["mask"], z_max)
        area = int((m > 0).sum())
        if area < 500:
            rows.append({"file": f.name, "status": "BỎ: mặt nạ rỗng"})
            say(f"   {f.name}: BỎ (mặt nạ rỗng)")
            continue
        if save:
            (out / "masks").mkdir(exist_ok=True)
            vis = und.copy()
            cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(vis, cnts, -1, (0, 0, 255), max(2, img.shape[1] // 600))
            cv2.imwrite(str(out / "masks" / f"{f.stem}.jpg"), cv2.resize(vis, None, fx=0.4, fy=0.4))
        masks.append(m)
        poses.append(pz)
        if mv.get("refine_masks"):
            unds.append(und)
        if mv.get("photo_refine") or mv.get("top_plane"):
            imgs_small.append(cv2.resize(cv2.GaussianBlur(und, (0, 0), 1.5), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        C = -pz["R"].T @ pz["t"]
        elev = float(np.degrees(np.arcsin(C[2] / np.linalg.norm(C))))
        rows.append({"file": f.name, "status": "ok", "n_markers": pz["n_markers"], "err_px": pz["err_px"],
                     "elev_deg": elev, "dist_mm": float(np.linalg.norm(C)), "mask_px": area})
    if len(poses) < 6:
        raise RuntimeError(f"Chỉ {len(poses)} ảnh dùng được (cần ≥ 6): chụp thêm ảnh thấy rõ marker")
    errs = [r["err_px"] for r in rows if r["status"] == "ok"]
    say(f"[Bước 2] {len(poses)}/{len(files)} ảnh dùng được; sai số tái chiếu marker trung bình {np.mean(errs):.2f}px "
        f"(lớn nhất {np.max(errs):.2f}px); độ cao góc nhìn {min(r['elev_deg'] for r in rows if r['status']=='ok'):.0f}"
        f"–{max(r['elev_deg'] for r in rows if r['status']=='ok'):.0f}°")
    t1 = time.time()
    if mv.get("refine_masks"):
        # hull sơ bộ từ các ảnh nhìn từ trên (mặt nạ tin cậy), rồi dùng bóng của nó làm mồi GrabCut cho mọi ảnh
        el_min = float(mv.get("prior_min_elev", 30))
        hi = [i for i, r in enumerate([r for r in rows if r["status"] == "ok"]) if r["elev_deg"] >= el_min]
        if len(hi) >= 6:
            o0, ax0, _ = hull_two_stage([masks[i] for i in hi], [poses[i] for i in hi], K, layout["inner_free_mm"], z_max,
                                        mv["coarse_step_mm"], 1.0, mv["min_vote"], mv.get("bbox_mm"), say=lambda *a: None)
            if mv.get("top_plane"):
                o0 = top_plane_cut(o0, ax0, imgs_small, poses, K, say=say)
            new_masks = []
            for i, (m, pz, und_) in enumerate(zip(masks, poses, unds)):
                r = refine_mask_with_prior(und_, _silhouette(o0, ax0, pz, K, und_.shape))
                new_masks.append(r if r is not None else m)
                if save:
                    vis = und_.copy()
                    cn = cv2.findContours(new_masks[-1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                    cv2.drawContours(vis, cn, -1, (0, 255, 0), 3)
                    cv2.imwrite(str(out / "masks" / f"refined_{i:03d}.jpg"), cv2.resize(vis, None, fx=0.4, fy=0.4))
            masks = new_masks
            say(f"[Bước 3b] đã tinh chỉnh mặt nạ {len(masks)} ảnh bằng GrabCut + hull sơ bộ ({len(hi)} ảnh độ cao ≥ {el_min:.0f}°)")
    occ, axes, bbox = hull_two_stage(masks, poses, K, layout["inner_free_mm"], z_max, mv["coarse_step_mm"],
                                     mv["step_mm"], mv["min_vote"], mv.get("bbox_mm"), say=say)
    if mv.get("top_plane"):
        occ = top_plane_cut(occ, axes, imgs_small, poses, K, say=say)
    if mv.get("photo_refine"):
        occ = photo_refine(occ, axes, imgs_small, masks, poses, K, thr=float(mv.get("photo_thr", 28)), say=say)
    V, F = occupancy_to_mesh(occ, axes, mv["smooth_sigma_vox"])
    stl = out / "object_hull.stl"
    rep = save_solid_stl(stl, V, F, header=b"multiview-hull")
    dims = mesh_dims(V)
    res = {"mode": "multiview_hull", "n_images": len(files), "n_used": len(poses), "views": rows,
           "dims_mm": dims, "volume_mm3": rep["signed_volume_mm3"], "bbox_mm": list(map(float, bbox)),
           "mesh": rep, "step_mm": mv["step_mm"],
           "timing_s": {"poses_masks": t1 - t0, "hull_mesh": time.time() - t1, "total": time.time() - t0}}
    ref = (cfg.get("reference_dims_mm") or {})
    if ref:
        res["reference_dims_mm"] = ref
    say(f"[Bước 4-6] {rep['n_triangles']:,} tam giác, kín={rep['watertight']}, thể tích {rep['signed_volume_mm3']:.0f} mm³, "
        f"kích thước {dims['x_mm']:.1f} x {dims['y_mm']:.1f} x {dims['z_mm']:.1f} mm")
    if save:
        save_json(out / "metrics.json", res)
    res["_V"], res["_F"] = V, F
    return res
