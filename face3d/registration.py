"""Bước 5 - Ghép 3 góc nhìn thành 1 khối mặt thống nhất (TV2).

1. Căn chỉnh thô: SIFT trên ảnh chính diện và ảnh nghiêng, Lowe ratio test,
   tra toạ độ 3D của từng keypoint trên bản đồ điểm của mỗi góc -> cặp điểm 3D-3D,
   RANSAC (vòng lặp tự viết) + Kabsch ước lượng [R | t] ban đầu.
2. Căn chỉnh tinh: ICP point-to-plane (tự cài bằng KD-tree) khớp đám mây trái/phải
   vào hệ toạ độ của góc chính diện.
3. Gộp, lọc điểm ngoại lai, làm mịn vùng giao nhau (trung bình voxel).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .geometry import (apply_T, estimate_normals, kabsch, make_T,
                       statistical_outlier_mask, voxel_downsample)


# ----------------------------------------------------------------------------
# Căn chỉnh thô
# ----------------------------------------------------------------------------
def sift_matches(img_a, img_b, mask_a=None, mask_b=None, ratio=0.8, detector="sift",
                 clahe_clip=3.0):
    """Khớp đặc trưng + Lowe ratio test. Da mặt mịn ít đặc trưng nên mặc định tăng
    tương phản cục bộ bằng CLAHE trước khi dò (clahe_clip=0 để tắt)."""
    ga = img_a if img_a.ndim == 2 else cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gb = img_b if img_b.ndim == 2 else cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    if clahe_clip and clahe_clip > 0:
        cl = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        ga, gb = cl.apply(ga), cl.apply(gb)
    if detector == "orb":
        det = cv2.ORB_create(8000, fastThreshold=5)
        norm = cv2.NORM_HAMMING
    else:
        det = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.004)
        norm = cv2.NORM_L2
    ka, da = det.detectAndCompute(ga, mask_a)
    kb, db = det.detectAndCompute(gb, mask_b)
    if da is None or db is None or len(ka) < 3 or len(kb) < 3:
        return np.zeros((0, 2)), np.zeros((0, 2))
    knn = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    return pa.reshape(-1, 2), pb.reshape(-1, 2)


def lookup_points(pointmap, uv, radius=2):
    """Lấy điểm 3D tại toạ độ pixel (dùng điểm hợp lệ gần nhất trong cửa sổ nhỏ)."""
    H, W = pointmap.shape[:2]
    out = np.full((len(uv), 3), np.nan)
    for i, (u, v) in enumerate(np.round(uv).astype(int)):
        u0, u1 = max(u - radius, 0), min(u + radius + 1, W)
        v0, v1 = max(v - radius, 0), min(v + radius + 1, H)
        win = pointmap[v0:v1, u0:u1].reshape(-1, 3)
        ok = np.isfinite(win[:, 2])
        if ok.any():
            out[i] = np.median(win[ok], axis=0)
    return out


def ransac_rigid(A, B, thresh=4.0, iters=3000, seed=0):
    """RANSAC: mẫu tối thiểu 3 cặp điểm -> Kabsch -> đếm inlier; cuối cùng ước lượng lại."""
    rng = np.random.default_rng(seed)
    n = len(A)
    best = np.zeros(n, bool)
    if n < 3:
        return np.eye(4), best
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        # bỏ mẫu suy biến (3 điểm gần thẳng hàng)
        if np.linalg.norm(np.cross(A[idx[1]] - A[idx[0]], A[idx[2]] - A[idx[0]])) < 1e-3:
            continue
        R, t = kabsch(A[idx], B[idx])
        inl = np.linalg.norm(A @ R.T + t - B, axis=1) < thresh
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 3:
        return np.eye(4), best
    R, t = kabsch(A[best], B[best])
    inl = np.linalg.norm(A @ R.T + t - B, axis=1) < thresh
    R, t = kabsch(A[inl], B[inl])
    return make_T(R, t), inl


def coarse_align(img_src, img_dst, pm_src, pm_dst, mask_src=None, mask_dst=None,
                 ratio=0.8, thresh=4.0, detector="sift", clahe_clip=3.0, min_inliers=8):
    """Ước lượng T (src -> dst) từ đặc trưng 2D + bản đồ điểm 3D."""
    pa, pb = sift_matches(img_src, img_dst, mask_src, mask_dst, ratio, detector, clahe_clip)
    info = {"n_matches": int(len(pa))}
    if len(pa) < 3:
        info.update(n_inliers=0, ok=False)
        return np.eye(4), info
    A = lookup_points(pm_src, pa)
    B = lookup_points(pm_dst, pb)
    ok = np.isfinite(A[:, 2]) & np.isfinite(B[:, 2])
    A, B = A[ok], B[ok]
    T, inl = ransac_rigid(A, B, thresh)
    info.update(n_3d=int(len(A)), n_inliers=int(inl.sum()),
                ok=bool(inl.sum() >= min_inliers),
                rmse_inliers_mm=float(np.sqrt((np.linalg.norm(apply_T(T, A[inl]) - B[inl], axis=1) ** 2).mean()))
                if inl.sum() else None)
    return T, info


# ----------------------------------------------------------------------------
# ICP point-to-plane
# ----------------------------------------------------------------------------
def _small_rotation(w):
    R, _ = cv2.Rodrigues(np.asarray(w, np.float64).reshape(3, 1))
    return R


def icp(src, dst, T0=np.eye(4), max_iter=60, dist_schedule=(10.0, 5.0, 3.0, 2.0),
        point_to_plane=True, tol=1e-6, dst_normals=None):
    """Căn tinh src -> dst. Trả về (T, info)."""
    tree = cKDTree(dst)
    if point_to_plane and dst_normals is None:
        dst_normals = estimate_normals(dst, k=20)
    T = T0.copy()
    stage_len = max(1, max_iter // len(dist_schedule))
    prev_err = np.inf
    info = {}
    for it in range(max_iter):
        max_d = dist_schedule[min(it // stage_len, len(dist_schedule) - 1)]
        P = apply_T(T, src)
        d, j = tree.query(P, k=1, distance_upper_bound=max_d)
        ok = np.isfinite(d)
        if ok.sum() < 10:
            break
        p, q = P[ok], dst[j[ok]]
        if point_to_plane:
            n = dst_normals[j[ok]]
            # min sum ((R p + t - q) . n)^2, tuyến tính hoá R ~ I + [w]x
            A = np.hstack([np.cross(p, n), n])
            b = -np.einsum("ij,ij->i", p - q, n)
            x, *_ = np.linalg.lstsq(A, b, rcond=None)
            dT = make_T(_small_rotation(x[:3]), x[3:])
        else:
            R, t = kabsch(p, q)
            dT = make_T(R, t)
        T = dT @ T
        err = float(np.sqrt((d[ok] ** 2).mean()))
        info = {"iterations": it + 1, "rmse_mm": err, "fitness": float(ok.mean()),
                "max_corr_dist_mm": max_d}
        if abs(prev_err - err) < tol and it // stage_len >= len(dist_schedule) - 1:
            break
        prev_err = err
    return T, info


# ----------------------------------------------------------------------------
# Gộp đám mây
# ----------------------------------------------------------------------------
def merge_clouds(clouds, colors=None, voxel=1.0, outlier_k=16, outlier_std=2.0):
    pts = np.concatenate(clouds)
    cols = np.concatenate(colors) if colors is not None and all(c is not None for c in colors) else None
    pts, cols = voxel_downsample(pts, voxel, cols)
    keep = statistical_outlier_mask(pts, outlier_k, outlier_std)
    return pts[keep], (cols[keep] if cols is not None else None)


def multistart_yaw_init(src, dst, dst_normals, yaw_hint=0.0, pivot_depth=90.0,
                        span=20.0, step=5.0):
    """Dự phòng khi thiếu đặc trưng: thử nhiều góc quay quanh trục đứng đi qua tâm đầu
    (ước lượng = trọng tâm mặt lùi ra sau pivot_depth mm), chạy ICP ngắn, chọn tốt nhất."""
    from .geometry import rot_y
    c = dst.mean(0) + np.array([0.0, 0.0, pivot_depth])
    best = (np.inf, np.eye(4), None)
    for yaw in np.arange(yaw_hint - span, yaw_hint + span + 1e-9, step):
        Ry = rot_y(-yaw)
        T0 = make_T(Ry, c - Ry @ c)
        T, info = icp(src, dst, T0, 20, (15.0, 8.0), True, dst_normals=dst_normals)
        if not info:
            continue
        score = info["rmse_mm"] / max(info["fitness"], 1e-3)
        if score < best[0]:
            best = (score, T, yaw)
    return best[1], best[2]


def register_views(views, cfg: dict, verbose=True):
    """views: list dict {img, mask, pointmap, points, colors}; views[0] là chính diện.
    Trả về (list T_k->0, list info)."""
    Ts, infos = [np.eye(4)], [{"view": 0}]
    ref = views[0]
    ref_pts_ds, _ = voxel_downsample(ref["points"], cfg.get("icp_voxel", 1.5))
    ref_n = estimate_normals(ref_pts_ds, k=20)
    for k in range(1, len(views)):
        v = views[k]
        T0, cinfo = coarse_align(v["img"], ref["img"], v["pointmap"], ref["pointmap"],
                                 v["mask"], ref["mask"], cfg.get("ratio", 0.8),
                                 cfg.get("ransac_thresh_mm", 4.0), cfg.get("detector", "sift"),
                                 cfg.get("sift_clahe_clip", 3.0), cfg.get("min_inliers", 8))
        src_ds, _ = voxel_downsample(v["points"], cfg.get("icp_voxel", 1.5))
        cinfo["fallback"] = False
        if not cinfo["ok"]:
            yaw = cfg.get("fallback_yaw_deg", {}).get(k, 0.0)
            T0, best_yaw = multistart_yaw_init(src_ds, ref_pts_ds, ref_n, yaw,
                                               cfg.get("pivot_depth_mm", 90.0))
            cinfo.update(fallback=True, fallback_yaw=best_yaw)
            if verbose:
                print(f"    view {k}: SIFT/RANSAC không đủ inlier -> ICP đa khởi tạo quanh yaw {yaw}°"
                      f" (chọn {best_yaw}°)")
        T, iinfo = icp(src_ds, ref_pts_ds, T0, cfg.get("icp_max_iter", 60),
                       tuple(cfg.get("icp_dist_schedule", (10, 5, 3, 2))),
                       cfg.get("point_to_plane", True), dst_normals=ref_n)
        Ts.append(T)
        infos.append({"view": k, "coarse": cinfo, "icp": iinfo, "T_coarse": T0, "T": T})
        if verbose:
            print(f"    view {k}: SIFT {cinfo['n_matches']} khớp, RANSAC {cinfo['n_inliers']} inlier"
                  f" | ICP rmse {iinfo.get('rmse_mm', float('nan')):.2f} mm,"
                  f" fitness {iinfo.get('fitness', 0):.2f}")
    return Ts, infos
