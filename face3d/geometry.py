"""Các hàm hình học 3D dùng chung (tự cài bằng NumPy/SciPy, không cần Open3D)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def apply_T(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def rot_y(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotation_angle_deg(R: np.ndarray) -> float:
    """Góc quay (độ) của ma trận xoay R."""
    c = (np.trace(R) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def kabsch(A: np.ndarray, B: np.ndarray, w: np.ndarray | None = None):
    """Tìm R, t tối thiểu sum w_i ||R a_i + t - b_i||^2 (SVD, thuật toán Kabsch/Umeyama)."""
    if w is None:
        w = np.ones(len(A))
    w = w / w.sum()
    ca, cb = (w[:, None] * A).sum(0), (w[:, None] * B).sum(0)
    H = ((A - ca) * w[:, None]).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def voxel_downsample(pts: np.ndarray, voxel: float, colors: np.ndarray | None = None):
    """Gộp các điểm trong cùng ô voxel thành trung bình (làm mịn vùng chồng lấn)."""
    if voxel <= 0 or len(pts) == 0:
        return pts, colors
    keys = np.floor(pts / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((len(counts), 3))
    np.add.at(out, inv, pts)
    out /= counts[:, None]
    out_c = None
    if colors is not None:
        out_c = np.zeros((len(counts), 3))
        np.add.at(out_c, inv, colors.astype(np.float64))
        out_c = (out_c / counts[:, None]).round().astype(np.uint8)
    return out, out_c


def statistical_outlier_mask(pts: np.ndarray, k: int = 16, std_ratio: float = 2.0) -> np.ndarray:
    """Loại điểm có khoảng cách trung bình tới k láng giềng > mean + std_ratio * std."""
    if len(pts) <= k:
        return np.ones(len(pts), bool)
    d, _ = cKDTree(pts).query(pts, k=k + 1)
    md = d[:, 1:].mean(1)
    return md < md.mean() + std_ratio * md.std()


def estimate_normals(pts: np.ndarray, k: int = 20, viewpoint=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Pháp tuyến bằng PCA k láng giềng, quay về phía camera (viewpoint)."""
    _, idx = cKDTree(pts).query(pts, k=min(k, len(pts)))
    nb = pts[idx]                                   # (N,k,3)
    nb = nb - nb.mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vecs = np.linalg.eigh(cov)
    n = vecs[:, :, 0]
    flip = np.einsum("ni,ni->n", n, np.asarray(viewpoint) - pts) < 0
    n[flip] *= -1
    return n


def nn_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Khoảng cách từ mỗi điểm của A tới điểm gần nhất của B."""
    return cKDTree(B).query(A, k=1)[0]


def chamfer(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Chamfer distance: accuracy (pred->gt), completeness (gt->pred), trung bình 2 chiều (mm)."""
    acc = nn_distances(pred, gt)
    comp = nn_distances(gt, pred)
    return {
        "accuracy_mm": float(acc.mean()),
        "completeness_mm": float(comp.mean()),
        "chamfer_mm": float((acc.mean() + comp.mean()) / 2),
        "completeness_ratio_2mm": float((comp < 2.0).mean()),
    }


def project_points(pts: np.ndarray, K: np.ndarray, size_wh, splat: int = 0):
    """Chiếu điểm (hệ camera) bằng K, trả về ảnh độ sâu Z (NaN nơi không có điểm).
    Z-buffer giữ điểm gần camera nhất. splat=r: mỗi điểm phủ ô (2r+1)^2 pixel
    (dùng cho đám mây đã giảm mẫu thưa hơn lưới pixel)."""
    w, h = size_wh
    pts = pts[pts[:, 2] > 1e-6]
    uv = pts @ K.T
    u0 = np.round(uv[:, 0] / uv[:, 2]).astype(int)
    v0 = np.round(uv[:, 1] / uv[:, 2]).astype(int)
    depth = np.full(h * w, np.inf)
    for du in range(-splat, splat + 1):
        for dv in range(-splat, splat + 1):
            u, v = u0 + du, v0 + dv
            ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            np.minimum.at(depth, v[ok] * w + u[ok], pts[ok, 2])
    depth[np.isinf(depth)] = np.nan
    return depth.reshape(h, w)


def backproject(depth: np.ndarray, K: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Ảnh độ sâu -> điểm 3D: X = (u - cx) Z / fx, Y = (v - cy) Z / fy."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    ok = np.isfinite(depth)
    if mask is not None:
        ok &= mask > 0
    Z = depth[ok]
    X = (u[ok] - K[0, 2]) * Z / K[0, 0]
    Y = (v[ok] - K[1, 2]) * Z / K[1, 1]
    return np.stack([X, Y, Z], 1)
