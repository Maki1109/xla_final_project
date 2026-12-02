"""Bước 6 - Dựng lưới tam giác & xuất STL in 3D (TV2). Dùng chung cho nhánh A/B.

1. Chiếu lại đám mây điểm thành lưới đều H x W (bước lưới tính bằng mm) - kiểu
   z-buffer trực giao - nội suy lỗ trống, làm mịn.
2. Chuẩn hoá kích thước vật lý (giữ mm thật hoặc theo chiều cao mặt mong muốn).
3. Mỗi ô 2x2 đỉnh -> 2 tam giác (tổng 2(H-1)(W-1)); thứ tự đỉnh đảm bảo pháp tuyến
   n = (v1-v0)x(v2-v0)/||.|| hướng ra ngoài.
4. Đóng kín (watertight): mặt đáy phẳng + 4 thành bên nối viền mặt trên với đáy.
5. Kiểm tra: mỗi cạnh dùng đúng 2 lần, ngược chiều nhau; thể tích có dấu > 0.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import griddata

from .io_utils import write_stl_binary


# ----------------------------------------------------------------------------
# Heightmap -> lưới
# ----------------------------------------------------------------------------
def _grid_xy(H, W, pixel):
    ys, xs = np.mgrid[0:H, 0:W]
    # hàng 0 của ảnh nằm phía trên (y lớn) -> nhìn từ +z thấy ảnh đúng chiều, không bị lật
    return xs * pixel, (H - 1 - ys) * pixel


def heightmap_top_faces(H, W):
    """Chỉ số tam giác mặt trên (pháp tuyến +z)."""
    idx = np.arange(H * W).reshape(H, W)
    a, b = idx[:-1, :-1], idx[:-1, 1:]
    c, d = idx[1:, :-1], idx[1:, 1:]
    t1 = np.stack([a, c, b], -1).reshape(-1, 3)
    t2 = np.stack([b, c, d], -1).reshape(-1, 3)
    return np.concatenate([t1, t2])


def boundary_loop(H, W):
    """Vòng biên theo chiều ngược kim đồng hồ khi nhìn từ trên (+z)."""
    idx = np.arange(H * W).reshape(H, W)
    bottom = idx[H - 1, :]                 # y = 0, đi theo +x
    right = idx[H - 2::-1, W - 1]          # x = max, đi theo +y
    top = idx[0, W - 2::-1]                # y = max, đi theo -x
    left = idx[1:H - 1, 0]                 # x = 0, đi theo -y
    return np.concatenate([bottom, right, top, left])


def heightmap_to_solid(z, pixel=1.0, base=0.0):
    """Khối kín từ heightmap: mặt trên z (+base), đáy phẳng z=0, 4 thành bên.
    Trả về (V, F) - lưới có chỉ số."""
    z = np.asarray(z, dtype=np.float64) + base
    if (z <= 0).any():
        raise ValueError("Mọi độ cao phải > 0 (tăng base hoặc z_min)")
    H, W = z.shape
    X, Y = _grid_xy(H, W, pixel)
    top = np.stack([X.ravel(), Y.ravel(), z.ravel()], 1)
    loop = boundary_loop(H, W)
    nb = len(loop)
    bot = top[loop].copy()
    bot[:, 2] = 0.0
    center = np.array([[X.mean(), Y.mean(), 0.0]])
    V = np.concatenate([top, bot, center])
    n_top = H * W
    bot_idx = n_top + np.arange(nb)
    c_idx = n_top + nb

    F_top = heightmap_top_faces(H, W)
    p_t, q_t = loop, np.roll(loop, -1)
    p_b, q_b = bot_idx, np.roll(bot_idx, -1)
    F_wall = np.concatenate([np.stack([p_t, p_b, q_b], 1), np.stack([p_t, q_b, q_t], 1)])
    F_bot = np.stack([np.full(nb, c_idx), q_b, p_b], 1)
    return V, np.concatenate([F_top, F_wall, F_bot])


def faces_to_triangles(V, F):
    return V[F]


def check_mesh(V, F) -> dict:
    """Kiểm tra lưới kín, pháp tuyến nhất quán và hướng ra ngoài."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    und = np.sort(e, axis=1)
    _, cnt = np.unique(und, axis=0, return_counts=True)
    _, dcnt = np.unique(e, axis=0, return_counts=True)
    tris = V[F]
    vol = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0
    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    return {
        "n_vertices": int(len(V)),
        "n_triangles": int(len(F)),
        "boundary_edges": int((cnt == 1).sum()),
        "nonmanifold_edges": int((cnt > 2).sum()),
        "orientation_consistent": bool((dcnt == 1).all()),
        "watertight": bool((cnt == 2).all() and (dcnt == 1).all()),
        "signed_volume_mm3": float(vol),
        "normals_outward": bool(vol > 0),
        "degenerate_triangles": int((area < 1e-12).sum()),
    }


def save_solid_stl(path, V, F, header=b"face3d"):
    size = write_stl_binary(path, faces_to_triangles(V, F), header)
    rep = check_mesh(V, F)
    rep["file_bytes"] = int(size)
    rep["path"] = str(path)
    return rep


# ----------------------------------------------------------------------------
# Đám mây điểm -> heightmap trên lưới đều (mm)
# ----------------------------------------------------------------------------
def cloud_to_heightgrid(points, step_mm=0.5, close_px=7, smooth_sigma=1.0, margin_mm=4.0):
    """Chiếu trực giao đám mây (hệ camera chính diện: x phải, y xuống, z ra xa) lên mặt
    phẳng XY. Độ cao h = Z_ref - Z (mũi cao nhất). Trả về dict(height, region, step, ...)."""
    P = np.asarray(points, np.float64)
    lo = P[:, :2].min(0) - margin_mm
    hi = P[:, :2].max(0) + margin_mm
    W = int(np.ceil((hi[0] - lo[0]) / step_mm)) + 1
    H = int(np.ceil((hi[1] - lo[1]) / step_mm)) + 1
    j = np.clip(((P[:, 0] - lo[0]) / step_mm).round().astype(int), 0, W - 1)
    i = np.clip(((P[:, 1] - lo[1]) / step_mm).round().astype(int), 0, H - 1)
    zbuf = np.full(H * W, np.inf)
    np.minimum.at(zbuf, i * W + j, P[:, 2])          # giữ điểm gần camera nhất
    zbuf = zbuf.reshape(H, W)
    occ = np.isfinite(zbuf)

    # vùng mặt: đóng lỗ + lấp lỗ + thành phần lớn nhất
    st = np.ones((close_px, close_px), bool)
    region = ndi.binary_closing(occ, st, iterations=1, border_value=0)
    region = ndi.binary_fill_holes(region)
    lab, n = ndi.label(region)
    if n > 1:
        sizes = ndi.sum(region, lab, range(1, n + 1))
        region = lab == (1 + int(np.argmax(sizes)))
    region &= ndi.binary_erosion(region, iterations=1) | occ

    # lọc trung vị loại gai rồi nội suy lỗ trống
    Z = zbuf.copy()
    # điền tạm ô trống bằng giá trị ô có dữ liệu gần nhất rồi lọc trung vị 3x3
    near = ndi.distance_transform_edt(~occ, return_distances=False, return_indices=True)
    med = ndi.median_filter(Z[near[0], near[1]], size=3)
    spike = occ & (np.abs(Z - med) > 3.0)
    occ &= ~spike
    Z[~occ] = np.nan
    miss = region & ~occ
    if miss.any() and occ.sum() > 3:
        yi, xi = np.nonzero(occ)
        ym, xm = np.nonzero(miss)
        vals = griddata((yi, xi), Z[occ], (ym, xm), method="linear")
        bad = ~np.isfinite(vals)
        if bad.any():
            vals[bad] = griddata((yi, xi), Z[occ], (ym[bad], xm[bad]), method="nearest")
        Z[ym, xm] = vals
    # làm mịn chuẩn hoá (chỉ trong vùng mặt)
    if smooth_sigma > 0:
        w = region.astype(float)
        num = ndi.gaussian_filter(np.where(region, Z, 0.0), smooth_sigma)
        den = ndi.gaussian_filter(w, smooth_sigma)
        Z = np.where(region, num / np.maximum(den, 1e-9), np.nan)
    z_ref = np.nanmax(Z[region])
    height = np.where(region, z_ref - Z, 0.0)
    return {"height": height, "region": region, "step_mm": step_mm, "origin_xy": lo,
            "z_ref": float(z_ref), "occupancy": float(occ.sum() / max(region.sum(), 1))}


def cloud_to_stl(points, path, step_mm=0.5, base_mm=3.0, target_height_mm=None,
                 smooth_sigma=1.0, close_px=7, relief_floor_mm=1.0):
    """Đám mây khuôn mặt -> khối phù điêu kín trên tấm đế -> STL.
    target_height_mm: nếu đặt, co giãn đều để chiều cao mặt (trục y) bằng giá trị này."""
    g = cloud_to_heightgrid(points, step_mm, close_px, smooth_sigma)
    h, region = g["height"], g["region"]
    step = step_mm
    rows = np.nonzero(region.any(1))[0]
    face_h = (rows.max() - rows.min() + 1) * step if len(rows) else 1.0
    s = 1.0 if not target_height_mm else target_height_mm / face_h
    # mặt nằm trên đế; vùng ngoài mặt = đế; viền mặt nhô tối thiểu relief_floor_mm
    z = np.where(region, h * s + relief_floor_mm, 0.0)
    V, F = heightmap_to_solid(z, pixel=step * s, base=base_mm)
    rep = save_solid_stl(path, V, F, b"face3d stereo relief")
    rep.update(grid_hw=list(h.shape), step_mm=step * s, scale=s,
               face_height_mm=face_h * s, face_width_mm=float(region.any(0).sum() * step * s),
               relief_depth_mm=float(h[region].max() * s), occupancy=g["occupancy"])
    return rep, g
