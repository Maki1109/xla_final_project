"""Sinh bộ dữ liệu tổng hợp có ground truth (GT) cho toàn bộ pipeline.

Mục đích: khi chưa có phần cứng 2 camera, nhóm vẫn chạy, gỡ lỗi và đo sai số được.
Tài liệu đề tài khuyến nghị "render nhiều góc nhìn với camera đã biết, vì khi đó
ground truth hoàn hảo".

Bộ dữ liệu tạo ra (cùng cấu trúc với dữ liệu chụp thật):

    <out>/calib/left_XX.png, right_XX.png   15-20 cặp ảnh bàn cờ (Bước 0)
    <out>/views/L0.png R0.png ... L2.png R2.png   3 tư thế: 0°, trái, phải (Bước 1)
    <out>/session.yaml                       tham số riêng của phiên
    <out>/gt/                                ground truth: rig thật, độ sâu thật,
                                             mặt nạ da thật, phép biến đổi giữa các góc

Mô hình đầu: mặt ẩn F(p) = ||p / (a,b,c)|| - 1 - bumps(p) (elipsoid + mũi, hốc
mắt, môi, cằm, gò má), có tóc tối màu và vân da để thuật toán stereo khớp được.
Ảnh được render bằng ray-marching + chia đôi (bisection), chiếu sáng Lambert.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from .geometry import make_T, rot_y
from .io_utils import save_json, write_ply


# ----------------------------------------------------------------------------
# Hệ camera
# ----------------------------------------------------------------------------
def default_rig(width=640, height=480, f=800.0, baseline=60.0):
    K = np.array([[f, 0, width / 2 - 3.5], [0, f, height / 2 + 2.0], [0, 0, 1]])
    # camera phải hơi chụm vào trong + lệch nhẹ -> phép nắn chỉnh có việc để làm
    R, _ = cv2.Rodrigues(np.array([0.004, -0.03, 0.003]))
    C_right = np.array([baseline, 0.0, 0.0])        # tâm camera phải trong hệ camera trái
    t = -R @ C_right
    return {"K": K, "R": R, "t": t, "size": (width, height), "baseline": baseline}


def camera_rays(K, R, t, size, ss=1):
    """Tia (gốc, hướng) trong hệ thế giới (= hệ camera trái) cho mọi pixel.
    ss: hệ số siêu lấy mẫu (anti-aliasing)."""
    w, h = size
    v, u = np.mgrid[0:h * ss, 0:w * ss].astype(np.float64)
    u = (u + 0.5) / ss - 0.5
    v = (v + 0.5) / ss - 0.5
    pix = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
    d_cam = pix @ np.linalg.inv(K).T
    d = d_cam @ R                                  # R^T d_cam  (cam -> world)
    o = -R.T @ t
    return o, d                                     # d có thành phần z (hệ camera) = 1


# ----------------------------------------------------------------------------
# Bàn cờ (Bước 0)
# ----------------------------------------------------------------------------
def render_chessboard(K, R, t, size, board_T, pattern=(9, 6), square=25.0, ss=3, rng=None):
    """Render bàn cờ có (pattern[0]+1) x (pattern[1]+1) ô, viền trắng 1 ô."""
    rng = rng or np.random.default_rng(0)
    w, h = size
    o, d = camera_rays(K, R, t, size, ss)
    Rb, tb = board_T[:3, :3], board_T[:3, 3]
    n = Rb[:, 2]
    denom = d @ n
    lam = ((tb - o) @ n) / np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    P = o + lam[:, None] * d
    q = (P - tb) @ Rb                               # toạ độ trong hệ bàn cờ
    nx, ny = pattern[0] + 1, pattern[1] + 1
    gx, gy = q[:, 0] / square, q[:, 1] / square
    inside = (gx >= -1) & (gx < nx - 1 + 1) & (gy >= -1) & (gy < ny - 1 + 1) & (lam > 0)
    # ô (i,j) với gx in [-1+..]: các góc trong (inner corners) nằm tại số nguyên 0..pattern-1
    ix, iy = np.floor(gx + 1).astype(int), np.floor(gy + 1).astype(int)
    in_squares = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    black = ((ix + iy) % 2 == 0) & in_squares
    margin = (gx >= -2) & (gx < nx) & (gy >= -2) & (gy < ny) & (lam > 0)
    img = np.full(len(d), 95.0)                     # nền
    img[margin] = 235.0                             # giấy trắng
    img[black] = 25.0
    img = img.reshape(h * ss, w * ss)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    img = img + rng.normal(0, 1.5, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    del inside
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def random_board_pose(rng, pattern, square):
    bw, bh = (pattern[0] - 1) * square, (pattern[1] - 1) * square
    ang = np.deg2rad(rng.uniform([-30, -30, -15], [30, 30, 15]))
    R, _ = cv2.Rodrigues(ang)
    center = np.array([rng.uniform(-40, 70), rng.uniform(-40, 40), rng.uniform(420, 650)])
    t = center - R @ np.array([bw / 2, bh / 2, 0])
    return make_T(R, t)


# ----------------------------------------------------------------------------
# Đầu người giả lập
# ----------------------------------------------------------------------------
HEAD_AXES = np.array([72.0, 98.0, 88.0])            # bán trục elipsoid (mm)


def _g(x, y, cx, cy, sx, sy):
    return np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))


def head_F(p):
    """Hàm ẩn: F < 0 bên trong đầu. Hệ đầu: x phải, y xuống, z ra sau (mặt nhìn về -z)."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    a, b, c = HEAD_AXES
    q = np.sqrt((x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2)
    front = 1.0 / (1.0 + np.exp(z / 8.0))           # ~1 ở nửa trước
    bump = (
        0.17 * _g(x, y, 0, 2, 9, 26)                 # sống mũi
        + 0.07 * _g(x, y, 0, 26, 13, 9)              # đầu mũi
        + 0.05 * np.exp(-((y + 40) / 10) ** 2) * np.exp(-(x / 42) ** 2)   # cung mày
        - 0.07 * (_g(x, y, 30, -20, 14, 9) + _g(x, y, -30, -20, 14, 9))   # hốc mắt
        + 0.035 * _g(x, y, 0, 52, 21, 6)             # môi
        + 0.04 * _g(x, y, 0, 80, 20, 11)             # cằm
        + 0.03 * (_g(x, y, 38, 12, 17, 18) + _g(x, y, -38, 12, 17, 18))   # gò má
    ) * front
    return q - 1.0 - bump


def head_normals(p, eps=0.4):
    g = np.zeros_like(p)
    for i in range(3):
        e = np.zeros(3)
        e[i] = eps
        g[:, i] = head_F(p + e) - head_F(p - e)
    return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)


def _noise_texture(rng, h=512, w=1024):
    """Nhiễu đa tầng (multi-octave) chuẩn hoá về [-1, 1]."""
    tex = np.zeros((h, w))
    for k, amp in [(8, 1.0), (32, 0.6), (128, 0.45), (512, 0.35)]:
        small = rng.normal(0, 1, (max(2, h * k // w), k))
        tex += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    tex += 0.5 * rng.normal(0, 1, (h, w))            # vân/lỗ chân lông mịn
    tex = cv2.GaussianBlur(tex, (0, 0), 0.7)
    return (tex / (np.abs(tex).max() + 1e-9)).astype(np.float32)


def _sample(tex, az, el):
    h, w = tex.shape
    u = ((az / (2 * np.pi) + 0.5) % 1.0) * (w - 1)   # đường nối texture nằm sau gáy
    v = (el / np.pi + 0.5) * (h - 1)
    from scipy.ndimage import map_coordinates
    return map_coordinates(tex, [v, u], order=1, mode="nearest")


def head_material(ph, tex):
    """Trả về (albedo BGR float 0..1, is_skin) cho các điểm trên bề mặt (hệ đầu)."""
    x, y, z = ph[:, 0], ph[:, 1], ph[:, 2]
    az = np.arctan2(x, -z)
    el = np.arctan2(y, np.sqrt(x ** 2 + z ** 2))
    nz = _sample(tex, az, el)
    hair_line = -58 + 10 * (np.abs(x) / 70) ** 2      # chân tóc cong
    hair = (y < hair_line) | (z > 18) | ((np.abs(x) > 66) & (y < 10))
    brows = (np.exp(-((y + 36) / 3.5) ** 2) * (np.abs(np.abs(x) - 28) < 15)) > 0.5
    eyes = (((np.abs(x) - 30) / 9) ** 2 + ((y + 20) / 4) ** 2) < 1
    lips = (((x / 20) ** 2 + ((y - 52) / 5.5) ** 2) < 1)
    skin = np.array([0.55, 0.67, 0.88])              # BGR
    alb = np.tile(skin, (len(ph), 1)) * (1 + 0.22 * nz[:, None])
    alb[lips] = np.array([0.42, 0.45, 0.78]) * (1 + 0.15 * nz[lips, None])
    alb[eyes] = np.array([0.25, 0.22, 0.22]) * (1 + 0.2 * nz[eyes, None])
    alb[brows] = np.array([0.13, 0.15, 0.2]) * (1 + 0.3 * nz[brows, None])
    alb[hair] = np.array([0.08, 0.11, 0.16]) * (1 + 0.5 * nz[hair, None])
    is_skin = ~(hair | brows | eyes)
    return np.clip(alb, 0, 1), is_skin


def render_head(K, R, t, size, head_T, tex, rng, z_range=(330, 700), step=1.0,
                light_dir=(0.25, -0.35, -1.0), noise_sigma=2.0, chunk=8000):
    """Render đầu người giả lập. head_T: hệ đầu -> hệ thế giới.
    Trả về ảnh BGR uint8, độ sâu thật Z (hệ camera, NaN nếu nền), mặt nạ da thật."""
    w, h = size
    o, d = camera_rays(K, R, t, size)
    Rh, th = head_T[:3, :3], head_T[:3, 3]
    # tham số theo độ sâu camera: điểm = o + s * d_world, với d_cam_z = 1 -> s = Z
    ts = np.arange(z_range[0], z_range[1], step)
    hit_s = np.full(len(d), np.nan)
    for i0 in range(0, len(d), chunk):
        dd = d[i0:i0 + chunk]
        P = o[None, None, :] + ts[None, :, None] * dd[:, None, :]       # (n, T, 3)
        Ph = (P - th) @ Rh                                               # thế giới -> hệ đầu
        F = head_F(Ph)
        inside = F < 0
        has = inside.any(1)
        first = np.argmax(inside, 1)
        idx = np.where(has)[0]
        if len(idx) == 0:
            continue
        lo = ts[np.maximum(first[idx] - 1, 0)]
        hi = ts[first[idx]]
        for _ in range(12):                        # chia đôi để có bề mặt chính xác
            mid = (lo + hi) / 2
            pm = ((o + mid[:, None] * dd[idx]) - th) @ Rh
            ins = head_F(pm) < 0
            hi = np.where(ins, mid, hi)
            lo = np.where(ins, lo, mid)
        hit_s[i0 + idx] = (lo + hi) / 2

    hit = np.isfinite(hit_s)
    img = np.zeros((len(d), 3))
    # nền: tường trơn ở xa, màu xám-xanh nhạt
    wall = np.array([0.78, 0.74, 0.68]) * (1 + 0.03 * rng.normal(0, 1, (len(d), 1)))
    img[:] = wall * 0.85
    Pw = o + hit_s[hit, None] * d[hit]
    Ph = (Pw - th) @ Rh
    nh = head_normals(Ph)
    nw = nh @ Rh.T
    L = np.asarray(light_dir, float)
    L /= np.linalg.norm(L)
    shade = 0.45 + 0.55 * np.clip(-(nw @ L), 0, 1)
    alb, is_skin = head_material(Ph, tex)
    img[hit] = alb * shade[:, None]
    img = img.reshape(h, w, 3) * 255
    img += rng.normal(0, noise_sigma, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    depth = np.full(len(d), np.nan)
    Pc = Pw @ R.T + t
    depth[hit] = Pc[:, 2]
    skin = np.zeros(len(d), np.uint8)
    skin[np.where(hit)[0][is_skin]] = 255
    return img, depth.reshape(h, w), skin.reshape(h, w)


# ----------------------------------------------------------------------------
# Tạo bộ dữ liệu
# ----------------------------------------------------------------------------
VIEW_YAWS = {0: 0.0, 1: 30.0, 2: -30.0}            # 0: chính diện, 1: quay trái, 2: quay phải


def generate_dataset(out_dir, n_calib=18, seed=0, pattern=(9, 6), square=25.0,
                     head_distance=500.0, yaws=VIEW_YAWS, verbose=True):
    out = Path(out_dir)
    (out / "calib").mkdir(parents=True, exist_ok=True)
    (out / "views").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rig = default_rig()
    K, R, t, size = rig["K"], rig["R"], rig["t"], rig["size"]
    I3, z3 = np.eye(3), np.zeros(3)

    # --- Bước 0: ảnh bàn cờ
    k = 0
    tries = 0
    while k < n_calib and tries < n_calib * 5:
        tries += 1
        T = random_board_pose(rng, pattern, square)
        L = render_chessboard(K, I3, z3, size, T, pattern, square, rng=rng)
        Rr = render_chessboard(K, R, t, size, T, pattern, square, rng=rng)
        okL, _ = cv2.findChessboardCorners(L, pattern)
        okR, _ = cv2.findChessboardCorners(Rr, pattern)
        if not (okL and okR):
            continue
        cv2.imwrite(str(out / "calib" / f"left_{k:02d}.png"), L)
        cv2.imwrite(str(out / "calib" / f"right_{k:02d}.png"), Rr)
        k += 1
    if verbose:
        print(f"[synthetic] {k} cặp ảnh bàn cờ")

    # --- Bước 1: 3 tư thế khuôn mặt
    tex = _noise_texture(rng)
    C = np.array([rig["baseline"] / 2, 0.0, head_distance])  # tâm đầu nằm giữa 2 camera
    gt_T = {}
    gt_points = []
    for vi, yaw in yaws.items():
        head_T = make_T(rot_y(yaw), C)
        # dùng cùng một seed nhiễu cho L/R để công bằng
        L, dL, sL = render_head(K, I3, z3, size, head_T, tex, rng)
        Rr, _, _ = render_head(K, R, t, size, head_T, tex, rng)
        cv2.imwrite(str(out / "views" / f"L{vi}.png"), L)
        cv2.imwrite(str(out / "views" / f"R{vi}.png"), Rr)
        np.save(out / "gt" / f"depth_L{vi}.npy", dL.astype(np.float32))
        cv2.imwrite(str(out / "gt" / f"skin_L{vi}.png"), sL)
        # phép biến đổi: hệ camera trái ở tư thế vi -> hệ camera trái ở tư thế 0
        # X_0 = R0 Rk^T (X_k - C) + C
        T_k0 = make_T(rot_y(yaws[0]) @ rot_y(yaw).T, np.zeros(3))
        T_k0[:3, 3] = C - T_k0[:3, :3] @ C
        gt_T[vi] = T_k0
        # điểm GT trên vùng da nhìn thấy -> đưa về hệ chính diện
        v, u = np.nonzero(sL > 0)
        Z = dL[v, u]
        P = np.stack([(u - K[0, 2]) * Z / K[0, 0], (v - K[1, 2]) * Z / K[1, 1], Z], 1)
        gt_points.append(P @ T_k0[:3, :3].T + T_k0[:3, 3])
        if verbose:
            print(f"[synthetic] view {vi} (yaw {yaw:+.0f}°): {int((sL > 0).sum())} px da")

    gt_all = np.concatenate(gt_points)
    # giảm mẫu đều để Chamfer nhanh hơn
    from .geometry import voxel_downsample
    gt_all, _ = voxel_downsample(gt_all, 1.0)
    write_ply(out / "gt" / "gt_points.ply", gt_all)
    save_json(out / "gt" / "gt.json", {
        "K": K, "R": R, "t": t, "baseline_mm": rig["baseline"], "image_size": size,
        "pattern": pattern, "square_mm": square, "head_center": C,
        "yaw_deg": {str(k_): v_ for k_, v_ in yaws.items()},
        "T_view_to_front": {str(k_): v_ for k_, v_ in gt_T.items()},
        "head_axes_mm": HEAD_AXES,
        # kích thước tham chiếu (giống đo bằng thước kẹp trên mặt thật)
        "reference_dims_mm": _reference_dims(gt_all),
    })
    with open(out / "session.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({
            "name": "synthetic",
            "calibration": {"pattern": list(pattern), "square_mm": square},
            "stereo": {"depth_range_mm": [360, 700]},
        }, f, allow_unicode=True)
    if verbose:
        print(f"[synthetic] xong -> {out}")
    return out


def _reference_dims(front_pts):
    """Chiều rộng / cao của vùng da (cả 3 góc) - dùng như 'số đo thước kẹp'."""
    lo, hi = np.percentile(front_pts, [1, 99], axis=0)
    return {"width_mm": float(hi[0] - lo[0]), "height_mm": float(hi[1] - lo[1])}


# ----------------------------------------------------------------------------
# Chế độ 1 camera: máy di chuyển quanh mặt, bàn cờ nhỏ cố định trước ngực
# ----------------------------------------------------------------------------
MONO_YAWS = {0: 0.0, 1: 20.0, 2: -20.0}            # vị trí máy quay quanh trục đứng qua tâm đầu


def rot_x(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def board_layer(K, R, t, size, board_T, pattern, square):
    """Mặt nạ + độ sâu (hệ camera) của tờ bàn cờ (kể cả viền trắng 1 ô)."""
    w, h = size
    o, d = camera_rays(K, R, t, size)
    Rb, tb = board_T[:3, :3], board_T[:3, 3]
    n = Rb[:, 2]
    denom = d @ n
    lam = ((tb - o) @ n) / np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    q = (o + lam[:, None] * d - tb) @ Rb
    gx, gy = q[:, 0] / square, q[:, 1] / square
    nx, ny = pattern[0] + 1, pattern[1] + 1
    m = (gx >= -2) & (gx < nx) & (gy >= -2) & (gy < ny) & (lam > 0)
    return m.reshape(h, w), lam.reshape(h, w)           # lam = Z camera (vì d_cam_z = 1)


def mono_camera_pose(yaw, pivot):
    """Ngoại tham (R, t: thế giới -> camera) của máy đã đi vòng `yaw` độ quanh trục đứng qua pivot.
    Thế giới = hệ camera ở vị trí chính diện."""
    Rc = rot_y(yaw)                                  # camera -> thế giới
    C = pivot + Rc @ (-pivot)                        # tâm camera
    R = Rc.T
    return R, -R @ C


def generate_mono_dataset(out_dir, n_calib=16, seed=0, size=(600, 800), f=650.0,
                          head_distance=500.0, yaws=MONO_YAWS, scene_pattern=(7, 5), scene_square=20.0,
                          verbose=True):
    """Dữ liệu tổng hợp cho chế độ 1 điện thoại (ảnh dọc 600x800):
    calib/img_XX.png (bàn cờ 9x6 cho nội tham), views/V0..V2.png (mặt + bàn cờ nhỏ 7x5 trước ngực)."""
    out = Path(out_dir)
    for sub in ("calib", "views", "gt"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w, h = size
    K = np.array([[f, 0, w / 2 + 2.5], [0, f, h / 2 - 3.0], [0, 0, 1]])
    I3, z3 = np.eye(3), np.zeros(3)

    k = tries = 0
    while k < n_calib and tries < n_calib * 8:
        tries += 1
        T = random_board_pose(rng, (9, 6), 25.0)
        img = render_chessboard(K, I3, z3, size, T, (9, 6), 25.0, rng=rng)
        if cv2.findChessboardCorners(img, (9, 6))[0]:
            cv2.imwrite(str(out / "calib" / f"img_{k:02d}.png"), img)
            k += 1
    if verbose:
        print(f"[synthetic-mono] {k} ảnh bàn cờ (nội tham)")

    tex = _noise_texture(rng)
    C = np.array([0.0, -60.0, head_distance])              # đầu hơi cao hơn trục quang
    head_T = make_T(I3, C)
    bw, bh = (scene_pattern[0] - 1) * scene_square, (scene_pattern[1] - 1) * scene_square
    Rb = rot_x(-20.0)                                      # nghiêng ngửa lên về phía máy
    b_center = np.array([0.0, 150.0, head_distance - 30])
    board_T = make_T(Rb, b_center - Rb @ np.array([bw / 2, bh / 2, 0]))
    pivot = np.array([0.0, 0.0, head_distance])

    gt_T, gt_points, poses = {}, [], {}
    for vi, yaw in yaws.items():
        R, t = mono_camera_pose(yaw, pivot)
        img, depth, skin = render_head(K, R, t, size, head_T, tex, rng, z_range=(300, 720))
        bimg = render_chessboard(K, R, t, size, board_T, scene_pattern, scene_square, rng=rng)
        bm, bz = board_layer(K, R, t, size, board_T, scene_pattern, scene_square)
        front = bm & ~(np.isfinite(depth) & (depth < bz))
        img[front] = bimg[front]
        depth[front] = np.nan
        skin[front] = 0
        if not cv2.findChessboardCorners(img, scene_pattern)[0]:
            raise RuntimeError(f"view {vi}: bàn cờ cảnh không dò được - chỉnh vị trí")
        cv2.imwrite(str(out / "views" / f"V{vi}.png"), img)
        np.save(out / "gt" / f"depth_V{vi}.npy", depth.astype(np.float32))
        cv2.imwrite(str(out / "gt" / f"skin_V{vi}.png"), skin)
        T_wc = make_T(R, t)                                # thế giới (= camera chính diện) -> camera vi
        gt_T[vi] = np.linalg.inv(T_wc)                     # camera vi -> chính diện
        poses[vi] = T_wc
        v, u = np.nonzero(skin > 0)
        Z = depth[v, u]
        P = np.stack([(u - K[0, 2]) * Z / f, (v - K[1, 2]) * Z / f, Z], 1)
        gt_points.append(P @ gt_T[vi][:3, :3].T + gt_T[vi][:3, 3])
        if verbose:
            print(f"[synthetic-mono] view {vi} (máy đi vòng {yaw:+.0f}°): {int((skin > 0).sum())} px da")

    from .geometry import voxel_downsample
    gt_all, _ = voxel_downsample(np.concatenate(gt_points), 1.0)
    write_ply(out / "gt" / "gt_points.ply", gt_all)
    save_json(out / "gt" / "gt.json", {
        "K": K, "image_size": size, "yaw_deg": {str(a): b for a, b in yaws.items()},
        "T_view_to_front": {str(a): b for a, b in gt_T.items()},
        "board_T_world": board_T, "reference_dims_mm": _reference_dims(gt_all)})
    with open(out / "session.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump({"name": "synthetic_mono",
                        "calibration": {"pattern": [9, 6], "square_mm": 25.0},
                        "mono": {"scene_pattern": list(scene_pattern), "scene_square_mm": scene_square},
                        "stereo": {"depth_range_mm": [350, 750]}}, fh, allow_unicode=True)
    if verbose:
        print(f"[synthetic-mono] xong -> {out}")
    return out
