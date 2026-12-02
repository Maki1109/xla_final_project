"""Dữ liệu tổng hợp cho chế độ multiview: vật đặt trên tờ marker, chụp quanh 3 vòng (có ground truth).

Hiện có: khối rubik (khối lập phương 3x3 nhãn màu, xoay quanh trục z một góc).
Phép chiếu, ánh sáng (có bóng đổ), nhiễu và JPEG giống ảnh điện thoại ở mức đủ để thử thuật toán.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .io_utils import ROOT, save_yaml, write_stl_binary

SIZE = (1920, 2560)          # w, h (ảnh dọc như điện thoại)
FOCAL = 1900.0
STICKERS = [(40, 40, 220), (30, 140, 255), (40, 200, 240), (60, 170, 60), (200, 100, 30), (235, 235, 235)]  # BGR


def intrinsics():
    return np.array([[FOCAL, 0, SIZE[0] / 2], [0, FOCAL, SIZE[1] / 2], [0, 0, 1]], np.float64)


def look_at(C, target, up=(0, 0, 1)):
    C, target, up = (np.asarray(v, np.float64) for v in (C, target, up))
    f = target - C
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    R = np.stack([x, y, f])
    return R, -R @ C


def orbit_cameras(dist=380.0, target=(0, 0, 25.0), elevs=(30, 55, 80), counts=(14, 12, 8), seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for el, n in zip(elevs, counts):
        for k in range(n):
            az = 2 * np.pi * (k + 0.5 * rng.random()) / n + np.radians(el)
            e = np.radians(el + rng.uniform(-3, 3))
            d = dist * rng.uniform(0.95, 1.08)
            C = np.array(target) + d * np.array([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)])
            out.append(look_at(C, np.array(target) + rng.normal(0, 3, 3) * [1, 1, 0]))
    return out


def _sticker_texture(seed, px=300):
    rng = np.random.default_rng(seed)
    t = np.zeros((px, px, 3), np.uint8)             # nền đen (nhựa)
    c = px // 3
    for i in range(3):
        for j in range(3):
            col = STICKERS[rng.integers(len(STICKERS))]
            cv2.rectangle(t, (j * c + 8, i * c + 8), ((j + 1) * c - 8, (i + 1) * c - 8), col, -1)
    return t


def cube_corners(side, yaw_deg):
    h = side / 2
    a = np.radians(yaw_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    base = np.array([(x, y, z) for z in (0, side) for y in (-h, h) for x in (-h, h)], np.float64)
    return base @ Rz.T, Rz


def render_cube_scene(R, t, K, sheet, sheet_mm, side, yaw_deg, textures, rng):
    W, H = SIZE
    img = np.full((H, W, 3), (95, 120, 150), np.float32) + rng.normal(0, 3, (H, W, 1)).astype(np.float32)
    Wp, Hp = sheet_mm
    s = sheet.shape[1] / Wp
    paper = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)
    paper = (paper.astype(np.float32) * 0.92 + 8)
    ppts = np.array([[-Wp / 2, Hp / 2, 0], [Wp / 2, Hp / 2, 0], [Wp / 2, -Hp / 2, 0], [-Wp / 2, -Hp / 2, 0]], np.float64)
    dst = cv2.projectPoints(ppts, cv2.Rodrigues(R)[0], t, K, None)[0].reshape(-1, 2).astype(np.float32)
    src = np.float32([[0, 0], [sheet.shape[1], 0], [sheet.shape[1], sheet.shape[0]], [0, sheet.shape[0]]])
    Hm = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(paper, Hm, (W, H), flags=cv2.INTER_AREA)
    wmask = cv2.warpPerspective(np.full(sheet.shape, 255, np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
    img[wmask] = warped[wmask]
    V, Rz = cube_corners(side, yaw_deg)

    def proj(P):
        return cv2.projectPoints(np.asarray(P, np.float64), cv2.Rodrigues(R)[0], t, K, None)[0].reshape(-1, 2)
    # bóng đổ nhẹ trên giấy: chân khối lệch (+16, -10) mm, tối 18%
    foot = V[:4][[0, 1, 3, 2]] + np.array([16, -10, 0])
    sh = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(sh, cv2.convexHull(proj(np.vstack([V[:4], foot])).astype(np.float32)).astype(np.int32), 255)
    sh = cv2.GaussianBlur(sh, (0, 0), 6).astype(np.float32) / 255.0 * 0.18
    img *= (1 - sh[..., None])
    C = -R.T @ t
    faces = {  # đỉnh theo thứ tự (TL, TR, BR, BL) khi nhìn từ ngoài; pháp tuyến ngoài
        "top": ([4 + 2, 4 + 3, 4 + 1, 4 + 0], np.array([0, 0, 1.0])),
        "+x": ([4 + 3, 4 + 1, 1, 3], Rz @ np.array([1.0, 0, 0])),
        "-x": ([4 + 0, 4 + 2, 2, 0], Rz @ np.array([-1.0, 0, 0])),
        "+y": ([4 + 2, 4 + 3, 3, 2], Rz @ np.array([0, 1.0, 0])),
        "-y": ([4 + 1, 4 + 0, 0, 1], Rz @ np.array([0, -1.0, 0])),
    }
    ctr = V.mean(0)
    for k, (idx, n) in faces.items():
        fc = V[idx].mean(0)
        if n @ (C - fc) <= 0:
            continue
        quad = proj(V[idx]).astype(np.float32)
        tex = textures[k]
        px = tex.shape[0]
        Hf = cv2.getPerspectiveTransform(np.float32([[0, 0], [px, 0], [px, px], [0, px]]), quad)
        wt = cv2.warpPerspective(tex, Hf, (W, H), flags=cv2.INTER_AREA)
        fm = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(fm, quad.astype(np.int32), 255)
        shade = 0.75 + 0.25 * max(n @ np.array([0.3, -0.4, 0.86]), 0)
        img[fm > 0] = wt[fm > 0].astype(np.float32) * shade
    img = cv2.GaussianBlur(img, (0, 0), 0.9) + rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def box_stl(path, V_corners):
    idx = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6),
           (1, 3, 5), (3, 7, 5)]
    tris = V_corners[np.array(idx)]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ctr = V_corners.mean(0)
    flip = (n * (tris.mean(1) - ctr)).sum(1) < 0
    tris[flip] = tris[flip][:, ::-1]
    write_stl_binary(path, tris.astype(np.float32), b"gt-box")


def generate_rubik_dataset(out_dir="data/synthetic_rubik", side=56.0, yaw_deg=20.0, seed=0, verbose=True,
                           elevs=(30, 55, 80), counts=(14, 12, 8)):
    out = Path(out_dir)
    (out / "views_mv").mkdir(parents=True, exist_ok=True)
    layout = json.load(open(ROOT / "docs" / "marker_sheet_A4.json"))
    sheet = cv2.imread(str(ROOT / "docs" / "marker_sheet_A4.png"), cv2.IMREAD_GRAYSCALE)
    K = intrinsics()
    rng = np.random.default_rng(seed)
    textures = {k: _sticker_texture(seed + i) for i, k in enumerate(["top", "+x", "-x", "+y", "-y"])}
    cams = orbit_cameras(seed=seed, elevs=elevs, counts=counts)
    for i, (R, t) in enumerate(cams):
        im = render_cube_scene(R, t, K, sheet, layout["paper_mm"], side, yaw_deg, textures, rng)
        cv2.imwrite(str(out / "views_mv" / f"img_{i:03d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    np.savez(out / "camera_params.npz", K=K, D=np.zeros(5), image_size=np.array(SIZE), rms=0.0)
    V, _ = cube_corners(side, yaw_deg)
    box_stl(out / "gt_cube.stl", V)
    json.dump({"shape": "rubik", "side_mm": side, "yaw_deg": yaw_deg, "n_views": len(cams)},
              open(out / "gt.json", "w"), indent=1)
    save_yaml(out / "session.yaml", {"reference_dims_mm": {"side_mm": side}})
    if verbose:
        print(f"[synth multiview] {len(cams)} ảnh {SIZE[0]}x{SIZE[1]}, khối {side} mm xoay {yaw_deg}° -> {out}")
    return out


# ----------------------------------------------------------------------------
# Đánh giá với ground truth (khối lập phương)
# ----------------------------------------------------------------------------
def _dist_to_box(P, side, yaw_deg):
    a = np.radians(yaw_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    q = (P - np.array([0, 0, side / 2])) @ Rz                     # về hệ khối, gốc ở tâm khối
    d = np.abs(q) - side / 2
    outside = np.linalg.norm(np.maximum(d, 0), axis=1)
    inside = -d.max(1)
    return np.where(d.max(1) > 0, outside, inside)


def sample_mesh(V, F, n, rng):
    tri = V[F]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    idx = rng.choice(len(F), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return tri[idx, 0] + u[:, None] * (tri[idx, 1] - tri[idx, 0]) + v[:, None] * (tri[idx, 2] - tri[idx, 0])


def evaluate_cube(V, F, side, yaw_deg, seed=0):
    rng = np.random.default_rng(seed)
    P = sample_mesh(V, F, 60000, rng)
    d_pred = _dist_to_box(P, side, yaw_deg)                       # mô hình -> GT
    Vg, _ = cube_corners(side, yaw_deg)
    g = []
    n = 20000
    h = side / 2
    a = np.radians(yaw_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    for ax in range(3):
        for sgn in (-1, 1):
            q = rng.uniform(-h, h, (n // 6, 3))
            q[:, ax] = sgn * h
            g.append(q)
    g = np.concatenate(g) @ Rz.T + np.array([0, 0, side / 2])
    d_gt = cKDTree(P).query(g)[0]                                 # GT -> mô hình
    tri = V[F]
    vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
    return {"chamfer_mm": float(0.5 * (d_pred.mean() + d_gt.mean())), "pred_to_gt_mean_mm": float(d_pred.mean()),
            "gt_to_pred_mean_mm": float(d_gt.mean()), "hausdorff_mm": float(max(d_pred.max(), d_gt.max())),
            "volume_err_pct": float(100 * (vol - side ** 3) / side ** 3)}
