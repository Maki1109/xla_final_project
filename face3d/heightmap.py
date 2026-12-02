"""Nhánh A (đối chứng) - 3D từ 1 ảnh: ánh xạ độ sáng -> độ cao (relief / lithophane).

    z_relief = z_min + I/255 * (z_max - z_min)
    z_litho  = z_min + (1 - I/255) * (z_max - z_min)

Kèm kiểm chứng kiểu bài tuần 7: đọc lại STL, chiếu z-buffer các đỉnh mặt trên lên
lưới H x W rồi so với ảnh gốc bằng RMSE / SSIM.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .io_utils import read_stl
from .meshing import heightmap_to_solid, save_solid_stl
from .preprocess import clahe, denoise, gamma_correct, to_gray


def prepare_image(img, size=200, filter="gaussian", use_clahe=False, gamma=1.0,
                  clahe_clip=2.0, mask=None):
    """Ảnh -> ảnh xám đã resize (cạnh dài = size) và tiền xử lý."""
    g = to_gray(img)
    h, w = g.shape
    s = size / max(h, w)
    g = cv2.resize(g, (max(2, round(w * s)), max(2, round(h * s))), interpolation=cv2.INTER_AREA)
    raw = g.copy()
    g = denoise(g, filter)
    if use_clahe:
        g = clahe(g, clahe_clip)
    g = gamma_correct(g, gamma)
    if mask is not None:
        m = cv2.resize(mask, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        g = np.where(m > 0, g, 0).astype(np.uint8)
    return g, raw


def intensity_to_height(gray, mode="relief", z_min=1.0, z_max=6.0):
    I = gray.astype(np.float64) / 255.0
    if mode == "relief":
        return z_min + I * (z_max - z_min)
    if mode == "litho":
        return z_min + (1.0 - I) * (z_max - z_min)
    raise ValueError(mode)


def heightmap_stl(img, out_path, size=200, width_mm=100.0, mode="relief", z_min=1.0, z_max=6.0,
                  filter="gaussian", use_clahe=False, gamma=1.0, mask=None):
    t0 = time.time()
    g, raw = prepare_image(img, size, filter, use_clahe, gamma, mask=mask)
    z = intensity_to_height(g, mode, z_min, z_max)
    pixel = width_mm / (g.shape[1] - 1)
    V, F = heightmap_to_solid(z, pixel=pixel, base=0.0)
    rep = save_solid_stl(out_path, V, F, f"face3d heightmap {mode}".encode())
    rep.update(mode=mode, grid_hw=list(g.shape), pixel_mm=pixel, time_s=time.time() - t0)
    return rep, g, raw, z


def stl_top_to_image(stl_path, grid_hw, z_min, z_max, mode="relief"):
    """Kiểm chứng tuần 7: chiếu các đỉnh mặt trên (z > 0) lên lưới H x W, giữ z lớn nhất
    (mặt trên thắng mặt đáy), đổi ngược z -> độ sáng."""
    tris = read_stl(stl_path)
    v = np.unique(tris.reshape(-1, 3).round(5), axis=0)
    v = v[v[:, 2] > 1e-6]
    H, W = grid_hw
    x0, x1 = v[:, 0].min(), v[:, 0].max()
    y0, y1 = v[:, 1].min(), v[:, 1].max()
    j = np.clip(np.round((v[:, 0] - x0) / (x1 - x0) * (W - 1)).astype(int), 0, W - 1)
    i = np.clip(np.round((y1 - v[:, 1]) / (y1 - y0) * (H - 1)).astype(int), 0, H - 1)
    depth = np.full(H * W, -np.inf)
    np.maximum.at(depth, i * W + j, v[:, 2])
    depth = depth.reshape(H, W)
    I = (depth - z_min) / (z_max - z_min)
    if mode == "litho":
        I = 1 - I
    return np.clip(I * 255, 0, 255), depth


def image_metrics(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return {"rmse": float(np.sqrt(((a - b) ** 2).mean())),
            "ssim": float(structural_similarity(a, b, data_range=255))}


def verify_roundtrip(img, out_path, size=64, **kw):
    """Tạo STL size x size, đọc lại, khôi phục ảnh; so với ảnh đã xử lý và ảnh gốc."""
    kw.setdefault("z_min", 1.0)
    kw.setdefault("z_max", 6.0)
    rep, g, raw, _ = heightmap_stl(img, out_path, size=size, **kw)
    rec, _ = stl_top_to_image(out_path, g.shape, kw["z_min"], kw["z_max"], kw.get("mode", "relief"))
    return {"vs_processed": image_metrics(rec, g), "vs_raw": image_metrics(rec, raw),
            "stl": rep}, rec


def surface_roughness(z):
    """Độ gồ ghề: trung bình |Laplacian| của bề mặt (đơn vị độ cao)."""
    return float(np.abs(cv2.Laplacian(z.astype(np.float64), cv2.CV_64F)).mean())
