"""Bước 2 - Nắn chỉnh ảnh & tiền xử lý (TV1).

1. Epipolar rectification: đưa ảnh trái-phải về cùng hàng ngang -> tìm điểm tương
   đồng chỉ cần quét 1 chiều.
2. Ảnh xám + giảm độ phân giải (tránh lưới 3D hàng triệu tam giác).
3. Các cấu hình lọc phục vụ thí nghiệm so sánh:
     - khử nhiễu: none | gaussian | bilateral (giữ biên)
     - tăng tương phản: CLAHE, hiệu chỉnh gamma
"""
from __future__ import annotations

import cv2
import numpy as np


def rectify_pair(L, R, calib):
    Lr = cv2.remap(L, calib["map1x"], calib["map1y"], cv2.INTER_LINEAR)
    Rr = cv2.remap(R, calib["map2x"], calib["map2y"], cv2.INTER_LINEAR)
    return Lr, Rr


def rectify_mask_like(img, calib, left=True, interp=cv2.INTER_NEAREST):
    mx, my = (calib["map1x"], calib["map1y"]) if left else (calib["map2x"], calib["map2y"])
    return cv2.remap(img, mx, my, interp)


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize(img, scale: float, interp=cv2.INTER_AREA):
    if scale == 1.0:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)


def denoise(gray, kind="bilateral", gaussian_ksize=5, gaussian_sigma=1.2,
            bilateral_d=7, bilateral_sigma_color=40, bilateral_sigma_space=7):
    if kind in (None, "none"):
        return gray
    if kind == "gaussian":
        return cv2.GaussianBlur(gray, (gaussian_ksize, gaussian_ksize), gaussian_sigma)
    if kind == "bilateral":
        return cv2.bilateralFilter(gray, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)
    if kind == "median":
        return cv2.medianBlur(gray, gaussian_ksize)
    raise ValueError(f"bộ lọc không hỗ trợ: {kind}")


def clahe(gray, clip=2.0, tile=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def gamma_correct(gray, gamma=1.0):
    """I_out = 255 * (I / 255) ^ (1 / gamma)."""
    if gamma == 1.0:
        return gray
    lut = (255.0 * (np.arange(256) / 255.0) ** (1.0 / gamma)).clip(0, 255).astype(np.uint8)
    return cv2.LUT(gray, lut)


def preprocess_gray(img, cfg: dict):
    """Áp dụng chuỗi tiền xử lý theo cfg['preprocess']."""
    g = to_gray(img)
    g = denoise(g, cfg.get("filter", "none"), **cfg.get("filter_params", {}))
    if cfg.get("clahe", False):
        g = clahe(g, cfg.get("clahe_clip", 2.0), cfg.get("clahe_tile", 8))
    g = gamma_correct(g, cfg.get("gamma", 1.0))
    return g
