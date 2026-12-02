"""Vật phẳng có hốc (đồ chơi xếp hình) -> STL kín bằng heightmap mặt trên.

1. Chỉnh phối cảnh mặt trên bằng homography từ 4 góc (tỉ lệ dài/rộng lấy từ K, không phải từ pixel).
2. Tách hốc bằng độ bão hoà màu (hốc đậm màu hơn mặt trên), Otsu.
3. z = T cho mặt trên, T - độ sâu cho hốc; độ sâu ước lượng từ dải thành hốc nhìn thấy:
   d = bề rộng dải thành / tan(góc nhìn lệch pháp tuyến).
Kích thước thật (mm) chưa biết thì phải giả định chiều dài `length_mm`; mọi số đo mm tỉ lệ theo nó.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .meshing import check_mesh, heightmap_to_solid, save_solid_stl


def plane_geometry(K, quad):
    """quad (TL,TR,BR,BL, pixel) -> (tỉ lệ dài/rộng, góc nhìn lệch pháp tuyến độ)."""
    H = cv2.getPerspectiveTransform(np.float32([(0, 0), (1, 0), (1, 1), (0, 1)]), np.float32(quad))
    M = np.linalg.inv(K) @ H
    aspect = np.linalg.norm(M[:, 0]) / np.linalg.norm(M[:, 1])
    r1, r2 = M[:, 0] / np.linalg.norm(M[:, 0]), M[:, 1] / np.linalg.norm(M[:, 1])
    n = np.cross(r1, r2)
    ray = M @ np.array([.5, .5, 1.0])
    ray /= np.linalg.norm(ray)
    return float(aspect), float(np.degrees(np.arccos(min(abs(n @ ray), 1.0))))


def rectify_top(img, quad, length_mm, aspect, px_per_mm=5):
    w = int(length_mm * px_per_mm)
    h = int(length_mm / aspect * px_per_mm)
    Hm = cv2.getPerspectiveTransform(np.float32(quad), np.float32([(0, 0), (w, 0), (w, h), (0, h)]))
    return cv2.warpPerspective(img, Hm, (w, h), flags=cv2.INTER_CUBIC)


def pocket_mask(rect, border=8, min_area_px=3000):
    hsv = cv2.cvtColor(cv2.GaussianBlur(rect, (5, 5), 0), cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1]
    t, _ = cv2.threshold(S[border:-border, border:-border], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (S > t).astype(np.uint8)
    m[:border] = m[-border:] = 0
    m[:, :border] = m[:, -border:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = np.zeros_like(m)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= min_area_px:     # bỏ đốm nhỏ (bóng, vân)
            cnt = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
            cv2.fillPoly(out, [cv2.convexHull(cnt)], 1)   # mọi hốc của vật này lồi -> bao lồi cho biên sạch
    return out, float(t)


def build_plate(mask, px_per_mm, thickness_mm, depth_mm, out_stl, out_px_per_mm=2.0, smooth=0.8):
    s = out_px_per_mm / px_per_mm
    m = cv2.resize(mask.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m = ndi.gaussian_filter(m, smooth)
    z = thickness_mm - depth_mm * np.clip(m, 0, 1)
    V, F = heightmap_to_solid(z[::-1], pixel=1.0 / out_px_per_mm)   # lật để y hướng lên
    rep = save_solid_stl(out_stl, V, F)
    return rep
