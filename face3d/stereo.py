"""Bước 4 - Tái tạo chiều sâu & đám mây điểm từng góc (TV2).

1. StereoBM / StereoSGBM -> bản đồ độ lệch d = u_L - u_R (pixel, ảnh đã nắn chỉnh).
   Kiểm tra nhất quán trái-phải (LR check) để loại vùng che khuất.
2. Lọc hậu kỳ disparity: median / bilateral -> triệt gai nhọn.
3. Áp mask, quy đổi sang toạ độ 3D (mm):
        Z = f * b / (d - doffs),   X = (u - cx) Z / f,   Y = (v - cy) Z / f
   rồi đưa về hệ camera trái gốc: X_cam = R1^T X_rect.
"""
from __future__ import annotations

import cv2
import numpy as np

from .calibration import rectified_intrinsics


def rect_doffs(calib) -> float:
    """Chênh lệch tâm ảnh sau nắn chỉnh cx_L - cx_R (px). = 0 với CALIB_ZERO_DISPARITY (hệ 2 webcam);
    khác 0 khi nắn chỉnh để mặt nằm giữa cả 2 ảnh (1 camera di chuyển, góc chụm lớn).
    Khi đó d = f*b/Z + doffs  <=>  Z = f*b / (d - doffs)."""
    return float(calib["P1"][0, 2] - calib["P2"][0, 2])


def disparity_range(calib, depth_range_mm, scale=1.0):
    """Suy ra (minDisparity, numDisparities) từ khoảng cách đặt mặt (mm)."""
    f, _, _, b = rectified_intrinsics(calib)
    f *= scale
    doffs = rect_doffs(calib) * scale
    zmin, zmax = depth_range_mm
    dmin = int(np.floor((f * b / zmax + doffs) / 16.0) * 16)
    dmax = f * b / zmin + doffs
    num = int(np.ceil((dmax - dmin) / 16.0) * 16)
    if doffs == 0:
        dmin = max(dmin, 0)
    return dmin, max(num, 16)


def make_matcher(kind, min_disp, num_disp, block=7, cfg=None):
    cfg = cfg or {}
    if kind == "bm":
        bs = block if block % 2 else block + 1
        bs = max(bs, 5)
        m = cv2.StereoBM_create(numDisparities=num_disp, blockSize=bs)
        m.setMinDisparity(min_disp)
        m.setPreFilterType(cv2.STEREO_BM_PREFILTER_XSOBEL)
        m.setPreFilterCap(31)
        m.setTextureThreshold(cfg.get("texture_threshold", 5))
        m.setUniquenessRatio(cfg.get("uniqueness", 10))
        m.setSpeckleWindowSize(cfg.get("speckle_window", 100))
        m.setSpeckleRange(cfg.get("speckle_range", 2))
        m.setDisp12MaxDiff(1)
        return m
    if kind == "sgbm":
        bs = block if block % 2 else block + 1
        return cv2.StereoSGBM_create(
            minDisparity=min_disp, numDisparities=num_disp, blockSize=bs,
            P1=8 * bs * bs, P2=32 * bs * bs, disp12MaxDiff=1,
            preFilterCap=63, uniquenessRatio=cfg.get("uniqueness", 10),
            speckleWindowSize=cfg.get("speckle_window", 100),
            speckleRange=cfg.get("speckle_range", 2),
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    raise ValueError(kind)


def _match(matcher, L, R):
    return matcher.compute(L, R).astype(np.float32) / 16.0


def compute_disparity(Lg, Rg, kind="sgbm", min_disp=0, num_disp=128, block=7,
                      lr_check=True, lr_tol=1.5, cfg=None):
    """Trả về disparity float32 (pixel), NaN = không hợp lệ."""
    m = make_matcher(kind, min_disp, num_disp, block, cfg)
    dL = _match(m, Lg, Rg)
    dL[dL < min_disp] = np.nan
    if lr_check:
        # disparity ảnh phải = so khớp trên cặp ảnh lật ngang, đổi vai trò trái/phải
        # (sau khi lật, độ lệch vẫn dương và cùng khoảng [min_disp, min_disp+num_disp))
        W = Lg.shape[1]
        dR = _match(m, cv2.flip(Rg, 1), cv2.flip(Lg, 1))[:, ::-1]
        dR[dR < min_disp] = np.nan
        H = Lg.shape[0]
        v, u = np.mgrid[0:H, 0:W]
        ur = np.round(u - np.nan_to_num(dL, nan=0)).astype(int)
        ok = np.isfinite(dL) & (ur >= 0) & (ur < W)
        dr = np.full_like(dL, np.nan)
        dr[ok] = dR[v[ok], ur[ok]]
        bad = ~(np.abs(dL - dr) <= lr_tol)
        dL[bad] = np.nan
    return dL


def postfilter(disp, kind="median", ksize=5, bilateral_sigma=1.5):
    """Lọc hậu kỳ chỉ trên vùng hợp lệ (vùng NaN giữ nguyên NaN)."""
    if kind in (None, "none"):
        return disp
    valid = np.isfinite(disp)
    if not valid.any():
        return disp
    fill = np.where(valid, disp, np.nanmedian(disp)).astype(np.float32)
    if kind == "median":
        out = cv2.medianBlur(fill, ksize if ksize <= 5 else 5)
    elif kind == "bilateral":
        out = cv2.bilateralFilter(fill, ksize, bilateral_sigma, ksize)
    else:
        raise ValueError(kind)
    out[~valid] = np.nan
    # loại gai: điểm lệch nhiều so với bản đã lọc
    spike = np.abs(out - disp) > 2.0
    out[spike] = np.nan
    return out


def disparity_to_pointmap(disp, calib, scale=1.0, zrange=None):
    """Bản đồ điểm HxWx3 (mm) trong hệ camera trái GỐC (NaN nơi không hợp lệ).
    Công thức tam giác hoá: Z = f*b/d (f, cx, cy đã nhân scale nếu ảnh bị thu nhỏ)."""
    f, cx, cy, b = rectified_intrinsics(calib)
    f, cx, cy = f * scale, (cx + 0.5) * scale - 0.5, (cy + 0.5) * scale - 0.5
    H, W = disp.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    doffs = rect_doffs(calib) * scale
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = f * b / (disp - doffs)
    X = (u - cx) * Z / f
    Y = (v - cy) * Z / f
    P = np.stack([X, Y, Z], -1)
    if zrange is not None:
        bad = ~((Z >= zrange[0]) & (Z <= zrange[1]))
        P[bad] = np.nan
    # hệ rectified -> hệ camera trái gốc
    P = P @ calib["R1"]           # (R1^T X)^T = X^T R1
    return P.astype(np.float32)


def pointmap_to_cloud(P, mask=None, color_bgr=None):
    ok = np.isfinite(P[..., 2])
    if mask is not None:
        ok &= mask > 0
    pts = P[ok].astype(np.float64)
    cols = None
    if color_bgr is not None:
        cols = color_bgr[ok][:, ::-1].copy()      # BGR -> RGB
    return pts, cols, ok


def colorize_disparity(disp):
    d = disp.copy()
    ok = np.isfinite(d)
    out = np.zeros(d.shape + (3,), np.uint8)
    if ok.any():
        lo, hi = np.percentile(d[ok], [1, 99])
        n = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
        n = (np.nan_to_num(n) * 255).astype(np.uint8)
        out = cv2.applyColorMap(n, cv2.COLORMAP_TURBO)
        out[~ok] = 0
    return out
