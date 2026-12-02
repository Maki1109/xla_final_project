"""Bước 3 - Khoanh vùng khuôn mặt & bỏ tóc/sau gáy (TV1).

1. Haar-like cascade phát hiện khung khuôn mặt (ROI); thử cả mặt nghiêng (profile).
2. Tách vùng da khỏi nền và tóc bằng ngưỡng màu (YCrCb / HSV) hoặc Otsu trên kênh Cr.
3. Hình thái học: opening (bỏ nhiễu rìa) + closing (lấp lỗ nhỏ), lấp lỗ trong
   (mắt, lông mày), giữ thành phần liên thông lớn nhất.
Đầu ra: mặt nạ nhị phân (255 = da mặt) từ trán xuống cằm, ra tới mang tai.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

_CASCADES = {}


def _cascade(name):
    if name not in _CASCADES:
        _CASCADES[name] = cv2.CascadeClassifier(cv2.data.haarcascades + name)
    return _CASCADES[name]


def detect_face(bgr, min_size=60):
    """Trả về (x, y, w, h) của khuôn mặt lớn nhất hoặc None."""
    gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    W = gray.shape[1]
    cands = []
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
        c = _cascade(name)
        for flip in (False, True):
            g = cv2.flip(gray, 1) if flip else gray
            for (x, y, w, h) in c.detectMultiScale(g, 1.1, 5, minSize=(min_size, min_size)):
                if flip:
                    x = W - x - w
                cands.append((int(x), int(y), int(w), int(h)))
            if name.startswith("haarcascade_frontal"):
                break                                   # mặt chính diện không cần lật
    if not cands:
        return None
    return max(cands, key=lambda r: r[2] * r[3])


def expand_roi(roi, shape, sx=1.35, sy_top=0.45, sy_bot=0.25):
    """Mở rộng khung Haar (vốn chỉ ôm mắt-miệng) ra trán, cằm và mang tai."""
    x, y, w, h = roi
    H, W = shape[:2]
    cx = x + w / 2
    nw = w * sx
    x0, x1 = int(max(0, cx - nw / 2)), int(min(W, cx + nw / 2))
    y0, y1 = int(max(0, y - sy_top * h)), int(min(H, y + h + sy_bot * h))
    return x0, y0, x1 - x0, y1 - y0


def skin_threshold(bgr, method="ycrcb", cfg=None):
    cfg = cfg or {}
    if method == "ycrcb":
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        lo = np.array(cfg.get("ycrcb_lo", [40, 135, 80]), np.uint8)
        hi = np.array(cfg.get("ycrcb_hi", [255, 175, 130]), np.uint8)
        return cv2.inRange(ycc, lo, hi)
    if method == "hsv":
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lo = np.array(cfg.get("hsv_lo", [0, 40, 50]), np.uint8)
        hi = np.array(cfg.get("hsv_hi", [25, 200, 255]), np.uint8)
        m = cv2.inRange(hsv, lo, hi)
        # màu da cũng có thể nằm ở đầu kia vòng Hue (đỏ)
        m |= cv2.inRange(hsv, np.array([165, lo[1], lo[2]], np.uint8), np.array([180, hi[1], hi[2]], np.uint8))
        return m
    if method == "otsu":
        cr = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 1]
        cr = cv2.GaussianBlur(cr, (5, 5), 0)
        _, m = cv2.threshold(cr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return m
    raise ValueError(method)


def clean_mask(mask, open_k=5, close_k=9, fill_holes=True):
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
    if n <= 1:
        return np.zeros_like(mask)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == big)
    if fill_holes:
        m = ndi.binary_fill_holes(m)
    return (m * 255).astype(np.uint8)


def grabcut_face(bgr, skin, roi, iters=5, work_scale=0.5):
    """Nền trùng màu da (rèm be, tường gỗ...): giới hạn trong khung mặt nới rộng rồi dùng GrabCut
    (mô hình màu GMM tiền cảnh / nền) khởi tạo từ ngưỡng da + lõi khung Haar."""
    H, W = skin.shape
    x, y, w, h = expand_roi(roi, bgr.shape, sx=1.15, sy_top=0.25, sy_bot=0.30)
    rx, ry, rw, rh = roi
    sk = skin > 0
    gm = np.full((H, W), cv2.GC_BGD, np.uint8)
    gm[y:y + h, x:x + w] = cv2.GC_PR_BGD
    gm[(gm == cv2.GC_PR_BGD) & sk] = cv2.GC_PR_FGD
    core = np.zeros_like(sk)
    core[ry + int(.15 * rh):ry + int(.95 * rh), rx + int(.2 * rw):rx + int(.8 * rw)] = True
    gm[core & sk] = cv2.GC_FGD
    small = cv2.resize(bgr, None, fx=work_scale, fy=work_scale, interpolation=cv2.INTER_AREA)
    gms = cv2.resize(gm, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    bgm, fgm = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(small, gms, None, bgm, fgm, iters, cv2.GC_INIT_WITH_MASK)
    fg = cv2.resize(((gms == cv2.GC_FGD) | (gms == cv2.GC_PR_FGD)).astype(np.uint8), (W, H),
                    interpolation=cv2.INTER_NEAREST) > 0
    return ((fg & sk) * 255).astype(np.uint8)


def _apply_face_roi(m, roi, cfg, info, bgr=None):
    """Dùng khung Haar làm *hạt giống* thay vì cắt cứng 4 phía:
    - chọn vùng da liên thông chồng lấn khung nhiều nhất (loại tay, người khác),
    - chỉ cắt phía dưới (cổ) ở y + h*(1 + neck_cut),
    - bỏ qua khung nếu nó hẹp bất thường so với vùng da (Haar nhận nhầm 1 phần mặt)."""
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.get("open_k", 5),) * 2)
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.get("close_k", 9),) * 2)
    mo = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k1), cv2.MORPH_CLOSE, k2)
    n, lab, _, _ = cv2.connectedComponentsWithStats((mo > 0).astype(np.uint8), 8)
    x, y, w, h = roi
    if n <= 1:
        return m, info
    overlap = np.bincount(lab[y:y + h, x:x + w].ravel(), minlength=n)[1:]
    if overlap.max() == 0:
        info["roi_rejected"] = [x, y, w, h]
        return m, info
    comp = lab == 1 + int(np.argmax(overlap))
    # vùng da chạm mép trái/phải/trên ảnh -> nền trùng màu da, mặt nạ "tràn" ra nền
    if bgr is not None and cfg.get("grabcut_on_bleed", True) and (
            comp[:, 0].any() or comp[:, -1].any() or comp[0, :].any()):
        info["roi"] = [x, y, w, h]
        info["bleed_fix"] = "grabcut"
        out = grabcut_face(bgr, m, roi)
        y_cut = int(y + h * (1 + cfg.get("neck_cut", 0.45)))
        out[y_cut:] = 0
        info["neck_cut_y"] = y_cut
        return out, info
    cols = np.nonzero(comp[y:y + h].any(axis=0))[0]
    comp_w = cols.max() - cols.min() + 1
    if w < cfg.get("roi_min_width_ratio", 0.5) * comp_w:
        info["roi_rejected"] = [x, y, w, h]
        return m, info
    y_cut = int(y + h * (1 + cfg.get("neck_cut", 0.45)))
    comp[y_cut:] = False
    info["roi"] = [x, y, w, h]
    info["neck_cut_y"] = y_cut
    return ((comp & (m > 0)) * 255).astype(np.uint8), info


def face_mask(bgr, cfg: dict | None = None):
    """Trả về (mask uint8, info dict)."""
    cfg = cfg or {}
    method = cfg.get("method", "ycrcb")
    m = skin_threshold(bgr, method, cfg)
    info = {"method": method, "roi": None}
    if cfg.get("use_haar", True):
        roi = detect_face(bgr)
        if roi is not None:
            m, info = _apply_face_roi(m, roi, cfg, info, bgr)
    m = clean_mask(m, cfg.get("open_k", 5), cfg.get("close_k", 9))
    erode = cfg.get("erode_px", 2)
    if erode > 0:      # bỏ dải rìa mỏng - nơi disparity thường sai (biên mặt / nền)
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode + 1,) * 2))
    info["area_px"] = int((m > 0).sum())
    return m, info


def mask_iou(a, b):
    a, b = a > 0, b > 0
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0
