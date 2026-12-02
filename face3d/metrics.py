"""Bước 7 - Chỉ số đánh giá.

- Tỷ lệ pixel có chiều sâu hợp lệ (%) trong mặt nạ khuôn mặt
- Sai số kích thước thật (mm) so với số đo thước kẹp / ground truth
- RMSE độ sâu (mm): trực tiếp (phương pháp có thang đo thật) và sau căn chỉnh
  scale+shift (công bằng cho phương pháp chỉ cho độ sâu tương đối: heightmap, AI)
- Chamfer distance (accuracy / completeness) so với đám mây ground truth
- SSIM giữa ảnh độ sâu dự đoán và ground truth
- Số tam giác, dung lượng file, thời gian xử lý (lấy từ báo cáo STL)
"""
from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity

from .geometry import backproject, chamfer, project_points


def valid_ratio(valid, mask):
    m = mask > 0
    return float((valid & m).sum() / max(m.sum(), 1))


def align_scale_shift(pred, gt, mask):
    """Tìm a, b tối thiểu ||a*pred + b - gt||^2 trên mask."""
    p, g = pred[mask], gt[mask]
    A = np.stack([p, np.ones_like(p)], 1)
    (a, b), *_ = np.linalg.lstsq(A, g, rcond=None)
    return a * pred + b, float(a), float(b)


def depth_metrics(pred, gt, mask, align=False):
    ok = mask & np.isfinite(pred) & np.isfinite(gt)
    if ok.sum() < 10:
        return {"n": int(ok.sum())}, None
    p = pred.copy()
    out = {}
    if align:
        p, a, b = align_scale_shift(pred, gt, ok)
        out.update(scale=a, shift=b)
    e = p[ok] - gt[ok]
    out.update(n=int(ok.sum()), rmse_mm=float(np.sqrt((e ** 2).mean())),
               mae_mm=float(np.abs(e).mean()), median_abs_mm=float(np.median(np.abs(e))))
    # SSIM trên vùng chung (chuẩn hoá theo khoảng của GT)
    lo, hi = np.percentile(gt[ok], [0, 100])
    ga = np.where(ok, (gt - lo) / max(hi - lo, 1e-6), 0)
    pa = np.where(ok, (p - lo) / max(hi - lo, 1e-6), 0)
    out["ssim"] = float(structural_similarity(ga, pa, data_range=1.0))
    return out, p


def bbox_dims(points, q=(1, 99)):
    lo, hi = np.percentile(points, q, axis=0)
    return {"width_mm": float(hi[0] - lo[0]), "height_mm": float(hi[1] - lo[1]),
            "depth_mm": float(hi[2] - lo[2])}


def size_error(points, reference: dict):
    d = bbox_dims(points)
    out = {}
    for k in ("width_mm", "height_mm"):
        if k in reference:
            out[f"{k}_est"] = d[k]
            out[f"{k}_ref"] = reference[k]
            out[f"{k}_err"] = d[k] - reference[k]
    return out


def evaluate_against_gt(points_front, gt_points, depth_gt_rect, mask_gt_rect, K_rect, R1,
                        size_wh, relative=False, splat=1):
    """Đánh giá đám mây (hệ camera trái chính diện) với GT.
    - Chamfer với gt_points
    - RMSE độ sâu trên lưới ảnh đã nắn chỉnh (chiếu lại bằng K_rect sau khi xoay R1)."""
    res = {}
    if len(points_front) > 0:
        res.update(chamfer(points_front, gt_points))
        depth = project_points(points_front @ R1.T, K_rect, size_wh, splat)
        m = mask_gt_rect > 0
        res["coverage"] = valid_ratio(np.isfinite(depth), mask_gt_rect)
        met, _ = depth_metrics(depth, depth_gt_rect, m, align=relative)
        res.update({f"depth_{k}": v for k, v in met.items()})
    return res


def evaluate_depthmap(depth_pred, depth_gt_rect, mask_gt_rect, K_rect, R1, gt_points, relative=True):
    """Đánh giá phương pháp cho ảnh độ sâu (heightmap / AI / stereo) trên lưới đã nắn chỉnh.
    relative=True: căn scale+shift với GT trước (phương pháp không có thang đo)."""
    m = (mask_gt_rect > 0) & np.isfinite(depth_pred)
    met, aligned = depth_metrics(depth_pred, depth_gt_rect, m, align=relative)
    if aligned is None:
        return {"depth_n": met["n"]}
    out = {f"depth_{k}": v for k, v in met.items()}
    out["coverage"] = valid_ratio(np.isfinite(depth_pred), mask_gt_rect)
    pts = backproject(np.where(m, aligned, np.nan), K_rect) @ R1   # hệ rectified -> camera gốc
    if len(pts):
        out.update(chamfer(pts, gt_points))
    return out
