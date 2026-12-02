"""Chạy tuần tự Bước 2 -> 6 cho một phiên chụp (session).

    data/<session>/calib_params.npz      (Bước 0)
    data/<session>/views/L0..L2, R0..R2  (Bước 1)
        |
        v
    outputs/<session>/
        rectified/L{k}.png R{k}.png      Bước 2
        pre/L{k}_gray.png
        masks/mask_{k}.png               Bước 3
        disparity/disp_{k}.png, .npy     Bước 4
        pcd_front.ply pcd_left.ply pcd_right.ply
        face_merged.ply                  Bước 5
        face_stereo_1view.stl            Bước 6 (1 góc - trung gian)
        face_stereo_3views.stl           Bước 6 (3 góc)
        metrics.json
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from . import preprocess as pp
from .calibration import calibrate_stereo, load_calib, rectified_intrinsics
from .geometry import apply_T, rotation_angle_deg
from .io_utils import load_json, read_ply, save_json, save_yaml, write_ply
from .meshing import cloud_to_stl
from .metrics import evaluate_against_gt, size_error, valid_ratio
from .registration import merge_clouds, register_views
from .segmentation import face_mask
from .stereo import (colorize_disparity, compute_disparity, disparity_range,
                     disparity_to_pointmap, pointmap_to_cloud, postfilter)

VIEW_NAMES = {0: "front", 1: "left", 2: "right"}


def ensure_calibration(session, cfg, verbose=True):
    p = Path(session) / "calib_params.npz"
    if not p.exists():
        if verbose:
            print("[Bước 0] chưa có calib_params.npz -> hiệu chỉnh từ ảnh bàn cờ")
        c = cfg["calibration"]
        calibrate_stereo(Path(session) / "calib", c["pattern"], c["square_mm"], p,
                         c.get("alpha", 0.0), verbose)
    return load_calib(p)


def load_view_images(session, views=(0, 1, 2)):
    out = {}
    for k in views:
        for ext in ("png", "jpg", "jpeg"):
            lp = Path(session) / "views" / f"L{k}.{ext}"
            rp = Path(session) / "views" / f"R{k}.{ext}"
            if lp.exists() and rp.exists():
                out[k] = (cv2.imread(str(lp)), cv2.imread(str(rp)))
                break
    return out


def process_view(L, R, calib, cfg, timing=None):
    """Bước 2-4 cho 1 cặp ảnh. Trả về dict kết quả của góc nhìn."""
    timing = timing if timing is not None else {}
    t = time.time()
    want = tuple(int(v) for v in calib["image_size"])
    for name, img in (("trái", L), ("phải", R)):
        if (img.shape[1], img.shape[0]) != want:
            raise ValueError(f"Ảnh {name} {img.shape[1]}x{img.shape[0]} khác kích thước lúc hiệu chỉnh "
                             f"{want[0]}x{want[1]}. Ảnh mặt phải chụp cùng độ phân giải, cùng hướng máy "
                             "với ảnh bàn cờ (ảnh điện thoại: `python main.py import --mode views`).")
    Lr, Rr = pp.rectify_pair(L, R, calib)
    s = cfg["preprocess"].get("scale", 1.0)
    Lr_s, Rr_s = pp.resize(Lr, s), pp.resize(Rr, s)
    Lg = pp.preprocess_gray(Lr_s, cfg["preprocess"])
    Rg = pp.preprocess_gray(Rr_s, cfg["preprocess"])
    timing["preprocess"] = timing.get("preprocess", 0) + time.time() - t

    t = time.time()
    mask, minfo = face_mask(Lr_s, cfg["segmentation"])
    timing["segmentation"] = timing.get("segmentation", 0) + time.time() - t

    t = time.time()
    st = cfg["stereo"]
    mn, num = disparity_range(calib, st["depth_range_mm"], s)
    block = st["block_size"] if st["matcher"] == "sgbm" else st.get("bm_block_size", 11)
    disp = compute_disparity(Lg, Rg, st["matcher"], mn, num, block, st.get("lr_check", True), cfg=st)
    disp = postfilter(disp, st.get("postfilter", "median"), st.get("postfilter_ksize", 5))
    P = disparity_to_pointmap(disp, calib, s, st["depth_range_mm"])
    P[mask == 0] = np.nan
    pts, cols, ok = pointmap_to_cloud(P, mask, Lr_s)
    timing["stereo"] = timing.get("stereo", 0) + time.time() - t
    return {"rect_L": Lr_s, "rect_R": Rr_s, "gray_L": Lg, "gray_R": Rg, "mask": mask,
            "mask_info": minfo, "disp": disp, "pointmap": P, "points": pts, "colors": cols,
            "valid_ratio": valid_ratio(ok, mask), "disp_range": (mn, num)}


def _save_view(out, k, v):
    for sub in ("rectified", "pre", "masks", "disparity"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "rectified" / f"L{k}.png"), v["rect_L"])
    cv2.imwrite(str(out / "rectified" / f"R{k}.png"), v["rect_R"])
    cv2.imwrite(str(out / "pre" / f"L{k}_gray.png"), v["gray_L"])
    cv2.imwrite(str(out / "masks" / f"mask_{k}.png"), v["mask"])
    cv2.imwrite(str(out / "disparity" / f"disp_{k}.png"), colorize_disparity(v["disp"]))
    np.save(out / "disparity" / f"disp_{k}.npy", v["disp"])
    write_ply(out / f"pcd_{VIEW_NAMES.get(k, k)}.ply", v["points"], v["colors"])


# ----------------------------------------------------------------------------
# Ground truth (chỉ có với dữ liệu tổng hợp)
# ----------------------------------------------------------------------------
def load_ground_truth(session, calib, scale=1.0):
    gdir = Path(session) / "gt"
    if not (gdir / "gt.json").exists():
        return None
    g = load_json(gdir / "gt.json")
    K = np.array(g["K"])
    depth = np.load(gdir / "depth_L0.npy")
    skin = cv2.imread(str(gdir / "skin_L0.png"), 0)
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    X = ((u - K[0, 2]) * depth / K[0, 0]).astype(np.float32)
    Y = ((v - K[1, 2]) * depth / K[1, 1]).astype(np.float32)
    # lấy mẫu sang lưới ảnh đã nắn chỉnh bằng bảng ánh xạ của Bước 0
    rm = lambda a: cv2.remap(a, calib["map1x"], calib["map1y"], cv2.INTER_NEAREST,
                             borderValue=np.nan)
    Xr, Yr, Zr = rm(X), rm(Y), rm(depth.astype(np.float32))
    sk = cv2.remap(skin, calib["map1x"], calib["map1y"], cv2.INTER_NEAREST)
    P = np.stack([Xr, Yr, Zr], -1) @ calib["R1"].T            # hệ camera gốc -> rectified
    depth_rect = P[..., 2]
    if scale != 1.0:
        size = (round(W * scale), round(H * scale))
        depth_rect = cv2.resize(depth_rect, size, interpolation=cv2.INTER_NEAREST)
        sk = cv2.resize(sk, size, interpolation=cv2.INTER_NEAREST)
    gt_pts, _ = read_ply(gdir / "gt_points.ply")
    return {"json": g, "depth_rect": depth_rect, "skin_rect": sk, "points": gt_pts,
            "T": {int(k): np.array(v) for k, v in g["T_view_to_front"].items()}}


def rect_K(calib, scale=1.0):
    f, cx, cy, _ = rectified_intrinsics(calib)
    return np.array([[f * scale, 0, (cx + 0.5) * scale - 0.5],
                     [0, f * scale, (cy + 0.5) * scale - 0.5], [0, 0, 1]])


# ----------------------------------------------------------------------------
def run_pipeline(session, out_dir, cfg, views=(0, 1, 2), save=True, verbose=True,
                 make_stl=True, evaluate=True):
    session, out = Path(session), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    timing = {}
    t_all = time.time()
    calib = ensure_calibration(session, cfg, verbose)
    imgs = load_view_images(session, views)
    if 0 not in imgs:
        raise FileNotFoundError(f"Thiếu ảnh chính diện {session}/views/L0.png, R0.png")
    say = print if verbose else (lambda *a, **k: None)

    # ---- Bước 2-4
    V = {}
    for k, (L, R) in imgs.items():
        V[k] = process_view(L, R, calib, cfg, timing)
        say(f"[Bước 2-4] view {k} ({VIEW_NAMES.get(k)}): {len(V[k]['points'])} điểm, "
            f"hợp lệ {100 * V[k]['valid_ratio']:.1f}% mặt nạ, disparity {V[k]['disp_range']}")
        if save:
            _save_view(out, k, V[k])

    res = {"session": str(session), "config": cfg, "views": sorted(V),
           "valid_ratio": {k: V[k]["valid_ratio"] for k in V},
           "n_points": {k: int(len(V[k]["points"])) for k in V},
           "calibration": {"rms_stereo_px": float(calib["rms_stereo"]),
                           "baseline_mm": float(calib["baseline_mm"])}}

    # ---- Bước 5
    order = sorted(V)
    if len(order) > 1:
        t = time.time()
        say("[Bước 5] ghép các góc nhìn (SIFT+RANSAC -> ICP)")
        views_list = [{"img": V[k]["rect_L"], "mask": V[k]["mask"], "pointmap": V[k]["pointmap"],
                       "points": V[k]["points"], "colors": V[k]["colors"]} for k in order]
        reg_cfg = dict(cfg["registration"])
        reg_cfg["fallback_yaw_deg"] = {i: reg_cfg.get("fallback_yaw_deg", {}).get(k, 0.0)
                                       for i, k in enumerate(order)}
        Ts, infos = register_views(views_list, reg_cfg, verbose)
        clouds = [apply_T(T, V[k]["points"]) for T, k in zip(Ts, order)]
        merged, mcols = merge_clouds(clouds, [V[k]["colors"] for k in order],
                                     reg_cfg.get("merge_voxel", 1.0),
                                     reg_cfg.get("outlier_k", 16), reg_cfg.get("outlier_std", 2.0))
        timing["registration"] = time.time() - t
        res["registration"] = [{kk: vv for kk, vv in i.items()} for i in infos]
        if save:
            write_ply(out / "face_merged.ply", merged, mcols)
        say(f"[Bước 5] face_merged: {len(merged)} điểm")
    else:
        merged = V[0]["points"]
        Ts = [np.eye(4)]

    # ---- Bước 6
    if make_stl:
        m = cfg["mesh"]
        t = time.time()
        rep1, _ = cloud_to_stl(V[0]["points"], out / "face_stereo_1view.stl", m["step_mm"],
                               m["base_mm"], m.get("target_height_mm"), m["smooth_sigma"],
                               m["close_px"], m["relief_floor_mm"])
        res["stl_1view"] = rep1
        if len(order) > 1:
            rep3, _ = cloud_to_stl(merged, out / "face_stereo_3views.stl", m["step_mm"],
                                   m["base_mm"], m.get("target_height_mm"), m["smooth_sigma"],
                                   m["close_px"], m["relief_floor_mm"])
            res["stl_3views"] = rep3
        timing["mesh"] = time.time() - t
        say(f"[Bước 6] STL 1 góc: {rep1['n_triangles']} tam giác, kín={rep1['watertight']}"
            + (f" | STL 3 góc: {res['stl_3views']['n_triangles']} tam giác, "
               f"kín={res['stl_3views']['watertight']}" if "stl_3views" in res else ""))

    # ---- Đánh giá
    ref = cfg.get("reference_dims_mm") or {}
    gt = load_ground_truth(session, calib, cfg["preprocess"].get("scale", 1.0)) if evaluate else None
    if gt is not None and not ref:
        ref = gt["json"].get("reference_dims_mm", {})
    if ref:
        res["size_error_1view"] = size_error(V[0]["points"], ref)
        res["size_error_merged"] = size_error(merged, ref)
    if gt is not None:
        K = rect_K(calib, cfg["preprocess"].get("scale", 1.0))
        size = gt["depth_rect"].shape[::-1]
        res["gt_1view"] = evaluate_against_gt(V[0]["points"], gt["points"], gt["depth_rect"],
                                              gt["skin_rect"], K, calib["R1"], size)
        res["gt_merged"] = evaluate_against_gt(merged, gt["points"], gt["depth_rect"],
                                               gt["skin_rect"], K, calib["R1"], size)
        if len(order) > 1:
            res["gt_registration"] = []
            for T, k in zip(Ts[1:], order[1:]):
                Tg = gt["T"][k]
                dR = rotation_angle_deg(T[:3, :3] @ Tg[:3, :3].T)
                # sai số tịnh tiến đo tại tâm khuôn mặt
                c = V[k]["points"].mean(0)
                dt = float(np.linalg.norm(apply_T(T, c[None]) - apply_T(Tg, c[None])))
                res["gt_registration"].append({"view": k, "rot_err_deg": dR, "trans_err_mm": dt})
        say(f"[Đánh giá] Chamfer 1 góc {res['gt_1view'].get('chamfer_mm', np.nan):.2f} mm"
            f" | gộp {res['gt_merged'].get('chamfer_mm', np.nan):.2f} mm;"
            f" completeness(<2mm) 1 góc {100 * res['gt_1view'].get('completeness_ratio_2mm', 0):.1f}%"
            f" -> gộp {100 * res['gt_merged'].get('completeness_ratio_2mm', 0):.1f}%")
    timing["total"] = time.time() - t_all
    res["timing_s"] = timing
    if save:
        save_json(out / "metrics.json", res)
        save_yaml(out / "config_used.yaml", cfg,
                  "Cấu hình thực tế đã dùng cho lần chạy này (default.yaml <- session.yaml <- tham số dòng lệnh).\n"
                  "Muốn chạy lại y hệt: copy file này thành <phiên>/session.yaml")
    res["_views"] = V
    res["_merged"] = merged
    return res
