"""Chế độ 1 camera KHÔNG cần bàn cờ trong ảnh mặt (thử nghiệm).

Vị trí máy giữa 2 ảnh lấy từ chính điểm SIFT trên mặt: ma trận cốt yếu (essential matrix) cho
phép xoay R và HƯỚNG dịch chuyển t (|t| = 1). Khoảng dịch chuyển thật (mm) không biết được, nên:
  - đặt baseline tạm B (mm bất kỳ) để nắn chỉnh + SGBM chạy được,
  - ước lượng dải độ sâu từ các điểm SIFT tam giác hoá,
  - sau khi có đám mây, co giãn đều cho chiều rộng mặt bằng số đo tham chiếu (thước kẹp / giả định).
Phần còn lại dùng lại pipeline của chế độ có bàn cờ.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import cv2
import numpy as np

from .geometry import apply_T, estimate_normals, make_T, rotation_angle_deg
from .io_utils import save_json, write_ply
from .meshing import cloud_to_stl
from .metrics import bbox_dims
from .mono import load_intrinsics, pair_calib
from .pipeline import _save_view, process_view
from .registration import icp, merge_clouds
from .segmentation import face_mask


def estimate_pose_sift(A, B, mask_a, mask_b, K, D, ratio=0.75):
    """Trả về dict: R, t (X_b = R X_a + t, |t|=1), inlier, điểm khớp đã khử méo (pixel)."""
    clahe = cv2.createCLAHE(3.0, (8, 8))
    sift = cv2.SIFT_create(8000)
    ga, gb = (clahe.apply(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)) for i in (A, B))
    ka, da = sift.detectAndCompute(ga, mask_a)
    kb, db = sift.detectAndCompute(gb, mask_b)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        raise RuntimeError("Quá ít điểm đặc trưng SIFT trên mặt")
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < ratio * n.distance]
    if len(good) < 15:
        raise RuntimeError(f"Chỉ {len(good)} điểm khớp SIFT - 2 ảnh quá khác nhau (góc / nét mặt)")
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    ua = cv2.undistortPoints(pa[:, None], K, D, P=K)[:, 0]
    ub = cv2.undistortPoints(pb[:, None], K, D, P=K)[:, 0]
    E, inl = cv2.findEssentialMat(ua, ub, K, cv2.RANSAC, 0.999, 1.0)
    if E is None:
        raise RuntimeError("Không tính được ma trận cốt yếu")
    E = E[:3]
    _, R, t, _ = cv2.recoverPose(E, ua, ub, K, mask=inl.copy())
    inl = inl.ravel() > 0
    return {"R": R, "t": t.ravel(), "n_match": len(good), "n_inlier": int(inl.sum()),
            "rot_deg": rotation_angle_deg(R), "parallax_px": float(np.median(np.linalg.norm(ua - ub, axis=1)[inl])),
            "ua": ua[inl], "ub": ub[inl]}


def triangulate_depth_range(pose, K, baseline, lo=2, hi=98, margin=(0.75, 1.4)):
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([pose["R"], (pose["t"] * baseline)[:, None]])
    X = cv2.triangulatePoints(P1, P2, pose["ua"].T.astype(np.float64), pose["ub"].T.astype(np.float64))
    Z = X[2] / X[3]
    Z = Z[(Z > 0) & np.isfinite(Z)]
    if len(Z) < 10:
        raise RuntimeError("Tam giác hoá điểm SIFT thất bại (baseline quá nhỏ hoặc hướng dịch sai)")
    zl, zh = np.percentile(Z, [lo, hi])
    return [float(zl * margin[0]), float(zh * margin[1])], float(np.median(Z))


def lateral_pose(pose, K, z0=450.0):
    """Phương án dự phòng khi hướng dịch chuyển từ ma trận cốt yếu không đáng tin (chủ yếu theo trục
    quang - xảy ra khi baseline rất nhỏ và mặt gần như phẳng): giả định máy dịch NGANG như cặp stereo
    thường. Giữ xoay R từ ma trận cốt yếu, tính baseline tạm từ độ lệch ngang trung vị của điểm khớp
    với mặt ở khoảng cách giả định z0. Trả về pose mới (t có độ dài = baseline, mm)."""
    dx = pose["ua"][:, 0] - pose["ub"][:, 0]
    sgn = 1.0 if np.median(dx) > 0 else -1.0
    B = max(abs(float(np.median(dx))) * z0 / K[0, 0], 1.0)
    C_b = np.array([sgn * B, 0.0, 0.0])
    return {**pose, "t": -pose["R"] @ C_b, "baseline_guess": B, "z0": z0}


def run_mono_noboard(session, out_dir, cfg, image_paths, ref_width_mm=140.0, baseline_guess=100.0,
                     save=True, verbose=True, force_lateral=None, z0=450.0):
    """image_paths[0] = ảnh tham chiếu (chính diện), các ảnh còn lại ghép với nó."""
    session, out = Path(session), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)
    t_all, timing = time.time(), {}
    intr = load_intrinsics(session / "camera_params.npz")
    K, D, size = intr["K"], intr["D"], tuple(int(v) for v in intr["image_size"])
    imgs = []
    for p in image_paths:
        im = cv2.imread(str(p))
        if (im.shape[1], im.shape[0]) != size:
            im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        imgs.append(im)
    # mặt nạ để SIFT chỉ bám vào mặt (không bám rèm phía sau, vốn đứng yên so với camera)
    scfg = cfg["segmentation"]
    masks = [face_mask(im, scfg)[0] for im in imgs]
    masks_s = [cv2.erode(m, np.ones((15, 15), np.uint8)) for m in masks]
    if save:
        for i, m in enumerate(masks):
            cv2.imwrite(str(out / f"mask_in_{i}.png"), m)
    res = {"mode": "mono_noboard", "images": [str(p) for p in image_paths], "pairs": {}, "ref_width_mm": ref_width_mm}
    clouds, cols = {}, {}
    for k in range(1, len(imgs)):
        t = time.time()
        pose = estimate_pose_sift(imgs[0], imgs[k], masks_s[0], masks_s[k], K, D)
        say(f"[Pose] ảnh 0 -> {k}: {pose['n_match']} khớp, {pose['n_inlier']} inlier, xoay {pose['rot_deg']:.1f}°, "
            f"hướng dịch ({pose['t'][0]:+.2f}, {pose['t'][1]:+.2f}, {pose['t'][2]:+.2f}), "
            f"độ lệch ảnh {pose['parallax_px']:.0f}px")
        lateral = force_lateral if force_lateral is not None else abs(pose["t"][2]) > 0.5
        if lateral:
            pose = lateral_pose(pose, K, z0)
            baseline_k, zr = pose["baseline_guess"], [0.6 * z0, 1.6 * z0]
            say(f"    hướng dịch từ ma trận cốt yếu không đáng tin (chủ yếu theo trục quang) -> giả định máy dịch "
                f"NGANG, baseline tạm {baseline_k:.1f} mm, mặt ở khoảng {z0:.0f} mm")
            t_unit = pose["t"] / baseline_k
        else:
            baseline_k = baseline_guess
            zr, _ = triangulate_depth_range(pose, K, baseline_k)
            t_unit = pose["t"]
        c2 = copy.deepcopy(cfg)
        c2["stereo"]["depth_range_mm"] = zr
        T_b = make_T(pose["R"], t_unit * baseline_k)
        pc = pair_calib(K, D, size, np.eye(4), T_b)
        L, R = (imgs[0], imgs[k]) if pc["left"] == "a" else (imgs[k], imgs[0])
        v = process_view(L, R, pc, c2, timing)
        pts = v["points"]
        info = {**{kk: pose[kk] for kk in ("n_match", "n_inlier", "rot_deg", "parallax_px")},
                "t_dir": t_unit, "lateral_assumed": bool(lateral), "baseline_tmp": baseline_k, "convergence_deg": pc["convergence_deg"], "depth_range_units": zr,
                "valid_ratio": v["valid_ratio"], "n_points": len(pts), "disp_range": v["disp_range"]}
        if len(pts) < 500:
            info["status"] = "THẤT BẠI: quá ít điểm"
            res["pairs"][k] = info
            say(f"[Stereo] cặp 0+{k}: chỉ {len(pts)} điểm hợp lệ - bỏ qua")
            continue
        w, h = bbox_dims(pts)["width_mm"], bbox_dims(pts)["height_mm"]
        s = ref_width_mm / w
        T_left = np.eye(4) if pc["left"] == "a" else make_T(pose["R"], t_unit * baseline_k * s)
        clouds[k] = apply_T(np.linalg.inv(T_left), pts * s)
        cols[k] = v["colors"]
        info.update(scale=s, width_raw=w, height_raw=h, height_mm_scaled=h * s, status="ok")
        res["pairs"][k] = info
        say(f"[Stereo] cặp 0+{k}: {len(pts)} điểm, hợp lệ {100 * v['valid_ratio']:.0f}% mặt nạ, baseline thật ở thang "
            f"đã co giãn ≈ {baseline_k * s:.1f} mm, chiều cao mặt sau co giãn {h * s:.0f} mm")
        if save:
            _save_view(out, k, v)
            write_ply(out / f"pcd_pair{k}.ply", clouds[k], cols[k])
        timing[f"pair{k}"] = time.time() - t
    if not clouds:
        raise RuntimeError("Không cặp nào dựng được đám mây")
    ks = sorted(clouds)
    ref = clouds[ks[0]]
    res["icp"] = {}
    if len(ks) > 1:
        nrm = estimate_normals(ref, viewpoint=(0, 0, 0))
        for k in ks[1:]:
            T, info = icp(clouds[k], ref, np.eye(4), 40, (8.0, 4.0, 2.0), True, dst_normals=nrm)
            ang, sh = rotation_angle_deg(T[:3, :3]), float(np.linalg.norm(T[:3, 3]))
            ok = ang < 5.0 and sh < 15.0
            if ok:
                clouds[k] = apply_T(T, clouds[k])
            res["icp"][k] = {**info, "rot_deg": ang, "shift_mm": sh, "applied": bool(ok)}
            say(f"[ICP] cặp {k} -> cặp {ks[0]}: chỉnh {ang:.1f}°, {sh:.1f} mm, rmse {info['rmse_mm']:.2f} mm"
                f"{'' if ok else ' (BỎ QUA)'}")
    merged, mcols = merge_clouds([clouds[k] for k in ks], [cols[k] for k in ks], 1.0, 16, 2.0)
    m = cfg["mesh"]
    args = (m["step_mm"], m["base_mm"], None, m["smooth_sigma"], m["close_px"], m["relief_floor_mm"])
    res["stl_1pair"], _ = cloud_to_stl(ref, out / "face_noboard_1pair.stl", *args)
    res["stl_merged"], _ = cloud_to_stl(merged, out / "face_noboard_merged.stl", *args)
    write_ply(out / "face_merged.ply", merged, mcols)
    d = bbox_dims(merged)
    res["merged_dims_mm"] = d
    res["depth_relief_mm"] = float(np.percentile(merged[:, 2], 98) - np.percentile(merged[:, 2], 2))
    say(f"[STL] {res['stl_merged']['n_triangles']} tam giác, kín={res['stl_merged']['watertight']}, "
        f"mặt {d['width_mm']:.0f} x {d['height_mm']:.0f} mm, độ nhô theo z {res['depth_relief_mm']:.0f} mm")
    timing["total"] = time.time() - t_all
    res["timing_s"] = timing
    save_json(out / "metrics.json", res)
    res["_merged"] = merged
    res["_clouds"] = clouds
    return res
