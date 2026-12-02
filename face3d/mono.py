"""Chế độ 1 camera (1 điện thoại): mặt đứng yên, MÁY di chuyển tới 3 vị trí.

Ý tưởng: 2 ảnh chụp từ 2 vị trí khác nhau của cùng 1 camera = 1 cặp stereo, miễn là biết
chính xác máy đã dịch chuyển bao nhiêu (mm) và xoay bao nhiêu giữa 2 lần chụp.

  Bước 0  Nội tham  : calibrateCamera trên 15-20 ảnh bàn cờ 9x6           -> camera_params.npz (K, D)
  Bước 1  Ngoại tham: một bàn cờ NHỎ (7x5 góc, ô 20 mm) đặt cố định trước ngực, có mặt trong cả
                      3 ảnh. solvePnP -> tư thế máy (R, t) theo mm ở mỗi lần chụp.
  Bước 2  Cặp (chính diện, nghiêng k): (R, t) tương đối -> stereoRectify -> ảnh đã nắn chỉnh.
          Nắn chỉnh KHÔNG dùng CALIB_ZERO_DISPARITY để mặt nằm giữa cả 2 ảnh (góc chụm lớn);
          độ lệch tâm doffs được tính vào Z = f*b/(d - doffs) (xem stereo.rect_doffs).
  Bước 3-4  Tách da + SGBM + đám mây điểm: dùng lại pipeline.process_view.
  Bước 5  Ghép: mọi đám mây đã chung hệ toạ độ nhờ bàn cờ (không cần SIFT trên da),
          ICP tinh chỉnh nhẹ để bù việc đầu hơi nhúc nhích giữa các lần chụp.
  Bước 6  STL như pipeline chính.
"""
from __future__ import annotations

import glob
import time
from pathlib import Path

import cv2
import numpy as np

from .calibration import find_corners
from .geometry import apply_T, chamfer, estimate_normals, make_T, rotation_angle_deg
from .io_utils import load_json, read_ply, save_json, save_yaml, write_ply
from .meshing import cloud_to_stl
from .metrics import size_error
from .pipeline import _save_view, process_view
from .registration import icp, merge_clouds

PAIR_NAMES = {1: "chinh_dien+goc_1", 2: "chinh_dien+goc_2"}


# ----------------------------------------------------------------------------
# Bước 0: nội tham 1 camera
# ----------------------------------------------------------------------------
DIST_FLAGS = {
    "full": 0,
    "k1k2": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
    "k1": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2,
    "none": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K1,
}


def coverage_grid(corner_list, size, rows=4, cols=3):
    pts = np.concatenate([c[:, 0] for c in corner_list])
    g, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=[rows, cols], range=[[0, size[1]], [0, size[0]]])
    return g.astype(int)


def calibrate_single(calib_dir, pattern=(9, 6), square_mm=25.0, out_path=None, verbose=True,
                     dist_model="full") -> dict:
    """dist_model: full | k1k2 | k1 | none. Ảnh điện thoại đã được khử méo bằng phần mềm, và nếu
    ảnh bàn cờ không phủ tới rìa khung hình thì mô hình 'full' dễ khớp quá mức (k2, k3 vô lý)
    -> dùng 'k1'."""
    calib_dir = Path(calib_dir)
    files = sorted(glob.glob(str(calib_dir / "img_*.png")) + glob.glob(str(calib_dir / "img_*.jpg")))
    if not files:
        raise FileNotFoundError(f"Cần ảnh bàn cờ img_XX.png trong {calib_dir} "
                                "(dùng `python main.py import --single ... --mode calib`)")
    pattern = tuple(pattern)
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    obj, img_pts, used, size = [], [], [], None
    for f in files:
        im = cv2.imread(f)
        if size is not None and (im.shape[1], im.shape[0]) != size:
            raise ValueError(f"{Path(f).name}: {im.shape[1]}x{im.shape[0]} khác kích thước các ảnh khác {size}")
        size = (im.shape[1], im.shape[0])
        c = find_corners(im, pattern)
        if c is None:
            if verbose:
                print(f"  bỏ qua {Path(f).name}: không thấy đủ góc bàn cờ")
            continue
        obj.append(objp)
        img_pts.append(c)
        used.append(Path(f).name)
    if len(obj) < 5:
        raise RuntimeError("Quá ít ảnh bàn cờ hợp lệ (cần >= 5, khuyến nghị 15-20)")
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(obj, img_pts, size, None, None, flags=DIST_FLAGS[dist_model])
    cov = coverage_grid(img_pts, size)
    per = []
    for o, ip, rv, tv in zip(obj, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, rv, tv, K, D)
        per.append(float(np.sqrt(np.mean(np.sum((proj - ip) ** 2, axis=2)))))
    res = {"K": K, "D": D, "image_size": np.array(size), "rms": float(rms), "n_images": len(obj),
           "per_image_err": dict(zip(used, per)), "coverage_grid": cov, "dist_model": dist_model,
           "rvecs": rvecs, "tvecs": tvecs, "image_points": img_pts, "object_points": obj,
           "n_files": len(files), "pattern": pattern, "square_mm": square_mm, "skipped":
           [Path(f).name for f in files if Path(f).name not in used]}
    if verbose:
        print(f"  dùng {len(obj)}/{len(files)} ảnh | RMS tái chiếu {rms:.3f} px | "
              f"fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f}")
        worst = sorted(res["per_image_err"].items(), key=lambda kv: -kv[1])[:3]
        print("  ảnh sai số lớn nhất: " + ", ".join(f"{n} {e:.2f}px" for n, e in worst))
        print(f"  mô hình méo '{dist_model}': D = {np.round(D.ravel(), 4).tolist()}")
        print("  số góc ô cờ trong từng vùng ảnh (4 hàng x 3 cột):")
        for row in cov:
            print("     " + " ".join(f"{v:5d}" for v in row))
        if rms >= 1.0:
            print("  CẢNH BÁO: RMS >= 1px - xoá các ảnh sai số lớn / mờ rồi hiệu chỉnh lại!")
        if (cov == 0).any():
            print(f"  CẢNH BÁO: {(cov == 0).sum()}/{cov.size} vùng ảnh không có góc ô cờ nào -> hệ số méo ở rìa "
                  "không tin được. Chụp thêm ảnh có bàn cờ ở các góc/mép khung hình"
                  + (" hoặc dùng dist_model: k1." if dist_model in ("full", "k1k2") else "."))
        if np.abs(D.ravel()[1:2]).max(initial=0) > 1.0 or (D.size > 4 and abs(D.ravel()[4]) > 1.0):
            print("  CẢNH BÁO: hệ số méo k2/k3 bất thường (>1) - dấu hiệu khớp quá mức.")
    if out_path is not None:
        out_path = Path(out_path)
        np.savez_compressed(out_path, K=K, D=D, image_size=np.array(size), rms=rms, n_images=len(obj),
                            coverage_grid=cov)
        fs = cv2.FileStorage(str(out_path.with_suffix(".yaml")), cv2.FILE_STORAGE_WRITE)
        fs.write("image_width", int(size[0]))
        fs.write("image_height", int(size[1]))
        fs.write("rms", float(rms))
        fs.write("K", K)
        fs.write("D", D)
        fs.release()
        rp = write_calib_report(res, out_path.parent / "calib_report.md", out_path.parent.name)
        if verbose:
            print(f"  đã lưu {out_path} (+ {out_path.with_suffix('.yaml').name}, báo cáo {rp.name})")
    return res


def compare_dist_models(obj, img_pts, size, models=("full", "k1k2", "k1", "none")):
    """RMS + sai số kiểm tra chéo bỏ-1-ảnh cho từng mô hình méo."""
    rows = []
    for m in models:
        fl = DIST_FLAGS[m]
        rms, K, D, _, _ = cv2.calibrateCamera(obj, img_pts, size, None, None, flags=fl)
        loo = []
        for i in range(len(obj)):
            idx = [j for j in range(len(obj)) if j != i]
            _, Ki, Di, _, _ = cv2.calibrateCamera([obj[j] for j in idx], [img_pts[j] for j in idx], size,
                                                  None, None, flags=fl)
            _, rv, tv = cv2.solvePnP(obj[i], img_pts[i], Ki, Di)
            pr, _ = cv2.projectPoints(obj[i], rv, tv, Ki, Di)
            loo.append(float(np.sqrt(np.mean(np.sum((pr - img_pts[i]) ** 2, axis=2)))))
        rows.append({"model": m, "rms": float(rms), "loo": float(np.mean(loo)), "K": K, "D": D.ravel()})
    return rows


def write_calib_report(res, path, session_name="", compare=True):
    """Tổng hợp kết quả hiệu chỉnh 1 camera vào 1 file Markdown."""
    import datetime
    K, D, size = res["K"], res["D"].ravel(), tuple(int(v) for v in res["image_size"])
    cov = res["coverage_grid"]
    tilts, dists = [], []
    for rv, tv in zip(res["rvecs"], res["tvecs"]):
        R = cv2.Rodrigues(rv)[0]
        tilts.append(float(np.degrees(np.arccos(min(1.0, abs(R[2, 2]))))))
        dists.append(float(tv[2, 0]))
    fov_h = 2 * np.degrees(np.arctan(size[0] / 2 / K[0, 0]))
    fov_v = 2 * np.degrees(np.arctan(size[1] / 2 / K[1, 1]))
    empty = int((cov == 0).sum())
    k_bad = len(D) > 1 and (abs(D[1]) > 1.0 or (len(D) > 4 and abs(D[4]) > 1.0))
    checks = [
        ("RMS tái chiếu < 1 px", res["rms"] < 1.0, f"{res['rms']:.3f} px"),
        ("Số ảnh dùng được >= 15", res["n_images"] >= 15, f"{res['n_images']}/{res['n_files']}"),
        ("Độ phủ: mọi vùng 4x3 có góc ô cờ", empty == 0, f"{cov.size - empty}/{cov.size} vùng có dữ liệu"),
        ("Có ảnh nghiêng >= 30°", max(tilts) >= 30, f"lớn nhất {max(tilts):.0f}°, trung vị {np.median(tilts):.0f}°"),
        ("fx ≈ fy (lệch < 2%)", abs(K[0, 0] / K[1, 1] - 1) < 0.02, f"{100 * abs(K[0, 0] / K[1, 1] - 1):.2f}%"),
        ("Tâm ảnh gần giữa (lệch < 5%)", abs(K[0, 2] - size[0] / 2) < 0.05 * size[0]
         and abs(K[1, 2] - size[1] / 2) < 0.05 * size[1],
         f"({K[0, 2]:.0f}, {K[1, 2]:.0f}) so với ({size[0] / 2:.0f}, {size[1] / 2:.0f})"),
        ("Hệ số méo hợp lý (k2, k3 trong khoảng ±1)", not k_bad, ", ".join(f"{v:.4f}" for v in D)),
    ]
    L = [f"# Báo cáo hiệu chỉnh camera{' - ' + session_name if session_name else ''}", "",
         f"Tạo lúc {datetime.datetime.now():%Y-%m-%d %H:%M}. Bàn cờ {res['pattern'][0]}x{res['pattern'][1]} góc trong, "
         f"ô {res['square_mm']} mm. Ảnh {size[0]}x{size[1]} px. Mô hình méo: `{res['dist_model']}`.", "",
         "## Tóm tắt", "", "| Kiểm tra | Kết quả | Giá trị |", "|---|---|---|"]
    L += [f"| {n} | {'Đạt' if ok else '**Chưa đạt**'} | {v} |" for n, ok, v in checks]
    L += ["", "## Tham số nội tại", "",
          "| Tham số | Giá trị |", "|---|---|",
          f"| fx, fy (px) | {K[0, 0]:.2f}, {K[1, 1]:.2f} |",
          f"| cx, cy (px) | {K[0, 2]:.2f}, {K[1, 2]:.2f} |",
          f"| Góc nhìn ngang x dọc | {fov_h:.1f}° x {fov_v:.1f}° |",
          f"| Hệ số méo (k1, k2, p1, p2, k3) | {', '.join(f'{v:.5f}' for v in D)} |",
          f"| RMS tái chiếu | {res['rms']:.3f} px |", "",
          "Ma trận K:", "", "```",
          *["  ".join(f"{v:10.3f}" for v in row) for row in K], "```", "",
          "## Độ phủ khung hình", "",
          "Số góc ô cờ rơi vào từng vùng ảnh (chia 4 hàng x 3 cột). Ô = 0 là vùng chưa có dữ liệu,"
          " ở đó hệ số méo không được kiểm chứng.", "",
          "| | Trái | Giữa | Phải |", "|---|---|---|---|"]
    L += [f"| Hàng {i + 1} | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(cov)]
    L += ["", f"Độ nghiêng bàn cờ so với máy: {min(tilts):.0f}°–{max(tilts):.0f}° (trung vị {np.median(tilts):.0f}°). "
          f"Khoảng cách: {min(dists):.0f}–{max(dists):.0f} mm.", ""]
    if compare and len(res["object_points"]) >= 6:
        rows = compare_dist_models(res["object_points"], res["image_points"], size)
        L += ["## So sánh mô hình méo", "",
              "Kiểm tra chéo: bỏ ra 1 ảnh, hiệu chỉnh trên các ảnh còn lại, đo sai số trên ảnh bỏ ra. "
              "Lưu ý: chỉ kiểm chứng được ở vùng ảnh có dữ liệu.", "",
              "| Mô hình | RMS (px) | Kiểm tra chéo (px) | fx | fy | k1 | k2 | k3 |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            d = list(r["D"]) + [0] * 5
            mark = " (đang dùng)" if r["model"] == res["dist_model"] else ""
            L.append(f"| `{r['model']}`{mark} | {r['rms']:.3f} | {r['loo']:.3f} | {r['K'][0, 0]:.0f} | "
                     f"{r['K'][1, 1]:.0f} | {d[0]:.3f} | {d[1]:.3f} | {d[4]:.3f} |")
        L.append("")
    L += ["## Sai số từng ảnh", "", "| Ảnh | Sai số (px) | Nghiêng (°) | Khoảng cách (mm) |", "|---|---|---|---|"]
    names = list(res["per_image_err"])
    for n, t, dd in sorted(zip(names, tilts, dists), key=lambda x: -res["per_image_err"][x[0]]):
        L.append(f"| {n} | {res['per_image_err'][n]:.3f} | {t:.0f} | {dd:.0f} |")
    if res["skipped"]:
        L += ["", "Ảnh bị bỏ (không dò được đủ góc): " + ", ".join(res["skipped"])]
    advice = []
    if empty:
        advice.append("Chụp thêm 10–15 ảnh có bàn cờ ở **4 góc và các mép** khung hình, rồi chạy lại `calibrate --single`.")
    if max(tilts) < 30:
        advice.append("Thêm ảnh nhìn chéo bàn cờ 30–45° (từ trái, phải, trên, dưới).")
    if k_bad:
        advice.append("Hệ số méo bất thường: đặt `calibration.dist_model: k1` trong session.yaml.")
    if res["rms"] >= 1.0:
        advice.append("RMS >= 1 px: xoá các ảnh sai số lớn nhất ở bảng trên rồi hiệu chỉnh lại.")
    advice.append("Đo lại cạnh ô cờ trên tờ đã in; nếu khác "
                  f"{res['square_mm']} mm thì sửa `calibration.square_mm` (ảnh hưởng thang mm).")
    L += ["", "## Việc cần làm", ""] + [f"{i + 1}. {a}" for i, a in enumerate(advice)]
    L += ["", "## File liên quan", "", "- `camera_params.npz`: tham số cho pipeline (`run --mono`)",
          "- `camera_params.yaml`: cùng tham số, định dạng cv2.FileStorage", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")
    return Path(path)


def load_intrinsics(path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in d.files}


# ----------------------------------------------------------------------------
# Bước 1: tư thế máy từ bàn cờ cảnh
# ----------------------------------------------------------------------------
def board_pose(img, K, D, pattern=(7, 5), square_mm=20.0):
    """Trả về (T: hệ bàn cờ -> hệ camera 4x4, sai số tái chiếu px) hoặc (None, None)."""
    c = find_corners(img, tuple(pattern))
    if c is None:
        return None, None
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    ok, rv, tv = cv2.solvePnP(objp, c, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    rv, tv = cv2.solvePnPRefineLM(objp, c, K, D, rv, tv)
    proj, _ = cv2.projectPoints(objp, rv, tv, K, D)
    err = float(np.sqrt(np.mean(np.sum((proj - c) ** 2, axis=2))))
    return make_T(cv2.Rodrigues(rv)[0], tv.ravel()), err


# ----------------------------------------------------------------------------
# Bước 2: dựng "calib" stereo cho 1 cặp vị trí máy
# ----------------------------------------------------------------------------
def pair_calib(K, D, size, T_a, T_b, alpha=0.0):
    """T_a, T_b: bàn cờ -> camera ở 2 lần chụp. Trả về dict dùng được như calib_params của hệ 2 camera,
    kèm 'left' ('a'|'b') và T_left (bàn cờ -> camera bên trái)."""
    T_ab = T_b @ np.linalg.inv(T_a)                        # X_b = T_ab X_a
    C_b_in_a = -T_ab[:3, :3].T @ T_ab[:3, 3]
    if C_b_in_a[0] >= 0:                                   # máy b nằm bên phải máy a
        left, T_lr, T_left = "a", T_ab, T_a
    else:
        left, T_lr, T_left = "b", np.linalg.inv(T_ab), T_b
    R, t = T_lr[:3, :3], T_lr[:3, 3].reshape(3, 1)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K, D, K, D, size, R, t, flags=0, alpha=alpha)
    m1x, m1y = cv2.initUndistortRectifyMap(K, D, R1, P1, size, cv2.CV_32FC1)
    m2x, m2y = cv2.initUndistortRectifyMap(K, D, R2, P2, size, cv2.CV_32FC1)
    return {"R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q, "map1x": m1x, "map1y": m1y,
            "map2x": m2x, "map2y": m2y, "image_size": np.array(size), "left": left, "T_left": T_left,
            "baseline_mm": float(np.linalg.norm(t)),
            "convergence_deg": rotation_angle_deg(R)}


def load_mono_views(session):
    out = {}
    for k in (0, 1, 2):
        for ext in ("png", "jpg", "jpeg"):
            p = Path(session) / "views" / f"V{k}.{ext}"
            if p.exists():
                out[k] = cv2.imread(str(p))
                break
    return out


# ----------------------------------------------------------------------------
def run_mono(session, out_dir, cfg, save=True, verbose=True, evaluate=True):
    session, out = Path(session), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)
    t_all, timing = time.time(), {}
    mc = cfg.get("mono", {})
    pattern, square = tuple(mc.get("scene_pattern", [7, 5])), float(mc.get("scene_square_mm", 20.0))

    ip = session / "camera_params.npz"
    if not ip.exists():
        c = cfg["calibration"]
        say("[Bước 0] chưa có camera_params.npz -> hiệu chỉnh nội tham")
        calibrate_single(session / "calib", c["pattern"], c["square_mm"], ip, verbose,
                         dist_model=c.get("dist_model", "full"))
    intr = load_intrinsics(ip)
    K, D, size = intr["K"], intr["D"], tuple(int(v) for v in intr["image_size"])

    imgs = load_mono_views(session)
    if 0 not in imgs or len(imgs) < 2:
        raise FileNotFoundError(f"Cần {session}/views/V0.png (chính diện) và ít nhất V1.png")
    poses, res = {}, {"session": str(session), "mode": "mono", "config": cfg,
                      "intrinsics": {"rms_px": float(intr["rms"]), "image_size": list(size)}, "pose": {}}
    for k, img in imgs.items():
        if (img.shape[1], img.shape[0]) != size:
            raise ValueError(f"V{k}: {img.shape[1]}x{img.shape[0]} khác kích thước lúc hiệu chỉnh {size}")
        T, err = board_pose(img, K, D, pattern, square)
        if T is None:
            raise RuntimeError(f"V{k}: không thấy đủ bàn cờ {pattern[0]}x{pattern[1]} góc trong ảnh - bàn cờ "
                               "phải nằm trọn trong khung, không bị che, không loá.")
        poses[k] = T
        res["pose"][k] = {"board_reproj_px": err, "board_distance_mm": float(np.linalg.norm(T[:3, 3]))}
        say(f"[Bước 1] V{k}: tư thế máy từ bàn cờ, sai số {err:.2f} px, cách bàn cờ "
            f"{np.linalg.norm(T[:3, 3]):.0f} mm")

    # ---- Bước 2-4: mỗi cặp (chính diện, k)
    V, clouds, cols, pair_info = {}, {}, {}, {}
    for k in sorted(k for k in imgs if k != 0):
        pc = pair_calib(K, D, size, poses[0], poses[k], mc.get("alpha", 0.0))
        L, R = (imgs[0], imgs[k]) if pc["left"] == "a" else (imgs[k], imgs[0])
        v = process_view(L, R, pc, cfg, timing)
        T_front = poses[0] @ np.linalg.inv(pc["T_left"])          # camera trái của cặp -> camera chính diện
        clouds[k] = apply_T(T_front, v["points"])
        cols[k] = v["colors"]
        V[k] = v
        moved = poses[0] @ np.linalg.inv(poses[k])
        yaw = float(np.degrees(np.arctan2(moved[0, 2], moved[2, 2])))
        pair_info[k] = {"baseline_mm": pc["baseline_mm"], "convergence_deg": pc["convergence_deg"],
                        "camera_yaw_deg": yaw, "valid_ratio": v["valid_ratio"], "n_points": len(v["points"]),
                        "disp_range": v["disp_range"]}
        say(f"[Bước 2-4] cặp V0+V{k}: máy lệch {yaw:+.1f}°, baseline {pc['baseline_mm']:.0f} mm | "
            f"{len(v['points'])} điểm, hợp lệ {100 * v['valid_ratio']:.1f}% mặt nạ, disparity {v['disp_range']}")
        if pc["baseline_mm"] < 40:
            say("    CẢNH BÁO: baseline < 40 mm - di chuyển máy xa hơn (đi vòng 15-25°) để độ sâu chính xác hơn")
        if save:
            _save_view(out, k, v)
    res["pairs"] = pair_info

    # ---- Bước 5: ghép (chung hệ nhờ bàn cờ) + ICP tinh chỉnh
    order = sorted(clouds)
    t = time.time()
    ref_k = order[0]
    res["icp"] = {}
    if len(order) > 1 and mc.get("icp_refine", True):
        dst = clouds[ref_k]
        nrm = estimate_normals(dst, viewpoint=(0, 0, 0))
        for k in order[1:]:
            T, info = icp(clouds[k], dst, np.eye(4), 40, (6.0, 3.0, 2.0), True, dst_normals=nrm)
            ang, sh = rotation_angle_deg(T[:3, :3]), float(np.linalg.norm(T[:3, 3]))
            ok = ang < mc.get("icp_max_deg", 3.0) and sh < mc.get("icp_max_mm", 8.0)
            if ok:
                clouds[k] = apply_T(T, clouds[k])
            res["icp"][k] = {**info, "rot_deg": ang, "shift_mm": sh, "applied": bool(ok)}
            say(f"[Bước 5] ICP V0+V{k} -> V0+V{ref_k}: chỉnh {ang:.2f}°, {sh:.1f} mm, rmse "
                f"{info['rmse_mm']:.2f} mm{'' if ok else ' (BỎ QUA: lệch quá lớn, giữ tư thế từ bàn cờ)'}")
    merged, mcols = merge_clouds([clouds[k] for k in order], [cols[k] for k in order],
                                 cfg["registration"].get("merge_voxel", 1.0),
                                 cfg["registration"].get("outlier_k", 16),
                                 cfg["registration"].get("outlier_std", 2.0))
    timing["registration"] = time.time() - t
    say(f"[Bước 5] face_merged: {len(merged)} điểm")
    if save:
        for k in order:
            write_ply(out / f"pcd_pair{k}.ply", clouds[k], cols[k])
        write_ply(out / "face_merged.ply", merged, mcols)

    # ---- Bước 6
    m = cfg["mesh"]
    t = time.time()
    args = (m["step_mm"], m["base_mm"], m.get("target_height_mm"), m["smooth_sigma"],
            m["close_px"], m["relief_floor_mm"])
    res["stl_1pair"], _ = cloud_to_stl(clouds[ref_k], out / "face_mono_1pair.stl", *args)
    if len(order) > 1:
        res["stl_3views"], _ = cloud_to_stl(merged, out / "face_mono_3views.stl", *args)
    timing["mesh"] = time.time() - t
    say(f"[Bước 6] STL 1 cặp: {res['stl_1pair']['n_triangles']} tam giác, kín={res['stl_1pair']['watertight']}"
        + (f" | STL 3 ảnh: {res['stl_3views']['n_triangles']} tam giác, kín={res['stl_3views']['watertight']}"
           if "stl_3views" in res else ""))

    # ---- Đánh giá
    ref = cfg.get("reference_dims_mm") or {}
    gtj = session / "gt" / "gt.json"
    gt = load_json(gtj) if evaluate and gtj.exists() else None
    if gt is not None and not ref:
        ref = gt.get("reference_dims_mm", {})
    if ref:
        res["size_error_1pair"] = size_error(clouds[ref_k], ref)
        res["size_error_merged"] = size_error(merged, ref)
    if gt is not None:
        gpts, _ = read_ply(session / "gt" / "gt_points.ply")
        res["gt_1pair"] = chamfer(clouds[ref_k], gpts)
        res["gt_merged"] = chamfer(merged, gpts)
        res["gt_pose"] = {}
        for k in imgs:
            if k == 0:
                continue
            Te = poses[0] @ np.linalg.inv(poses[k])
            Tg = np.array(gt["T_view_to_front"][str(k)])
            c = clouds[ref_k].mean(0)
            res["gt_pose"][k] = {"rot_err_deg": rotation_angle_deg(Te[:3, :3] @ Tg[:3, :3].T),
                                 "trans_err_mm": float(np.linalg.norm(apply_T(Te, c[None]) - apply_T(Tg, c[None])))}
        say(f"[Đánh giá] Chamfer 1 cặp {res['gt_1pair']['chamfer_mm']:.2f} mm | gộp "
            f"{res['gt_merged']['chamfer_mm']:.2f} mm; độ phủ(<2mm) "
            f"{100 * res['gt_1pair']['completeness_ratio_2mm']:.1f}% -> "
            f"{100 * res['gt_merged']['completeness_ratio_2mm']:.1f}% | sai số tư thế máy "
            + ", ".join(f"V{k}: {e['rot_err_deg']:.2f}°/{e['trans_err_mm']:.1f} mm" for k, e in res["gt_pose"].items()))
    timing["total"] = time.time() - t_all
    res["timing_s"] = timing
    if save:
        save_json(out / "metrics.json", res)
        save_yaml(out / "config_used.yaml", cfg, "Cấu hình đã dùng (chế độ 1 camera).")
    res["_views"], res["_merged"] = V, merged
    return res
