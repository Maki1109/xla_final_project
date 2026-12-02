"""Bước 0 - Hiệu chỉnh hệ 2 camera bằng bàn cờ (TV1).

Đầu vào : 15-20 cặp ảnh bàn cờ chụp đồng thời  <session>/calib/left_XX.png, right_XX.png
Xử lý   : cv2.calibrateCamera cho từng camera -> K, hệ số méo D
          cv2.stereoCalibrate -> [R, t] giữa 2 camera, E, F
          cv2.stereoRectify + initUndistortRectifyMap -> bảng ánh xạ nắn ảnh
Kiểm tra: sai số tái chiếu (reprojection error) < 1 pixel
Đầu ra  : <session>/calib_params.npz
"""
from __future__ import annotations

import glob
from pathlib import Path

import cv2
import numpy as np


def find_corners(img, pattern):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)


def calibrate_stereo(calib_dir, pattern=(9, 6), square_mm=25.0, out_path=None,
                     alpha=0.0, verbose=True) -> dict:
    calib_dir = Path(calib_dir)
    lefts = sorted(glob.glob(str(calib_dir / "left_*.png")) + glob.glob(str(calib_dir / "left_*.jpg")))
    rights = sorted(glob.glob(str(calib_dir / "right_*.png")) + glob.glob(str(calib_dir / "right_*.jpg")))
    if len(lefts) != len(rights) or not lefts:
        raise FileNotFoundError(f"Cần các cặp left_XX/right_XX trong {calib_dir}")

    pattern = tuple(pattern)
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm

    obj_pts, img_l, img_r, used = [], [], [], []
    size = None
    for lp, rp in zip(lefts, rights):
        L, R = cv2.imread(lp), cv2.imread(rp)
        if L.shape != R.shape or (size is not None and (L.shape[1], L.shape[0]) != size):
            raise ValueError(f"{Path(lp).name}/{Path(rp).name}: kích thước ảnh {L.shape[1]}x{L.shape[0]} và "
                             f"{R.shape[1]}x{R.shape[0]} không khớp các ảnh khác. Mọi ảnh hiệu chỉnh của 2 camera "
                             "phải cùng độ phân giải (ảnh điện thoại: dùng `python main.py import`).")
        size = (L.shape[1], L.shape[0])
        cl, cr = find_corners(L, pattern), find_corners(R, pattern)
        if cl is None or cr is None:
            if verbose:
                print(f"  bỏ qua {Path(lp).name}: không thấy đủ góc bàn cờ")
            continue
        obj_pts.append(objp)
        img_l.append(cl)
        img_r.append(cr)
        used.append(Path(lp).name)
    if len(obj_pts) < 5:
        raise RuntimeError("Quá ít cặp ảnh bàn cờ hợp lệ (cần >= 5, khuyến nghị 15-20)")

    rms_l, K1, D1, _, _ = cv2.calibrateCamera(obj_pts, img_l, size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(obj_pts, img_r, size, None, None)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_s, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_pts, img_l, img_r, K1, D1, K2, D2, size,
        criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC)

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
    m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
    m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)

    # sai số epipolar sau nắn chỉnh: chênh lệch hàng (y) của các góc tương ứng
    yl = cv2.undistortPoints(np.concatenate(img_l), K1, D1, R=R1, P=P1)[:, 0, 1]
    yr = cv2.undistortPoints(np.concatenate(img_r), K2, D2, R=R2, P=P2)[:, 0, 1]
    epi_err = float(np.abs(yl - yr).mean())

    res = dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F,
               R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
               map1x=m1x, map1y=m1y, map2x=m2x, map2y=m2y,
               image_size=np.array(size), rms_left=rms_l, rms_right=rms_r,
               rms_stereo=rms_s, epipolar_err_px=epi_err,
               baseline_mm=float(np.linalg.norm(T)), n_pairs=len(obj_pts))
    if verbose:
        print(f"  dùng {len(obj_pts)}/{len(lefts)} cặp ảnh")
        print(f"  RMS tái chiếu: trái {rms_l:.3f}px | phải {rms_r:.3f}px | stereo {rms_s:.3f}px")
        print(f"  baseline = {res['baseline_mm']:.2f} mm, f = {P1[0, 0]:.1f} px, "
              f"lệch hàng sau nắn = {epi_err:.3f} px")
        if rms_s >= 1.0:
            print("  CẢNH BÁO: sai số tái chiếu >= 1px - nên chụp lại bàn cờ trước khi khoá tham số!")
    if out_path is not None:
        np.savez_compressed(out_path, **res)
        yml = export_calib_yaml(res, Path(out_path).with_suffix(".yaml"))
        if verbose:
            print(f"  đã lưu {out_path} (+ bản đọc được {yml.name})")
    return res


CALIB_MATS = ("K1", "D1", "K2", "D2", "R", "T", "E", "F", "R1", "R2", "P1", "P2", "Q")
CALIB_SCALARS = ("rms_left", "rms_right", "rms_stereo", "epipolar_err_px", "baseline_mm", "n_pairs")


def export_calib_yaml(calib: dict, path) -> Path:
    """Xuất tham số hiệu chỉnh ra YAML chuẩn OpenCV (cv2.FileStorage), đọc được bằng mắt và bằng
    OpenCV ở mọi ngôn ngữ. Không ghi bảng ánh xạ map1x.. (rất lớn, tạo lại được từ K, D, R1, P1)."""
    path = Path(path)
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    w, h = (int(v) for v in calib["image_size"])
    fs.write("image_width", w)
    fs.write("image_height", h)
    for k in CALIB_SCALARS:
        if k in calib:
            v = np.asarray(calib[k]).item()
            fs.write(k, int(v) if k == "n_pairs" else float(v))
    for k in CALIB_MATS:
        fs.write(k, np.asarray(calib[k], np.float64))
    fs.release()
    return path


def load_calib_yaml(path) -> dict:
    """Đọc lại file YAML ở trên và dựng lại bảng ánh xạ nắn chỉnh -> dùng được như load_calib."""
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    c = {k: fs.getNode(k).mat() for k in CALIB_MATS}
    for k in CALIB_SCALARS:
        if not fs.getNode(k).empty():
            c[k] = fs.getNode(k).real()
    size = (int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real()))
    fs.release()
    c["image_size"] = np.array(size)
    c["map1x"], c["map1y"] = cv2.initUndistortRectifyMap(c["K1"], c["D1"], c["R1"], c["P1"], size, cv2.CV_32FC1)
    c["map2x"], c["map2y"] = cv2.initUndistortRectifyMap(c["K2"], c["D2"], c["R2"], c["P2"], size, cv2.CV_32FC1)
    return c


def load_calib(path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in d.files}


def rectified_intrinsics(calib: dict):
    """f (px), cx, cy, baseline b (mm) của cặp ảnh đã nắn chỉnh."""
    P1, Q = calib["P1"], calib["Q"]
    return float(P1[0, 0]), float(P1[0, 2]), float(P1[1, 2]), float(1.0 / abs(Q[3, 2]))
