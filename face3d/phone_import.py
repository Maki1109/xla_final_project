"""Nhập ảnh chụp từ 2 điện thoại thay cho 2 webcam (Bước 0/1).

Ảnh điện thoại nằm trong 2 thư mục (vd. copy từ máy trái vào phone_L/, máy phải vào phone_R/).
Hàm này:
  - ghép cặp theo thứ tự tên file (IMG_0001, IMG_0002, ...) và in bảng ghép để kiểm tra,
  - xoay theo EXIF (cv2.imread tự làm), kiểm tra 2 máy cùng tỉ lệ khung hình,
  - thu nhỏ CẢ HAI về cùng một kích thước (cạnh dài <= max_side). Ảnh 12 MP làm SGBM rất chậm,
  - ảnh mặt (views) được đưa về ĐÚNG kích thước ảnh đã dùng để hiệu chỉnh,
  - đổi tên thành left_XX/right_XX (calib) hoặc L0..L2/R0..R2 (views).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .io_utils import load_json, save_json

EXTS = (".jpg", ".jpeg", ".png")


def _list_images(d):
    d = Path(d)
    files = sorted(f for f in d.iterdir() if f.is_file())
    heic = [f.name for f in files if f.suffix.lower() in (".heic", ".heif")]
    if heic:
        raise ValueError(f"OpenCV không đọc được HEIC ({heic[0]}...). Trên iPhone chọn "
                         "Cài đặt > Camera > Định dạng > 'Tương thích nhất' (JPEG), hoặc đổi sang JPG trước.")
    return [f for f in files if f.suffix.lower() in EXTS]


def _target_size(session, mode, w, h, max_side):
    """Kích thước đích (w, h). Ảnh mặt phải trùng kích thước ảnh hiệu chỉnh."""
    session = Path(session)
    if mode == "views":
        for name in ("calib_params.npz", "camera_params.npz"):
            calib = session / name
            if calib.exists():
                return tuple(int(v) for v in np.load(calib)["image_size"])
        info = session / "calib" / "import_info.json"
        if info.exists():
            return tuple(load_json(info)["size_wh"])
    info = session / "calib" / "import_info.json"
    if mode == "calib" and info.exists():                 # chụp bổ sung: giữ kích thước cũ
        return tuple(load_json(info)["size_wh"])
    s = min(1.0, max_side / max(w, h))
    return (round(w * s), round(h * s))


def import_phone_photos(session, left_dir, right_dir, mode="calib", max_side=1600, verbose=True):
    L_files, R_files = _list_images(left_dir), _list_images(right_dir)
    if not L_files or len(L_files) != len(R_files):
        raise ValueError(f"Số ảnh 2 máy khác nhau hoặc rỗng: trái {len(L_files)}, phải {len(R_files)}. "
                         "Mỗi lần bấm phải có đúng 1 ảnh ở mỗi máy; xoá ảnh thừa rồi chạy lại.")
    if mode == "views" and len(L_files) != 3:
        raise ValueError(f"Chế độ views cần đúng 3 cặp (chính diện, quay trái, quay phải), có {len(L_files)}")

    first = cv2.imread(str(L_files[0]))
    if first is None:
        raise ValueError(f"Không đọc được {L_files[0]}")
    h0, w0 = first.shape[:2]
    size = _target_size(session, mode, w0, h0, max_side)

    out = Path(session) / ("calib" if mode == "calib" else "views")
    out.mkdir(parents=True, exist_ok=True)
    start = 0
    if mode == "calib":
        nums = [int(f.stem.split("_")[1]) for f in out.glob("left_*.png") if f.stem.split("_")[1].isdigit()]
        start = max(nums) + 1 if nums else 0

    pairs = []
    for i, (lf, rf) in enumerate(zip(L_files, R_files)):
        imgs = []
        for f in (lf, rf):
            img = cv2.imread(str(f))                     # tự xoay theo EXIF
            if img is None:
                raise ValueError(f"Không đọc được {f}")
            h, w = img.shape[:2]
            if abs(w / h - size[0] / size[1]) > 0.01:
                raise ValueError(
                    f"{f.name}: {w}x{h} khác tỉ lệ khung hình đích {size[0]}x{size[1]}. Đặt 2 máy cùng tỉ lệ "
                    "(vd. 4:3), cùng hướng (cùng dọc hoặc cùng ngang), và giống lúc hiệu chỉnh.")
            interp = cv2.INTER_AREA if w > size[0] else cv2.INTER_CUBIC
            imgs.append(cv2.resize(img, size, interpolation=interp) if (w, h) != size else img)
        if mode == "calib":
            names = (f"left_{start + i:02d}.png", f"right_{start + i:02d}.png")
        else:
            names = (f"L{i}.png", f"R{i}.png")
        cv2.imwrite(str(out / names[0]), imgs[0])
        cv2.imwrite(str(out / names[1]), imgs[1])
        pairs.append({"left_src": lf.name, "right_src": rf.name, "saved": list(names)})
        if verbose:
            print(f"  {lf.name:>16s} + {rf.name:<16s} -> {names[0]}, {names[1]}")

    info_path = out / "import_info.json"
    old = load_json(info_path)["pairs"] if info_path.exists() and mode == "calib" else []
    save_json(info_path, {"size_wh": list(size), "source_size_wh": [w0, h0], "pairs": old + pairs})
    if verbose:
        print(f"  {len(pairs)} cặp, {w0}x{h0} -> {size[0]}x{size[1]}, lưu vào {out}")
        print("  KIỂM TRA bảng trên: mỗi dòng phải là 2 ảnh của CÙNG MỘT lần bấm.")
    return pairs, size


def import_single_photos(session, src_dir, mode="calib", max_side=1600, verbose=True):
    """Chế độ 1 điện thoại: calib -> calib/img_XX.png (đánh số tiếp), views -> views/V0..V2.png
    (thứ tự tên file: chính diện, góc 1, góc 2)."""
    files = _list_images(src_dir)
    if not files:
        raise ValueError(f"Không có ảnh JPG/PNG trong {src_dir}")
    if mode == "views" and not 2 <= len(files) <= 3:
        raise ValueError(f"Chế độ views cần 3 ảnh (chính diện, góc 1, góc 2), có {len(files)}")
    first = cv2.imread(str(files[0]))
    if first is None:
        raise ValueError(f"Không đọc được {files[0]}")
    h0, w0 = first.shape[:2]
    size = _target_size(session, mode, w0, h0, max_side)
    out = Path(session) / ("calib" if mode == "calib" else "views")
    out.mkdir(parents=True, exist_ok=True)
    start = 0
    if mode == "calib":
        nums = [int(f.stem.split("_")[1]) for f in out.glob("img_*.png") if f.stem.split("_")[1].isdigit()]
        start = max(nums) + 1 if nums else 0
    saved = []
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        if img is None:
            raise ValueError(f"Không đọc được {f}")
        h, w = img.shape[:2]
        if abs(w / h - size[0] / size[1]) > 0.01:
            raise ValueError(f"{f.name}: {w}x{h} khác tỉ lệ / hướng máy so với {size[0]}x{size[1]} "
                             "(giữ nguyên hướng máy - cùng dọc hoặc cùng ngang - và độ phân giải)")
        if (w, h) != size:
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if w > size[0] else cv2.INTER_CUBIC)
        name = f"img_{start + i:02d}.png" if mode == "calib" else f"V{i}.png"
        cv2.imwrite(str(out / name), img)
        saved.append({"src": f.name, "saved": name})
        if verbose:
            print(f"  {f.name:>16s} -> {name}")
    info_path = out / "import_info.json"
    old = load_json(info_path)["pairs"] if info_path.exists() and mode == "calib" else []
    save_json(info_path, {"size_wh": list(size), "source_size_wh": [w0, h0], "pairs": old + saved})
    if verbose:
        print(f"  {len(saved)} ảnh, {w0}x{h0} -> {size[0]}x{size[1]}, lưu vào {out}")
    return saved, size
