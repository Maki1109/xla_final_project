#!/usr/bin/env python
"""Dựng STL cho vật dạng tấm có hốc (tấm nhựa vàng) bằng ánh xạ độ cao từ MỘT ảnh.

Ví dụ:
    python tools/run_plate.py --image data/raw_360/<ảnh>.jpg --calib data/mot_may/camera_params.npz \
        --quad 165,1058 1655,1007 1735,1305 135,1378 --length-mm 200 --thickness-mm 20 --band-mm 6.6 \
        --out outputs/plate_360

--quad: bốn góc mặt trên theo thứ tự trái-trên, phải-trên, phải-dưới, trái-dưới (pixel, ảnh gốc).
Kích thước thật của tấm chưa đo nên --length-mm và --thickness-mm là giả định; mọi số mm tỉ lệ theo chúng.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from face3d.plate_heightmap import build_plate, plane_geometry, pocket_mask, rectify_top  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--calib", required=True, help="camera_params.npz (K, image_size) của lần hiệu chỉnh bàn cờ")
    ap.add_argument("--quad", nargs=4, required=True, metavar="X,Y")
    ap.add_argument("--length-mm", type=float, default=200.0)
    ap.add_argument("--thickness-mm", type=float, default=20.0)
    ap.add_argument("--band-mm", type=float, default=6.6, help="bề rộng dải thành hốc nhìn thấy trên mặt phẳng nắn chỉnh")
    ap.add_argument("--px-per-mm", type=float, default=5.0)
    ap.add_argument("--out", default="outputs/plate_360")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"Không đọc được ảnh {a.image}")
    cp = np.load(a.calib)
    K = cp["K"].astype(np.float64).copy()
    cw, ch = (int(v) for v in cp["image_size"])
    K[0] *= img.shape[1] / cw          # tỉ lệ hóa K theo cỡ ảnh đang dùng
    K[1] *= img.shape[0] / ch
    quad = [tuple(float(v) for v in q.split(",")) for q in a.quad]

    aspect, theta = plane_geometry(K, quad)
    rect = rectify_top(img, quad, a.length_mm, aspect, a.px_per_mm)
    mask, t = pocket_mask(rect)
    depth = a.band_mm / np.tan(np.radians(theta))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "top_rectified.png"), rect)
    cv2.imwrite(str(out / "pocket_mask.png"), mask * 255)
    rep = build_plate(mask, a.px_per_mm, a.thickness_mm, depth, str(out / "plate_heightmap.stl"))
    print(f"tỉ lệ dài/rộng {aspect:.2f} | góc lệch pháp tuyến {theta:.1f}° | Otsu S={t:.0f} | "
          f"diện tích hốc {mask.sum() / a.px_per_mm ** 2:.0f} mm² | độ sâu {depth:.1f} mm")
    print(f"STL: {rep['n_triangles']:,} tam giác, kín={rep['watertight']}, thể tích {rep['signed_volume_mm3']:.0f} mm³")


if __name__ == "__main__":
    main()
