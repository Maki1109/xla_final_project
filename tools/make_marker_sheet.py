#!/usr/bin/env python
"""Tạo tờ marker ArUco bao quanh vùng đặt vật (để mỗi ảnh tự cho biết vị trí máy + thang mm).

    python tools/make_marker_sheet.py                       # A4 ngang, vùng trống 230 x 120 mm
    python tools/make_marker_sheet.py --paper 420 297       # A3 ngang

Ghi docs/marker_sheet_A4.png/.pdf (in 300 dpi, KHÔNG scale) và docs/marker_sheet_A4.json
(id -> 4 góc, mm, gốc tại tâm tờ giấy, x phải, y lên, z ra khỏi mặt giấy).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--paper", type=float, nargs=2, default=[297, 210], help="rộng cao (mm)")
ap.add_argument("--marker", type=float, default=22.0, help="cạnh marker (mm)")
ap.add_argument("--gap", type=float, default=6.0, help="khe trắng giữa marker (mm)")
ap.add_argument("--margin", type=float, default=8.0)
ap.add_argument("--rings", type=int, default=1, help="số hàng marker bao quanh")
ap.add_argument("--out", default="docs/marker_sheet_A4")
a = ap.parse_args()

Wp, Hp = a.paper
pitch = a.marker + a.gap
dpi = 300
px = lambda mm: int(round(mm / 25.4 * dpi))
img = np.full((px(Hp), px(Wp)), 255, np.uint8)
dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
nx = int((Wp - 2 * a.margin + a.gap) // pitch)
ny = int((Hp - 2 * a.margin + a.gap) // pitch)
x0 = (Wp - (nx * pitch - a.gap)) / 2
y0 = (Hp - (ny * pitch - a.gap)) / 2
layout, mid = {}, 0
for j in range(ny):
    for i in range(nx):
        if a.rings <= i < nx - a.rings and a.rings <= j < ny - a.rings:
            continue                      # vùng trống giữa tờ giấy cho vật
        mk = cv2.aruco.generateImageMarker(dic, mid, px(a.marker))
        xs, ys = x0 + i * pitch, y0 + j * pitch     # góc trên-trái (mm, gốc trên-trái tờ giấy, y xuống)
        img[px(ys):px(ys) + mk.shape[0], px(xs):px(xs) + mk.shape[1]] = mk
        cx, cy = Wp / 2, Hp / 2
        c = [(xs - cx, cy - ys), (xs + a.marker - cx, cy - ys),
             (xs + a.marker - cx, cy - ys - a.marker), (xs - cx, cy - ys - a.marker)]   # TL TR BR BL, y lên
        layout[mid] = [[round(x, 3), round(y, 3), 0.0] for x, y in c]
        mid += 1
inner = ((nx - 2 * a.rings) * pitch - a.gap, (ny - 2 * a.rings) * pitch - a.gap)
cv2.putText(img, f"{a.marker:.0f} mm marker | in 100% (khong fit-to-page) | vung trong {inner[0]:.0f}x{inner[1]:.0f} mm",
            (px(a.margin), px(Hp) - px(2)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1)
out = Path(a.out)
cv2.imwrite(str(out) + ".png", img)
Image.fromarray(img).save(str(out) + ".pdf", resolution=dpi)
json.dump({"paper_mm": [Wp, Hp], "marker_mm": a.marker, "dictionary": "DICT_4X4_250",
           "markers": layout, "inner_free_mm": inner}, open(str(out) + ".json", "w"), indent=1)
print(f"{len(layout)} marker, lưới {nx}x{ny}, vùng trống giữa {inner[0]:.0f} x {inner[1]:.0f} mm -> {out}.png/.pdf/.json")
