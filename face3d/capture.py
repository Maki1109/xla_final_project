"""Bước 1 (và ảnh cho Bước 0) - Thu nhận ảnh đồng thời từ 2 camera (TV1).

Dùng grab() cho cả hai camera rồi mới retrieve() để hai khung hình gần đồng thời nhất.

Chế độ "calib": nhấn SPACE để lưu cặp ảnh bàn cờ (chỉ lưu khi cả 2 ảnh thấy bàn cờ),
                cần 15-20 cặp ở các góc nghiêng khác nhau. Nhấn q để thoát.
Chế độ "views": nhấn SPACE 3 lần theo thứ tự: chính diện (0°) -> quay trái (25-35°)
                -> quay phải (25-35°). Lưu thành L0/R0, L1/R1, L2/R2.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .calibration import find_corners

VIEW_PROMPTS = ["CHINH DIEN (0 do)", "QUAY TRAI (25-35 do)", "QUAY PHAI (25-35 do)"]


def open_cameras(left=0, right=1, width=1280, height=720):
    caps = []
    for idx in (left, right):
        cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)       # tắt tự lấy nét: K phải cố định sau hiệu chỉnh
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được camera {idx}")
        caps.append(cap)
    return caps


def grab_pair(caps):
    for c in caps:
        c.grab()
    frames = [c.retrieve()[1] for c in caps]
    if any(f is None for f in frames):
        raise RuntimeError("Đọc khung hình thất bại")
    return frames


def capture(out_dir, mode="views", left=0, right=1, width=1280, height=720, pattern=(9, 6), n_calib=20):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    caps = open_cameras(left, right, width, height)
    k = 0
    target = n_calib if mode == "calib" else 3
    # chế độ calib: đánh số tiếp sau các ảnh đã có, không ghi đè khi chụp bổ sung
    start = 0
    if mode == "calib":
        nums = [int(f.stem.split("_")[1]) for f in out.glob("left_*.png") if f.stem.split("_")[1].isdigit()]
        start = max(nums) + 1 if nums else 0
        if start:
            print(f"  đã có ảnh tới left_{start - 1:02d}, ảnh mới bắt đầu từ left_{start:02d}")
    try:
        while k < target:
            L, R = grab_pair(caps)
            show = np.hstack([L, R]).copy()
            msg = (f"Ban co {start + k} (moi {k}/{target}) - SPACE: chup, q: thoat" if mode == "calib"
                   else f"{VIEW_PROMPTS[k]} - SPACE: chup, q: thoat")
            cv2.putText(show, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("face3d capture", cv2.resize(show, None, fx=0.5, fy=0.5))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key != ord(" "):
                continue
            if mode == "calib":
                if find_corners(L, pattern) is None or find_corners(R, pattern) is None:
                    print("  không thấy đủ bàn cờ trên cả 2 ảnh - thử lại")
                    continue
                cv2.imwrite(str(out / f"left_{start + k:02d}.png"), L)
                cv2.imwrite(str(out / f"right_{start + k:02d}.png"), R)
            else:
                cv2.imwrite(str(out / f"L{k}.png"), L)
                cv2.imwrite(str(out / f"R{k}.png"), R)
            print(f"  đã lưu cặp {start + k if mode == 'calib' else k}")
            k += 1
    finally:
        for c in caps:
            c.release()
        cv2.destroyAllWindows()
    return k
