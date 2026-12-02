#!/usr/bin/env python
"""Xem file STL (hoặc PLY) trong trình duyệt, xoay / phóng to bằng chuột.

Ví dụ:
    python view_stl.py outputs/mot_may/face_heightmap_anh24.stl
    python view_stl.py outputs/mot_may_noboard_frontal/face_noboard_merged.stl --max-tri 100000
    python view_stl.py face_merged.ply                  # đám mây điểm .ply
    python view_stl.py a.stl --out a.html --no-open     # chỉ ghi HTML, không mở trình duyệt

Chuột trái: xoay | cuộn: phóng to | chuột phải kéo: dịch.
Mô hình được hiển thị với tỉ lệ 1:1:1 (mm), nên méo hình nghĩa là mô hình thật sự méo.
"""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face3d.io_utils import read_ply, read_stl  # noqa: E402


def indexed_mesh(tris: np.ndarray, decimals: int = 4):
    """(n,3,3) tam giác rời -> (đỉnh duy nhất, chỉ số mặt)."""
    flat = np.round(tris.reshape(-1, 3), decimals)
    verts, inv = np.unique(flat, axis=0, return_inverse=True)
    return verts, inv.reshape(-1, 3)


def decimate(verts: np.ndarray, faces: np.ndarray, max_tri: int):
    """Giảm số tam giác bằng gộp đỉnh theo ô lưới (vertex clustering) cho tới khi <= max_tri."""
    if len(faces) <= max_tri:
        return verts, faces
    extent = float(np.ptp(verts, axis=0).max())
    cell = extent / 400.0
    for _ in range(12):
        key = np.floor(verts / cell).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        centers = np.zeros((len(first), 3))
        np.add.at(centers, inv, verts)
        centers /= np.bincount(inv, minlength=len(first))[:, None]
        f = inv[faces]
        ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        f = f[ok]
        if len(f) <= max_tri:
            return centers, f
        cell *= 1.25
    return centers, f


def mesh_figure(path: Path, max_tri: int):
    tris = read_stl(path)
    n0 = len(tris)
    verts, faces = indexed_mesh(tris)
    verts, faces = decimate(verts, faces, max_tri)
    lo, hi = verts.min(0), verts.max(0)
    # tô màu theo độ cao z (độ nhô của phù điêu), vì STL không chứa màu
    z = verts[:, 2]
    fig = go.Figure(go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        intensity=z, colorscale="Viridis", showscale=True, colorbar=dict(title="z (mm)"),
        flatshading=False, lighting=dict(ambient=0.45, diffuse=0.8, specular=0.25, roughness=0.6),
        lightposition=dict(x=0, y=-2000, z=3000)))
    info = (f"{path.name}: {n0:,} tam giác"
            + (f" (hiển thị {len(faces):,})" if len(faces) != n0 else "")
            + f" | {hi[0] - lo[0]:.1f} x {hi[1] - lo[1]:.1f} x {hi[2] - lo[2]:.1f} mm (rộng x cao x dày)")
    return fig, info, lo, hi


def cloud_figure(path: Path, max_pts: int):
    P, C = read_ply(path)
    n0 = len(P)
    if n0 > max_pts:
        sel = np.random.default_rng(0).choice(n0, max_pts, replace=False)
        P, C = P[sel], (C[sel] if C is not None else None)
    color = [f"rgb({r},{g},{b})" for r, g, b in C] if C is not None else P[:, 2]
    fig = go.Figure(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers",
                                 marker=dict(size=1.6, color=color)))
    lo, hi = P.min(0), P.max(0)
    info = f"{path.name}: {n0:,} điểm" + (f" (hiển thị {len(P):,})" if len(P) != n0 else "") + \
           f" | {hi[0] - lo[0]:.1f} x {hi[1] - lo[1]:.1f} x {hi[2] - lo[2]:.1f} mm"
    return fig, info, lo, hi


def main():
    ap = argparse.ArgumentParser(description="Xem STL / PLY trong trình duyệt")
    ap.add_argument("file", help="đường dẫn .stl hoặc .ply")
    ap.add_argument("--max-tri", type=int, default=150000, help="số tam giác tối đa hiển thị (mặc định 150000)")
    ap.add_argument("--max-pts", type=int, default=60000, help="số điểm tối đa với .ply")
    ap.add_argument("--out", help="file HTML ghi ra (mặc định: cạnh file đầu vào)")
    ap.add_argument("--no-open", action="store_true", help="chỉ ghi HTML, không mở trình duyệt")
    args = ap.parse_args()

    path = Path(args.file)
    if not path.exists():
        sys.exit(f"Không thấy file: {path}")
    if path.suffix.lower() == ".stl":
        fig, info, lo, hi = mesh_figure(path, args.max_tri)
    elif path.suffix.lower() == ".ply":
        fig, info, lo, hi = cloud_figure(path, args.max_pts)
    else:
        sys.exit("Chỉ hỗ trợ .stl và .ply")

    # STL của dự án: x sang phải, y hướng lên, mặt nhô về +z -> nhìn từ +z, y hướng lên là thấy mặt thẳng.
    # (.ply là đám mây điểm ở hệ camera: y hướng xuống, z ra xa -> cần camera ngược lại)
    if path.suffix.lower() == ".ply":
        cam = dict(eye=dict(x=0.0, y=0.0, z=-2.2), up=dict(x=0, y=-1, z=0))
    else:
        cam = dict(eye=dict(x=0.0, y=0.0, z=2.2), up=dict(x=0, y=1, z=0))
    fig.update_layout(
        title=info, margin=dict(l=0, r=0, t=40, b=0), height=800,
        scene=dict(aspectmode="data", xaxis_title="x (mm)", yaxis_title="y (mm)", zaxis_title="z (mm)",
                   camera=cam))
    out = Path(args.out) if args.out else path.with_suffix(".view.html")
    fig.write_html(str(out), include_plotlyjs="cdn")
    print(info)
    print(f"Đã ghi {out}")
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
