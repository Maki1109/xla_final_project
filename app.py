"""Demo Streamlit (Bước 7): tải ảnh, chọn bộ lọc / phương pháp, xoay xem mô hình 3D, tải STL.

Chạy:  streamlit run app.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from face3d.heightmap import heightmap_stl, verify_roundtrip
from face3d.io_utils import load_config
from face3d.meshing import cloud_to_heightgrid

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="face3d - Ảnh 2D sang 3D", layout="wide")
st.title("Chuyển ảnh 2D sang mô hình 3D khuôn mặt")
st.caption("Stereo 2 camera, 3 góc nhìn, kèm 2 nhánh đối chứng: Heightmap và Vision AI")


def surface_fig(z, pixel=1.0, title="", max_side=220):
    """Vẽ heightmap bằng go.Surface (nhẹ hơn nhiều so với vẽ từng tam giác)."""
    s = max(1, int(np.ceil(max(z.shape) / max_side)))
    zz = z[::s, ::s]
    H, W = zz.shape
    x = np.arange(W) * pixel * s
    y = (H - 1 - np.arange(H)) * pixel * s
    fig = go.Figure(go.Surface(z=zz, x=x, y=y, colorscale="Greys", showscale=False,
                               lighting=dict(ambient=0.35, diffuse=0.8, specular=0.15, roughness=0.6),
                               lightposition=dict(x=100, y=200, z=300)))
    fig.update_layout(title=title, height=520, margin=dict(l=0, r=0, t=40, b=0),
                      scene=dict(aspectmode="data", xaxis_title="x (mm)", yaxis_title="y (mm)",
                                 zaxis_title="z (mm)", camera=dict(eye=dict(x=0.0, y=-1.2, z=1.6))))
    return fig


def cloud_fig(pts, cols=None, n=40000, title=""):
    if len(pts) > n:
        idx = np.random.default_rng(0).choice(len(pts), n, replace=False)
        pts = pts[idx]
        cols = cols[idx] if cols is not None else None
    color = [f"rgb({r},{g},{b})" for r, g, b in cols] if cols is not None else pts[:, 2]
    fig = go.Figure(go.Scatter3d(x=pts[:, 0], y=-pts[:, 1], z=-pts[:, 2], mode="markers",
                                 marker=dict(size=1.6, color=color)))
    fig.update_layout(title=title, height=520, margin=dict(l=0, r=0, t=40, b=0),
                      scene=dict(aspectmode="data", camera=dict(eye=dict(x=0, y=0.2, z=1.8),
                                                                up=dict(x=0, y=1, z=0))))
    return fig


def read_upload(f):
    data = np.frombuffer(f.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


tab_a, tab_s, tab_ai, tab_res = st.tabs(["Nhánh A: Heightmap", "Stereo 3 góc (chính)",
                                         "Nhánh B: Vision AI", "Kết quả thí nghiệm"])

# ----------------------------------------------------------------------------
with tab_a:
    c1, c2 = st.columns([1, 2])
    with c1:
        up = st.file_uploader("Ảnh đầu vào", type=["png", "jpg", "jpeg"], key="hm_up")
        img = read_upload(up) if up else cv2.imread(str(ROOT / "data" / "sample_portrait.png"))
        MODES = {"Phù điêu (sáng = cao)": "relief", "Lithophane (tối = dày)": "litho"}
        mode = MODES[st.radio("Kiểu sản phẩm", list(MODES), horizontal=True)]
        size = st.select_slider("Độ phân giải (cạnh dài, px)", [32, 64, 100, 128, 200, 256, 300], 200)
        flt = st.selectbox("Khử nhiễu", ["none", "gaussian", "bilateral"], 1)
        use_clahe = st.checkbox("CLAHE (tăng tương phản cục bộ)")
        gamma = st.slider("Gamma", 0.3, 3.0, 1.0, 0.1)
        width_mm = st.number_input("Chiều rộng thật (mm)", 20.0, 300.0, 100.0, 5.0)
        zr = st.slider("Khoảng độ cao z_min - z_max (mm)", 0.4, 20.0, (1.0, 6.0), 0.2)
    with c2:
        if img is None:
            st.info("Hãy tải một ảnh lên")
        else:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "heightmap.stl"
                rep, g, raw, z = heightmap_stl(img, p, size, width_mm, mode, zr[0], zr[1], flt, use_clahe, gamma)
                stl_bytes = p.read_bytes()
            a, b = st.columns(2)
            a.image(raw, caption="Ảnh xám gốc (đã resize)", clamp=True)
            b.image(g, caption="Sau tiền xử lý", clamp=True)
            st.plotly_chart(surface_fig(z, rep["pixel_mm"], "Mô hình 3D (xoay bằng chuột)"), use_container_width=True)
            m = st.columns(4)
            m[0].metric("Số tam giác", f"{rep['n_triangles']:,}")
            m[1].metric("Dung lượng", f"{rep['file_bytes'] / 1e6:.2f} MB")
            m[2].metric("Lưới kín", "Có" if rep["watertight"] else "Không")
            m[3].metric("Thời gian", f"{rep['time_s'] * 1000:.0f} ms")
            st.download_button("Tải file .stl", stl_bytes, f"heightmap_{mode}.stl", "model/stl")
            if st.checkbox("Kiểm chứng kiểu tuần 7 (STL 64x64, đọc lại, z-buffer)"):
                with tempfile.TemporaryDirectory() as td:
                    r, rec = verify_roundtrip(img, Path(td) / "rt.stl", 64, mode=mode, z_min=zr[0], z_max=zr[1], filter=flt)
                st.write(r["vs_processed"])
                st.image(np.hstack([cv2.resize(rec.astype(np.uint8), (192, 192), interpolation=cv2.INTER_NEAREST)]),
                         caption="Ảnh khôi phục từ STL")

# ----------------------------------------------------------------------------
with tab_s:
    sessions = sorted(p.parent.name for p in (ROOT / "data").glob("*/views"))
    if not sessions:
        st.warning("Chưa có phiên dữ liệu. Chạy `python main.py synth` hoặc `python main.py capture ...`")
    else:
        c1, c2 = st.columns([1, 2])
        with c1:
            sess = st.selectbox("Phiên dữ liệu (data/...)", sessions)
            flt = st.selectbox("Bộ lọc tiền xử lý", ["none", "gaussian", "bilateral"], key="s_f")
            cl = st.checkbox("CLAHE", key="s_c")
            mt = st.radio("Thuật toán", ["SGBM", "BM"], horizontal=True).lower()
            nv = st.radio("Số góc nhìn", [3, 1], horizontal=True)
            mask_m = st.selectbox("Tách da", ["ycrcb", "hsv", "otsu"])
            th = st.number_input("Chiều cao mặt khi in (mm, 0 = giữ thật)", 0.0, 300.0, 0.0, 5.0)
            go_btn = st.button("Chạy pipeline", type="primary")
        if go_btn:
            from face3d.pipeline import run_pipeline
            cfg = load_config(ROOT / "data" / sess, {
                "preprocess": {"filter": flt, "clahe": cl}, "stereo": {"matcher": mt},
                "segmentation": {"method": mask_m}, "mesh": {"target_height_mm": th or None}})
            out = ROOT / "outputs" / f"{sess}_app"
            with st.spinner("Đang chạy Bước 2-6..."):
                res = run_pipeline(ROOT / "data" / sess, out, cfg, views=(0,) if nv == 1 else (0, 1, 2), verbose=False)
            st.session_state["stereo_res"] = (res, out, nv)
        if "stereo_res" in st.session_state:
            res, out, nv = st.session_state["stereo_res"]
            with c2:
                V = res["_views"]
                st.image([cv2.cvtColor(V[k]["rect_L"], cv2.COLOR_BGR2RGB) for k in V],
                         caption=[f"view {k}" for k in V], width=200)
                st.image([V[k]["mask"] for k in V], caption=[f"mask_{k}" for k in V], width=200)
                from face3d.stereo import colorize_disparity
                st.image([cv2.cvtColor(colorize_disparity(V[k]["disp"]), cv2.COLOR_BGR2RGB) for k in V],
                         caption=[f"disparity {k}" for k in V], width=200)
            pts = res["_merged"]
            a, b = st.columns(2)
            cols = None
            if nv == 3 and (out / "face_merged.ply").exists():
                from face3d.io_utils import read_ply
                pts, cols = read_ply(out / "face_merged.ply")
            a.plotly_chart(cloud_fig(pts, cols, title="Đám mây điểm"), use_container_width=True)
            step = 0.5
            g = cloud_to_heightgrid(pts, step, smooth_sigma=3.0)
            b.plotly_chart(surface_fig(np.where(g["region"], g["height"], np.nan), step, "Bề mặt (mm)"),
                           use_container_width=True)
            key = "stl_3views" if nv == 3 else "stl_1view"
            rep = res.get(key, {})
            m = st.columns(5)
            m[0].metric("% pixel hợp lệ (chính diện)", f"{100 * res['valid_ratio'][0]:.1f}%")
            m[1].metric("Số tam giác", f"{rep.get('n_triangles', 0):,}")
            m[2].metric("Dung lượng", f"{rep.get('file_bytes', 0) / 1e6:.1f} MB")
            m[3].metric("Lưới kín", "Có" if rep.get("watertight") else "Không")
            m[4].metric("Thời gian", f"{res['timing_s']['total']:.1f} s")
            gk = "gt_merged" if nv == 3 else "gt_1view"
            if gk in res:
                st.subheader("So với ground truth")
                st.json({k: round(v, 3) if isinstance(v, float) else v for k, v in res[gk].items()})
            if "registration" in res:
                st.subheader("Ghép góc nhìn")
                st.dataframe(pd.DataFrame([{"view": r["view"], "SIFT khớp": r["coarse"]["n_matches"],
                                            "RANSAC inlier": r["coarse"]["n_inliers"],
                                            "ICP rmse (mm)": r["icp"].get("rmse_mm"),
                                            "ICP fitness": r["icp"].get("fitness")} for r in res["registration"][1:]]))
            stl_path = Path(rep.get("path", ""))
            if stl_path.exists():
                st.download_button("Tải file .stl", stl_path.read_bytes(), stl_path.name, "model/stl")

# ----------------------------------------------------------------------------
with tab_ai:
    st.write("Ước lượng độ sâu tương đối bằng MiDaS / Depth Anything. Lần chạy đầu sẽ tải mô hình qua mạng.")
    up = st.file_uploader("Ảnh đầu vào", type=["png", "jpg", "jpeg"], key="ai_up")
    model = st.selectbox("Mô hình", ["midas_small", "dpt_hybrid", "depth_anything"])
    zmax = st.slider("Độ sâu tối đa (mm)", 3.0, 40.0, 15.0)
    if up and st.button("Chạy Vision AI"):
        from face3d.depth_ai import DepthAIUnavailable, estimate_depth
        from face3d.meshing import heightmap_to_solid, save_solid_stl
        img = read_upload(up)
        try:
            with st.spinner("Đang suy luận..."):
                d = estimate_depth(img, model)
            s = 200 / max(d.shape)
            d2 = cv2.resize(d, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            z = 1.0 + d2 * (zmax - 1.0)
            V, F = heightmap_to_solid(z, pixel=100.0 / (z.shape[1] - 1))
            with tempfile.TemporaryDirectory() as td:
                rep = save_solid_stl(Path(td) / "ai.stl", V, F)
                data = Path(rep["path"]).read_bytes()
            a, b = st.columns([1, 2])
            a.image(d, caption="Độ sâu tương đối (sáng = gần)", clamp=True)
            b.plotly_chart(surface_fig(z, 100.0 / (z.shape[1] - 1)), use_container_width=True)
            st.download_button("Tải file .stl", data, f"vision_ai_{model}.stl", "model/stl")
        except DepthAIUnavailable as e:
            st.error(str(e))

# ----------------------------------------------------------------------------
with tab_res:
    ex = ROOT / "outputs" / "experiments"
    if not (ex / "stereo_grid.csv").exists():
        st.info("Chưa có kết quả. Chạy: `python main.py experiments --session data/synthetic --image data/sample_portrait.png`")
    else:
        st.subheader("Giữa các phương pháp")
        st.dataframe(pd.read_csv(ex / "methods.csv"), use_container_width=True)
        st.subheader("Lưới cấu hình stereo")
        st.dataframe(pd.read_csv(ex / "stereo_grid.csv"), use_container_width=True)
        if (ex / "heightmap_experiments.csv").exists():
            st.subheader("Thí nghiệm heightmap")
            st.dataframe(pd.read_csv(ex / "heightmap_experiments.csv"), use_container_width=True)
        for png in sorted(ex.glob("chart_*.png")):
            st.image(str(png))
