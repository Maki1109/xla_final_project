"""Bước 7 - Nhánh đối chứng, đo đạc & tổng hợp bảng so sánh (TV3).

So sánh theo 2 chiều (đúng như "Triển khai.pdf"):
  (1) Trong cùng thuật toán stereo: không lọc / Gaussian / Bilateral; có/không CLAHE;
      StereoBM / StereoSGBM; 1 góc / 3 góc; lọc hậu kỳ disparity.
  (2) Giữa các phương pháp: Heightmap vs Stereo 1 góc vs Stereo 3 góc vs Vision AI.
  (+) Thí nghiệm phần A của đề tài: độ phân giải 32/64/128/256, bộ lọc, CLAHE, gamma.

Đầu ra: outputs/experiments/*.csv + *.png (biểu đồ) + summary.md
"""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .heightmap import heightmap_stl, surface_roughness, verify_roundtrip
from .io_utils import deep_update
from .meshing import heightmap_to_solid, save_solid_stl
from .metrics import evaluate_depthmap
from .pipeline import load_ground_truth, rect_K, run_pipeline
from .geometry import project_points

# bảng màu phân loại (thứ tự cố định, đã kiểm định cho người mù màu - skill dataviz)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def _grouped_bar(df, label_col, cols, names, title, ylabel, path, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(df) + 2), 3.6), dpi=130)
    x = np.arange(len(df))
    n = len(cols)
    w = 0.8 / n
    for i, (c, nm) in enumerate(zip(cols, names)):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, df[c], w * 0.92, color=SERIES[i], label=nm)
        if len(df) <= 8:
            ax.bar_label(bars, labels=[fmt.format(v) for v in df[c]], fontsize=7, color=INK2, padding=2)
    ax.set_xticks(x, df[label_col], rotation=35 if len(df) > 5 else 0, ha="right" if len(df) > 5 else "center")
    _style(ax, title, ylabel)
    if n > 1:
        ax.legend(frameon=False, fontsize=8, ncol=n, loc="lower right", bbox_to_anchor=(1, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# (1) Lưới thí nghiệm stereo
# ----------------------------------------------------------------------------
def stereo_grid(session, out, cfg, filters=("none", "gaussian", "bilateral"), clahes=(False, True),
                matchers=("bm", "sgbm"), postfilters=("median",), verbose=True):
    rows = []
    combos = list(itertools.product(matchers, filters, clahes, postfilters))
    for i, (mt, flt, cl, pf) in enumerate(combos):
        name = f"{mt}_{flt}{'_clahe' if cl else ''}" + ("" if pf == "median" else f"_pf-{pf}")
        c = deep_update(cfg, {"preprocess": {"filter": flt, "clahe": cl},
                              "stereo": {"matcher": mt, "postfilter": pf}})
        if verbose:
            print(f"  [{i + 1}/{len(combos)}] {name}")
        r = run_pipeline(session, out / "runs" / name, c, save=False, verbose=False)
        for nv, gk, sk in ((1, "gt_1view", "stl_1view"), (3, "gt_merged", "stl_3views")):
            g = r.get(gk, {})
            rows.append({
                "config": name, "matcher": mt.upper(), "filter": flt, "clahe": cl, "postfilter": pf,
                "views": nv,
                "valid_pct_front": 100 * r["valid_ratio"][0],
                "valid_pct_mean": 100 * float(np.mean(list(r["valid_ratio"].values()))),
                "chamfer_mm": g.get("chamfer_mm"), "accuracy_mm": g.get("accuracy_mm"),
                "completeness_mm": g.get("completeness_mm"),
                "completeness_2mm_pct": 100 * g.get("completeness_ratio_2mm", np.nan),
                "depth_rmse_mm": g.get("depth_rmse_mm"), "depth_ssim": g.get("depth_ssim"),
                "width_err_mm": r.get("size_error_1view" if nv == 1 else "size_error_merged", {}).get("width_mm_err"),
                "height_err_mm": r.get("size_error_1view" if nv == 1 else "size_error_merged", {}).get("height_mm_err"),
                "n_triangles": r.get(sk, {}).get("n_triangles"),
                "file_mb": r.get(sk, {}).get("file_bytes", np.nan) / 1e6,
                "rot_err_deg": (np.mean([e["rot_err_deg"] for e in r.get("gt_registration", [])])
                                if nv == 3 and r.get("gt_registration") else None),
                "time_s": r["timing_s"]["total"],
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# (2) So sánh giữa các phương pháp trên ảnh chính diện
# ----------------------------------------------------------------------------
def method_comparison(session, out, cfg, base_run=None, try_ai=True, verbose=True):
    if base_run is None:
        base_run = run_pipeline(session, out / "runs" / "default", cfg, save=True, verbose=False)
    from .calibration import load_calib
    calib = load_calib(Path(session) / "calib_params.npz")
    s = cfg["preprocess"].get("scale", 1.0)
    gt = load_ground_truth(session, calib, s)
    if gt is None:
        raise RuntimeError("So sánh phương pháp cần ground truth (dữ liệu tổng hợp)")
    K = rect_K(calib, s)
    size = gt["depth_rect"].shape[::-1]
    V0 = base_run["_views"][0]
    front, mask = V0["rect_L"], V0["mask"]
    rows = []

    def add(name, depth, metric, t, stl_rep, note=""):
        m = evaluate_depthmap(depth, gt["depth_rect"], gt["skin_rect"], K, calib["R1"], gt["points"], relative=True)
        rows.append({"method": name, "metric_scale": metric, "coverage_pct": 100 * m.get("coverage", 0),
                     "depth_rmse_aligned_mm": m.get("depth_rmse_mm"), "depth_ssim": m.get("depth_ssim"),
                     "chamfer_mm": m.get("chamfer_mm"), "completeness_2mm_pct": 100 * m.get("completeness_ratio_2mm", np.nan),
                     "n_triangles": stl_rep.get("n_triangles"), "file_mb": stl_rep.get("file_bytes", np.nan) / 1e6,
                     "time_s": t, "note": note})

    # Heightmap: độ sáng -> độ cao (sáng = gần), chỉ trong mặt nạ
    t = time.time()
    hm = cfg["heightmap"]
    rep, g, _, z = heightmap_stl(front, out / "methods" / "heightmap.stl", size=hm["size"],
                                 width_mm=hm["width_mm"], z_min=hm["z_min"], z_max=hm["z_max"],
                                 filter=hm["filter"], mask=mask)
    depth_hm = np.where(mask > 0, -cv2.resize(z, size, interpolation=cv2.INTER_LINEAR), np.nan)
    add("Heightmap (1 ảnh)", depth_hm, False, time.time() - t, rep, "độ sáng -> độ cao, căn scale+shift")

    # Stereo 1 góc / 3 góc: chiếu đám mây về ảnh độ sâu
    for name, pts, rk in (("Stereo 1 góc", V0["points"], "stl_1view"),
                          ("Stereo 3 góc", base_run["_merged"], "stl_3views")):
        d = project_points(pts @ calib["R1"].T, K, size, splat=1)
        add(name, d, True, base_run["timing_s"]["total"], base_run.get(rk, {}), "mm thật từ hiệu chỉnh")

    # Vision AI (tuỳ chọn)
    if try_ai:
        from .depth_ai import DepthAIUnavailable, estimate_depth
        try:
            t = time.time()
            rel = estimate_depth(front, cfg["depth_ai"]["model"])
            da = cfg["depth_ai"]
            zz = da["z_min"] + rel * (da["z_max"] - da["z_min"])
            zz = np.where(mask > 0, zz, da["z_min"] * 0.5)
            V, F = heightmap_to_solid(zz, pixel=hm["width_mm"] / (zz.shape[1] - 1))
            rep = save_solid_stl(out / "methods" / "vision_ai.stl", V, F, b"face3d vision ai")
            add(f"Vision AI ({da['model']})", np.where(mask > 0, -rel, np.nan), False, time.time() - t, rep,
                "độ sâu tương đối, căn scale+shift")
        except DepthAIUnavailable as e:
            if verbose:
                print(f"  bỏ qua Vision AI: {str(e)[:120]}")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# (+) Thí nghiệm phần A (heightmap)
# ----------------------------------------------------------------------------
def heightmap_experiments(image, out):
    rows = []
    for size in (32, 64, 128, 256):
        t = time.time()
        rep, g, raw, z = heightmap_stl(image, out / "heightmap" / f"res_{size}.stl", size=size)
        rows.append({"experiment": "resolution", "setting": str(size), "n_triangles": rep["n_triangles"],
                     "file_mb": rep["file_bytes"] / 1e6, "time_s": time.time() - t,
                     "roughness": surface_roughness(z), "watertight": rep["watertight"]})
    for flt in ("none", "gaussian", "bilateral"):
        rep, g, raw, z = heightmap_stl(image, out / "heightmap" / f"filter_{flt}.stl", size=200, filter=flt)
        edge = float(np.abs(cv2.Sobel(g, cv2.CV_64F, 1, 0)).mean() + np.abs(cv2.Sobel(g, cv2.CV_64F, 0, 1)).mean())
        rows.append({"experiment": "filter", "setting": flt, "roughness": surface_roughness(z),
                     "edge_strength": edge, "n_triangles": rep["n_triangles"]})
    for cl in (False, True):
        rep, g, raw, z = heightmap_stl(image, out / "heightmap" / f"clahe_{int(cl)}.stl", size=200, use_clahe=cl)
        dark = raw < np.percentile(raw, 25)
        rows.append({"experiment": "clahe", "setting": "on" if cl else "off",
                     "relief_std_mm": float(z.std()), "dark_region_std_mm": float(z[dark].std()),
                     "n_triangles": rep["n_triangles"]})
    for gm in (0.5, 1.0, 2.0):
        rep, g, raw, z = heightmap_stl(image, out / "heightmap" / f"gamma_{gm}.stl", size=200, gamma=gm)
        rows.append({"experiment": "gamma", "setting": str(gm), "mean_height_mm": float(z.mean()),
                     "relief_std_mm": float(z.std())})
    r, _ = verify_roundtrip(image, out / "heightmap" / "roundtrip_64.stl", size=64, filter="none")
    rows.append({"experiment": "roundtrip_week7", "setting": "64x64",
                 "rmse": r["vs_processed"]["rmse"], "ssim": r["vs_processed"]["ssim"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
def run_all(session, out_dir, cfg, image_for_heightmap=None, quick=False, try_ai=True, verbose=True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)

    say("[Thí nghiệm 1] lưới cấu hình stereo")
    if quick:
        grid = stereo_grid(session, out, cfg, filters=("none", "bilateral"), clahes=(False,),
                           matchers=("sgbm",), verbose=verbose)
    else:
        grid = stereo_grid(session, out, cfg, verbose=verbose)
        pf = stereo_grid(session, out, cfg, filters=("none",), clahes=(False,), matchers=("sgbm",),
                         postfilters=("none", "bilateral"), verbose=verbose)
        grid = pd.concat([grid, pf], ignore_index=True)
    grid.to_csv(out / "stereo_grid.csv", index=False)

    say("[Thí nghiệm 2] so sánh phương pháp")
    base = run_pipeline(session, out / "runs" / "default", cfg, save=True, verbose=False)
    methods = method_comparison(session, out, cfg, base, try_ai, verbose)
    methods.to_csv(out / "methods.csv", index=False)

    hmx = None
    if image_for_heightmap is not None:
        say("[Thí nghiệm 3] heightmap (phần A)")
        hmx = heightmap_experiments(cv2.imread(str(image_for_heightmap)), out)
        hmx.to_csv(out / "heightmap_experiments.csv", index=False)

    say("[Biểu đồ]")
    make_charts(grid, methods, hmx, out)
    write_summary(grid, methods, hmx, out)
    say(f"  -> {out}")
    return grid, methods, hmx


def make_charts(grid, methods, hmx, out):
    p = grid.pivot_table(index="config", columns="views", values="chamfer_mm").reset_index()
    p.columns = ["config", "v1", "v3"]
    _grouped_bar(p, "config", ["v1", "v3"], ["1 góc", "3 góc"],
                 "Chamfer distance so với ground truth (thấp hơn = tốt hơn)", "mm",
                 out / "chart_chamfer_by_config.png")
    q = grid[grid.views == 1][["config", "valid_pct_front"]]
    _grouped_bar(q, "config", ["valid_pct_front"], ["% hợp lệ"],
                 "Tỷ lệ pixel có độ sâu hợp lệ trong mặt nạ (ảnh chính diện)", "%",
                 out / "chart_valid_by_config.png", "{:.0f}")
    c = grid.pivot_table(index="config", columns="views", values="completeness_2mm_pct").reset_index()
    c.columns = ["config", "v1", "v3"]
    _grouped_bar(c, "config", ["v1", "v3"], ["1 góc", "3 góc"],
                 "Độ phủ bề mặt: % điểm GT có điểm dựng lại trong 2 mm", "%",
                 out / "chart_completeness_by_config.png", "{:.0f}")
    _grouped_bar(methods, "method", ["depth_rmse_aligned_mm"], ["RMSE"],
                 "RMSE độ sâu sau căn scale+shift, giữa các phương pháp", "mm",
                 out / "chart_methods_rmse.png")
    _grouped_bar(methods, "method", ["chamfer_mm"], ["Chamfer"],
                 "Chamfer distance giữa các phương pháp", "mm", out / "chart_methods_chamfer.png")
    if hmx is not None:
        r = hmx[hmx.experiment == "resolution"]
        _grouped_bar(r, "setting", ["n_triangles"], ["tam giác"],
                     "Heightmap: số tam giác theo độ phân giải (cạnh dài, px)", "tam giác",
                     out / "chart_heightmap_resolution.png", "{:,.0f}")


def write_summary(grid, methods, hmx, out):
    def md(df):
        return df.to_markdown(index=False, floatfmt=".3f") if hasattr(df, "to_markdown") else df.to_string()
    lines = ["# Kết quả thí nghiệm\n", "## 1. Lưới cấu hình stereo\n"]
    cols = ["config", "views", "valid_pct_front", "chamfer_mm", "accuracy_mm", "completeness_2mm_pct",
            "depth_rmse_mm", "width_err_mm", "height_err_mm", "n_triangles", "file_mb", "rot_err_deg", "time_s"]
    try:
        lines.append(md(grid[cols]))
        lines += ["\n## 2. So sánh phương pháp\n", md(methods)]
        if hmx is not None:
            lines += ["\n## 3. Thí nghiệm heightmap (phần A)\n", md(hmx)]
    except ImportError:          # thiếu 'tabulate' -> dùng bảng văn bản
        lines = ["# Kết quả thí nghiệm\n", "```", grid[cols].to_string(), "```", "```",
                 methods.to_string(), "```"] + (["```", hmx.to_string(), "```"] if hmx is not None else [])
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
