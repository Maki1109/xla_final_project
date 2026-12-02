#!/usr/bin/env python
"""CLI cho dự án face3d - dựng mô hình 3D khuôn mặt từ ảnh 2D.

Ví dụ (dữ liệu tổng hợp, không cần camera):
    python main.py synth --out data/synthetic           # sinh dữ liệu có ground truth
    python main.py calibrate --session data/synthetic   # Bước 0
    python main.py run --session data/synthetic         # Bước 2-6 -> outputs/synthetic/*.stl
    python main.py experiments --session data/synthetic --image data/sample_portrait.png
    python main.py heightmap --image data/sample_portrait.png --out outputs/portrait.stl

Với phần cứng thật (2 webcam):
    python main.py capture --session data/nhom1 --mode calib
    python main.py capture --session data/nhom1 --mode views
    python main.py calibrate --session data/nhom1
    python main.py run --session data/nhom1

Với 2 điện thoại (copy ảnh máy trái vào phone_L/, máy phải vào phone_R/):
    python main.py import --session data/nhom1 --left phone_L/calib --right phone_R/calib --mode calib
    python main.py calibrate --session data/nhom1
    python main.py import --session data/nhom1 --left phone_L/face --right phone_R/face --mode views
    python main.py run --session data/nhom1

Với 1 điện thoại (máy di chuyển 3 vị trí, bàn cờ nhỏ 7x5 trước ngực):
    python main.py import --session data/nhom1 --single phone/calib --mode calib
    python main.py calibrate --session data/nhom1 --single
    python main.py import --session data/nhom1 --single phone/face --mode views
    python main.py run --session data/nhom1 --mono --clahe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def _out_dir(args):
    return Path(args.out) if args.out else Path("outputs") / Path(args.session).name


def cmd_synth(args):
    if args.multiview:
        from face3d.synthetic_mv import generate_rubik_dataset
        generate_rubik_dataset(args.out if args.out != "data/synthetic" else "data/synthetic_rubik", seed=args.seed,
                               elevs=(12, 35, 60, 80), counts=(14, 12, 10, 8))
        return
    if args.mono:
        from face3d.synthetic import generate_mono_dataset
        generate_mono_dataset(args.out if args.out != "data/synthetic" else "data/synthetic_mono",
                              n_calib=min(args.n_calib, 16), seed=args.seed)
        return
    from face3d.synthetic import generate_dataset
    generate_dataset(args.out, n_calib=args.n_calib, seed=args.seed)


def cmd_capture(args):
    from face3d.capture import capture
    from face3d.io_utils import load_config
    cfg = load_config(args.session)
    c = cfg["capture"]
    sub = "calib" if args.mode == "calib" else "views"
    capture(Path(args.session) / sub, args.mode, c["left_cam"], c["right_cam"], c["width"], c["height"],
            tuple(cfg["calibration"]["pattern"]))


def cmd_import(args):
    from face3d.phone_import import import_phone_photos
    print(f"[Nhập ảnh điện thoại] chế độ {args.mode}")
    if args.single:
        from face3d.phone_import import import_single_photos
        import_single_photos(args.session, args.single, args.mode, args.max_side)
        return
    if not (args.left and args.right):
        raise SystemExit("Cần --left và --right (2 điện thoại), hoặc --single <thư mục> (1 điện thoại)")
    import_phone_photos(args.session, args.left, args.right, args.mode, args.max_side)


def cmd_export(args):
    from face3d.calibration import export_calib_yaml, load_calib
    from face3d.io_utils import load_config, save_yaml
    sess = Path(args.session)
    out = Path(args.out) if args.out else sess / "config_effective.yaml"
    save_yaml(out, load_config(sess, _overrides(args)),
              f"Cấu hình hiệu lực của phiên {sess} (default.yaml <- session.yaml <- tham số dòng lệnh).\n"
              "Sửa trực tiếp rồi lưu thành <phiên>/session.yaml (chỉ cần giữ các khoá muốn đổi).")
    print(f"  đã xuất cấu hình -> {out}")
    npz = sess / "calib_params.npz"
    if npz.exists():
        y = export_calib_yaml(load_calib(npz), npz.with_suffix(".yaml"))
        print(f"  đã xuất tham số hiệu chỉnh -> {y}")
    elif (sess / "camera_params.npz").exists():
        print(f"  tham số 1 camera: {sess / 'camera_params.yaml'} (do `calibrate --single` ghi)")
    else:
        print("  (chưa có calib_params.npz / camera_params.npz - chạy `calibrate` trước)")


def cmd_calibrate(args):
    from face3d.calibration import calibrate_stereo
    from face3d.io_utils import load_config
    cfg = load_config(args.session)["calibration"]
    if args.single:
        from face3d.mono import calibrate_single
        print("[Bước 0] hiệu chỉnh nội tham 1 camera")
        calibrate_single(Path(args.session) / "calib", cfg["pattern"], cfg["square_mm"],
                         Path(args.session) / "camera_params.npz", dist_model=cfg.get("dist_model", "full"))
        return
    print("[Bước 0] hiệu chỉnh stereo")
    calibrate_stereo(Path(args.session) / "calib", cfg["pattern"], cfg["square_mm"],
                     Path(args.session) / "calib_params.npz", cfg.get("alpha", 0.0))


def _overrides(args):
    o = {"preprocess": {}, "stereo": {}, "segmentation": {}, "mesh": {}}
    if args.filter:
        o["preprocess"]["filter"] = args.filter
    if args.clahe:
        o["preprocess"]["clahe"] = True
    if args.matcher:
        o["stereo"]["matcher"] = args.matcher
    if args.mask:
        o["segmentation"]["method"] = args.mask
    if args.target_height:
        o["mesh"]["target_height_mm"] = args.target_height
    return o


def cmd_run(args):
    from face3d.io_utils import load_config
    from face3d.pipeline import run_pipeline
    cfg = load_config(args.session, _overrides(args))
    if args.multiview:
        from face3d.multiview import run_multiview
        r = run_multiview(args.session, _out_dir(args), cfg, images_dir=args.images)
        print(f"\nKết quả lưu tại {_out_dir(args)} (object_hull.stl, metrics.json, masks/)")
        return r
    if args.mono:
        from face3d.mono import run_mono
        r = run_mono(args.session, _out_dir(args), cfg)
        print(f"\nKết quả lưu tại {_out_dir(args)} (metrics.json, *.ply, face_mono_*.stl)")
        return r
    views = (0,) if args.views == 1 else (0, 1, 2)
    r = run_pipeline(args.session, _out_dir(args), cfg, views=views)
    print(f"\nKết quả lưu tại {_out_dir(args)} (metrics.json, *.ply, *.stl)")
    return r


def cmd_experiments(args):
    from face3d.experiments import run_all
    from face3d.io_utils import load_config
    cfg = load_config(args.session)
    out = Path(args.out) if args.out else Path("outputs") / "experiments"
    run_all(args.session, out, cfg, args.image, quick=args.quick, try_ai=not args.no_ai)


def cmd_heightmap(args):
    from face3d.heightmap import heightmap_stl, verify_roundtrip
    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(args.image)
    rep, *_ = heightmap_stl(img, args.out, size=args.size, width_mm=args.width_mm, mode=args.mode,
                            z_min=args.z_min, z_max=args.z_max, filter=args.filter,
                            use_clahe=args.clahe, gamma=args.gamma)
    print(json.dumps({k: rep[k] for k in ("n_triangles", "file_bytes", "watertight", "normals_outward",
                                          "grid_hw", "time_s")}, ensure_ascii=False, indent=2))
    if args.verify:
        r, _ = verify_roundtrip(img, Path(args.out).with_name("roundtrip_64.stl"), size=64,
                                mode=args.mode, z_min=args.z_min, z_max=args.z_max, filter=args.filter)
        print("Kiểm chứng tuần 7 (64x64):", r["vs_processed"])


def cmd_ai(args):
    from face3d.depth_ai import estimate_depth
    from face3d.meshing import heightmap_to_solid, save_solid_stl
    img = cv2.imread(args.image)
    d = estimate_depth(img, args.model)
    s = args.size / max(d.shape)
    d = cv2.resize(d, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    z = args.z_min + d * (args.z_max - args.z_min)
    V, F = heightmap_to_solid(z, pixel=args.width_mm / (z.shape[1] - 1))
    rep = save_solid_stl(args.out, V, F, b"face3d vision ai")
    cv2.imwrite(str(Path(args.out).with_suffix(".depth.png")), (d * 255).astype("uint8"))
    print({k: rep[k] for k in ("n_triangles", "file_bytes", "watertight")})


def main():
    ap = argparse.ArgumentParser(description="face3d: ảnh 2D -> mô hình 3D khuôn mặt (STL)")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("synth", help="sinh dữ liệu tổng hợp có ground truth")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n-calib", type=int, default=18)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mono", action="store_true", help="dữ liệu cho chế độ 1 camera (-> data/synthetic_mono)")
    p.add_argument("--multiview", action="store_true", help="khối rubik trên tờ marker (-> data/synthetic_rubik)")
    p.set_defaults(fn=cmd_synth)

    p = sp.add_parser("capture", help="chụp ảnh từ 2 camera (Bước 0/1)")
    p.add_argument("--session", required=True)
    p.add_argument("--mode", choices=["calib", "views"], default="views")
    p.set_defaults(fn=cmd_capture)

    p = sp.add_parser("import", help="nhập ảnh từ 2 điện thoại (thay cho capture)")
    p.add_argument("--session", required=True)
    p.add_argument("--left", help="thư mục ảnh của máy TRÁI (chế độ 2 điện thoại)")
    p.add_argument("--right", help="thư mục ảnh của máy PHẢI (chế độ 2 điện thoại)")
    p.add_argument("--single", help="thư mục ảnh của 1 điện thoại (chế độ 1 máy)")
    p.add_argument("--mode", choices=["calib", "views"], default="calib")
    p.add_argument("--max-side", type=int, default=1600, help="thu nhỏ cạnh dài về N px")
    p.set_defaults(fn=cmd_import)

    p = sp.add_parser("export", help="xuất cấu hình hiệu lực + tham số hiệu chỉnh ra YAML")
    p.add_argument("--session", required=True)
    p.add_argument("--out", help="file YAML cấu hình (mặc định <phiên>/config_effective.yaml)")
    p.add_argument("--filter", choices=["none", "gaussian", "bilateral"])
    p.add_argument("--clahe", action="store_true")
    p.add_argument("--matcher", choices=["bm", "sgbm"])
    p.add_argument("--mask", choices=["ycrcb", "hsv", "otsu"])
    p.add_argument("--target-height", type=float)
    p.set_defaults(fn=cmd_export)

    p = sp.add_parser("calibrate", help="Bước 0: hiệu chỉnh stereo")
    p.add_argument("--session", required=True)
    p.add_argument("--single", action="store_true", help="chế độ 1 camera: chỉ hiệu chỉnh nội tham")
    p.set_defaults(fn=cmd_calibrate)

    p = sp.add_parser("run", help="Bước 2-6: stereo -> đám mây -> ghép -> STL")
    p.add_argument("--session", required=True)
    p.add_argument("--out")
    p.add_argument("--views", type=int, choices=[1, 3], default=3)
    p.add_argument("--mono", action="store_true", help="chế độ 1 camera di chuyển (ảnh V0..V2 + bàn cờ nhỏ)")
    p.add_argument("--multiview", action="store_true", help="vật bất kỳ: nhiều ảnh quanh vật + tờ marker (visual hull)")
    p.add_argument("--images", help="thư mục ảnh vật cho --multiview (mặc định <phiên>/views_mv)")
    p.add_argument("--filter", choices=["none", "gaussian", "bilateral"])
    p.add_argument("--clahe", action="store_true")
    p.add_argument("--matcher", choices=["bm", "sgbm"])
    p.add_argument("--mask", choices=["ycrcb", "hsv", "otsu"])
    p.add_argument("--target-height", type=float, help="co giãn để mặt cao N mm")
    p.set_defaults(fn=cmd_run)

    p = sp.add_parser("experiments", help="Bước 7: chạy các thí nghiệm so sánh + biểu đồ")
    p.add_argument("--session", required=True)
    p.add_argument("--image", help="ảnh cho thí nghiệm heightmap (phần A)")
    p.add_argument("--out")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-ai", action="store_true", help="bỏ qua Vision AI")
    p.set_defaults(fn=cmd_experiments)

    p = sp.add_parser("heightmap", help="Nhánh A: 1 ảnh -> STL (relief/lithophane)")
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="outputs/heightmap.stl")
    p.add_argument("--size", type=int, default=200)
    p.add_argument("--width-mm", type=float, default=100.0)
    p.add_argument("--mode", choices=["relief", "litho"], default="relief")
    p.add_argument("--z-min", type=float, default=1.0)
    p.add_argument("--z-max", type=float, default=6.0)
    p.add_argument("--filter", choices=["none", "gaussian", "bilateral"], default="gaussian")
    p.add_argument("--clahe", action="store_true")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--verify", action="store_true", help="kiểm chứng đọc lại STL kiểu tuần 7")
    p.set_defaults(fn=cmd_heightmap)

    p = sp.add_parser("ai", help="Nhánh B: MiDaS / Depth Anything -> STL")
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="outputs/vision_ai.stl")
    p.add_argument("--model", default="midas_small", choices=["midas_small", "dpt_hybrid", "depth_anything"])
    p.add_argument("--size", type=int, default=200)
    p.add_argument("--width-mm", type=float, default=100.0)
    p.add_argument("--z-min", type=float, default=1.0)
    p.add_argument("--z-max", type=float, default=15.0)
    p.set_defaults(fn=cmd_ai)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
