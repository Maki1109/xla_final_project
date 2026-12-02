"""Kiểm thử nhanh các khối cốt lõi (chạy: pytest -q)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face3d.geometry import apply_T, chamfer, kabsch, make_T, rot_y, rotation_angle_deg, voxel_downsample
from face3d.heightmap import heightmap_stl, verify_roundtrip
from face3d.io_utils import read_ply, read_stl, write_ply, write_stl_binary
from face3d.meshing import check_mesh, cloud_to_stl, heightmap_to_solid
from face3d.registration import icp, ransac_rigid
from face3d.segmentation import clean_mask
from face3d.stereo import compute_disparity


def test_solid_is_watertight_and_outward():
    z = np.random.default_rng(0).random((12, 9)) + 0.5
    V, F = heightmap_to_solid(z, 0.7, 1.0)
    r = check_mesh(V, F)
    assert r["watertight"] and r["normals_outward"] and r["degenerate_triangles"] == 0
    # số tam giác mặt trên = 2(H-1)(W-1)
    nb = 2 * (12 + 9) - 4
    assert r["n_triangles"] == 2 * 11 * 8 + 2 * nb + nb


def test_stl_roundtrip(tmp_path):
    V, F = heightmap_to_solid(np.ones((4, 5)), 1.0, 1.0)
    tris = V[F]
    size = write_stl_binary(tmp_path / "a.stl", tris)
    assert size == 84 + 50 * len(tris)
    np.testing.assert_allclose(read_stl(tmp_path / "a.stl"), tris, atol=1e-5)


def test_ply_roundtrip(tmp_path):
    p = np.random.default_rng(1).normal(size=(100, 3))
    c = np.random.default_rng(2).integers(0, 255, (100, 3)).astype(np.uint8)
    write_ply(tmp_path / "a.ply", p, c)
    p2, c2 = read_ply(tmp_path / "a.ply")
    np.testing.assert_allclose(p, p2, atol=1e-5)
    assert (c == c2).all()


def test_kabsch_and_ransac_recover_transform():
    rng = np.random.default_rng(3)
    A = rng.uniform(-50, 50, (200, 3))
    T = make_T(rot_y(25), [5, -3, 10])
    B = apply_T(T, A)
    R, t = kabsch(A, B)
    assert rotation_angle_deg(R @ T[:3, :3].T) < 1e-6
    B_noisy = B.copy()
    B_noisy[:60] += rng.uniform(-40, 40, (60, 3))          # 30% ngoại lai
    T2, inl = ransac_rigid(A, B_noisy, thresh=2.0, iters=500)
    assert rotation_angle_deg(T2[:3, :3] @ T[:3, :3].T) < 0.1
    assert inl[60:].all()


def test_icp_refines_small_offset():
    rng = np.random.default_rng(4)
    u, v = np.meshgrid(np.linspace(-1, 1, 60), np.linspace(-1, 1, 60))
    dst = np.c_[60 * u.ravel(), 60 * v.ravel(), 20 * np.exp(-(u ** 2 + v ** 2) * 2).ravel() + 5 * u.ravel() ** 2]
    T = make_T(rot_y(4), [2, 1, -1.5])
    src = apply_T(np.linalg.inv(T), dst) + rng.normal(0, 0.05, dst.shape)
    T_est, info = icp(src, dst, np.eye(4), 60, (10, 5, 2))
    assert rotation_angle_deg(T_est[:3, :3] @ T[:3, :3].T) < 0.5
    assert info["rmse_mm"] < 0.3


def test_disparity_on_shifted_texture():
    rng = np.random.default_rng(5)
    tex = cv2.GaussianBlur((rng.random((200, 300)) * 255).astype(np.uint8), (3, 3), 0)
    shift = 20
    L = tex[:, :-shift]                     # L(x) = tex(x)
    R = tex[:, shift:]                      # R(x) = tex(x + shift) -> điểm tex(p): x_L - x_R = shift
    d = compute_disparity(L, R, "sgbm", 0, 48, 7)
    med = np.nanmedian(d[:, 60:])
    assert abs(med - shift) < 0.5


def test_clean_mask_keeps_largest_and_fills_holes():
    m = np.zeros((100, 100), np.uint8)
    cv2.circle(m, (50, 50), 30, 255, -1)
    cv2.circle(m, (50, 50), 5, 0, -1)       # lỗ (mắt)
    cv2.circle(m, (90, 10), 4, 255, -1)     # nhiễu nhỏ
    out = clean_mask(m, 3, 3)
    assert out[50, 50] == 255 and out[10, 90] == 0


def test_cloud_to_stl_scale(tmp_path):
    u, v = np.meshgrid(np.linspace(-40, 40, 160), np.linspace(-60, 60, 240))
    Z = 500 - 30 * np.exp(-(u ** 2 + v ** 2) / 800)
    pts = np.c_[u.ravel(), v.ravel(), Z.ravel()]
    rep, g = cloud_to_stl(pts, tmp_path / "f.stl", step_mm=1.0, target_height_mm=60)
    assert rep["watertight"] and rep["normals_outward"]
    assert abs(rep["face_height_mm"] - 60) < 1.5
    assert abs(rep["relief_depth_mm"] - 15) < 2      # 30 mm * (60 / 120)


def test_heightmap_week7_roundtrip(tmp_path):
    img = (np.random.default_rng(6).random((64, 64)) * 255).astype(np.uint8)
    r, _ = verify_roundtrip(img, tmp_path / "r.stl", 64, filter="none")
    assert r["vs_processed"]["rmse"] < 0.01 and r["vs_processed"]["ssim"] > 0.999
    rep, *_ = heightmap_stl(img, tmp_path / "l.stl", 64, mode="litho")
    assert rep["watertight"]


def test_chamfer_zero_for_identical():
    p = np.random.default_rng(7).random((300, 3))
    assert chamfer(p, p)["chamfer_mm"] == 0
    q, _ = voxel_downsample(p, 0.5)
    assert len(q) <= len(p)


@pytest.mark.skipif(not (Path(__file__).resolve().parent.parent / "data/synthetic/calib_params.npz").exists(),
                    reason="cần chạy `python main.py synth` + calibrate trước")
def test_pipeline_on_synthetic(tmp_path):
    from face3d.io_utils import load_config
    from face3d.pipeline import run_pipeline
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "data/synthetic")
    r = run_pipeline(root / "data/synthetic", tmp_path, cfg, verbose=False)
    assert r["valid_ratio"][0] > 0.8
    assert r["stl_3views"]["watertight"]
    assert r["gt_merged"]["chamfer_mm"] < r["gt_1view"]["chamfer_mm"]
    assert all(e["rot_err_deg"] < 5 for e in r["gt_registration"])


def test_phone_import_pairs_resizes_and_matches_calib_size(tmp_path):
    from face3d.phone_import import import_phone_photos
    rng = np.random.default_rng(8)
    for side in ("L", "R"):
        for sub, n in (("calib", 4), ("face", 3)):
            d = tmp_path / side / sub
            d.mkdir(parents=True)
            for i in range(n):
                cv2.imwrite(str(d / f"IMG_{i:04d}.jpg"), (rng.random((960, 1280, 3)) * 255).astype(np.uint8))
    sess = tmp_path / "sess"
    pairs, size = import_phone_photos(sess, tmp_path / "L/calib", tmp_path / "R/calib", "calib", 640, False)
    assert size == (640, 480) and len(pairs) == 4
    assert cv2.imread(str(sess / "calib/right_03.png")).shape == (480, 640, 3)
    # chụp bổ sung: đánh số tiếp, giữ kích thước cũ dù max_side khác
    import_phone_photos(sess, tmp_path / "L/calib", tmp_path / "R/calib", "calib", 2000, False)
    assert cv2.imread(str(sess / "calib/left_07.png")).shape == (480, 640, 3)
    _, vsize = import_phone_photos(sess, tmp_path / "L/face", tmp_path / "R/face", "views", 9999, False)
    assert vsize == (640, 480) and (sess / "views/R2.png").exists()
    (tmp_path / "L/face/IMG_0002.jpg").unlink()                      # thiếu 1 ảnh -> báo lỗi
    with pytest.raises(ValueError):
        import_phone_photos(sess, tmp_path / "L/face", tmp_path / "R/face", "views", 640, False)


def test_face_roi_is_seed_not_hard_crop():
    from face3d.segmentation import _apply_face_roi
    m = np.zeros((300, 300), np.uint8)
    cv2.ellipse(m, (150, 130), (80, 100), 0, 0, 360, 255, -1)        # mặt
    cv2.rectangle(m, (120, 220), (180, 299), 255, -1)                 # cổ
    cv2.circle(m, (20, 20), 15, 255, -1)                              # tay / vật màu da khác
    out, info = _apply_face_roi(m, (90, 60, 120, 120), {}, {})        # khung Haar hợp lý
    assert out[130, 75] and out[130, 225]                             # giữ 2 bên má ngoài khung
    assert not out[290, 150] and not out[20, 20]                      # cắt cổ, bỏ vùng khác
    out2, info2 = _apply_face_roi(m, (170, 90, 40, 40), {}, {})       # khung nhận nhầm (quá hẹp)
    assert "roi_rejected" in info2 and (out2 == m).all()


def test_config_and_calib_yaml_roundtrip(tmp_path):
    import yaml
    from face3d.calibration import export_calib_yaml, load_calib_yaml
    from face3d.io_utils import load_config, save_yaml
    cfg = load_config()
    save_yaml(tmp_path / "c.yaml", cfg, "ghi chú")
    assert yaml.safe_load(open(tmp_path / "c.yaml", encoding="utf-8")) == cfg      # khoá số giữ nguyên
    K = np.array([[800., 0, 320], [0, 800, 240], [0, 0, 1]])
    c = dict(K1=K, D1=np.zeros((1, 5)), K2=K, D2=np.zeros((1, 5)), R=np.eye(3), T=np.array([[-60.], [0], [0]]),
             E=np.eye(3), F=np.eye(3), R1=np.eye(3), R2=np.eye(3), P1=np.c_[K, np.zeros(3)],
             P2=np.c_[K, [-48000., 0, 0]], Q=np.eye(4), image_size=np.array([640, 480]), rms_stereo=0.3, n_pairs=18)
    c2 = load_calib_yaml(export_calib_yaml(c, tmp_path / "calib.yaml"))
    assert np.allclose(c2["P2"], c["P2"]) and c2["map1x"].shape == (480, 640) and c2["n_pairs"] == 18


def test_mono_pair_rectification_triangulates_with_doffs():
    """2 vị trí máy chụm 20° (doffs khác 0): Z = f*b/(d - doffs) phải cho lại đúng toạ độ 3D."""
    from face3d.geometry import make_T, rot_y
    from face3d.mono import pair_calib
    from face3d.stereo import disparity_to_pointmap, rect_doffs
    K = np.array([[650., 0, 300], [0, 650, 400], [0, 0, 1]])
    D = np.zeros(5)
    size = (600, 800)
    board = make_T(np.eye(3), [-60, 100, 470])                         # bàn cờ -> thế giới (= camera a)
    pivot = np.array([0, 0, 500.])
    Rc = rot_y(20)
    Cb = pivot + Rc @ (-pivot)
    T_b = make_T(Rc.T, -Rc.T @ Cb) @ board                             # bàn cờ -> camera b
    pc = pair_calib(K, D, size, board, T_b)
    assert abs(rect_doffs(pc)) > 50                                    # nắn chỉnh không zero-disparity
    rng = np.random.default_rng(9)
    X = np.c_[rng.uniform(-60, 60, 50), rng.uniform(-80, 80, 50), rng.uniform(430, 560, 50)]  # hệ camera a
    T_l = pc["T_left"] @ np.linalg.inv(board)                          # thế giới -> camera trái
    T_r = (T_b if pc["left"] == "a" else board) @ np.linalg.inv(board)
    def rect(Tc, R_, P_):
        Xc = X @ Tc[:3, :3].T + Tc[:3, 3]
        uv = cv2.projectPoints(Xc, np.zeros(3), np.zeros(3), K, D)[0]
        return cv2.undistortPoints(uv, K, D, R=R_, P=P_)[:, 0]
    l, r = rect(T_l, pc["R1"], pc["P1"]), rect(T_r, pc["R2"], pc["P2"])
    assert np.abs(l[:, 1] - r[:, 1]).max() < 1e-3                      # cùng hàng sau nắn chỉnh
    disp = np.full((800, 600), np.nan, np.float32)
    u, v = np.round(l[:, 0]).astype(int), np.round(l[:, 1]).astype(int)
    disp[v, u] = (l[:, 0] - r[:, 0]) + (u - l[:, 0])                  # bù phần làm tròn cột
    P = disparity_to_pointmap(disp, pc)[v, u]
    X_left = X @ T_l[:3, :3].T + T_l[:3, 3]
    assert np.abs(P - X_left).max() < 1.0
    assert np.abs(P[:, 2] - X_left[:, 2]).mean() < 0.5


@pytest.mark.skipif(not (Path(__file__).resolve().parent.parent / "data/synthetic_mono/views/V2.png").exists(),
                    reason="cần chạy `python main.py synth --mono` trước")
def test_mono_pipeline_on_synthetic(tmp_path):
    from face3d.io_utils import load_config
    from face3d.mono import run_mono
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "data/synthetic_mono", {"preprocess": {"clahe": True}})
    r = run_mono(root / "data/synthetic_mono", tmp_path, cfg, verbose=False)
    assert r["stl_3views"]["watertight"]
    assert all(e["rot_err_deg"] < 1.0 and e["trans_err_mm"] < 5 for e in r["gt_pose"].values())
    assert r["gt_merged"]["accuracy_mm"] < 2.5
    assert r["gt_merged"]["completeness_ratio_2mm"] > r["gt_1pair"]["completeness_ratio_2mm"]


def test_multiview_rubik_synthetic(tmp_path):
    """Khối lập phương 56 mm trên tờ marker, 3 vòng chụp: kích thước, thể tích và Chamfer phải gần đúng."""
    from face3d.io_utils import load_config
    from face3d.multiview import run_multiview
    from face3d.synthetic_mv import evaluate_cube, generate_rubik_dataset
    d = generate_rubik_dataset(tmp_path / "rubik", verbose=False, elevs=(15, 40, 80), counts=(8, 8, 4))
    cfg = load_config(d)
    cfg["multiview"]["step_mm"] = 1.0
    r = run_multiview(d, tmp_path / "out", cfg, verbose=False)
    assert r["n_used"] == r["n_images"] == 20
    assert r["mesh"]["watertight"] and r["mesh"]["normals_outward"]
    ev = evaluate_cube(r["_V"], r["_F"], 56.0, 20.0)
    assert ev["chamfer_mm"] < 2.0 and abs(ev["volume_err_pct"]) < 20
