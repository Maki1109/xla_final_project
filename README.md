# face3d: Chuyển ảnh 2D sang mô hình 3D khuôn mặt

Project cuối kỳ môn Xử lý ảnh. Dựng mô hình 3D khuôn mặt **in được (STL kín)** từ ảnh
2D bằng **hệ stereo 2 camera, chụp ở 3 góc** (chính diện, quay trái, quay phải). Có 2
nhánh đối chứng: **Heightmap** (độ sáng → độ cao) và **Vision AI** (MiDaS / Depth Anything).

Code bám theo đúng *quy trình 7 bước* trong `Triển khai.pdf` và phần A/B của
`Đề tài Chuyển ảnh 2D sang mô hình 3D.pdf`.

## Cài đặt

```bash
pip install -r requirements.txt
```

Chỉ cần NumPy, OpenCV, SciPy, scikit-image. **Không cần Open3D**: ICP, RANSAC,
Kabsch, lọc ngoại lai, ước lượng pháp tuyến, Chamfer, ghi STL/PLY đều tự cài trong `face3d/`.

## Chạy nhanh (không cần camera)

Chưa có phần cứng thì dùng **dữ liệu tổng hợp có ground truth**: một hệ stereo ảo
(f = 800 px, baseline 60 mm, camera phải hơi chụm vào), 18 cặp ảnh bàn cờ, và một đầu
người giả lập (mũi, hốc mắt, môi, cằm, tóc, vân da) chụp ở 0°, +30°, −30°.

```bash
python main.py synth --out data/synthetic          # sinh dữ liệu (khoảng 2 phút)
python main.py calibrate --session data/synthetic  # Bước 0
python main.py run --session data/synthetic        # Bước 2-6 -> outputs/synthetic/
python main.py experiments --session data/synthetic --image data/sample_portrait.png   # Bước 7
streamlit run app.py                               # demo giao diện
pytest -q                                          # kiểm thử
```

## Chạy với 2 camera thật

1. Cố định 2 webcam song song trên giá, cách nhau 6–10 cm, **tắt tự lấy nét**.
   Sửa `config/default.yaml` → `capture.left_cam/right_cam`, và `calibration.pattern/square_mm`
   theo bàn cờ đã in (số góc **trong**, cạnh ô tính bằng mm).
2. Chụp bàn cờ (15–20 cặp, nghiêng nhiều góc, ở khoảng cách đặt mặt):
   `python main.py capture --session data/nhom1 --mode calib`
3. Hiệu chỉnh: `python main.py calibrate --session data/nhom1`. Sai số tái chiếu phải < 1 px.
4. Chụp 3 tư thế, phông nền trơn, ánh sáng đều:
   `python main.py capture --session data/nhom1 --mode views`
5. (Tuỳ chọn) tạo `data/nhom1/session.yaml` để ghi đè tham số, ví dụ:
   ```yaml
   stereo: {depth_range_mm: [400, 800]}        # khoảng cách mặt - camera
   reference_dims_mm: {width_mm: 142, height_mm: 188}   # số đo thước kẹp
   ```
6. `python main.py run --session data/nhom1 [--filter bilateral --clahe --matcher sgbm --target-height 80]`

## Chạy với 2 điện thoại (thay webcam)

Kẹp 2 điện thoại **cùng hướng** (nên để dọc) lên 1 thanh cứng. Dùng camera chính 1x, khoá lấy nét và
phơi sáng, tắt chế độ làm đẹp, chân dung, ban đêm. Chụp ảnh JPEG (iPhone: định dạng "Tương thích nhất").
Copy ảnh máy trái vào `phone_L/`, máy phải vào `phone_R/`, mỗi lần chụp 1 thư mục con:

```bash
python main.py import --session data/nhom1 --left phone_L/calib --right phone_R/calib --mode calib
python main.py calibrate --session data/nhom1
python main.py import --session data/nhom1 --left phone_L/face --right phone_R/face --mode views
python main.py run --session data/nhom1 --clahe
```
`import` ghép cặp theo thứ tự tên file, thu nhỏ cạnh dài về 1600 px (`--max-side`), và đưa ảnh mặt về
đúng kích thước ảnh hiệu chỉnh. Hãy kiểm tra bảng ghép cặp mà lệnh in ra.

## Chạy với 1 điện thoại (máy di chuyển 3 vị trí)

Mặt đứng yên (tựa đầu vào tường). Máy chụp ở 3 vị trí: chính diện, rồi đi vòng sang trái và sang phải.
Một **bàn cờ nhỏ** (`docs/chessboard_7x5_20mm_scene.pdf`) đặt cố định trên giá ngay dưới cằm, có mặt
trong cả 3 ảnh: `solvePnP` cho biết máy đã dịch chuyển bao nhiêu mm. Nhờ đó mỗi cặp (chính diện,
nghiêng) thành một cặp stereo có thang đo thật, và các đám mây điểm tự chung hệ toạ độ.

```bash
python main.py synth --mono                                    # thử trước: dữ liệu tổng hợp
python main.py run --session data/synthetic_mono --mono --clahe

python main.py import --session data/mot_may --single phone/calib --mode calib   # 15-20 ảnh bàn cờ 9x6
python main.py calibrate --session data/mot_may --single                         # -> camera_params.npz
python main.py import --session data/mot_may --single phone/face --mode views    # 3 ảnh -> V0, V1, V2
python main.py run --session data/mot_may --mono --clahe                         # -> face_mono_*.stl
```

## Xuất file cấu hình

```bash
python main.py export --session data/nhom1 [--clahe --matcher sgbm ...]
```
- `data/nhom1/config_effective.yaml`: cấu hình hiệu lực (`default.yaml` ← `session.yaml` ← tham số dòng lệnh).
- `data/nhom1/calib_params.yaml`: K, D, R, T, E, F, R1/R2, P1/P2, Q, RMS và baseline, theo định dạng
  `cv2.FileStorage`. Lệnh `calibrate` cũng tự ghi file này. Đọc lại bằng `face3d.calibration.load_calib_yaml`.
- Mỗi lần `run` cũng ghi `outputs/<phiên>/config_used.yaml`. Muốn chạy lại y hệt thì copy file này thành `session.yaml`.

## Cấu trúc & phân công

| Bước | Module | Người phụ trách | Nội dung |
|---|---|---|---|
| 0 | `face3d/calibration.py` | TV1 | `calibrateCamera` + `stereoCalibrate` + `stereoRectify` → `calib_params.npz` |
| 1 | `face3d/capture.py` | TV1 | grab/retrieve đồng thời 2 camera → `L0..L2`, `R0..R2` |
| 2 | `face3d/preprocess.py` | TV1 | nắn chỉnh epipolar, ảnh xám, Gaussian/Bilateral, CLAHE, gamma |
| 3 | `face3d/segmentation.py` | TV1 | Haar cascade (mặt thẳng + nghiêng), ngưỡng YCrCb/HSV/Otsu, opening/closing, thành phần liên thông lớn nhất → `mask_k.png` |
| 4 | `face3d/stereo.py` | TV2 | StereoBM/SGBM, kiểm tra trái-phải, lọc median/bilateral, Z = f·b/d → `pcd_*.ply` |
| 5 | `face3d/registration.py` | TV2 | SIFT + Lowe ratio + RANSAC/Kabsch 3D-3D (căn thô), ICP point-to-plane (căn tinh), voxel + lọc ngoại lai → `face_merged.ply` |
| 6 | `face3d/meshing.py` | TV2 | lưới đều H×W, 2 tam giác/ô, đáy + thành bên (watertight), kiểm tra pháp tuyến → `.stl` |
| 7 | `face3d/heightmap.py`, `depth_ai.py`, `metrics.py`, `experiments.py`, `app.py` | TV3 | nhánh đối chứng, đo đạc, biểu đồ, demo |
| – | `face3d/synthetic.py` | cả nhóm | dữ liệu tổng hợp có ground truth |

Kết quả của một lần `run` (trong `outputs/<phiên>/`):

```
rectified/  pre/  masks/mask_{0,1,2}.png  disparity/
pcd_front.ply  pcd_left.ply  pcd_right.ply  face_merged.ply
face_stereo_1view.stl  face_stereo_3views.stl  metrics.json
```

## Các điểm kỹ thuật chính

- **Đơn vị mm thật**: thang đo lấy từ cạnh ô bàn cờ (Bước 0), đi qua baseline `b`
  vào công thức `Z = f·b/d`. `--target-height` co giãn đều nếu muốn in nhỏ lại.
- **Dải disparity tự động** từ `depth_range_mm`: `d ∈ [f·b/Zmax, f·b/Zmin]`.
- **Kiểm tra trái-phải**: chạy matcher trên cặp ảnh lật ngang để có disparity ảnh phải,
  loại pixel lệch quá 1,5 px (vùng che khuất, vùng thiếu kết cấu).
- **SIFT trên da mặt**: da mịn ít đặc trưng nên áp CLAHE trước khi dò. Trên dữ liệu tổng hợp,
  số cặp khớp tăng từ 13 lên khoảng 45, sai số góc của RANSAC còn khoảng 1°. Nếu vẫn không đủ inlier, code
  chuyển sang *ICP đa khởi tạo*: thử nhiều góc quay quanh trục đứng đi qua tâm đầu.
- **Lưới kín**: mặt trên có pháp tuyến +z (thứ tự đỉnh `a,c,b` / `b,c,d`). Thành bên
  đi theo vòng biên ngược chiều kim đồng hồ, đáy là hình quạt quanh tâm (không có
  cạnh chữ T). `check_mesh` xác nhận mỗi cạnh dùng đúng 2 lần, ngược chiều nhau, và thể tích có dấu > 0.
- **Kiểm chứng kiểu tuần 7**: tạo STL 64×64, đọc lại, z-buffer các đỉnh mặt trên rồi so với
  ảnh: RMSE ≈ 1e-4, SSIM ≈ 1.0.

## Nhánh B: Vision AI (tuỳ chọn)

```bash
python main.py ai --image anh.jpg --model midas_small      # torch.hub, tải mô hình lần đầu
python main.py ai --image anh.jpg --model depth_anything   # cần: pip install transformers
```
Không tải được mô hình (mất mạng, thiếu thư viện) thì `experiments` tự bỏ qua nhánh này.
Muốn tắt hẳn thì thêm `--no-ai`.

## Kết quả trên dữ liệu tổng hợp

Xem `outputs/experiments/summary.md` và các biểu đồ `chart_*.png`, đã tổng hợp trong
[`docs/KET_QUA.md`](docs/KET_QUA.md).

## Hạn chế / lưu ý khi chụp thật

- Da thật mịn hơn vân da tổng hợp, nên tỷ lệ pixel hợp lệ của StereoBM sẽ thấp. Nên dùng SGBM,
  bật CLAHE, hoặc thử trước trên vật mẫu có hoa văn (như tài liệu gợi ý).
- Phông nền không được trùng màu da. Ánh sáng đều, tránh bóng loáng.
- Kết quả là **phù điêu nửa mặt trước** (trán → cằm → mang tai) đặt trên tấm đế, không phải đầu 360°.
- Mặt phải đứng yên giữa 2 lần bấm của cùng một cặp ảnh. Hai camera được grab gần đồng thời,
  nhưng webcam USB không có đồng bộ phần cứng.
