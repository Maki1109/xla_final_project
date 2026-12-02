# Chuyển ảnh 2D sang mô hình 3D (STL)

Project cuối kỳ môn Xử lý ảnh. Chụp một vật từ nhiều góc bằng điện thoại, rồi dựng mô hình 3D dạng lưới
tam giác (file STL kín, in 3D được) từ các ảnh 2D. Báo cáo: [`main.tex`](main.tex).

Vật thử nghiệm chính trong báo cáo là **tấm nhựa vàng có 5 hốc** (đồ chơi xếp hình), dựng bằng
**ánh xạ độ cao (heightmap)** từ ảnh mặt trên đã nắn chỉnh phối cảnh. Repo còn có thêm một pipeline
tổng quát hơn cho vật bất kỳ, thử trên **khối Rubik**: đặt vật trên tờ marker ArUco, chụp nhiều góc, dựng
bằng **visual hull** (bản báo cáo riêng cho phần này là [`main_rubik.tex`](main_rubik.tex)).

## Cài đặt

```bash
pip install -r requirements.txt
```

Ảnh HEIC của iPhone cần `pillow-heif` để đổi sang JPEG (OpenCV không đọc được HEIC).

## 1. Tấm nhựa vàng: ánh xạ độ cao

Quy trình (chi tiết trong báo cáo): chọn 4 góc mặt trên, nắn chỉnh bằng homography (tỉ lệ dài/rộng tính từ ma trận
camera K), tách hốc bằng độ bão hòa màu HSV + Otsu, ước lượng độ sâu hốc từ dải thành nhìn thấy
`d = w / tan(θ)`, rồi dựng khối đặc kín và ghi STL.

```bash
python tools/run_plate.py \
    --image data/raw_360/<ảnh>.jpg \
    --calib data/mot_may/camera_params.npz \
    --quad 165,1058 1655,1007 1735,1305 135,1378 \
    --length-mm 200 --thickness-mm 20 --band-mm 6.6 \
    --out outputs/plate_360
```

- `--quad`: bốn góc mặt trên theo thứ tự trái-trên, phải-trên, phải-dưới, trái-dưới (pixel trong ảnh gốc).
- `--calib`: file `camera_params.npz` (K, image_size) từ lần hiệu chỉnh bàn cờ; K được tỉ lệ hóa theo cỡ ảnh.
- Đầu ra trong `--out`: `top_rectified.png`, `pocket_mask.png`, `plate_heightmap.stl`.
- Xem STL: `python view_stl.py outputs/plate_360/plate_heightmap.stl`.

Kết quả với ảnh đầu tiên của bộ 13 ảnh: tỉ lệ dài/rộng 4,48, góc nhìn lệch pháp tuyến 27,1°, tìm đúng 5 hốc,
độ sâu hốc ước lượng 12,9 mm, lưới kín 73.146 tam giác, 199,5 × 44 × 20 mm.

**Lưu ý:** kích thước thật của tấm chưa đo nên chiều dài 200 mm và bề dày 20 mm là **giả định**; mọi số đo mm
(kể cả độ sâu hốc) tỉ lệ theo hai giả định này. Mô hình mới dùng 1 trong 13 ảnh, biên hốc còn sai (méo, bị bo
tròn), một độ sâu chung cho cả 5 hốc, nên **chưa giống vật thật hoàn toàn** (xem phần Kết quả trong báo cáo).

## 2. Khối Rubik: visual hull trên tờ marker (mở rộng)

Tờ marker ArUco A4 cho tư thế máy ảnh của từng ảnh trong cùng một hệ tọa độ mm. Mỗi ảnh được tách vật
(màu Lab so với giấy, tinh chỉnh bằng GrabCut), rồi cắt khối voxel theo các mặt nạ.

```bash
python tools/make_marker_sheet.py                      # tạo tờ marker -> docs/marker_sheet_A4.{png,pdf,json}; in đúng 100%
python main.py calibrate --session data/rubik --single # hiệu chỉnh bằng bàn cờ -> camera_params.npz
python main.py run --multiview --session data/rubik    # ảnh trong data/rubik/views_mv/ -> outputs/rubik/object_hull.stl
```

Tham số của phiên (ghi đè `config/default.yaml`, mục `multiview`) đặt trong `data/rubik/session.yaml`, ví dụ:

```yaml
multiview:
  use_distortion: false   # ảnh iPhone đã sửa méo sẵn
  focal_px: 1950          # tiêu cự tự ước lượng từ ảnh tờ marker (ảnh rộng 1440 px)
  max_reproj_px: 8
  mask: {convex: true}    # vật lồi: lấp mặt trắng trùng màu giấy
  refine_masks: true      # GrabCut khởi tạo từ hull sơ bộ (cần cho ảnh góc thấp)
  top_plane: true         # vật có đỉnh phẳng: cắt phần thừa bằng quét mặt phẳng
```

Kết quả trên 49 ảnh Rubik thật: lưới kín, 62 × 57,5 × 57,5 mm (Rubik thật khoảng 56–57 mm mỗi cạnh), cạnh
và góc còn bo tròn. Trên dữ liệu giả lập có đáp án (khối 56 mm, có vòng chụp thấp): Chamfer ≈ 0,97 mm,
sai thể tích +0,7%.

Kiểm thử trên dữ liệu giả lập:

```bash
python main.py synth --multiview     # sinh data/synthetic_rubik (có ground truth)
pytest -q                            # gồm test_multiview_rubik_synthetic
```

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `main.tex`, `output/` | báo cáo (tấm nhựa vàng) và các hình; `rufrbr.png` là logo trang bìa |
| `main_rubik.tex` | báo cáo cho phần Rubik |
| `tools/run_plate.py` | chạy pipeline heightmap cho tấm nhựa |
| `tools/make_marker_sheet.py` | tạo tờ marker ArUco |
| `face3d/plate_heightmap.py` | nắn chỉnh homography, tách hốc, dựng khối cho tấm nhựa |
| `face3d/multiview.py` | pose từ marker, mặt nạ, visual hull, quét mặt phẳng, STL (Rubik) |
| `face3d/synthetic_mv.py` | dữ liệu giả lập Rubik có ground truth và hàm đánh giá |
| `face3d/meshing.py` | dựng lưới từ heightmap/voxel, kiểm tra kín, ghi STL |
| `face3d/calibration.py` | hiệu chỉnh máy ảnh bằng bàn cờ |
| `view_stl.py` | xem STL trong trình duyệt (xoay, phóng to) |
| `docs/` | tờ marker, bàn cờ, hướng dẫn chụp (`GUIDE_360_HEIGHTMAP.md`) |
| `config/default.yaml` | tham số mặc định |
| `tests/` | kiểm thử |

Các module còn lại trong `face3d/` (stereo, ghép đám mây điểm, vision AI) là mã từ giai đoạn đầu của dự án
(dựng khuôn mặt bằng stereo), không thuộc báo cáo này.

## Dữ liệu

Ảnh gốc, ảnh hiệu chỉnh và kết quả trung gian không nằm trong repo (`data/`, `outputs/` đã được bỏ qua).
Muốn chạy lại, đặt ảnh theo cấu trúc ở trên: ảnh tấm nhựa trong `data/raw_360/`, ảnh Rubik trong
`data/rubik/views_mv/`, ảnh bàn cờ để hiệu chỉnh trong `data/rubik/calib/`.

## Hạn chế

- Tấm nhựa: kích thước thật chưa đo, mới dùng 1/13 ảnh, bốn góc chọn tay, biên hốc chưa chính xác.
- Rubik: hiệu chỉnh bàn cờ RMS 1,435 px (chưa đạt < 1 px vì bàn cờ in không phẳng), tư thế máy ảnh còn nhiễu
  khoảng 3 px (giấy gợn), mới có 8 ảnh góc thấp, chưa đo thước kẹp để có sai số theo mm.
- `top_plane` và `convex` chỉ đúng với vật có đỉnh phẳng và lồi; vật có phần lõm (cục sạc) cần cách xử lý khác.
- Visual hull không biểu diễn được phần lõm và luôn lớn hơn hoặc bằng vật thật.
