# Báo cáo tiến độ – Dựng mô hình 3D (STL) từ ảnh chụp nhiều góc

Ngày: 02/12/2026 · Gói mã: `face3d` · Đối tượng hiện tại: khối Rubik 3×3

## 1. Mục tiêu và hướng đi

- Mục tiêu cuối: chụp một vật từ nhiều góc (360°) bằng điện thoại, dựng file STL giống vật thật nhất có thể, dùng được cho nhiều vật (bắt đầu từ Rubik, sau đó cục sạc).
- Lịch sử hướng đi:
  1. Hai camera stereo chụp mặt người → STL.
  2. Một điện thoại, chế độ "mono" cho mặt người.
  3. **Hiện tại:** chụp một vật đặt trên tờ marker ArUco, nhiều ảnh quanh vật, dựng bằng **visual hull** (cắt khối voxel theo mặt nạ từng ảnh). Phương pháp ánh xạ độ cao (heightmap) giữ lại làm nhánh so sánh (đã thử trên tấm "plate"; kết quả chưa giống vật thật).

## 2. Quy trình đã xây dựng (`face3d/multiview.py`)

| Bước | Nội dung | Trạng thái |
|---|---|---|
| 1. Tờ marker | `tools/make_marker_sheet.py` sinh tờ A4 (30 marker 22 mm, DICT_4X4_250, vùng trống 218×134 mm, in 100%) | Xong, đã in và dùng |
| 2. Pose camera | Phát hiện marker, `solvePnP` (IPPE) + tinh chỉnh LM, loại marker ngoại lai; hệ tọa độ mm gốc ở tâm tờ giấy | Xong |
| 3. Mặt nạ vật | So màu với giấy trong không gian Lab, loại nền bàn, bỏ marker, lấy thành phần chồng lên vùng đặt vật | Xong; có tùy chọn `convex` cho vật lồi |
| 3b. Tinh chỉnh mặt nạ | Hull sơ bộ từ ảnh có góc ≥ 30°, chiếu bóng vào mọi ảnh làm mồi GrabCut | **Mới**, bật bằng `refine_masks` |
| 4. Visual hull | Voxel carving hai tầng (2 mm → 0.5 mm), ngưỡng bỏ phiếu 0.98, giữ khối liên thông lớn nhất | Xong |
| 4b. Cắt mặt trên | Quét mặt phẳng z = const, chọn độ cao có màu khớp nhất giữa các ảnh, cắt phần hull thừa | **Mới**, bật bằng `top_plane`; chỉ cho vật có mặt trên phẳng |
| 5. Lưới STL | Gaussian σ 0.8 voxel, marching cubes, đóng đáy, kiểm tra kín (watertight) | Xong |
| 6. Tinh chỉnh bằng độ khớp màu từng voxel (`photo_refine`) | Đã viết, **không hiệu quả** vì mặt trên màu đồng nhất; để tắt | Không dùng |
| 7. Plane-sweep cho vùng lõm | Mới ở mức thiết kế trong guide | **Chưa làm** |

Lệnh chạy: `python main.py run --multiview --session data/rubik [--images DIR]`.
Dữ liệu giả lập: `python main.py synth --multiview` (có ground truth).

## 3. Kết quả kiểm chứng

### 3.1. Dữ liệu giả lập (có ground truth, khối 56 mm)
- Pose sai số 0,27 px, 20/20 ảnh dùng được.
- Có vòng chụp thấp 12°: chamfer ≈ 0,97 mm, sai thể tích +0,7%, cao hơn thật +3 mm.
- Bài test tự động `test_multiview_rubik_synthetic` (watertight, chamfer < 2 mm, sai thể tích < 20%) đã chạy đạt.
- Hausdorff còn một đỉnh ≈ 12 mm chưa xử lý.

### 3.2. Dữ liệu Rubik thật (49 ảnh: 41 ảnh góc 36–79° + 8 ảnh góc thấp 24–34°)

| Cấu hình | Kích thước (mm) | Thể tích (cm³) |
|---|---|---|
| 41 ảnh cao, chưa cắt mặt trên | 62 × 60 × 71,5 | 193 |
| 41 ảnh cao + cắt mặt trên | 62 × 60 × 57,5 | 178 |
| 49 ảnh, mặt nạ cũ | 62 × 60 × 46,5 | 75 (hỏng) |
| **49 ảnh + GrabCut + cắt mặt trên (hiện tại)** | **62 × 57,5 × 57,5** | **158** |

- Rubik thông thường khoảng 56–57 mm mỗi cạnh (thể tích ≈ 180 cm³). Chiều cao 57,5 mm khớp; mặt cắt ngang đo được 57,3 × 61,1 mm, xoay khoảng 12° so với trục tờ marker.
- Mô hình kín (watertight), 169.188 tam giác, thời gian chạy khoảng 1 phút 47 giây.
- File: `outputs/rubik/object_hull.stl` (xem bằng `python view_stl.py outputs/rubik/object_hull.stl`).
- Mức giống vật thật: **đúng khối hộp và đúng kích thước chính**, nhưng cạnh/góc bị bo tròn, mặt hơi gồ ghề, chưa có màu hay hoa văn nhãn dán. Chưa đo độ lệch so với hình hộp chuẩn bằng số.

## 4. Hiệu chỉnh camera

- Ảnh bàn cờ 9×6, ô 24,5 mm (đã đo 10 ô = 245 mm). 25 ảnh HEIC chuyển sang JPEG, thu về 1440×2560.
- Mô hình `k1k2`, bỏ 5 ảnh xấu nhất (lưu ở `data/rubik/calib_rejected/`): RMS **1,435 px** (chưa đạt mục tiêu < 1 px), fx ≈ 1863, fy ≈ 1870.
- Nguyên nhân RMS cao: tờ bàn cờ in đặt trên da có nếp gấp nên không phẳng. Bỏ tới 10 ảnh RMS vẫn 1,24.
- Phát hiện quan trọng khi chạy trên ảnh thật:
  - Ảnh iPhone (HEIC) đã được máy sửa méo, nên áp hệ số méo từ calib làm sai số marker tăng (2,6 → 4,8 px). Hiện **tắt khử méo** (`use_distortion: false`).
  - Tiêu cự tự hiệu chỉnh từ 41 ảnh tờ marker ≈ 1950–1975 px, cao hơn calib bàn cờ (1863). Hiện dùng `focal_px: 1950`.
  - Tờ marker in cũng hơi gợn: sai số homography ≈ 3 px (≈ 0,3 mm). Ngưỡng `max_reproj_px` nâng lên 8.
- Các thiết lập trên nằm trong `data/rubik/session.yaml`.

## 5. Các vấn đề đã gặp và cách xử lý

| Vấn đề | Nguyên nhân | Xử lý |
|---|---|---|
| Toàn bộ ảnh thật bị loại | Ngưỡng sai số 1,5 px chỉnh theo ảnh giả lập | Nâng lên 8 px |
| Hull mất phần thân, đáy bị cắt ở 8 mm | Mặt trắng của Rubik trùng màu giấy → mặt nạ thủng | Tùy chọn `mask.convex` (bao lồi) |
| Hull cao 71,5 mm | Ảnh chỉ có góc ≥ 36°, không cắt được đỉnh | `top_plane_cut` → 57,5 mm |
| Thêm ảnh góc thấp làm hull co còn 46 mm | Nền phòng lộn xộn làm mặt nạ sai (đỉnh khối đè lên ghế, tủ) | Tinh chỉnh mặt nạ bằng GrabCut từ hull sơ bộ |
| `photo_refine` không cắt được đỉnh | Mặt trên màu xanh đồng nhất, màu luôn khớp | Bỏ, dùng quét mặt phẳng |
| Không đọc được HEIC | cv2/ffmpeg không hỗ trợ | Dùng `pillow-heif` (bạn đã cài; side effect: Pillow 13.0, cảnh báo xung đột với streamlit/rich) |

## 6. Hạn chế hiện tại

1. Pose còn nhiễu ≈ 3 px (giấy gợn, tờ marker đặt trên thùng carton) → cạnh đứng lồi lõm, cạnh trên bo.
2. Ảnh góc thấp bạn gửi chỉ 718×1276 px (bị nén khi gửi) và phải phóng 2 lần → viền kém sắc.
3. Ảnh góc thấp mới 8 ảnh, tập trung ở 24–34°; chưa có vòng 10–15° đều quanh vật.
4. RMS calib bàn cờ 1,435 px chưa đạt; tiêu cự tự hiệu chỉnh lệch ≈ 5% so với calib bàn cờ (chưa xác định giá trị nào đúng hơn; hull ít nhạy với giá trị này).
5. `top_plane` và `convex` chỉ đúng với vật có đỉnh phẳng và lồi. Cục sạc (có phần lõm, đầu cắm) cần cách xử lý khác.
6. Chưa có màu/texture, chưa có bước plane-sweep cho phần lõm.
7. Chưa có số đo định lượng trên dữ liệu thật (chưa có ground truth ngoài kích thước ước lượng).

## 7. Việc cần làm tiếp (đề xuất theo thứ tự ưu tiên)

1. **Chụp lại dữ liệu tốt hơn:** ảnh gốc 2268×4032, tờ marker dán phẳng lên mặt cứng, 12–16 ảnh góc 10–25° đều quanh vật + 20–30 ảnh góc cao; giữ nguyên vị trí vật và tờ giấy trong lúc chụp.
2. **Calib lại** bằng bàn cờ dán phẳng lên mặt cứng, ≥ 10 ảnh nghiêng 35–45°, để RMS < 1 px và chốt tiêu cự.
3. **Đo định lượng:** đo thật cạnh khối Rubik bằng thước cặp, so với STL; báo cáo sai số theo mm.
4. **Làm mượt cạnh:** giảm bo tròn (sigma nhỏ hơn hoặc làm mịn sau marching cubes có bảo toàn cạnh), có thể cắt theo mặt phẳng thân khối.
5. **Chuyển sang cục sạc:** đánh giá riêng mặt nạ (vật tối/bóng, có phần lõm), tắt `convex`, triển khai plane-sweep.
6. **Tô màu/texture** từ ảnh gốc lên mô hình (nếu cần cho báo cáo).
7. **Cập nhật tài liệu:** sửa `docs/GUIDE_360_HEIGHTMAP.md` (vòng góc thấp 10–15°, tùy chọn mới, tắt khử méo với ảnh iPhone) và hướng dẫn chạy `main.py`; thêm chế độ multiview vào `app.py`/`experiments`; kiểm tra lại streamlit sau khi nâng Pillow.

## 8. Danh sách file chính

- Mã: `face3d/multiview.py`, `face3d/synthetic_mv.py`, `face3d/plate_heightmap.py`, `tools/make_marker_sheet.py`, `main.py`, `tests/test_core.py`
- Cấu hình: `config/default.yaml` (mục `multiview`), `data/rubik/session.yaml`
- Tờ marker: `docs/marker_sheet_A4.pdf/.png/.json`
- Dữ liệu Rubik: `data/rubik/views_mv/` (49 ảnh), `data/rubik/calib/`, `data/rubik/camera_params.npz`, `data/rubik/calib_report.md`
- Kết quả: `outputs/rubik/object_hull.stl`, `outputs/rubik/metrics.json`, `outputs/rubik/masks/`
