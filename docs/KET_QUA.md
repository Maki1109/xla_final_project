# Kết quả thí nghiệm (dữ liệu tổng hợp có ground truth)

> Mọi số liệu dưới đây đo trên **dữ liệu tổng hợp** (`python main.py synth`, seed 0), nơi
> biết chính xác hình dạng thật. Khi có ảnh chụp thật, chạy lại
> `python main.py experiments --session data/<phiên>` để có số liệu thật (các chỉ số cần
> ground truth như Chamfer sẽ không có, nhưng % pixel hợp lệ, sai số kích thước so với thước kẹp,
> số tam giác, dung lượng và thời gian vẫn đo được).
> Bảng đầy đủ: `outputs/experiments/summary.md`, `stereo_grid.csv`, `methods.csv`.

## Bước 0: Hiệu chỉnh

| Chỉ số | Giá trị |
|---|---|
| Số cặp bàn cờ dùng được | 18/18 |
| RMS tái chiếu (trái / phải / stereo) | 0.075 / 0.074 / 0.076 px (yêu cầu < 1 px) |
| Baseline ước lượng / thật | 60.00 / 60.00 mm |
| Lệch hàng sau nắn chỉnh | 0.06 px |

## Bước 3: Tách da mặt (IoU với mặt nạ thật, ảnh chính diện)

YCrCb ≈ HSV ≈ 0.96–0.97, Otsu trên kênh Cr ≈ 0.79–0.85 (Otsu lấn ra nền).

## Thí nghiệm 1: Trong cùng thuật toán stereo

| Cấu hình | % pixel hợp lệ | Chamfer 1 góc (mm) | Chamfer 3 góc (mm) | Độ phủ <2 mm, 3 góc | Sai số góc ghép |
|---|---|---|---|---|---|
| BM, không lọc | 28.4 | 4.69 | 3.89 | 42% | 19.5° (ghép hỏng) |
| BM + Gaussian | 55.8 | 3.79 | 1.91 | 68% | 2.0° |
| BM + Bilateral | 49.5 | 4.07 | 2.48 | 59% | 8.7° |
| SGBM, không lọc | 91.7 | 3.10 | 1.79 | 76% | 2.0° |
| **SGBM + CLAHE** | **93.9** | **2.71** | **1.18** | **90%** | **0.7°** |
| SGBM + Gaussian + CLAHE | 94.0 | 2.82 | 1.35 | 88% | 1.0° |
| SGBM + Bilateral | 87.1 | 4.17 | 2.70 | 55% | 2.3° |

Nhận xét:
- **SGBM vượt trội BM** về độ phủ (≈ 92% so với 28–56%). BM chỉ so khớp cục bộ nên
  bỏ trống vùng da ít kết cấu. Với BM, làm trơn Gaussian gần như *nhân đôi* số pixel hợp lệ.
- **CLAHE có lợi cho SGBM** (Chamfer 3 góc 1.79 → 1.18 mm) vì tăng tương phản cục bộ của vân
  da. Với BM thì CLAHE làm giảm số pixel hợp lệ.
- **Bilateral không tốt hơn Gaussian ở đây**: bộ lọc giữ biên nên giữ luôn nhiễu cảm biến
  ở vùng da phẳng, và xoá bớt vân da mà stereo cần.
- **1 góc → 3 góc**: Chamfer giảm 35–55%, độ phủ tăng 20–30 điểm phần trăm. Sai số chiều rộng
  mặt giảm từ ≈ −23 mm xuống ≈ −1…−4 mm, vì 1 góc không nhìn thấy hai bên má và mang tai.
- Lọc hậu kỳ disparity (median / bilateral) thay đổi rất ít (1.71–1.79 mm), vì kiểm tra trái-phải
  và lọc speckle đã loại phần lớn gai nhọn.

## Thí nghiệm 2: Giữa các phương pháp (ảnh chính diện)

| Phương pháp | Thang đo thật | RMSE độ sâu* (mm) | SSIM | Chamfer* (mm) | Độ phủ <2 mm | Tam giác | Thời gian |
|---|---|---|---|---|---|---|---|
| Heightmap (1 ảnh) | không | 15.2 | 0.94 | 14.5 | 7% | 61k | 0.3 s |
| Stereo 1 góc | có (mm) | 4.1 | 0.99 | 3.4 | 48% | 188k | 6.7 s** |
| Stereo 3 góc | có (mm) | 2.6 | 0.99 | 2.8 | 72% | 205k | 6.7 s** |
| Vision AI (MiDaS) | không | chưa chạy (cần tải mô hình) | | | | | |

\* Heightmap và AI chỉ cho độ sâu tương đối, nên mọi phương pháp đều được căn scale + shift theo
ground truth trước khi đo, để so sánh công bằng. Stereo còn cho kích thước thật mà không cần căn.
\*\* Thời gian của cả pipeline 3 góc (phần lớn là Haar cascade và dựng lưới).

**Heightmap** cho bề mặt "đúng ảnh" nhưng sai hình khối: độ sáng phụ thuộc màu da, tóc,
lông mày, ánh sáng, chứ không phụ thuộc độ sâu. Lông mày tối thành rãnh sâu, má sáng thành
gò cao. Đây là lý do cần stereo (hoặc AI) để có hình khối thật.

## Thí nghiệm phần A (heightmap, ảnh chân dung mẫu)

| Độ phân giải | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| Số tam giác | 2,294 | 8,694 | 33,782 | 133,110 |
| Dung lượng (MB) | 0.11 | 0.43 | 1.69 | 6.66 |

Số tam giác ≈ 2(H−1)(W−1) + thành bên + đáy, tăng theo bình phương cạnh.
Độ gồ ghề bề mặt: không lọc 0.44 → bilateral 0.29 → Gaussian 0.13.
Kiểm chứng tuần 7 (STL 64×64 → đọc lại → z-buffer): RMSE = 0.0001, SSIM = 1.000.
