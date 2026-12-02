"""face3d - Dựng mô hình 3D khuôn mặt từ ảnh 2D (stereo 2 camera, 3 góc nhìn).

Các module tương ứng với quy trình 7 bước trong "Triển khai.pdf":

    Bước 0  calibration.py    Hiệu chỉnh hệ 2 camera (bàn cờ)
    Bước 1  capture.py        Thu nhận 3 cặp ảnh (L0,R0), (L1,R1), (L2,R2)
    Bước 2  preprocess.py     Nắn chỉnh epipolar + lọc / CLAHE / gamma
    Bước 3  segmentation.py   Haar cascade + ngưỡng màu da + hình thái học
    Bước 4  stereo.py         StereoBM / StereoSGBM -> đám mây điểm (mm)
    Bước 5  registration.py   SIFT + RANSAC (căn thô) + ICP (căn tinh)
    Bước 6  meshing.py        Lưới tam giác kín (watertight) -> STL nhị phân
    Bước 7  heightmap.py      Nhánh A: độ sáng -> độ cao
            depth_ai.py       Nhánh B: MiDaS / Depth Anything
            metrics.py        RMSE, SSIM, Chamfer, % pixel hợp lệ ...
            experiments.py    Bảng so sánh + biểu đồ

    synthetic.py  Sinh dữ liệu tổng hợp có ground truth (bàn cờ + đầu người
                  giả lập) để kiểm thử toàn bộ pipeline khi chưa có phần cứng.
"""

__version__ = "1.0.0"
