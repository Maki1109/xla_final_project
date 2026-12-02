# Guide v2: ảnh 2D nhiều góc → mô hình 3D giống vật thật nhất

Viết lại sau khi đọc `Triển khai.pdf` (quy trình 7 bước) và `Đề tài Chuyển ảnh 2D sang mô hình 3D.pdf` (Phần A: heightmap, Phần B: visual hull / SfM). Vật thử nghiệm: **tấm nhựa vàng có 5 hốc** (tròn, vuông, lục giác, tam giác, đĩa lớn).

---

## 0. Vì sao bản STL trước chưa giống vật thật

| Nguyên nhân | Hậu quả | Cách sửa trong guide này |
|---|---|---|
| Chỉ dùng **1 ảnh**, 4 góc chỉnh phối cảnh chọn tay | Biên tấm lệch vài pixel | Dùng **nhiều ảnh**, vị trí máy tính tự động từ marker |
| **Thang mm giả định** (dài 200 mm, dày 20 mm) | Mọi kích thước chỉ đúng tỉ lệ | Marker in đúng kích thước, kiểm tra bằng thước kẹp |
| **Độ sâu hốc ước lượng** từ dải thành hốc | Sai vài mm | Đo độ sâu bằng **nhiều góc nhìn (plane-sweep)** |
| Hốc tách bằng **màu**, rồi lấy bao lồi | Biên hốc phình ra | Hốc lấy từ độ sâu hình học, không từ màu |
| Đĩa lớn coi là phẳng | Sai dạng | Đáy cong được đo bằng độ sâu từng điểm |
| Độ sáng ≠ độ sâu | Heightmap theo độ sáng không bao giờ ra đúng hình khối | Chỉ giữ làm **nhánh đối chứng** (Phần A) |

**Nguyên tắc để giống vật thật:** *đo hình học, đừng đoán từ độ sáng.* Mỗi ảnh phải biết chính xác máy đứng ở đâu và theo thang mm.

---

## 1. Tổng quan phương pháp (Phần B của đề tài + plane-sweep)

```
                     ┌──────────── ảnh có tờ marker (ArUco) ────────────┐
Bước 0: calib K,D ──►│ Bước 2: vị trí máy từng ảnh (solvePnP, mm)        │
                     └───────────────┬───────────────────────────────────┘
        Bước 3: mặt nạ vật ──► Bước 4a: Visual Hull (đục voxel)  ─► hình bao ngoài, thành bên
                                Bước 4b: Plane-sweep nhiều ảnh   ─► độ sâu hốc, mặt trên
                                         │
                       Bước 5: ghép  V = Hull ∩ {z ≤ h(x,y)}  ─► marching cubes
                                         │
                       Bước 6: làm trơn, kín, STL (mm)  ──► Bước 7: so với thước kẹp
```

| Bước trong `Triển khai.pdf` | Trong guide này |
|---|---|
| 0. Hiệu chỉnh camera | Hiệu chỉnh 1 điện thoại (`calibrate --single`) |
| 1. Thu nhận 3 góc | Chụp **3 vòng quanh vật**, 36–60 ảnh, có tờ marker |
| 2. Nắn chỉnh, tiền xử lý | Tính vị trí máy bằng marker; khử méo; CLAHE |
| 3. Khoanh vùng | Mặt nạ vật (HSV/GrabCut) |
| 4. Chiều sâu từng góc | Visual Hull + plane-sweep (thay StereoBM, vì máy tự do) |
| 5. Ghép góc | Không cần ICP: mọi ảnh đã chung hệ toạ độ của tờ marker |
| 6. Dựng lưới, STL kín | Marching cubes + kiểm tra `check_mesh` |
| 7. Đối chứng, đo đạc | Heightmap độ sáng, MiDaS, (tuỳ chọn COLMAP); đo bằng thước kẹp |

**Ghi chú về hiện trạng code:** đã có `calibrate --single`, `import`, `segmentation.py`, `meshing.py` (`check_mesh`, STL), `heightmap.py`, `depth_ai.py`, `view_stl.py`, và mới thêm `tools/make_marker_sheet.py`. **Chưa có** phần Bước 2, 4, 5 (định vị bằng marker, visual hull, plane-sweep): dự kiến viết trong `face3d/multiview.py` (mục 11).

---

## 2. Chuẩn bị (làm 1 lần)

### 2.1. Đo vật bằng thước kẹp (đây là "đáp án đúng")
Ghi vào `data/<vật>/session.yaml`:

| Số đo | Giá trị |
|---|---|
| Dài × rộng × dày tấm | ? × ? × ? mm (đo 3 chỗ, lấy trung bình) |
| Đường kính hốc tròn nhỏ | ? mm |
| Cạnh hốc vuông | ? mm |
| Cạnh hốc lục giác (đối cạnh) | ? mm |
| Cạnh đáy, chiều cao hốc tam giác | ? mm |
| Đường kính đĩa lớn, **độ sâu đĩa** | ? mm |
| **Độ sâu từng hốc** (que hoặc đuôi thước kẹp) | ? mm |
| Toạ độ tâm từng hốc tính từ mép trái | ? mm |

Mọi chỉ số sai số ở Bước 7 so với các số này. Đo kỹ và đo hai lần.

### 2.2. In tờ marker
```bash
python tools/make_marker_sheet.py          # -> docs/marker_sheet_A4.pdf / .png / .json
```
- 30 marker ArUco (`DICT_4X4_250`), cạnh 22 mm, bao quanh **vùng trống 218 × 134 mm** (vừa tấm 200 × 45 mm). Vật to hơn thì tăng giấy: `--paper 420 297` (A3).
- In **ở 100%**, tắt "fit to page". Giấy trắng mờ (không bóng).
- **Kiểm tra bằng thước kẹp:** đo cạnh một marker (phải 22,0 mm ± 0,2) và khoảng cách hai marker xa nhau. Nếu khác, nhập số đo thật vào `docs/marker_sheet_A4.json` hoặc in lại.
- Dán tờ giấy **phẳng** lên bìa cứng hoặc kính phẳng. Giấy nhăn hoặc cong là sai số trực tiếp.
- Đã thử mô phỏng: phát hiện 30/30 marker, sai số tái chiếu 0,63 px, vị trí máy khớp thật.

### 2.3. Bàn cờ hiệu chỉnh camera
- Dùng lại bàn cờ 9×6, **ô đã đo = 24,5 mm** (đã ghi trong `data/mot_may/session.yaml`).
- Dán lên bìa cứng phẳng.

### 2.4. Vật dụng
Chân máy hoặc giá đỡ điện thoại (dùng được tay nếu có marker, nhưng chân máy giữ nét tốt hơn); đèn bàn ×2 + giấy trắng làm tản sáng (hoặc ánh sáng cửa sổ gián tiếp); bình xịt mờ/phấn (xem 3.3); bàn xoay (tuỳ chọn, giúp chụp đều).

---

## 3. Chuẩn bị vật và cảnh

### 3.1. Dựng cảnh
```
        đèn tản sáng ─┐                        ┌─ đèn tản sáng
                      ▼                        ▼
           ┌────────────────────────────────────┐
           │ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣  (marker)      │
           │ ▣     ┌─ vật (tấm) ─┐         ▣    │   tờ marker nằm phẳng
           │ ▣     └─────────────┘         ▣    │   trên bàn, KHÔNG xê dịch
           │ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣                │
           └────────────────────────────────────┘
```
- Đặt vật **ở giữa vùng trống**, cách marker ≥ 10 mm. **Dán nhẹ vật xuống tờ giấy** (băng dính hai mặt, hoặc tack) để không xê dịch suốt buổi chụp.
- **Vật và tờ giấy không được động vào nhau sau khi bắt đầu chụp.** Bạn đi quanh bàn, không xoay vật.
- Nền bàn khác màu vàng (bàn gỗ nâu ổn). Tránh vật khác màu vàng đặt gần.

### 3.2. Ánh sáng (quan trọng không kém hình học)
- Bộ ảnh cũ có **bóng nắng gắt** ngang bàn: bóng đổ làm mặt nạ và độ sâu sai. Phải có **ánh sáng mềm, đều, từ hai phía**, tránh nắng trực tiếp.
- Đèn **đứng yên** suốt buổi chụp (không quay theo người chụp).
- Không có điểm loá bóng. Vật nhựa bóng → xem 3.3.

### 3.3. Tạo hoa văn để đo độ sâu (bắt buộc với vật trơn màu)
Tấm vàng **trơn đều màu**: thuật toán so khớp ảnh không có gì để bám, đặc biệt trong hốc. Cách xử lý (chọn một):
- **Phun sương mỏng bình xịt mờ/đen** hoặc **rắc bột (bột mì, tiêu xay mịn) rồi thổi nhẹ** để có chấm ngẫu nhiên, dày vừa phải (khoảng 1 chấm/2–3 mm²).
- **Chấm bút xoá bảng** (dễ lau) ngẫu nhiên khắp bề mặt và trong hốc.
- Hoặc **chiếu hoa văn** bằng máy chiếu nhỏ (vẫn cố định, không dời).

Phần hoa văn là **mô hình thật + hoa văn tạm thời**: kích thước vẫn là của vật, hoa văn chỉ giúp đo. Chụp **hai bộ**: (A) có hoa văn để đo độ sâu, (B) không hoa văn để lấy màu và đối chứng (nếu muốn).

---

## 4. Bước 0: hiệu chỉnh camera (làm lại cho đúng điều kiện chụp vật)

Lý do làm lại: ảnh vật sẽ chụp ở **cự ly gần** (25–35 cm), lấy nét gần. Với điện thoại, tiêu cự hiệu dụng đổi theo khoảng cách lấy nét, nên calib cần ở **cùng khoảng cách và cùng cài đặt**.

1. Dùng **đúng camera, ống kính và độ phân giải** sẽ dùng để chụp vật (ví dụ camera chính 1x, 1920×2560 hoặc độ phân giải gốc của máy). **Không chụp calib ở một độ phân giải rồi chụp vật ở độ phân giải khác** (nếu có, phải quy đổi K theo đúng tỉ lệ, không crop).
2. Khoá lấy nét (AF lock) ở khoảng cách chụp vật, khoảng 30 cm. Dùng chạm giữ lấy nét. Không đổi lại cho tới hết buổi chụp vật.
3. Chụp **25–30 ảnh bàn cờ 9×6** ở cự ly đó:
   - Bàn cờ phủ **đủ 12 vùng** khung hình (4 góc, 4 mép, giữa), mỗi vùng ≥ 2 ảnh.
   - Nghiêng 15–45° nhiều hướng. Mỗi ảnh một tư thế, không lặp.
   - Nét, không rung, bàn cờ phẳng.
4. Nhập và chạy:
   ```bash
   python main.py import --session data/<vật> --single <thư_mục_ảnh_bàn_cờ> --mode calib
   python main.py calibrate --session data/<vật> --single
   ```
5. **Đạt khi:** RMS < 0,5 px, bảng độ phủ 12/12 vùng, không ảnh nào sai số > 2–3 lần trung bình. Nếu phủ đủ, thử `dist_model: k1k2` (chấp nhận khi RMS không tệ đi và |k2| không phình to).
6. **Cất file** `camera_params.npz/.yaml` cùng với ghi chú: máy, ống kính, độ phân giải, khoảng cách lấy nét.

---

## 5. Bước 1: chụp ảnh vật

### 5.1. Quỹ đạo: 3 vòng quanh vật
Máy đi quanh vật theo vòng tròn, hướng vào tâm vật, ở các độ cao khác nhau:

| Vòng | Góc nhìn so với mặt bàn | Số ảnh | Để làm gì |
|---|---|---|---|
| 1 | **~25°** (thấp) | 16–24 (mỗi 15–22°) | Thành bên, biên dưới, hình bao ngoài |
| 2 | **~50°** | 16–24 | Mặt trên, thành trong hốc |
| 3 | **~75–85°** (gần thẳng đứng) | 8–12 | **Đáy hốc**, độ sâu, chi tiết mặt trên |

Tổng 40–60 ảnh. Khoảng cách 25–35 cm, **tấm choán 60–80% khung hình**. Mỗi ảnh đều phải thấy **ít nhất 6–8 marker rõ** (nếu che hết marker thì ảnh đó không dùng được).

Vòng 3 là vòng quan trọng nhất với tấm có hốc: chỉ khi nhìn gần thẳng xuống mới thấy đáy hốc. Chụp **vòng 3 kỹ nhất**.

### 5.2. Cài đặt máy
- Camera chính 1x, **định dạng JPEG** (iPhone: Cài đặt → Camera → Định dạng → Tương thích nhất), độ phân giải gốc.
- **Khoá lấy nét và phơi sáng** (đã khoá ở Bước 0); khoá cân bằng trắng nếu có. Tắt HDR, làm đẹp, chân dung, đèn flash, ổn định kỹ thuật số tuỳ máy (có thể làm méo).
- Hẹn giờ 2 giây hoặc nút âm lượng để tránh rung. **Không zoom số** (đổi tiêu cự = sai K).
- Ảnh phải **nét** trên mặt trên của vật (kiểm tra bằng cách phóng to trên máy).

### 5.3. Chụp có hoa văn / không hoa văn
Làm xong **bộ A** (có hoa văn) đủ 3 vòng, rồi **lau hoa văn** và chụp **bộ B** (sạch) nếu cần màu hoặc đối chứng.

### 5.4. Kiểm tra ngay tại chỗ
Xem lướt toàn bộ ảnh trên máy tính:
- Mọi ảnh thấy ≥ 6 marker; không nhoè; không loá.
- Vật **không dịch** giữa các ảnh (so ảnh đầu với ảnh cuối: vị trí tấm so với marker y hệt).
- Có ít nhất 10 ảnh ở vòng 3.

### 5.5. Chuyển ảnh
Cáp USB hoặc Google Drive (bản gốc). Không dùng Zalo/Messenger (nén ảnh, đổi kích thước).

```bash
python main.py import --session data/<vật> --single <thư_mục_ảnh_vật> --mode views
```
(Hiện lệnh `import --mode views` chỉ lấy 3 ảnh V0–V2. Cần mở rộng cho 40–60 ảnh, xem mục 11.)

---

## 6. Bước 2: vị trí máy từng ảnh (từ marker)

Với mỗi ảnh:
1. Đọc ảnh, **khử méo** bằng K, D từ Bước 0 (hoặc truyền D vào `solvePnP`).
2. `cv2.aruco.ArucoDetector` phát hiện marker; lấy 4 góc mỗi marker (làm chính xác dưới pixel bằng `cornerRefinementMethod`).
3. Ghép với toạ độ góc mm trong `marker_sheet_A4.json` (toạ độ gốc ở tâm giấy, x phải, y lên, **z ra khỏi mặt giấy**).
4. `cv2.solvePnP` (RANSAC nếu có ngoại lai) rồi tinh chỉnh `solvePnPRefineLM` → `R_k, t_k` (đơn vị **mm**).
5. **Loại ảnh** nếu: ít hơn 6 marker, sai số tái chiếu > 1 px, hoặc marker nghiêng quá (> 75° so với trục quang).

Kết quả: toàn bộ ảnh nằm trong **cùng một hệ toạ độ mm gắn với tờ giấy** (z = 0 là mặt giấy, z > 0 là phía trên). Không cần ICP, không cần biết góc quay bàn xoay.

**Kiểm tra:** in bảng `ảnh → số marker → sai số px → vị trí máy`; vẽ quỹ đạo máy (phải là 3 vòng gần tròn quanh tâm tờ giấy).

---

## 7. Bước 3: mặt nạ vật

- Vùng quan tâm: hộp quanh tâm tờ giấy (đã biết vị trí vật trong hệ mm → chiếu hộp 3D vào ảnh).
- Tách **tấm vàng**: ngưỡng HSV (vàng: H ≈ 20–38, S > 120, V > 120), `opening` rồi `closing`, giữ thành phần liên thông lớn nhất, lấp lỗ. Hoa văn đen/trắng trên vật có thể tạo lỗ → `fill holes` + `closing` lớn hơn.
- Vật không phải màu vàng: trừ nền theo màu (Lab) hoặc `GrabCut` với khung hộp.
- **Xem mắt từng mask** (làm lưới contact sheet). Mask sai làm hình bao sai trực tiếp.
- Quan trọng: mask **không được rộng hơn** vật. Nếu viền sáng/bóng làm mask rộng ra 1–2 px, co lại (`erode`) rồi đo kích thước mô hình so với thước kẹp để hiệu chỉnh.

---

## 8. Bước 4a: Visual Hull (hình bao ngoài)

Đúng B1 của đề tài, nhưng dùng pose từ marker thay cho bàn xoay:

1. Lưới voxel trong hệ tờ giấy, phủ vật + 5 mm lề: ví dụ x ∈ [−115, 115], y ∈ [−35, 35], z ∈ [0, 40] mm, **bước 0,5 mm** (khoảng 460×140×80 ≈ 5,2 triệu voxel). Dùng 0,25 mm nếu cần mịn hơn.
2. Với mỗi ảnh k: chiếu tâm voxel bằng `K [R_k|t_k]` (có méo) lên ảnh. Voxel **rơi ngoài mask** của ảnh k thì bị loại. (Voxel rơi ngoài khung ảnh: bỏ qua ảnh đó cho voxel này, đừng loại.)
3. Cắt `z ≥ 0` (mặt giấy).
4. Vì mask có sai số 1–2 px, dùng **bỏ phiếu mềm**: voxel được giữ nếu ≥ 95–98% ảnh nhìn thấy nó cho là "trong mask" (chịu được vài ảnh mask lỗi).

Hull cho **hình bao ngoài đúng**: chiều dài, rộng, dày, thành bên, góc, đĩa lớn nhìn từ ngoài. **Hull không thấy hốc**: các hốc ở mặt trên bị lấp đầy → cần Bước 4b.

---

## 9. Bước 4b: Plane-sweep, đo độ sâu hốc (thay cho "độ sáng → độ cao")

Đây là phần làm mô hình giống vật thật.

**Ý tưởng:** mặt trên của tấm là một **heightfield** `z = h(x, y)` so với tờ giấy. Với mỗi ô lưới (x, y) và mỗi độ cao thử z, điểm 3D (x, y, z) chiếu vào các ảnh. Nếu z đúng, điểm đó nhìn giống nhau ở mọi ảnh (cùng hoa văn). Chọn z cho độ giống nhau cao nhất.

Các bước:
1. Lưới (x, y) bước **0,25–0,5 mm** trong vùng vật; z thử từ 0 đến 1,3×dày, bước **0,1–0,25 mm** (≈ 150–250 mức).
2. Chọn **ảnh tham chiếu** ở vòng 3 (gần thẳng đứng), chiếu cửa sổ ảnh 9×9 quanh điểm chiếu.
3. Với mỗi z: chiếu (x, y, z) sang **các ảnh còn lại ở vòng 2 và 3** (vòng 1 quá nghiêng), lấy mẫu cửa sổ, tính **NCC** (hoặc ZNCC) với tham chiếu.
4. Chi phí = trung bình **K tốt nhất** trong các ảnh (K ≈ 4–6): bỏ ảnh bị che hoặc có phản chiếu.
5. `h(x,y) = argmax_z NCC`, nội suy dưới bước bằng parabol. Bỏ ô có NCC cao nhất < 0,6 hoặc đỉnh không rõ ràng ("không tin cậy").
6. Hậu xử lý: lọc median 5×5, lấp ô không tin cậy bằng nội suy từ ô lân cận **chỉ khi ô nhỏ**; ô lớn thì đánh dấu để nhìn.
7. Giới hạn trong **dấu chân** của hull (chiếu hull xuống mặt phẳng): ngoài tấm không tính.

**Điều kiện để chạy tốt:** có hoa văn (3.3), ánh sáng đều, đủ ảnh vòng 2 và 3, pose từ marker chính xác (< 1 px).
**Chỗ khó:** đáy hốc sâu và hẹp bị che bởi thành hốc ở góc nhìn nghiêng; vì thế vòng 3 (gần thẳng đứng) là then chốt. Thành thẳng đứng của hốc không đo được (hiện ra là bước nhảy trong h), ta chấp nhận bước nhảy sắc.

---

## 10. Bước 5 và 6: ghép, dựng lưới, STL kín

### 10.1. Ghép
Đối với mỗi voxel (x, y, z):
```
giữ  nếu  hull(x,y,z)  VÀ  ( z ≤ h(x,y) + ε   nếu ô (x,y) có h tin cậy,   hoặc hull(x,y,z) nếu không )
```
ε ≈ 0,3 mm. Tức hull cho hình bao, h(x, y) khoét hốc từ mặt trên xuống. Với vật không phải heightfield (có phần nhô ngang), hull vẫn đúng ở các vùng ngoài mặt trên.

### 10.2. Dựng lưới
1. Làm trơn nhẹ thể tích bằng Gaussian σ ≈ 0,7 voxel.
2. `skimage.measure.marching_cubes(vol, level=0.5, spacing=(bước, bước, bước))` → đỉnh theo mm.
3. **Đệm 1 lớp voxel rỗng quanh khối** để marching cubes tự đóng kín mặt đáy tại z = 0.
4. Làm trơn lưới nhẹ: Taubin (không co thể tích). **Không làm trơn mạnh**: sẽ bo tròn cạnh thật của tấm và hốc.
5. Giảm tam giác nếu > 500 nghìn (vertex clustering như `view_stl.py`), nhưng giữ bước ≤ 0,5 mm.
6. Kiểm tra bằng `meshing.check_mesh`: `watertight=True`, `normals_outward=True`, không cạnh hở, không tam giác suy biến.
7. Ghi STL nhị phân (mm). Xem bằng `python view_stl.py ...` và **mở thử trong MeshLab hoặc slicer (Cura/PrusaSlicer)** như yêu cầu Bước 6 của đề.

---

## 11. Việc cần viết thêm (code)

Hiện **chưa có** các hàm sau. Dự kiến `face3d/multiview.py`:

| Hàm | Việc |
|---|---|
| `load_marker_layout(json)` | đọc toạ độ góc marker |
| `view_pose(img, K, D, layout)` | Bước 2: phát hiện + `solvePnP` + sai số |
| `object_mask(img, cfg)` | Bước 3 |
| `visual_hull(poses, masks, K, D, bbox, step)` | Bước 4a (voxel, bỏ phiếu mềm) |
| `plane_sweep_height(poses, imgs, K, D, bbox, z_range, ...)` | Bước 4b (NCC) |
| `fuse_and_mesh(hull, h, step)` | Bước 5–6 (marching cubes, đệm đáy, STL) |
| `run_multiview(session, out_dir, cfg)` | gom lại; xuất `metrics.json` |

Mở rộng: `import --single --mode views` nhận N ảnh (hiện chỉ 3); CLI `run --multiview`. Thử trước bằng **dữ liệu tổng hợp**: dựng tấm có hốc ảo, render từ 3 vòng với pose biết trước, chạy pipeline để có sai số thật (như đã làm với khuôn mặt tổng hợp) rồi mới đụng vào ảnh thật.

---

## 12. Bước 7: đối chứng và đánh giá

### 12.1. Mô hình tham chiếu từ thước kẹp
Dựng bằng code một STL "CAD" của tấm từ số đo ở 2.1 (hộp có 5 hốc đúng vị trí, đường kính, độ sâu). Đây là **ground truth** nên đánh giá được **Chamfer** và **sai số từng chi tiết**, không chỉ đo chiều dài.

### 12.2. Các chỉ số
| Chỉ số | Cách đo | Mục tiêu |
|---|---|---|
| Dài/rộng/dày | so thước kẹp | ≤ 1 mm (≈ 0,5%) |
| Đường kính hốc, cạnh hốc | đo trên lát cắt ngang ở z = đỉnh − 1 mm | ≤ 1 mm |
| **Độ sâu từng hốc** | h(x,y) trong hốc so với thước | ≤ 1 mm |
| Vị trí tâm hốc | so thước | ≤ 1 mm |
| Chamfer (so với mô hình tham chiếu) | hai chiều, lấy mẫu bề mặt | ≤ 1 mm trung bình |
| **IoU mask tái chiếu** | chiếu mô hình lên từng ảnh, so mask; thêm kiểm tra ảnh **bỏ riêng ra không dùng** | > 0,97 |
| Sai số tái chiếu marker | từ Bước 2 | < 1 px |
| % ô heightfield tin cậy | từ Bước 4b | > 90% |
| Watertight, số tam giác, dung lượng, thời gian | `check_mesh`, `metrics.json` | kín |

### 12.3. So sánh các nhánh (đúng yêu cầu Bước 7 của đề)
| Nhánh | Mô tả | Kỳ vọng |
|---|---|---|
| **Hull + plane-sweep** (chính) | guide này | giống thật nhất |
| Hull đơn thuần | chỉ B1, không hốc | đúng khối, mất 5 hốc |
| Heightmap độ sáng (Phần A) | `heightmap` trên ảnh rút từ vòng 3 chỉnh phối cảnh | nổi sai chỗ, độ sâu sai |
| Vision AI (MiDaS) | `python main.py ai` | độ sâu tương đối, sai thang |
| (Tuỳ chọn) COLMAP / Meshroom | SfM + MVS làm đối chứng, đặt tỉ lệ bằng marker | đám mây dày; so Chamfer |

Cùng một bảng: kích thước, độ sâu hốc, Chamfer, thời gian. Phân tích **vì sao** heightmap độ sáng và AI không đo được độ sâu thật.

### 12.4. Thí nghiệm
- Số ảnh: 12 / 24 / 48 → IoU, Chamfer, sai số độ sâu.
- Có/không hoa văn → % ô tin cậy của plane-sweep.
- Có/không vòng 3 → độ sâu hốc.
- Bước voxel 1,0 / 0,5 / 0,25 mm → chi tiết, tam giác, thời gian.
- Có/không CLAHE trong NCC.

---

## 13. Xử lý sự cố

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| Ít marker được phát hiện | Ảnh mờ, loá, nghiêng quá, thiếu sáng | Chụp lại; tăng ánh sáng; marker lớn hơn (A3) |
| Sai số tái chiếu marker > 1 px | Giấy cong; K sai; ảnh bị crop/resize | In lại trên giấy phẳng; calib lại; nhập đúng độ phân giải |
| Mô hình lệch kích thước đều (ví dụ 3%) | Marker in sai tỉ lệ | Đo marker bằng thước kẹp, sửa JSON |
| Hull to hơn vật | Mask rộng; pose lệch | Co mask; kiểm tra pose |
| Hull có "gờ/vây" | Thiếu ảnh ở một hướng | Chụp bù hướng đó |
| h(x,y) nhiễu, nhiều ô không tin cậy | Không có hoa văn; ảnh rung | Thêm hoa văn (3.3); chụp lại nét |
| Đáy hốc sai | Thiếu ảnh vòng 3; thành hốc che | Chụp thêm ảnh gần thẳng đứng |
| Mô hình có răng cưa | Bước voxel to | Giảm bước, tăng σ làm trơn rất nhẹ |
| Hốc bị bo tròn góc | Làm trơn quá mạnh | Giảm σ, giảm số lần lặp Taubin |

---

## 14. Lộ trình công việc

| # | Việc | Thời gian | Ghi chú |
|---|---|---|---|
| 1 | Đo vật bằng thước kẹp, in + kiểm tra tờ marker | 0,5 giờ | điền bảng 2.1 |
| 2 | Calib lại camera ở cự ly ~30 cm (25–30 ảnh) | 0,5 giờ | RMS < 0,5, phủ 12/12 |
| 3 | Dựng cảnh, đèn, hoa văn | 0,5 giờ | |
| 4 | Chụp 3 vòng, 40–60 ảnh | 0,5–1 giờ | bộ A (hoa văn), bộ B (sạch) |
| 5 | Viết `multiview.py` + dữ liệu tổng hợp + test | 1,5–2 ngày | trước khi chạy ảnh thật |
| 6 | Chạy ảnh thật, kiểm tra từng bước | 0,5 ngày | |
| 7 | Nhánh đối chứng (heightmap, MiDaS, tuỳ chọn COLMAP) | 0,5 ngày | |
| 8 | Bảng đo, biểu đồ, báo cáo, demo | 1 ngày | |

---

## 15. Cần quyết định trước khi chụp
1. Bạn có sẵn thước kẹp không? (bắt buộc để có ground truth)
2. Bạn có thể phun/chấm hoa văn tạm thời lên tấm không? (nếu không được, độ chính xác độ sâu hốc sẽ thấp hơn, phải dựa nhiều hơn vào vòng 3 + thành hốc)
3. Tờ marker in A4 hay A3? (A4 đủ cho tấm 200 mm này)

**Điểm cốt lõi:** để giống vật thật, cần *marker ở mọi ảnh*, *hoa văn tạm thời trên vật trơn*, *vòng chụp gần thẳng đứng*, và *đo bằng thước kẹp làm đáp án*. Heightmap theo độ sáng giữ lại chỉ như nhánh đối chứng.
