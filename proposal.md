# HIGHWAYGUARD AI
**Hệ thống giám sát an toàn giao thông và cảnh báo nguy cơ va chạm trên cao tốc sử dụng camera chuyển động**  
*(Bản đề cương chốt — Học phần Hệ thống Giao thông Thông minh - ITS)*

---

## 1. Giới thiệu & Bài toán cần giải quyết
**HighwayGuard AI** là hệ thống hỗ trợ giám sát an toàn giao thông trên đường cao tốc, sử dụng dữ liệu hình ảnh từ camera hành trình (dashcam) gắn trên phương tiện đang di chuyển để nhận diện, theo dõi và phân tích các phương tiện xung quanh.

Khi di chuyển ở tốc độ cao ($80\text{--}120\text{ km/h}$), việc đánh giá khoảng cách, tốc độ tiếp cận và tình huống xe cắt mặt hoàn toàn bằng mắt thường dễ gặp hạn chế do mật độ xe lớn hoặc phản xạ chậm. HighwayGuard AI tự động hóa quá trình quan sát này, cung cấp thông tin khoảng cách, xu hướng chuyển động và cảnh báo sớm nguy cơ va chạm trực quan cho người lái.

---

## 2. Mục tiêu, Phạm vi & Giả định vận hành

### Mục tiêu chính
1. **Nhận diện phương tiện:** Phát hiện và phân loại các nhóm xe (`car`, `truck`, `bus`, `motorcycle`) xuất hiện trong khung hình.
2. **Theo dõi đa đối tượng:** Duy trì định danh (`track_id`) liên tục cho từng phương tiện qua các khung hình dù camera đang chuyển động.
3. **Xác định mục tiêu & Ước lượng khoảng cách:** Chọn lọc phương tiện phía trước cùng làn, ước lượng khoảng cách thực tế và phân tích vận tốc tiếp cận.
4. **Cảnh báo nguy cơ va chạm:** Phân loại mức độ rủi ro theo thời gian thực (`SAFE`, `WARNING`, `DANGER`) kết hợp cơ chế lọc nhiễu và chống báo động giả.
5. **Giám sát, Thống kê & Kiểm chứng:** Cung cấp giao diện web trực quan về mật độ giao thông xung quanh, lưu trữ lịch sử sự kiện cảnh báo và đánh giá định lượng sai số trên dữ liệu chuẩn.

### Phạm vi triển khai & Điều kiện vận hành (ODD)
* **Thiết bị & Tương thích phần cứng:** Mục tiêu vận hành và đo hiệu năng trên **Laptop có GPU NVIDIA (PyTorch CUDA)** đạt tốc độ real-time $20\text{--}30\text{ FPS}$; mã nguồn tự động hỗ trợ fallback thiết bị (`cuda` → `mps` → `cpu`) để phát triển và kiểm thử linh hoạt đa máy.
* **Đầu vào & Chuẩn hóa khung hình:** Chế độ chính là **video hành trình ghi sẵn** (`.mp4`, `.avi`, `.mov`); luồng camera trực tiếp là tùy chọn mở rộng. Video độ phân giải cao (như 4K) được chuẩn hóa resize về khung xử lý chuẩn (mặc định `1280×720`) trước khi tracking và hiển thị để đảm bảo FPS ổn định.
* **Điều kiện môi trường ưu tiên (MVP):** Đường cao tốc ban ngày / đủ sáng, thời tiết khô ráo, đoạn đường thẳng hoặc cong nhẹ (phù hợp với vùng làn đường hình thang tĩnh).
* **Giới hạn hệ thống:** Đóng vai trò là hệ thống hỗ trợ nhận thức và cảnh báo (tương đương tính năng FCW - Forward Collision Warning), **không** can thiệp điều khiển phanh/lái và không thay thế các hệ thống an toàn thương mại đạt chứng nhận.

---

## 3. Kiến trúc & Ánh xạ công nghệ Open-Source

Hệ thống được thiết kế tách biệt hoàn toàn giữa **lõi xử lý độc lập (`src/core/`)** (chạy được qua CLI để đo FPS thuần và benchmark) và **giao diện người dùng (`src/app/`)**:

| Thành phần / Chức năng | Công nghệ Open-Source | Vai trò & Cách áp dụng cụ thể |
| :--- | :--- | :--- |
| **1. Nhận diện phương tiện** | **Ultralytics YOLO** (`YOLO11s`, dự phòng `YOLOv8s`) | Dùng trọng số pre-trained trên bộ dữ liệu COCO để nhận diện các lớp `car`, `truck`, `bus`, `motorcycle`. Chạy bản `s` trên GPU cho cân bằng tốt giữa độ chính xác và FPS. |
| **2. Theo dõi phương tiện (Tracking)** | **BoT-SORT** (tích hợp sẵn trong Ultralytics) | Gán `track_id` cố định qua các frame. Ưu tiên BoT-SORT nhờ **Camera Motion Compensation (CMC)** giúp hạn chế nhảy ID khi xe gắn camera rung lắc hoặc chuyển làn. |
| **3. Xác định xe mục tiêu phía trước** | **Roboflow `supervision`** (`PolygonZone`) | Kẻ vùng quan tâm hình thang (**Trapezoid ROI**) mô phỏng làn đường phía trước. Lọc các xe có điểm đáy giữa khung bao (`bottom-center`) nằm trong ROI và chọn xe gần nhất làm mục tiêu chính. |
| **4. Ước lượng khoảng cách & Làm mượt** | **OpenCV + Hình học Pinhole** + **Kalman Filter / EMA** *(Tùy chọn mở rộng Tuần 4: **Depth Anything V2 Small**)* | **Mức chuẩn:** Ưu tiên tính khoảng cách theo **chiều cao khung bao ($h_{px}$)** (ít bị biến dạng khi xe tạt chéo làn) kết hợp chiều cao/chiều rộng tham chiếu theo lớp xe và cấu hình tiêu cự/`FOV` theo từng nguồn video; so sánh `height` vs `width` trên KITTI để chốt công thức có `MAE` thấp nhất, sau đó làm mượt bằng Kalman Filter/EMA.<br>**Mức nâng cao (Tuần 4, tùy chọn):** Thử nghiệm kết hợp *Depth Anything V2 Small* (kèm bước hiệu chuẩn tỷ lệ sang mét thực) sau khi lõi Pinhole đã hoàn thiện. |
| **5. Đánh giá nguy cơ & Cảnh báo** | **Python / NumPy** | Tính vận tốc tiếp cận tương đối $v_{rel} = -\Delta d / \Delta t$ trên cửa sổ trượt và thời gian dự kiến va chạm (**TTC**) để phân cấp `SAFE / WARNING / DANGER`, kết hợp debounce chống nhiễu. |
| **6. Phân tích giao thông & Vẽ trực quan** | **Roboflow `supervision`** + **OpenCV** | Vẽ bounding box, quỹ đạo di chuyển, thông số $d$ / $v_{rel}$ / $TTC$ / `FPS`, đếm tổng số xe và phân bố mật độ theo 3 vùng (trái / giữa / phải). |
| **7. Giao diện quản lý & Lưu trữ** | **Streamlit** + **SQLite / CSV** | Xây dựng Web Dashboard tải video, chỉnh cấu hình trực quan, xem kết quả xử lý, lưu log sự kiện `WARNING`/`DANGER` (có cơ chế chống spam) kèm ảnh snapshot và xuất báo cáo CSV. |

---

## 4. Quy trình xử lý cốt lõi (Pipeline)

1. **Đầu vào & Chuẩn hóa:** Đọc từng khung hình từ video hành trình, resize về độ phân giải xử lý chuẩn (ví dụ `1280×720`).
2. **Detect & Track:** Đưa qua `YOLO11s + BoT-SORT` trên thiết bị khả dụng (`cuda`/`mps`/`cpu`) để lấy tọa độ khung bao, lớp phương tiện và `track_id`.
3. **Lọc làn mục tiêu:** Dùng `supervision.PolygonZone` xác định các xe nằm trong vùng hình thang phía trước và chọn xe gần nhất làm mục tiêu chính (`lead_vehicle`).
4. **Tính toán động học & Làm mượt:**
   * Ước lượng khoảng cách $d(t)$ bằng mô hình Pinhole theo lớp xe (`car`, `truck`, `bus`, `motorcycle`) và thông số camera (`focal_length` / `FOV`).
   * Làm mượt chuỗi $d(t)$ bằng **Kalman Filter / EMA**, tính vận tốc tiếp cận tương đối $v_{rel}$ qua cửa sổ trượt $N$ frame để khử nhiễu vi phân, và tính $TTC = d / v_{rel}$ khi xe đang tiến lại gần ($v_{rel} > \epsilon$).
5. **Phân cấp cảnh báo & Chống báo động giả:**
   * Kết hợp điều kiện **HOẶC** giữa khoảng cách $d$ và $TTC$ (để vẫn cảnh báo khi bám quá sát dù $v_{rel} \approx 0$):
     * **SAFE (Xanh):** Khoảng cách an toàn và không có xu hướng tiếp cận nguy hiểm.
     * **WARNING (Vàng):** Khoảng cách gần hoặc $TTC$ giảm xuống ngưỡng chú ý (ngưỡng mặc định tham khảo: $d < 25\text{ m}$ hoặc $TTC < 4.0\text{ s}$, có thể cấu hình).
     * **DANGER (Đỏ):** Khoảng cách quá sát hoặc $TTC$ dưới ngưỡng nguy hiểm (ngưỡng mặc định tham khảo: $d < 12\text{ m}$ hoặc $TTC < 2.2\text{ s}$, có thể cấu hình).
   * **Debounce / Hysteresis:** Trạng thái chỉ leo thang lên `WARNING`/`DANGER` khi thỏa điều kiện liên tục $k$ frame (ví dụ $3\text{--}5$ frame) nhằm loại bỏ nhiễu tức thời.
   * **Chống spam log (Event Cooldown):** Mỗi `track_id` chỉ ghi nhận 1 sự kiện vào SQLite + lưu ảnh snapshot khi tăng mức cảnh báo hoặc cách lần ghi trước tối thiểu $3\text{--}5$ giây.
6. **Hiển thị & Báo cáo:** Xuất khung hình đã gắn nhãn và chỉ số mật độ giao thông (trái / giữa / phải) lên giao diện Streamlit hoặc xuất file video kết quả qua CLI.

---

## 5. Dữ liệu kiểm thử & Chỉ số đánh giá

### Nguồn dữ liệu kiểm thử (phân tách rõ mục đích)
* **Đánh giá hiệu năng vận hành & tình huống thực tế (`FPS`, `ID Switch`, `False Positive Rate`):** $3\text{--}5$ đoạn video *Highway Dashcam* dài $30\text{--}60$ giây bao phủ các kịch bản: đường thoáng, xe phanh gấp, xe tạt đầu chuyển làn, và đường đông.
* **Đánh giá định lượng sai số khoảng cách (`MAE`):** Một tập con **KITTI 3D Object Detection** ($100\text{--}200$ ảnh kèm file hiệu chuẩn `calib` và nhãn khoảng cách thực tế đo bằng LiDAR trong `label_2`).

### Chỉ số đánh giá (Metrics & Ngưỡng mục tiêu)
| Chỉ số | Nguồn đo | Mục tiêu tham khảo |
| :--- | :--- | :--- |
| **Tốc độ xử lý (`FPS`)** | Chạy lõi CLI trên Laptop GPU NVIDIA (khung `1280×720`) | $\ge 20\text{ FPS}$ |
| **Độ chính xác nhận diện (`mAP`)** | Trích dẫn benchmark COCO chính thức của `YOLO11s` (Ultralytics) | Tham chiếu chuẩn model |
| **Độ ổn định theo dõi (`ID Switch`)** | Bộ clip Highway Dashcam test | Giữ ổn định ID $\ge 90\%$ thời lượng xe mục tiêu trong ROI |
| **Sai số khoảng cách (`MAE`)** | Tập con KITTI (tầm $5\text{--}40\text{ m}$ so với LiDAR ground truth) | $\le 2.5\text{--}3.5\text{ m}$ |
| **Tỷ lệ báo động giả (`False Positive Rate`)** | Các đoạn video lái xe bình thường không có tình huống nguy hiểm | $< 5\%$ tổng số frame cảnh báo `DANGER` giả |

---

## 6. Sản phẩm đầu ra (Deliverables)
1. **Ứng dụng Web Dashboard (`Streamlit`):**
   * Upload video dashcam hoặc chọn clip mẫu; tinh chỉnh tham số camera (`FOV`/tiêu cự), vùng Trapezoid ROI, và ngưỡng cảnh báo (`WARNING`/`DANGER`).
   * Hiển thị khung hình real-time (bounding box, `track_id`, quỹ đạo, xe mục tiêu, $d$, $v_{rel}$, $TTC$, `FPS`, banner `SAFE/WARNING/DANGER`).
   * Bảng thống kê mật độ phương tiện (trái/giữa/phải), biểu đồ biến thiên $d$ & $TTC$, lịch sử sự kiện cảnh báo kèm ảnh snapshot từ SQLite và nút xuất CSV.
2. **Lõi xử lý & Bộ công cụ đánh giá CLI:**
   * Chạy suy luận độc lập trên video (đo `FPS` thuần, xuất video demo đã gắn nhãn).
   * Script benchmark tự động xuất bảng số liệu `MAE` (KITTI), `FPS`, `ID Switch`, `False Positive Rate`.
3. **Hồ sơ bàn giao học phần ITS:**
   * Mã nguồn sạch kèm `README.md` hướng dẫn cài đặt & vận hành đa thiết bị (`CUDA`/`MPS`/`CPU`).
   * Video demo $3\text{--}5$ kịch bản thực tế và báo cáo tổng kết học phần.

---

## 7. Lộ trình thực hiện (4 tuần)
* **Tuần 1 (Môi trường, Dữ liệu & Lõi AI):** Thiết lập môi trường Python `3.10/3.11` (`CUDA`/`MPS`/`CPU`), chuẩn bị sẵn $3\text{--}5$ clip dashcam test + subset $100\text{--}200$ ảnh KITTI, xây dựng lõi `YOLO11s + BoT-SORT + supervision.PolygonZone` xác định xe mục tiêu trong vùng hình thang.
* **Tuần 2 (Thuật toán ITS & Đánh giá KITTI):** Hoàn thiện mô hình Pinhole (so sánh `height` vs `width` trên KITTI), bộ lọc làm mượt Kalman/EMA, tính toán $v_{rel}$ & $TTC$, logic phân cấp `SAFE / WARNING / DANGER` kèm debounce và cooldown.
* **Tuần 3 (Dashboard & Lưu trữ):** Dựng giao diện web bằng Streamlit kết nối với lõi xử lý, hiển thị thống kê mật độ phương tiện 3 vùng, lưu trữ log sự kiện + snapshot vào SQLite/CSV và xuất báo cáo.
* **Tuần 4 (Tinh chỉnh, Benchmark & Báo cáo):** Tinh chỉnh ngưỡng giảm `False Positive Rate`, đo đạc đầy đủ bộ chỉ số (`FPS`, `MAE`, `ID Switch`, `FPR`), thử nghiệm *Depth Anything V2 Small* (nếu dư thời gian), quay video demo và hoàn thiện báo cáo môn học.
