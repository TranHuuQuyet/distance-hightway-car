# ĐẶC TẢ YÊU CẦU PHẦN MỀM (SRS) — HIGHWAYGUARD AI

> **Tên dự án:** HighwayGuard AI — Hệ thống giám sát an toàn giao thông và cảnh báo nguy cơ va chạm sớm trên cao tốc (**Forward Collision Warning — FCW**)  
> **Học phần:** Hệ thống Giao thông Thông minh (ITS)  
> **Phiên bản tài liệu:** `1.0.0`  
> **Ngày cập nhật:** `2026-12-14`  
> **Tài liệu liên quan:** [Đề cương dự án (`proposal.md`)](../proposal.md) | [Hướng dẫn sử dụng (`README.md`)](../README.md)

---

## 1. Giới thiệu (Introduction)

### 1.1 Mục đích tài liệu
Tài liệu Đặc tả Yêu cầu Phần mềm (**Software Requirements Specification — SRS**) này mô tả đầy đủ các yêu cầu chức năng (**FR**), yêu cầu phi chức năng (**NFR**), ca sử dụng (**Use Cases**), mô hình dữ liệu, giao diện hệ thống, điều kiện vận hành thiết kế (**ODD**) và ma trận truy vết kiểm thử (**RTM**) cho hệ thống **HighwayGuard AI**. Tài liệu đóng vai trò chuẩn đối chiếu giữa đề cương học phần, mã nguồn triển khai (`src/`) và bộ kiểm thử tự động (`tests/`).

### 1.2 Phạm vi sản phẩm
**HighwayGuard AI** là hệ thống thị giác máy tính hỗ trợ nhận thức và cảnh báo sớm nguy cơ va chạm phía trước (**FCW**) cùng phân tích mật độ giao thông từ video camera hành trình (dashcam) đang chuyển động trên đường cao tốc. Hệ thống gồm 4 phân hệ tách biệt:
1. **Lõi xử lý thị giác & động học (`src/core/`):** Độc lập giao diện, chạy trực tiếp qua CLI hoặc Python API.
2. **Phân hệ lưu trữ sự kiện (`src/storage/`):** Lưu lịch sử cảnh báo vào SQLite, lưu ảnh bằng chứng JPEG snapshot và xuất CSV an toàn.
3. **Giao diện Web Dashboard (`src/app/`):** Ứng dụng Streamlit tương tác phục vụ trình diễn, tinh chỉnh tham số và tra cứu lịch sử.
4. **Bộ công cụ đánh giá định lượng (`src/eval/`):** Benchmark sai số khoảng cách trên KITTI 3D (so sánh với LiDAR ground truth) và benchmark hiệu năng/độ ổn định trên video dashcam cao tốc.

### 1.3 Thuật ngữ & Từ viết tắt
| Thuật ngữ | Diễn giải |
| :--- | :--- |
| **ITS** | Intelligent Transportation Systems — Hệ thống Giao thông Thông minh |
| **FCW** | Forward Collision Warning — Cảnh báo nguy cơ va chạm phía trước |
| **ODD** | Operational Design Domain — Miền điều kiện vận hành thiết kế |
| **ROI** | Region of Interest — Vùng quan tâm hình thang mô phỏng làn đường phía trước |
| **CMC** | Camera Motion Compensation — Bù chuyển động camera trong thuật toán BoT-SORT |
| **TTC** | Time-to-Collision — Thời gian dự kiến va chạm ($TTC = d / v_{rel}$) |
| **$v_{rel}$** | Relative Closing Velocity — Vận tốc tiếp cận tương đối ($v_{rel} = -\Delta d / \Delta t$, m/s) |
| **EMA** | Exponential Moving Average — Bộ lọc trung bình trượt hàm mũ |
| **MAE / RMSE** | Mean Absolute Error / Root Mean Squared Error — Sai số tuyệt đối trung bình / Căn trung bình bình phương sai số (m) |
| **FPR** | False Positive Rate — Tỷ lệ cảnh báo `DANGER` giả trên video lái xe bình thường (%) |
| **WAL** | Write-Ahead Logging — Chế độ ghi nhật ký đồng thời của SQLite |

---

## 2. Mô tả tổng quan (Overall Description)

### 2.1 Kiến trúc tổng thể & Luồng xử lý
Hệ thống tuân thủ nguyên tắc tách biệt hoàn toàn giữa lõi thuật toán (`src/core/`) và lớp trình bày (`src/app/`):

```mermaid
flowchart LR
    V[Video Dashcam / KITTI] --> IO[VideoReader & Resize 1280x720]
    IO --> DT[YOLO11s + BoT-SORT CMC]
    DT --> ROI[Trapezoid PolygonZone & 3-Zone Density]
    ROI --> DIST[Distance Estimator: Pinhole / Depth Anything V2]
    DIST --> SM[Per-Track Smoother: 1D Kalman / EMA]
    SM --> AL[Kinematics v_rel, TTC & Debounced Alert Engine]
    AL --> VIS[FrameVisualizer Annotator]
    AL --> ST[(SQLite WAL + JPEG Snapshots + CSV)]
    VIS --> CLI[Standalone CLI]
    VIS --> UI[Streamlit Web Dashboard]
    ST --> UI
    AL --> EVAL[Evaluation CLI: KITTI & Dashcam Reports]
```

### 2.2 Tác nhân (Actors)
| Tác nhân | Vai trò & Nhu cầu chính |
| :--- | :--- |
| **Người lái / Người vận hành giám sát** | Tải video hành trình hoặc chọn clip mẫu trên Web Dashboard, xem cảnh báo `SAFE`/`WARNING`/`DANGER`, theo dõi biểu đồ $d$/$TTC$, tra cứu snapshot và xuất báo cáo CSV. |
| **Kỹ sư / Sinh viên nghiên cứu ITS** | Chạy lõi CLI không giao diện để đo FPS thuần, xuất video demo, cấu hình tham số camera/ROI/ngưỡng cảnh báo, chạy benchmark KITTI (2 chiều & 3 chiều) và Dashcam để thu thập số liệu báo cáo. |
| **Giảng viên đánh giá** | Cài đặt môi trường, chạy bộ kiểm thử tự động offline (`pytest`) trên CPU, kiểm tra tính đúng đắn thuật toán, vận hành Web Dashboard và đối chiếu số liệu benchmark. |

### 2.3 Điều kiện vận hành thiết kế (ODD) & Giả định
- **Phần cứng mục tiêu:** Tối ưu vận hành thời gian thực trên Laptop/PC có GPU NVIDIA (`PyTorch CUDA`, ví dụ RTX 4060 Laptop 8 GB); hỗ trợ tự động chuyển đổi thiết bị theo thứ tự ưu tiên `cuda` → `mps` (Apple Silicon) → `cpu`.
- **Môi trường ưu tiên:** Đường cao tốc ban ngày hoặc đủ sáng, mặt đường khô ráo, đoạn đường thẳng hoặc cong nhẹ phù hợp với vùng làn hình thang cố định.
- **Định dạng đầu vào:** Video ghi sẵn (`.mp4`, `.avi`, `.mov`, `.mkv`); video độ phân giải cao (như 4K) được chuẩn hóa về `1280×720` trước khi nhận diện và theo dõi.
- **Giả định hình học Pinhole:** Camera gắn cố định hướng về phía trước trên phương tiện, phương tiện phía trước có kích thước gần với kích thước chuẩn của lớp (`car`, `truck`, `bus`, `motorcycle`) và không bị che khuất hoàn toàn theo trục đo.

### 2.4 Ràng buộc & Phạm vi ngoài hệ thống (Out-of-Scope)
- **Không điều khiển phương tiện:** Hệ thống chỉ cung cấp cảnh báo nhận thức (**FCW**), **không** can thiệp phanh tự động (AEB), đánh lái (LKA) hay điều khiển hành trình thích ứng (ACC).
- **Không thay thế thiết bị thương mại:** Chỉ phục vụ nghiên cứu và đánh giá trong khuôn khổ học phần ITS.
- **Không bao gồm huấn luyện lại mô hình:** Sử dụng trọng số pre-trained (`YOLO11s` trên COCO, `Depth Anything V2 Small` trên HuggingFace) hoặc tệp `.pt` tùy chỉnh đặt cục bộ trong `models/`.
- **Không hỗ trợ đa người dùng / xác thực đăng nhập:** Web Dashboard vận hành cục bộ cho mục đích giám sát và trình diễn.

---

## 3. Đặc tả Ca sử dụng (Use Cases)

| Mã UC | Tên Ca sử dụng | Tác nhân | Giao diện |
| :--- | :--- | :--- | :--- |
| **UC-01** | Phân tích video hành trình trực quan trên Web Dashboard | Người vận hành / Giảng viên | `streamlit run src/app/dashboard.py` |
| **UC-02** | Tra cứu lịch sử cảnh báo, xem snapshot và xuất báo cáo CSV | Người vận hành / Giảng viên | Tab *Alert History & Export* |
| **UC-03** | Xử lý video hàng loạt & xuất video gắn nhãn qua CLI | Kỹ sư / Sinh viên ITS | `python -m src.core.cli` |
| **UC-04** | Đánh giá sai số khoảng cách trên tập con KITTI (2 chiều: `HEIGHT` vs `WIDTH`) | Kỹ sư / Sinh viên ITS | `python -m src.eval.cli kitti` |
| **UC-05** | So sánh 3 chiều trên KITTI (`Pinhole HEIGHT` vs `WIDTH` vs `Depth Anything V2 Small`) | Kỹ sư / Sinh viên ITS | `python -m src.eval.cli kitti --with-depth` |
| **UC-06** | Benchmark hiệu năng & độ ổn định trên tập clip Highway Dashcam | Kỹ sư / Sinh viên ITS | `python -m src.eval.cli dashcam` |

### Luồng nghiệp vụ chính tiêu biểu

#### UC-01 — Phân tích video trên Web Dashboard
1. Người dùng chọn nguồn video: tải file lên (`Upload Video`) hoặc chọn clip mẫu trong `data/samples/` (`Sample Clips`).
2. Người dùng tinh chỉnh tham số trên thanh bên (mô hình YOLO, thiết bị `auto/cuda/mps/cpu`, confidence, phương pháp khoảng cách `pinhole` / `depth_anything` kèm checkpoint metric outdoor & stride, chế độ Pinhole `height/width`, `FOV` hoặc `focal_length_px`, bộ lọc `kalman/ema`, 4 thông số hình thang ROI, ngưỡng `WARNING`/`DANGER`, `debounce_frames`, `cooldown_sec`, và tùy chọn **Export Annotated Video (.mp4)**).
3. Người dùng nhấn **Start Highway Analysis**.
4. Hệ thống tạo `session_id` hợp lệ, khởi tạo `DashboardSessionRunner`, xử lý từng khung hình và cập nhật trực tiếp: khung hình đã gắn nhãn, 5 thẻ KPI (`FPS`, `Risk Status`, `Lead Distance`, `TTC`, `Traffic L/C/R`) và 2 biểu đồ trượt (`Distance & TTC` và `3-Zone Density`).
5. Khi phát sinh `AlertEvent` đã qua debounce và cooldown, hệ thống tự động ghi bản ghi vào SQLite và lưu ảnh JPEG snapshot vào `outputs/snapshots/<session_id>/`.
6. **Ngoại lệ:** Nếu tham số không hợp lệ, file video lỗi hoặc thiếu trọng số, hệ thống dừng an toàn và hiển thị thông báo lỗi rõ ràng mà không sập ứng dụng.

#### UC-04 & UC-05 — Đánh giá định lượng KITTI
1. Người dùng cung cấp `--dataset-dir` chứa `calib/*.txt`, `label_2/*.txt` (và `image_2/*.png` khi dùng `--mode detector` hoặc `--with-depth`).
2. Hệ thống phân tích ma trận chiếu `P2` để lấy tiêu cự `fx`, `fy`, lọc các đối tượng hợp lệ trong khoảng LiDAR `[5.0, 40.0] m` theo ngưỡng `truncation` và `occlusion`.
3. Hệ thống tính sai số `MAE`, `RMSE`, `Median AE`, `Bias` tổng thể và theo từng lớp xe cho cả `PinholeMode.HEIGHT` và `PinholeMode.WIDTH` (kèm `Depth Anything V2 Small` và độ trễ `ms/frame` nếu bật `--with-depth`).
4. Hệ thống tự động xuất đồng thời 3 tệp báo cáo (`*_report.md`, `*_metrics.json`, `*_errors.csv`) vào `--output-dir`.

---

## 4. Yêu cầu chức năng (Functional Requirements — FR)

### 4.1 Đầu vào Video & Tiền xử lý
- **FR-01 (Đọc và chuẩn hóa khung hình):** Hệ thống phải đọc được các định dạng video `.mp4`, `.avi`, `.mov`, `.mkv` thông qua `VideoReader`, tự động chuẩn hóa mọi khung hình về độ phân giải cấu hình (mặc định `1280×720`) và kiểm tra tính hợp lệ của mảng BGR trước khi suy luận.
- **FR-02 (Bảo vệ luồng I/O & xuất video):** Hệ thống phải kiểm tra lỗi file đầu vào không tồn tại/không đọc được ngay trước khi tải trọng số nặng (`fail-fast`), đồng thời từ chối ghi đè nếu đường dẫn `--output` trùng với `--input`.

### 4.2 Nhận diện & Theo dõi đa đối tượng
- **FR-03 (Nhận diện 4 lớp phương tiện):** Hệ thống phải sử dụng Ultralytics YOLO (mặc định `yolo11s.pt`, hỗ trợ trọng số chuẩn hoặc file `.pt` cục bộ trong `models/`) và chỉ giữ lại 4 lớp phương tiện cao tốc theo ánh xạ COCO: `2 → car`, `3 → motorcycle`, `5 → bus`, `7 → truck`.
- **FR-04 (Theo dõi chống rung lắc camera & chọn thiết bị):** Hệ thống phải duy trì `track_id` liên tục giữa các khung hình bằng `BoT-SORT` (`botsort.yaml`, có Camera Motion Compensation), tự động chọn thiết bị chạy theo thứ tự `cuda` → `mps` → `cpu` khi cấu hình `device="auto"`, và cung cấp cơ chế `reset()` trạng thái tracker để tránh rò rỉ `track_id` giữa các video khác nhau.

### 4.3 Lọc làn đường ROI & Phân bố mật độ
- **FR-05 (Lọc mục tiêu bằng Trapezoid ROI):** Hệ thống phải xây dựng vùng đa giác hình thang từ tọa độ chuẩn hóa trong `[0.0, 1.0]` bằng `supervision.PolygonZone`, kiểm tra tính hợp lệ hình học (tối thiểu 3 đỉnh, diện tích dương, không tự cắt), xác định các xe có điểm đáy giữa khung bao (`bottom_center`) nằm trong ROI và chọn xe gần nhất (tọa độ đáy $y_2$ lớn nhất, phân định hòa theo chiều cao khung bao `height`) làm `lead_vehicle`.
- **FR-06 (Thống kê mật độ 3 vùng):** Hệ thống phải đếm tổng số phương tiện trên khung hình và phân bố vào 3 vùng ngang **Trái / Giữa / Phải** dựa trên tỷ lệ chia `region_split_ratios` (mặc định `(0.33, 0.67)`).

### 4.4 Ước lượng khoảng cách & Làm mượt tín hiệu
- **FR-07 (Mô hình khoảng cách Pinhole):** Hệ thống phải tính khoảng cách thực tế theo công thức:
  $$d_{raw} = \frac{S_{ref} \cdot f_{px}}{s_{px}}$$
  hỗ trợ cả hai chế độ `PinholeMode.HEIGHT` (mặc định, ổn định khi xe tạt chéo làn) và `PinholeMode.WIDTH`, tự suy ra tiêu cự hiệu dụng $f_{px}$ từ góc nhìn `fov_deg` khi không chỉ định tường minh `focal_length_px`, trả về `None` nếu kích thước khung bao $< 1.0\text{ px}$ và giới hạn kết quả trong đoạn $[0.5,\ 200.0]\text{ m}$.
- **FR-08 (Làm mượt chuỗi khoảng cách theo `track_id`):** Hệ thống phải làm mượt chuỗi $d(t)$ độc lập cho từng `track_id` bằng **1D Kalman Filter** (mặc định) hoặc **EMA** (với `ema_alpha ∈ (0, 1]`), đồng thời tự động giải phóng trạng thái các track không xuất hiện quá `max_stale_frames` (mặc định `30` khung hình).
- **FR-09 (Ước lượng độ sâu tùy chọn Depth Anything V2 Small):** Hệ thống hỗ trợ phương pháp `DistanceMethod.DEPTH_ANYTHING` xuyên suốt `HighwayPipeline`, CLI lõi (`src.core.cli`), Web Dashboard (`src.app`) và KITTI 3 chiều (`src.eval.cli`) với:
  - Lazy-import `transformers` và `PIL` để không ảnh hưởng luồng Pinhole khi chưa cài gói mở rộng.
  - Danh sách cho phép (**allowlist**) checkpoint HuggingFace hợp lệ; riêng suy luận video trực tiếp trên CLI & Dashboard giới hạn ở nhóm checkpoint metric outdoor (`METRIC_DEPTH_MODELS`, mặc định `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`) để chặn model relative chưa hiệu chuẩn.
  - Trích xuất trung vị (**median**) vùng lõi trung tâm bounding box theo tỷ lệ `depth_core_crop_ratio` (mặc định `0.50`).
  - Hỗ trợ `depth_stride ≥ 1` để cân bằng tốc độ trên video và tự động fallback sang Pinhole khi vùng crop không hợp lệ.

### 4.5 Động học (TTC) & Máy trạng thái cảnh báo
- **FR-10 (Tính vận tốc tiếp cận & TTC):** Hệ thống phải lưu lịch sử $(t, d_{smooth})$ trên cửa sổ trượt `window_size` (mặc định `5` mẫu) cho xe mục tiêu, tính vận tốc tiếp cận tương đối $v_{rel} = -\Delta d / \Delta t$ (m/s), và chỉ tính $TTC = d_{smooth} / v_{rel}$ khi $v_{rel} > \text{min\_closing\_speed\_mps}$ (mặc định `0.5 m/s`); ngược lại `ttc_sec = None`.
- **FR-11 (Phân cấp cảnh báo 3 mức kết hợp `OR`):** Hệ thống phải phân loại rủi ro của xe mục tiêu theo điều kiện kết hợp **HOẶC** giữa khoảng cách và TTC:
  - `DANGER`: $d < 12.0\text{ m}$ hoặc $TTC < 2.2\text{ s}$.
  - `WARNING`: $d < 25.0\text{ m}$ hoặc $TTC < 4.0\text{ s}$.
  - `SAFE`: các trường hợp còn lại hoặc không có xe mục tiêu trong ROI.
- **FR-12 (Chống nhiễu Debounce & Chống spam Event Cooldown):**
  - **Debounce / Hysteresis:** Mức cảnh báo chỉ leo thang lên `WARNING`/`DANGER` khi thỏa điều kiện liên tục `debounce_frames` (mặc định `3`) khung hình; khi tình huống giảm rủi ro thì hạ mức ngay lập tức và đặt lại bộ đếm leo thang.
  - **Event Cooldown:** Mỗi `track_id` chỉ phát sinh `AlertEvent` mới khi tăng cấp độ nghiêm trọng (ví dụ `WARNING → DANGER`) hoặc đã qua tối thiểu `cooldown_sec` (mặc định `4.0` giây) kể từ sự kiện gần nhất của cùng `track_id`.

### 4.6 Trực quan hóa & CLI độc lập
- **FR-13 (Vẽ trực quan khung hình):** `FrameVisualizer` phải vẽ vùng hình thang ROI, đường chia 3 vùng, bounding box, lớp xe, khoảng cách và `track_id` từng phương tiện, nổi bật `lead_vehicle`, banner trạng thái `SAFE`/`WARNING`/`DANGER` và bảng thông số `d`, `v_rel`, `TTC`, `FPS`, mật độ `L/C/R`.
- **FR-14 (CLI lõi xử lý):** `python -m src.core.cli` phải hỗ trợ các cờ `--input`, `--output`, `--model`, `--device`, `--conf`, `--pinhole-mode`, `--smoother`, `--distance-method`, `--depth-model`, `--depth-crop-ratio`, `--depth-stride`, `--max-frames`, `--no-display` và in tóm tắt phiên chạy (`device`, `frames`, `avg_fps`, `avg_inference_ms`, `unique_tracks`, `lead_frames`, `warning_frames`, `danger_frames`, `alerts`).

### 4.7 Lưu trữ sự kiện & Xuất báo cáo
- **FR-15 (Lưu trữ SQLite & Snapshot JPEG):** `AlertEventStore` phải tự khởi tạo bảng `alert_events` cùng chỉ mục trong SQLite (chế độ `WAL`, `busy_timeout=5000`), chỉ chấp nhận bản ghi `WARNING`/`DANGER`, lưu ảnh khung hình gắn nhãn dạng JPEG trong `outputs/snapshots/<session_id>/` và hỗ trợ truy vấn lọc theo `session_id`, `alert_level` cùng thống kê phiên (`SessionAlertStats`).
- **FR-16 (Xuất CSV an toàn):** Hệ thống phải xuất danh sách sự kiện ra định dạng CSV chuẩn UTF-8 với 13 cột cố định và tự động vô hiệu hóa ký tự mở đầu công thức bảng tính (`=`, `+`, `-`, `@`, ký tự điều khiển/BOM) chống lỗ hổng **CSV Formula Injection**.

### 4.8 Giao diện Web Dashboard (`Streamlit`)
- **FR-17 (Cấu hình, Giám sát trực tiếp & Xuất video `.mp4`):** Tab *Live Analysis & Telemetry* phải cho phép chọn/tải video, điều chỉnh toàn bộ tham số camera/ROI/smoother/ngưỡng cảnh báo, chuyển đổi phương pháp khoảng cách `pinhole` / `depth_anything` (với `METRIC_DEPTH_MODELS`, `depth_core_crop_ratio`, `depth_stride`), chạy phân tích theo luồng từng khung hình, hiển thị video annotated, 5 KPI trực tiếp, biểu đồ chuỗi thời gian `Distance (m)` & `TTC (s)` (cửa sổ 150 điểm), biểu đồ cột mật độ 3 vùng, và tùy chọn xuất + tải trực tiếp video `.mp4` đã gắn nhãn lưu an toàn tại `outputs/videos/<session_id>_annotated.mp4`.
- **FR-18 (Tra cứu lịch sử & Tải báo cáo):** Tab *Alert History & Export* phải cho phép lọc sự kiện theo phiên (`Session`) và mức cảnh báo (`Alert Level`), xem 5 chỉ số tổng hợp, tải tệp CSV trực tiếp, hiển thị bảng dữ liệu chi tiết và lưới xem trước ảnh snapshot (kèm kiểm tra đường dẫn an toàn nằm trong `snapshots_dir`).

### 4.9 Đánh giá định lượng & Benchmark (`src/eval/`)
- **FR-19 (Đánh giá KITTI Pinhole 2 chiều):** `python -m src.eval.cli kitti` phải đọc nhãn KITTI (`calib/`, `label_2/`), hỗ trợ hai chế độ `oracle` (dùng GT 2D bbox, chạy CPU không cần trọng số) và `detector` (khớp YOLO bbox theo IoU), so sánh `PinholeMode.HEIGHT` vs `PinholeMode.WIDTH` trên tầm `5–40 m` và đối chiếu với ngưỡng mục tiêu `--target-mae`.
- **FR-20 (Đánh giá KITTI 3 chiều với Depth Anything V2):** Khi truyền cờ `--with-depth`, hệ thống phải chạy đánh giá đơn lượt (**single-pass**) so sánh `Pinhole HEIGHT`, `Pinhole WIDTH` và `Depth Anything V2 Small` về cả độ chính xác (`MAE`, `RMSE`, `Median AE`, `Bias`) lẫn chi phí tính toán (`ms/frame`).
- **FR-21 (Benchmark Dashcam & Xuất báo cáo chuẩn):** `python -m src.eval.cli dashcam` phải nhận danh sách video kịch bản (`--videos`) và video lái xe bình thường (`--safe-videos`), đo `FPS`, `avg_inference_ms`, `lead_id_switches`, tỷ lệ ổn định track mục tiêu (`lead_stability_pct`) và tỷ lệ báo động giả (`false_positive_rate_pct`). Mọi lệnh đánh giá phải xuất nguyên tử (**atomic write**) 3 tệp: Markdown (`*_report.md`), JSON (`*_metrics.json`) và CSV (`*_errors.csv` / `*_summary.csv`).

---

## 5. Yêu cầu phi chức năng (Non-Functional Requirements — NFR)

| Mã NFR | Danh mục | Yêu cầu cụ thể & Ngưỡng đo |
| :--- | :--- | :--- |
| **NFR-01** | Hiệu năng thời gian thực | Đạt $\ge 20\text{ FPS}$ ở khung xử lý `1280×720` khi chạy `src.core.cli` trên Laptop có GPU NVIDIA (`CUDA`). |
| **NFR-02** | Tách biệt đo suy luận | Ghi nhận tách biệt thời gian suy luận thuần (`inference_ms`) và thông lượng toàn luồng (`avg_fps`) để benchmark chính xác. |
| **NFR-03** | Độ chính xác khoảng cách | Sai số `MAE` trên tập con KITTI (tầm `5–40 m` so với LiDAR ground truth) đạt mục tiêu $\le 2.5\text{--}3.5\text{ m}$. |
| **NFR-04** | Độ ổn định theo dõi | Giữ ổn định định danh `track_id` xe mục tiêu $\ge 90\%$ thời lượng xe ở trong ROI trên bộ clip Highway Dashcam test. |
| **NFR-05** | Độ tin cậy cảnh báo | Tỷ lệ báo động giả (`DANGER` trên các clip lái xe an toàn bình thường) phải $< 5\%$ tổng số khung hình. |
| **NFR-06** | Tính di động đa nền tảng | Hỗ trợ Python `3.10`–`3.11` trên Linux/Windows/macOS với fallback phần cứng tự động `cuda` → `mps` → `cpu` và tương thích Streamlit `1.35`–`1.49+`. |
| **NFR-07** | Bảo mật & Toàn vẹn I/O | Chống Path Traversal & symlink escape cho `session_id`, `video_name`, đường dẫn snapshot, video xuất (`outputs/videos/`) và `model_path`; chặn CSV Formula Injection; áp dụng allowlist nghiêm ngặt cho HuggingFace `depth_model_id`; ghi file báo cáo theo cơ chế nguyên tử (temp file + replace). |
| **NFR-08** | Xác thực dữ liệu đầu vào | Mọi cấu hình (`PipelineConfig`, `CameraConfig`, `AlertThresholds`) và đối tượng miền (`BoundingBox`, `TrackedVehicle`, `LeadKinematics`, `AlertEvent`) phải kiểm tra chặt kiểu dữ liệu, giá trị hữu hạn (`NaN`/`Inf`) và miền hợp lệ ngay khi khởi tạo (`frozen=True`). |
| **NFR-09** | Kiến trúc & Khả năng bảo trì | Không trộn toán học CV/động học vào lớp UI (`src/app/dashboard.py`); tập trung toàn bộ hằng số tinh chỉnh vào lớp cấu hình kiểu hóa (`src/core/config.py`). |
| **NFR-10** | Khả năng kiểm thử tự động | Toàn bộ bộ unit test (`tests/`) phải chạy hoàn toàn **offline trên CPU**, mang tính tất định (**deterministic**), không yêu cầu kết nối mạng, GPU hay tải trọng số mô hình. |

---

## 6. Đặc tả dữ liệu & Giao diện hệ thống

### 6.1 Tham số cấu hình mặc định ([`src/core/config.py`](../src/core/config.py))

| Nhóm | Tham số | Giá trị mặc định | Ràng buộc hợp lệ |
| :--- | :--- | :--- | :--- |
| **Detector & Video** | `model_path` / `tracker_config` | `yolo11s.pt` / `botsort.yaml` | Chuỗi không rỗng |
| | `device` | `auto` | `auto`, `cuda`, `mps`, `cpu` |
| | `imgsz` / `target_width × target_height` | `640` / `1280 × 720` | Số nguyên dương |
| | `conf_threshold` / `iou_threshold` | `0.35` / `0.45` | `(0, 1]` / `[0, 1]` |
| **ROI & Mật độ** | `roi_polygon_ratios` | `(0.15, 0.95), (0.42, 0.58), (0.58, 0.58), (0.85, 0.95)` | $\ge 3$ đỉnh trong `[0, 1]`, không tự cắt |
| | `region_split_ratios` | `(0.33, 0.67)` | $0 < \text{left} < \text{right} < 1$ |
| **Camera & Smoother** | `pinhole_mode` / `fov_deg` / `focal_length_px` | `height` / `70.0°` / `None` | `fov ∈ [0.1, 179.9]`, `f > 0` |
| | `smoother_mode` / `ema_alpha` / `max_stale_frames` | `kalman` / `0.35` / `30` | `ema_alpha ∈ (0, 1]`, stale $> 0$ |
| **Kích thước lớp xe** | `car` / `motorcycle` / `bus` / `truck` (`H × W`, m) | `1.50×1.80` / `1.10×0.80` / `3.10×2.50` / `3.30×2.50` | Hữu hạn $> 0$ |
| **Cảnh báo & TTC** | `warning_distance_m` / `danger_distance_m` | `25.0 m` / `12.0 m` | $0 < \text{danger} < \text{warning}$ |
| | `warning_ttc_sec` / `danger_ttc_sec` | `4.0 s` / `2.2 s` | $0 < \text{danger} < \text{warning}$ |
| | `min_closing_speed_mps` / `window_size` | `0.5 m/s` / `5` | $\ge 0$ / số nguyên $\ge 2$ |
| | `debounce_frames` / `cooldown_sec` | `3` / `4.0 s` | nguyên $> 0$ / $\ge 0$ |
| **Depth Anything V2** | `distance_method` / `depth_core_crop_ratio` / `depth_stride` | `pinhole` / `0.50` / `1` | ratio `∈ (0, 1]`, stride $> 0$ |

### 6.2 Lược đồ Cơ sở dữ liệu SQLite ([`src/storage/event_store.py`](../src/storage/event_store.py))
```sql
CREATE TABLE IF NOT EXISTS alert_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    video_name TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    track_id INTEGER NOT NULL,
    vehicle_class TEXT NOT NULL,
    alert_level TEXT NOT NULL,
    distance_m REAL NOT NULL,
    relative_velocity_mps REAL NOT NULL,
    ttc_sec REAL,
    snapshot_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_alert_events_session_frame
    ON alert_events (session_id, frame_index);

CREATE INDEX IF NOT EXISTS idx_alert_events_level
    ON alert_events (alert_level);
```

### 6.3 Lược đồ xuất CSV (`CSV_FIELDNAMES`)
`record_id`, `session_id`, `created_at_utc`, `video_name`, `frame_index`, `timestamp_sec`, `track_id`, `vehicle_class`, `alert_level`, `distance_m`, `relative_velocity_mps`, `ttc_sec`, `snapshot_path`.

### 6.4 Giao diện dòng lệnh (CLI Contracts)
| Lệnh | Mục đích | Mã thoát |
| :--- | :--- | :--- |
| `python -m src.core.cli --input <video> [--output <mp4>] [--model yolo11s.pt] [--device auto] [--conf 0.35] [--pinhole-mode height\|width] [--smoother kalman\|ema] [--distance-method pinhole\|depth_anything] [--depth-model <metric_id>] [--depth-crop-ratio 0.50] [--depth-stride 1] [--max-frames N] [--no-display]` | Chạy pipeline lõi độc lập UI, đo FPS thuần và xuất video demo | `0` (thành công), `1` (lỗi cấu hình/I/O) |
| `streamlit run src/app/dashboard.py` | Khởi chạy Web Dashboard giám sát & tra cứu lịch sử | Tiến trình web Streamlit |
| `python -m src.eval.cli kitti --dataset-dir <dir> [--mode oracle\|detector] [--with-depth] [--output-dir <dir>]` | Đánh giá sai số khoảng cách 2 chiều / 3 chiều trên tập con KITTI | `0` (thành công), `1` (lỗi) |
| `python -m src.eval.cli dashcam --videos <clip...> [--safe-videos <clip...>] [--output-dir <dir>]` | Benchmark `FPS`, `ID Switch`, `Lead Stability`, `FPR` trên video dashcam | `0` (thành công), `1` (lỗi) |

---

## 7. Ma trận truy vết yêu cầu (Requirements Traceability Matrix — RTM)

| Mã Yêu cầu | Mô-đun triển khai (`src/`) | Bộ kiểm thử xác minh (`tests/`) | Trạng thái |
| :--- | :--- | :--- | :--- |
| **FR-01, FR-02** | `src/core/video_io.py`, `src/core/cli.py` | `tests/test_core_week1.py` | Đã hoàn thành & Pass |
| **FR-03, FR-04** | `src/core/detector.py`, `src/core/config.py`, `src/core/models.py` | `tests/test_core_week1.py` | Đã hoàn thành & Pass |
| **FR-05, FR-06** | `src/core/roi.py`, `src/core/config.py` | `tests/test_core_week1.py` | Đã hoàn thành & Pass |
| **FR-07, FR-08** | `src/core/distance.py`, `src/core/smoothing.py` | `tests/test_core_week2.py` | Đã hoàn thành & Pass |
| **FR-09** | `src/core/depth.py`, `src/core/pipeline.py`, `src/core/config.py`, `src/core/cli.py`, `src/app/` | `tests/test_depth_week5.py`, `tests/test_upgrades_week6.py` | Đã hoàn thành & Pass |
| **FR-10, FR-11, FR-12** | `src/core/alerts.py`, `src/core/pipeline.py` | `tests/test_core_week2.py` | Đã hoàn thành & Pass |
| **FR-13, FR-14** | `src/core/visualizer.py`, `src/core/cli.py`, `src/core/pipeline.py` | `tests/test_core_week1.py`, `tests/test_core_week2.py`, `tests/test_upgrades_week6.py` | Đã hoàn thành & Pass |
| **FR-15, FR-16** | `src/storage/event_store.py` | `tests/test_storage_dashboard_week3.py` | Đã hoàn thành & Pass |
| **FR-17, FR-18** | `src/app/controller.py`, `src/app/dashboard.py` | `tests/test_storage_dashboard_week3.py`, `tests/test_upgrades_week6.py` | Đã hoàn thành & Pass |
| **FR-19, FR-21** | `src/eval/kitti.py`, `src/eval/dashcam.py`, `src/eval/report.py`, `src/eval/cli.py` | `tests/test_eval_week4.py` | Đã hoàn thành & Pass |
| **FR-20** | `src/eval/kitti.py`, `src/eval/report.py`, `src/eval/cli.py` | `tests/test_depth_week5.py` | Đã hoàn thành & Pass |
| **NFR-06, NFR-07, NFR-08, NFR-09, NFR-10** | Toàn bộ `src/`, `.github/workflows/ci.yml` | Toàn bộ `tests/` (**unit tests offline CPU + GitHub Actions CI Python 3.10/3.11**) | Đã xác minh tự động |
| **NFR-01, NFR-03, NFR-04** | `src/core/`, `src/eval/` | Thực nghiệm KITTI (`200` mẫu / `527` xe: **`MAE = 3.05 m`** $\le 3.5\text{ m}$) & Highway Dashcam GPU `CUDA` (`2.704` frames: **`42.63 FPS`** $\ge 20\text{ FPS}$, **`100.00%` Lead Stability**, `0` ID switches) | **Đã đạt (PASS)** |
| **NFR-05** | `src/core/alerts.py`, `src/eval/dashcam.py` | Logic đo `FPR` & chống báo giả xác minh qua `tests/test_eval_week4.py` & `tests/test_core_week2.py`; sẵn sàng đo thực tế qua `--safe-videos` | Đã kiểm thử logic (tùy chọn đo thêm safe-clip) |
