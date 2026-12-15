# HighwayGuard AI

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
[![CI](https://github.com/TranHuuQuyet/distance-hightway-car/actions/workflows/ci.yml/badge.svg)](https://github.com/TranHuuQuyet/distance-hightway-car/actions/workflows/ci.yml)

**Ứng dụng Thị giác Máy tính và Học sâu xây dựng Hệ thống Giám sát Giao thông và Cảnh báo Va chạm Sớm (FCW) trên Cao tốc từ Camera Hành trình** — thực hiện theo chủ đề *Traffic Surveillance* trong khuôn khổ học phần **Hệ thống Giao thông Thông minh (ITS)**.

> Chi tiết đề cương dự án xem tại [proposal.md](./proposal.md) và đặc tả yêu cầu phần mềm (SRS) tại [docs/SRS.md](./docs/SRS.md).

## Tính năng chính
- **Nhận diện & Theo dõi phương tiện:** Phát hiện các lớp `car`, `truck`, `bus`, `motorcycle` bằng `YOLO11s` kết hợp `BoT-SORT` (có Camera Motion Compensation chống rung lắc camera).
- **Lọc làn đường mục tiêu:** Sử dụng vùng quan tâm hình thang (`supervision.PolygonZone`) để chọn phương tiện phía trước cùng làn gần nhất (`lead_vehicle`).
- **Ước lượng khoảng cách & Động học:** Tính khoảng cách bằng hình học Pinhole (`HEIGHT` / `WIDTH`) hoặc tùy chọn **Depth Anything V2 Small**, làm mượt tín hiệu bằng **1D Kalman Filter** hoặc **EMA**, ước lượng vận tốc tiếp cận $v_{rel}$ trên cửa sổ trượt và thời gian dự kiến va chạm (**TTC**).
- **Cảnh báo rủi ro 3 mức:** Phân loại `SAFE` / `WARNING` / `DANGER` theo điều kiện kết hợp `OR` (khoảng cách hoặc TTC), tích hợp **debounce** chống báo động giả và **event cooldown** chống spam nhật ký.
- **Lưu trữ & Web Dashboard (`src/storage/`, `src/app/`):** Giao diện web `Streamlit` cho phép tải video hoặc chọn clip mẫu, chỉnh tham số camera/ROI/ngưỡng cảnh báo, chuyển đổi `Pinhole` / `Depth Anything V2`, xuất & tải trực tiếp video `.mp4` đã gắn nhãn, theo dõi biểu đồ động học & mật độ 3 vùng (trái / giữa / phải), xem lại sự kiện kèm snapshot từ `SQLite` và xuất báo cáo `CSV`.
- **Bộ đánh giá định lượng (`src/eval/`):** Đo sai số khoảng cách `MAE` / `RMSE` / `Median AE` trên tập con **KITTI 3D Object Detection** (đối chiếu LiDAR ground truth `5–40 m`, so sánh `HEIGHT` vs `WIDTH`) và đo `FPS`, `ID Switch`, độ ổn định track, `False Positive Rate` trên video dashcam cao tốc.

## Cấu trúc thư mục
```text
.
├── .github/workflows/ci.yml     # CI tự động chạy pytest offline trên Python 3.10 & 3.11
├── docs/
│   ├── images/                  # Ảnh minh họa kết quả chạy thực tế trên cao tốc
│   └── SRS.md                   # Đặc tả yêu cầu phần mềm (FR, NFR, Use Cases, Schema, RTM)
├── LICENSE                      # Giấy phép MIT
├── proposal.md                  # Đề cương chi tiết dự án
├── pyproject.toml               # Cấu hình gói Python & pytest
├── requirements.txt             # Danh sách thư viện phụ thuộc
├── src/
│   ├── core/                    # Lõi xử lý độc lập UI (detect, track, ROI, Pinhole, Kalman/EMA, TTC, alerts, CLI)
│   ├── storage/                 # Lưu trữ SQLite, lưu ảnh JPEG snapshot & xuất CSV an toàn
│   ├── app/                     # Controller tách UI và giao diện Web Dashboard (Streamlit)
│   └── eval/                    # Đánh giá định lượng (KITTI LiDAR MAE, Dashcam FPS/ID Switch/FPR, Report/CLI)
└── tests/                       # Bộ kiểm thử tự động offline trên CPU (pytest)
```

## Cài đặt môi trường
Yêu cầu **Python `3.10` hoặc `3.11`** (hỗ trợ tự động chọn thiết bị theo thứ tự `cuda` → `mps` → `cpu`).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Trên Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý GPU NVIDIA (CUDA):** Để đạt tốc độ xử lý thời gian thực `20–30 FPS` trên Laptop/PC có GPU NVIDIA (như RTX 4060 Laptop 8 GB), cài bản `torch` tương ứng với CUDA trước khi chạy `pip install -r requirements.txt` (tham khảo `https://pytorch.org/get-started/locally/`).
>
> **Tùy chọn mở rộng Depth Anything V2 Small (`SPEC-005`):** Nếu muốn thử nghiệm ước lượng độ sâu đơn mắt bằng Deep Learning và so sánh 3 phương pháp trên KITTI, cài thêm optional extra:
> ```bash
> pip install -e ".[depth]"
> # hoặc: pip install "transformers>=4.45.0" "pillow>=10.0.0"
> ```

## Hướng dẫn sử dụng

### 1. Chạy lõi xử lý độc lập qua CLI (đo FPS thuần & xuất video demo)
```bash
# Chế độ mặc định (Pinhole HEIGHT + Kalman Filter)
python -m src.core.cli \
  --input data/samples/highway_demo.mp4 \
  --output outputs/highway_annotated.mp4 \
  --model yolo11s.pt \
  --device auto \
  --no-display

# Tùy chọn nâng cao (Depth Anything V2 Metric Outdoor + stride cân bằng FPS)
python -m src.core.cli \
  --input data/samples/highway_demo.mp4 \
  --output outputs/highway_depth.mp4 \
  --model yolo11s.pt \
  --device auto \
  --distance-method depth_anything \
  --depth-model depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf \
  --depth-stride 2 \
  --smoother kalman \
  --no-display
```
Các cờ bổ sung được hỗ trợ trên CLI: `--pinhole-mode {height,width}`, `--smoother {kalman,ema}`, `--distance-method {pinhole,depth_anything}`, `--depth-model <metric_id>`, `--depth-crop-ratio <0..1>`, `--depth-stride <N>`.

### 2. Chạy giao diện Web Dashboard (Streamlit)
```bash
streamlit run src/app/dashboard.py
```
- Đặt các clip mẫu vào `data/samples/` (`.mp4`, `.avi`, `.mov`, `.mkv`) hoặc upload trực tiếp trên thanh sidebar.
- Nếu sử dụng trọng số YOLO tự huấn luyện, đặt file `.pt` vào thư mục `models/`.
- Trên thanh sidebar, có thể chọn `Distance Method` (`pinhole` hoặc `depth_anything` với các checkpoint metric outdoor) và tick **Export Annotated Video (.mp4)** để tự động lưu và tải video kết quả trực tiếp từ `outputs/videos/`.
- Nhật ký sự kiện cảnh báo và ảnh snapshot được lưu tại `outputs/highwayguard_alerts.db` và `outputs/snapshots/`.

### 3. Chạy bộ đánh giá định lượng & Benchmark (`src/eval/`)

**a) Đánh giá sai số khoảng cách trên tập con KITTI (`HEIGHT` vs `WIDTH`):**
Cấu trúc thư mục tập con KITTI gồm `calib/*.txt`, `label_2/*.txt` và (khi dùng `--mode detector` hoặc `--with-depth`) `image_2/*.png`:
```bash
# Chế độ Oracle (đánh giá sai số Pinhole thuần trên GT 2D bbox, chạy CPU không cần weights)
python -m src.eval.cli kitti \
  --dataset-dir data/kitti \
  --mode oracle \
  --output-dir outputs/eval_kitti

# Chế độ Detector (chạy YOLO khớp IoU với nhãn KITTI)
python -m src.eval.cli kitti \
  --dataset-dir data/kitti \
  --mode detector \
  --model yolo11s.pt \
  --device auto \
  --output-dir outputs/eval_kitti_detector

# So sánh 3 phương pháp (Pinhole HEIGHT vs WIDTH vs Depth Anything V2 Small)
python -m src.eval.cli kitti \
  --dataset-dir data/kitti \
  --mode oracle \
  --with-depth \
  --depth-model depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf \
  --device auto \
  --output-dir outputs/eval_kitti_3way
```

**b) Benchmark hiệu năng trên video Highway Dashcam (`FPS`, `ID Switch`, `FPR`):**
```bash
python -m src.eval.cli dashcam \
  --videos data/samples/hard_brake.mp4 \
  --videos data/samples/cut_in.mp4 \
  --safe-videos data/samples/normal_highway.mp4 \
  --model yolo11s.pt \
  --device auto \
  --output-dir outputs/eval_dashcam
```
Mỗi lệnh xuất tự động 3 tệp báo cáo (`*_report.md`, `*_metrics.json`, `*_errors.csv` / `*_summary.csv`) trong `--output-dir`. Tham số `--model` chấp nhận các trọng số chuẩn (`yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt`, `yolov8s.pt`) hoặc file `.pt` cục bộ đặt trong thư mục `models/`.

### 4. Chuẩn bị dữ liệu kiểm thử (Reproducibility)
Các thư mục dữ liệu và trọng số lớn không được commit vào Git (đã khai báo trong `.gitignore`). Để tái lập thực nghiệm:

```text
data/
├── samples/                     # 3–5 clip Highway Dashcam (.mp4/.avi/.mov/.mkv, 30–60s)
│   ├── normal_highway.mp4       # Lái xe bình thường (đo False Positive Rate)
│   ├── hard_brake.mp4           # Xe phía trước phanh gấp
│   └── cut_in.mp4               # Xe tạt đầu chuyển làn
└── kitti/                       # Tập con 100–200 ảnh KITTI 3D Object Detection
    ├── calib/                   # 000000.txt ... (ma trận chiếu P2)
    ├── label_2/                 # 000000.txt ... (nhãn 2D bbox + khoảng cách LiDAR z)
    └── image_2/                 # 000000.png ... (bắt buộc khi dùng --mode detector hoặc --with-depth)
models/                          # (Tùy chọn) Đặt file trọng số .pt cục bộ tại đây
```

- **Bộ KITTI 3D Object Detection:** Tải `data_object_calib.zip`, `data_object_label_2.zip` và `data_object_image_2.zip` tại [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d), sau đó trích 100–200 mẫu vào `data/kitti/`.
- **Video Highway Dashcam:** Chuẩn bị 3–5 đoạn dashcam đường cao tốc ban ngày (đường thoáng, phanh gấp, tạt đầu, đường đông) đặt vào `data/samples/`.

### 5. Chạy bộ kiểm thử tự động (Offline CPU)
Toàn bộ **97 unit tests** (`tests/test_core_week1.py` → `tests/test_upgrades_week6.py`) chạy hoàn toàn offline trên CPU (không cần GPU, kết nối mạng hay tải trọng số):
```bash
pytest tests/ -v
```

## Kết quả thực nghiệm & Demo

### 1. Đánh giá sai số khoảng cách trên KITTI (`200` mẫu / `527` phương tiện, tầm `5–40 m`, LiDAR Ground Truth)
Kết quả thực nghiệm ở chế độ `oracle` (`python -m src.eval.cli kitti --dataset-dir data/kitti/training --mode oracle --max-samples 200`):

| Phương pháp | Matched / GT | Recall | MAE (m) | RMSE (m) | Median AE (m) | Bias (m) | Mục tiêu ($\le 3.50\text{ m}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pinhole `HEIGHT` (mặc định)** | `527 / 527` | `100.0%` | **`3.05`** | `3.92` | `2.46` | `-2.95` | **PASS** |
| **Pinhole `WIDTH`** | `527 / 527` | `100.0%` | `7.88` | `9.77` | `6.29` | `-7.80` | FAIL |

**Phân tích theo lớp phương tiện (`Pinhole HEIGHT`):**
| Lớp phương tiện | Số lượng | MAE (m) | RMSE (m) | Median AE (m) | Bias (m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `car` | `519` | `2.99` | `3.82` | `2.44` | `-2.91` |
| `truck` | `8` | `7.13` | `7.95` | `6.16` | `-5.32` |

> **Nhận xét định lượng:** Chế độ `Pinhole HEIGHT` giảm sai số `MAE` **61.3%** so với `WIDTH` (`3.05 m` so với `7.88 m`) và đạt mục tiêu đề cương ($\le 3.50\text{ m}$), khẳng định chiều cao khung bao ít bị biến dạng hơn chiều rộng khi phương tiện di chuyển lệch góc nhìn. Độ lệch âm nhẹ (`Bias = -2.95 m`) cho thấy mô hình có xu hướng ước lượng an toàn (bảo thủ) — phù hợp với bài toán cảnh báo sớm FCW.

### 2. Benchmark hiệu năng trên video Highway Dashcam (`1280×720`, GPU `CUDA`)
Kết quả chạy thực tế `python -m src.eval.cli dashcam` trên 2 clip kịch bản nguy hiểm thực tế (`2.704` khung hình):
- **Overall Average FPS:** **`42.63 FPS`** (mục tiêu $\ge 20\text{ FPS}$ — **PASS**)
- **Overall Lead Track Stability:** **`100.00%`** (`0 ID Switches` trên `982` lead frames, mục tiêu $\ge 90\%$ — **PASS**)

| Kịch bản | Thiết bị | Frames | Avg FPS | Infer (ms) | Lead Frames | ID Switches | Lead Stability | Danger Frames | Min Dist (m) | Min TTC (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `demo` | `cuda` | `1500` | `42.10` | `18.64` | `223` | `0` | `100.00%` | `165` | `2.77` | `0.95` |
| `demo2` | `cuda` | `1204` | `43.32` | `18.28` | `759` | `0` | `100.00%` | `254` | `2.70` | `2.18` |

*(Ghi chú: 2 clip trên đều thuộc nhóm tình huống có nguy cơ va chạm thực tế; khi cần đo thêm `False Positive Rate` trên clip lái xe bình thường, truyền thêm cờ `--safe-videos <clip_an_toan.mp4>`.)*

- **Thư mục Video Demo đầy đủ (Google Drive):** [Xem bộ video demo HighwayGuard AI](https://drive.google.com/drive/folders/1XFgELMmeIXPkreVTIpJUizA0rFpeZT9d?usp=sharing)

### 3. Minh họa giao diện Web Dashboard & kết quả chạy thực tế

**Giao diện Web Dashboard Streamlit (cao tốc Việt Nam — `30.5 FPS` live, `DANGER`, biểu đồ `Distance / TTC` & mật độ 3 vùng):**

![HighwayGuard AI — Streamlit Web Dashboard](docs/images/demo_streamlit_dashboard.jpg)

**Khung hình cảnh báo trực tiếp trên các kịch bản Highway Dashcam:**

| Tình huống `DANGER` — Xe tạt đầu / bám cực sát (`36.9 FPS`) | Tình huống `WARNING` — Tiếp cận nhanh xe tải (`25.2 FPS`) |
| :---: | :---: |
| ![HighwayGuard AI — DANGER Cut-In](docs/images/demo_danger_cut_in.jpg) | ![HighwayGuard AI — WARNING Truck Approach](docs/images/demo_warning_truck_approach.jpg) |
| `Lead #98 DANGER \| d=3.4m \| v=+0.2m/s \| TTC=INF` *(kích hoạt nhờ điều kiện `OR` khi bám quá sát dù `v_rel` nhỏ)* | `Lead #77 WARNING \| d=7.2m \| v=+6.9m/s \| TTC=1.0s` *(tiếp cận nhanh xe tải trong Trapezoid ROI, đang leo thang cảnh báo qua Debounce)* |

## Giấy phép & Giới hạn hệ thống
- Phát hành theo giấy phép **MIT** — xem chi tiết tại [LICENSE](./LICENSE).
- HighwayGuard AI đóng vai trò là công cụ hỗ trợ nhận thức và cảnh báo sớm nguy cơ va chạm (**FCW**) trong phạm vi nghiên cứu học thuật, **không** can thiệp điều khiển phanh/lái và không thay thế các hệ thống an toàn thương mại đạt chứng nhận.
