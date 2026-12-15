# HighwayGuard AI

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
[![CI](https://github.com/TranHuuQuyet/distance-hightway-car/actions/workflows/ci.yml/badge.svg)](https://github.com/TranHuuQuyet/distance-hightway-car/actions/workflows/ci.yml)

Hệ thống giám sát an toàn giao thông và cảnh báo nguy cơ va chạm sớm trên đường cao tốc (**Forward Collision Warning — FCW**) từ camera hành trình chuyển động, thực hiện trong khuôn khổ học phần **Hệ thống Giao thông Thông minh (ITS)**.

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
```bash
pytest tests/ -v
```

## Kết quả thực nghiệm & Demo
*(Cập nhật bảng số liệu bên dưới từ các tệp `*_report.md` sau khi chạy benchmark trên GPU mục tiêu)*

### Đánh giá sai số khoảng cách trên KITTI (`5–40 m`, LiDAR Ground Truth)
| Phương pháp | Chế độ | MAE (m) | RMSE (m) | Median AE (m) | Độ trễ Depth (ms/frame) | Mục tiêu ($\le 3.5\text{ m}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Pinhole `HEIGHT` | Oracle / Detector | *TBD* | *TBD* | *TBD* | `0.0` | *TBD* |
| Pinhole `WIDTH` | Oracle / Detector | *TBD* | *TBD* | *TBD* | `0.0` | *TBD* |
| Depth Anything V2 Small | Metric Outdoor | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### Benchmark hiệu năng trên video Highway Dashcam (`1280×720`)
| Kịch bản | Thiết bị | Avg FPS (Mục tiêu $\ge 20$) | Lead Stability (Mục tiêu $\ge 90\%$) | ID Switches | FPR Safe Clip (Mục tiêu $< 5\%$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Đường thoáng (`normal_highway.mp4`) | CUDA | *TBD* | *TBD* | *TBD* | *TBD* |
| Phanh gấp (`hard_brake.mp4`) | CUDA | *TBD* | *TBD* | *TBD* | — |
| Xe tạt đầu (`cut_in.mp4`) | CUDA | *TBD* | *TBD* | *TBD* | — |

- **Video demo & Ảnh giao diện:** *(Đính kèm link video demo 3–5 kịch bản và ảnh chụp màn hình Dashboard trong `docs/images/` trước khi nộp báo cáo cuối kỳ).*

## Giấy phép & Giới hạn hệ thống
- Phát hành theo giấy phép **MIT** — xem chi tiết tại [LICENSE](./LICENSE).
- HighwayGuard AI đóng vai trò là công cụ hỗ trợ nhận thức và cảnh báo sớm nguy cơ va chạm (**FCW**) trong phạm vi nghiên cứu học thuật, **không** can thiệp điều khiển phanh/lái và không thay thế các hệ thống an toàn thương mại đạt chứng nhận.
