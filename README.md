# HighwayGuard AI

Hệ thống giám sát an toàn giao thông và cảnh báo nguy cơ va chạm sớm trên đường cao tốc (Forward Collision Warning — FCW) từ camera hành trình chuyển động, thực hiện trong khuôn khổ học phần **Hệ thống Giao thông Thông minh (ITS)**.

> Chi tiết đề cương dự án xem tại [proposal.md](./proposal.md).

## Tính năng chính
- **Nhận diện & Theo dõi phương tiện:** Phát hiện các lớp `car`, `truck`, `bus`, `motorcycle` bằng `YOLO11s` kết hợp `BoT-SORT` (có Camera Motion Compensation chống rung lắc camera).
- **Lọc làn đường mục tiêu:** Sử dụng vùng quan tâm hình thang (`supervision.PolygonZone`) để chọn phương tiện phía trước cùng làn gần nhất.
- **Ước lượng khoảng cách & Động học:** Tính khoảng cách bằng hình học Pinhole, làm mượt tín hiệu bằng Kalman Filter / EMA, ước lượng vận tốc tiếp cận $v_{rel}$ và thời gian dự kiến va chạm (**TTC**).
- **Cảnh báo rủi ro 3 mức:** Phân loại `SAFE` / `WARNING` / `DANGER` theo thời gian thực với cơ chế chống báo động giả (debounce) và chống trùng lặp log (event cooldown).
- **Dashboard & Nhật ký sự kiện:** Giao diện web `Streamlit` trực quan hóa mật độ giao thông theo 3 vùng (trái / giữa / phải), lưu log sự kiện cảnh báo kèm snapshot vào `SQLite` / `CSV`.
- **Đánh giá định lượng:** Script benchmark đo `FPS`, `ID Switch`, `False Positive Rate` trên video dashcam cao tốc và `MAE` khoảng cách trên tập mẫu **KITTI** (đối chiếu LiDAR ground truth).

## Công nghệ sử dụng
- **Ngôn ngữ:** Python `3.10` / `3.11`
- **Thị giác máy tính & AI:** `Ultralytics YOLO` (`YOLO11s` + `BoT-SORT`), `Roboflow supervision`, `OpenCV`, `PyTorch` (`CUDA` / `MPS` / `CPU`), `NumPy`
- **Giao diện & Lưu trữ:** `Streamlit`, `SQLite`, `CSV`
- **Kiểm thử:** `pytest`

## Cấu trúc thư mục dự kiến
```text
.
├── proposal.md       # Đề cương chi tiết dự án
├── src/
│   ├── core/         # Lõi xử lý (detect, track, ROI, Pinhole, Kalman/EMA, TTC, alert, logger, CLI)
│   ├── app/          # Giao diện Web Dashboard (Streamlit)
│   └── eval/         # Script đánh giá hiệu năng (KITTI MAE, FPS, ID Switch, FPR)
└── tests/            # Bộ kiểm thử tự động (pytest)
```

## Giới hạn hệ thống
HighwayGuard AI đóng vai trò là công cụ hỗ trợ nhận thức và cảnh báo sớm (FCW) trong môi trường học thuật, **không** can thiệp điều khiển phanh/lái và không thay thế các hệ thống an toàn thương mại đạt chứng nhận.
