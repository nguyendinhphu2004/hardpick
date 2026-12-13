# Kiến trúc HardPick

Tài liệu này mô tả hệ thống **đang chạy** trên nhánh `main`. Kiến trúc đích cho bản desktop cài đặt (Tauri) nằm ở
[DESKTOP_ARCHITECTURE.md](DESKTOP_ARCHITECTURE.md). Đặc tả chức năng ở [SPEC.md](SPEC.md), kiểm thử ở [TESTING.md](TESTING.md).

## 1. Tổng quan

HardPick là một ứng dụng web chạy trên máy người dùng. Trình duyệt mở giao diện React. Giao diện gọi một server FastAPI
nghe ở `127.0.0.1`. Server không tự chạy model: mỗi bước nặng được giao cho **một tiến trình con** chạy
`python -m hardsel.worker <task>` trong runtime Python phù hợp. Kết quả mỗi bước được ghi vào thư mục của dự án.

```mermaid
flowchart TB
    user([Người dùng]) --> ui

    subgraph browser["Trình duyệt"]
        ui["Giao diện React + Vite<br/>webapp/frontend/src/pages"]
    end

    subgraph server["Server FastAPI, 127.0.0.1:8000 (runtime core, không có torch)"]
        guard["Chặn trang ngoài<br/>Host / Origin"]
        api["API<br/>app.py"]
        reg["Danh mục dự án<br/>projects.py"]
        pipe["Pipeline 8 bước<br/>pipeline.py"]
        jobs["Bộ chạy job<br/>jobs.py"]
        read["Đọc kết quả<br/>workspace.py, real.py"]
        mach["Phần cứng, runtime<br/>machine.py, runtimes.py"]
        guard --> api
        api --> reg & pipe & read & mach
        pipe --> jobs
    end

    subgraph worker["Tiến trình con: python -m hardsel.worker &lt;task&gt;"]
        tasks["hardsel.tasks<br/>ingest, committee, score, embed,<br/>select, labels, train, evaluate"]
        lib["hardsel: models, scoring,<br/>selection, evaluation, data"]
        tasks --> lib
    end

    ui -- "HTTP JSON" --> guard
    jobs -- "spawn, 1 job một lúc" --> tasks
    tasks -- "sự kiện @@hp trên stdout" --> jobs

    subgraph disk["Ổ đĩa"]
        imgs[("Thư mục ảnh của người dùng<br/>chỉ đọc")]
        ws[("Thư mục dự án<br/>workspaces/&lt;id&gt;")]
        data[("Thư mục dữ liệu app<br/>runtimes, trọng số model, log")]
    end

    tasks --> imgs
    tasks --> ws
    read --> ws
    reg --> ws
    tasks --> data
    mach --> data
```

## 2. Các thành phần

| Thành phần | File | Việc làm |
|---|---|---|
| Giao diện | `webapp/frontend/src/pages/*.tsx` | React + TypeScript, build bằng Vite. Server phục vụ bản build tĩnh. Các trang: Overview, Image pool, Run pipeline, Model committee, Settings, Selection, Object concepts, Review, Labeling & export, Train & evaluate |
| Chặn trang ngoài | `webapp/backend/app.py` (middleware) | Chỉ trả lời khi `Host` là tên máy cục bộ (chống DNS rebinding); yêu cầu thay đổi dữ liệu phải đến từ chính trang HardPick (kiểm `Origin`) |
| API | `webapp/backend/app.py` | Endpoint JSON cho từng trang: dự án, ảnh, ủy ban, chọn ảnh, gói gán nhãn, kết quả |
| Danh mục dự án | `webapp/backend/projects.py` | Tạo, đổi tên, lưu trữ dự án. Lưu vào `library.json` sau mỗi thay đổi |
| Pipeline | `webapp/backend/pipeline.py` | Định nghĩa 8 bước: điều kiện chạy, lệnh, file đầu ra, dấu vân tay đầu vào. Tính trạng thái từng bước |
| Bộ chạy job | `webapp/backend/jobs.py` | Một hàng đợi, **một job một lúc**. Mỗi job là một tiến trình con với file log riêng; huỷ thì dừng cả cây tiến trình; server khởi động lại thì job dở được đánh dấu `interrupted` |
| Đọc kết quả | `webapp/backend/workspace.py`, `real.py` | Đọc parquet, npy, JSON của một dự án, có cache theo từng dự án để hai dự án không bao giờ thấy dữ liệu của nhau |
| Manifest, migration | `webapp/backend/manifests.py`, `migrations.py` | Ghi đầu vào, đầu ra và mã băm của mỗi bước; nâng thư mục dự án cũ lên bố cục mới |
| Phần cứng, runtime | `webapp/backend/machine.py`, `runtimes.py`, `src/hardsel/device.py` | Dò GPU và chọn thiết bị; chọn runtime `core` hoặc `ml-cu126` / `ml-cpu` cho từng bước |
| Worker | `src/hardsel/worker.py`, `protocol.py` | Một điểm vào cho mọi bước. Báo tiến độ bằng dòng sự kiện `@@hp` trên stdout |
| Phương pháp | `src/hardsel/{models,scoring,selection,evaluation,data}` | Adapter cho 3 detector, chấm bất đồng, các bộ chọn ảnh, mAP và bootstrap |
| Trọng số model | `src/hardsel/model_store.py`, `configs/` | Danh mục trọng số, kiểm SHA-256 trước khi dùng |
| Trình khởi chạy | `hardpick.cmd`, `scripts/hardpick.py` | `setup`, `start`, `doctor`, `test` |

## 3. Luồng dữ liệu: 8 bước của một dự án

Mỗi bước chỉ chạy khi các bước nó cần đã xong. Khi đầu vào của một bước thay đổi, bước đó và các bước sau nó chuyển sang
trạng thái **cũ** (stale) cho đến khi chạy lại.

```mermaid
flowchart LR
    A["1. Import folder<br/>CPU"] --> B["2. Committee predicts<br/>GPU"]
    B --> C["3. Score images<br/>CPU"]
    C --> D["4. Embeddings<br/>GPU"]
    C --> E["5. Select images<br/>danh sách khoá SHA-256"]
    D --> E
    E --> F["6. Import labels<br/>người gán nhãn"]
    F --> G["7. Train model<br/>RF-DETR-M, GPU"]
    G --> H["8. Evaluate<br/>mAP trên tập test, GPU"]
```

| Bước | Đầu vào | Đầu ra trong thư mục dự án |
|---|---|---|
| 1. Import folder | Thư mục ảnh | `images.parquet`, `near_duplicates.parquet`, `splits/` (kho U, validation V, test T) |
| 2. Committee predicts | Ảnh kho U | `cache/` dự đoán của Faster R-CNN v2, YOLOX-m, D-FINE-M (3 model chạy như một khối) |
| 3. Score images | Dự đoán của ủy ban | `scores/` điểm bất đồng từng ảnh và từng vật thể |
| 4. Embeddings | Ảnh, vật thể | `embeddings/` vector DINOv2 |
| 5. Select images | Điểm, embedding | `selections/` danh sách ảnh của mọi phương pháp và các danh sách ngẫu nhiên, kèm mã băm |
| 6. Import labels | File COCO JSON của người gán nhãn | `labels/`, `gt/` (nhãn validation, test) |
| 7. Train model | Nhãn của từng danh sách | `models/<danh sách>/` checkpoint, lịch sử train |
| 8. Evaluate | Model, nhãn test | `evaluation/results.json`: mAP, AP50, AP75, từng lớp, so với danh sách ngẫu nhiên |

Ba bước đầu đến bước 5 **không đọc nhãn**. Nhãn chỉ xuất hiện từ bước 6.

## 4. Một job chạy như thế nào

```mermaid
sequenceDiagram
    participant UI as Giao diện
    participant API as Server FastAPI
    participant J as Bộ chạy job
    participant W as Worker (tiến trình con)
    participant FS as Thư mục dự án

    UI->>API: POST /api/projects/{id}/stages/{bước}/run
    API->>API: Kiểm tra: bước trước đã xong? tham số hợp lệ?
    API->>J: Đưa job vào hàng đợi
    J->>W: spawn python -m hardsel.worker <task> --project <dir>
    loop trong khi chạy
        W-->>J: @@hp progress / log trên stdout
        UI->>API: GET .../stages, GET /api/jobs/{id}/log
    end
    W->>FS: Ghi đầu ra và manifest
    W-->>J: exit code
    J->>API: on_done: cập nhật trạng thái bước
    UI->>API: Đọc kết quả mới
```

## 5. Nơi lưu dữ liệu

| Dữ liệu | Vị trí | Ghi chú |
|---|---|---|
| Ảnh gốc | Thư mục người dùng chọn | Chỉ đọc; dự án chỉ lưu đường dẫn |
| Dự án | `workspaces/<id>/`, hoặc thư mục truyền cho `hardpick start --data` | Mọi đầu ra của 8 bước, job, log job |
| Danh mục dự án | `workspaces/library.json` | Danh sách dự án, dự án đang mở |
| Runtime Python, trọng số, log app | `%LOCALAPPDATA%\HardPick` (Windows) | Cài bằng `hardpick setup` từ lockfile có mã băm |

## 6. Runtime

| Runtime | Dùng cho | Có torch |
|---|---|---|
| `core` | Server, bước 1, 3, 6 và test của app | Không |
| `ml-cu126` | Bước có GPU NVIDIA: 2, 4, 5, 7, 8 | Có, CUDA 12.6 |
| `ml-cpu` | Như trên, trên máy không có GPU NVIDIA | Có, CPU |

## 7. Bảo mật

- Server chỉ nghe ở `127.0.0.1`.
- Yêu cầu có `Host` lạ bị từ chối với mã 403, để chống DNS rebinding.
- Yêu cầu thay đổi dữ liệu đến từ trang web khác bị từ chối với mã 403.
- Ảnh được trả theo mã ảnh có trong chỉ mục của dự án, không theo đường dẫn do trình duyệt gửi lên.
- Trang tĩnh không trả file nằm ngoài thư mục build của giao diện.
- Trọng số model được kiểm SHA-256 trước khi dùng.
- Thông tin máy chủ thuê (nếu có) chỉ nằm trong `configs/server.env`, không commit.
