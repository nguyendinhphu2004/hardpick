# v2: chọn ảnh khó bằng ủy ban detector pretrain (bối cảnh không có nhãn)

Bắt đầu ngày 2026-12-07, kế thừa hạ tầng của `../v1/` (xem `../v1/ARCHIVED.md`).

**Bài toán.** Một doanh nghiệp có khoảng 70k ảnh dashcam chưa có nhãn (official train của BDD100K) và chỉ đủ ngân sách gán nhãn khoảng 10k ảnh:

1. Một ủy ban detector pretrain sẵn (không finetune) dự đoán toàn bộ kho ảnh.
2. Các ảnh mà ủy ban bất đồng nhiều được chọn đi gán nhãn. Trong giả lập, "gán nhãn" chỉ là lấy GT có sẵn.
3. Chứng minh giá trị bằng cách train cùng một model trên 10k ảnh đã chọn và trên 10k ảnh ngẫu nhiên, rồi so mAP trên tập test.

**Kế hoạch:** [docs/PLAN.md](docs/PLAN.md). **Tiêu chí chốt trước:** [docs/preregistration.md](docs/preregistration.md). Cả hai còn là bản nháp, chờ duyệt.

## Cấu trúc thư mục

```
v2/
├── docs/          tài liệu: PLAN, preregistration, decisions, experiment_log
│   ├── analysis/  báo cáo phân tích từng giai đoạn (+ figures/, tables/)
│   └── references/ report tuần 4, research_notes
├── configs/       mọi tham số (đường dẫn, dữ liệu, split, chấm điểm, models/*.yaml)
├── data/          đầu vào: raw/ (BDD100K), processed/ (parquet, COCO), splits/
├── src/hardsel/   package: data · models · scoring · selection · evaluation · utils
├── scripts/       entry point đánh số theo pipeline; cloud/ = tooling Kaggle (đẩy job, kéo kết quả)
├── tests/         unit test
├── envs/          requirements, lock/, setup_envs.ps1
├── outputs/       mọi thứ do các lần chạy sinh ra: checkpoints/, cache/, models/ …
│   └── runs/      mỗi lần chạy một thư mục (config, run.log, env.json, metrics.json) + index.csv
└── third_party/   mã nguồn chính thức YOLOX, D-FINE
```

Hai thư mục ẩn `.venvs/` (môi trường) và `.cache/uv` (cache cài đặt) không đưa vào git. Trong `outputs/`, git chỉ theo dõi `runs/` (log nhỏ).

| Gói con của `hardsel` | Nội dung |
|---|---|
| `data` | BDD100K → bảng và COCO, chia split, cache dự đoán thống nhất (`ImageDets`, `PredictionCache`) |
| `models` | adapter cho từng framework (torchvision, RF-DETR, YOLOX, D-FINE) |
| `scoring` | gom cụm hộp, căn chỉnh điểm, S_cmt và các baseline một model |
| `selection` | chọn ảnh theo ngân sách (top-M → DINOv2 k-means), xuất danh sách |
| `evaluation` | ghép hộp, metric, bootstrap, nhãn khó của v1 |
| `utils` | config, đường dẫn theo máy, RunContext (log mỗi lần chạy) |

## Đã có sẵn (chuyển từ v1)

- **Dữ liệu:** `data/raw/bdd100k` (nhãn bản 2018); `data/processed/{images,boxes,near_duplicates}.parquet`.
- **Trọng số pretrain:** `outputs/checkpoints/{yolox_m.pth, dfine_m_obj2coco.pth}`. Trọng số torchvision và RF-DETR được tự tải từ nguồn chính thức khi dùng.
- **Môi trường:** `.venvs/{core, torchvision, rfdetr, yolox, dfine}`. Dựng lại offline bằng lệnh:

```powershell
powershell -ExecutionPolicy Bypass -File envs/setup_envs.ps1 -Name core -FromLock
```

## Chạy trên server GPU (Vast.ai, xem `docs/decisions.md` E1)

```bash
bash scripts/cloud/server.sh check                         # GPU, đĩa, job đang chạy
bash scripts/cloud/server.sh push-code                     # đẩy code sau mỗi lần sửa
bash scripts/cloud/server.sh run q1 .venvs/yolox/bin/python scripts/11_predict.py ...   # chạy trong tmux
bash scripts/cloud/server.sh logs q1                       # xem log console
bash scripts/cloud/server.sh pull                          # kéo outputs/runs + cache về (server không lưu bền!)
```

Dựng lại môi trường trên server: `bash scripts/cloud/server.sh setup` (gọi `envs/setup_envs.sh`).

## Quy ước

- Mọi lần chạy đều ghi log vào `outputs/runs/`.
- Tài liệu viết tiếng Việt, code viết tiếng Anh.
- Job cloud có script trong `scripts/cloud/`, và kết quả được kéo về `outputs/`.
- Dataset và kernel Kaggle để private. Không đưa ảnh BDD100K lên GitHub. Chỉ tải từ nguồn chính thức.
