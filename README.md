# Yusei — Cold-Start Active Learning trên BDD100K (`CB-Strat-QBC-Div` + `RF-DETR-M`)

[![Open Validate 100% in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/06_validate_100pct_colab.ipynb) **Kiểm chứng Paired Bootstrap 1.000× (`06_validate_100pct_colab.ipynb`)** · [![Open Resume Train in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/05_resume_train_colab.ipynb) **Train tiếp theo từng chặng (`05_resume_train_colab.ipynb`)** · [![Open All-in-One in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/00_all_in_one_colab.ipynb) **All-in-One (`00_all_in_one_colab.ipynb`)**

> **Tác giả / Tài khoản GitHub:** `Yusei1708` · **Repo Public (`main`):** [`Yusei1708/ai20k-hardsel-optimal`](https://github.com/Yusei1708/ai20k-hardsel-optimal) (**không cần GitHub token** khi chạy Colab) · **Bản tóm tắt riêng:** [`yusei.md`](yusei.md)
> **Bài toán:** Cold-Start Active Learning trên **BDD100K** (10 lớp vật thể) — chọn **10.000 ảnh** từ **70.000 ảnh chưa nhãn `U`** (tuyệt đối không đọc nhãn GT khi chọn) sao cho huấn luyện model downstream **`RF-DETR-M @ 576px`** đạt `mAP@[.5:.95]` cao nhất trên tập **Test `T` (7.943 ảnh)**.

---

## 1. Tóm tắt Kết quả Chính thức (20/20 Epoch + 1.000× Paired Bootstrap)

| Chỉ số đánh giá | `RND-s0` *(Colab đối chứng)* | `RND@10k` *(v2 TB 3 seed)* | `CMT-DIV@10k` *(v2 tốt nhất / TB)* | **`CB-Strat-QBC-Div@10k` (Yusei)** | Vượt trội của phương pháp mới |
|---|---:|---:|---:|---:|---|
| **Test `T` `mAP@[.5:.95]` (10 lớp)** | `0,2753` | `0,2755` | `0,2812` / `0,2799` | **`0,2860`** | **`+1,07 pp`** (`+3,89%`) vs RND-s0 · **`+0,48 pp`** vs CMT-DIV-s0 |
| **Paired Bootstrap 1.000× (`95% CI`, `p`)** | gốc | — | — | **`CI = [+0,73, +1,39] pp`** | **`p(Δ≤0) = 0,0000`** *(Đạt ý nghĩa thống kê tuyệt đối)* |
| **Test `T` `AP50` / `AP_small` / `AP_rare`** | `0,5006` / `0,0903` / `0,1703` | — | — | **`0,5142` / `0,0971` / `0,1828`** | **`+1,36 pp` / `+7,56%` / `+7,39%`** |
| **Lát cắt `Night` / `Daytime` / `Dense 10%`** | `0,2519` / `0,2873` / `0,2448` | — | — | **`0,2572` / `0,2988` / `0,2552`** | **Thắng 4/4 lát cắt miền** (`Night` `p = 0,0580`) |
| **Val `V` EMA đỉnh (`eval_max_dets=500`)** | `0,2921` (ep 9) | `0,2966` (`RND-s0` v2) | — | **`0,3220`** (ep 17) | **`+2,99 pp`** vs RND-s0 Colab · **`+2,54 pp`** vs v2 |
| **Tỷ lệ ảnh ban đêm** *(đích `T = 39,33%`)* | `40,48%` *(TB)* | `40,48%` | `18,75%` *(lệch miền nặng)* | **`38,70%`** | Khớp sát phân phối tập Test `T` (`-0,63 pp`) |
| **Tổng số box GT phải gán nhãn** | `182.366` | `183.379` | `237.558` | **`223.014`** | **Giảm `-6,12%`** (`-14.544` box) so với `CMT-DIV` |

---

## 2. Cách làm — Thiết kế Phương pháp `CB-Strat-QBC-Div` (v3)

### 2.1. Phân tích nhược điểm của phương pháp v2 (`CMT-DIV`)
Khi phân tích các bộ ảnh của v2 (`data/splits/selections/stats.csv`), có 2 nút thắt rõ rệt:
1. **Sụt giảm nghiêm trọng ảnh ban đêm:** Ủy ban detector pretrain phát hiện ít box ở cảnh tối nên đánh giá thấp bất đồng ban đêm — kết quả `CMT-DIV@10k` chỉ còn **`18,75%` ảnh đêm** (tụt hơn một nửa so với mức thực tế **`39,33%`** của `T`).
2. **Dư thừa lớp phổ biến & thiếu lớp hiếm:** Trọng số phẳng khiến điểm bất đồng bị chi phối bởi xe con (`car`: `126.059` box), trong khi các lớp dễ lỗi như `rider`, `motorcycle`, `bicycle`, `train` ít hơn đáng kể.

### 2.2. Kiến trúc 5 thành phần của `CB-Strat-QBC-Div` (hoàn toàn không dùng nhãn GT)
1. **Ủy ban đa kiến trúc + Count Matching (`scripts/11_predict.py`, `src/hardsel/models/yoloworld_adapter.py`, `configs/models/c4_yoloworld_l.yaml`):**
   - Kết hợp detector open-vocabulary **`YOLO-World-L` (`c4_yoloworld_l`)** (prompt trực tiếp 10 lớp BDD100K, chạy cả 2 view `orig` + `hflip`) và anchor-free **`YOLOX-m` (`c2_yolox`)**, chuẩn hoá đường cong tin cậy giữa các thành viên qua Quantile / Count Matching.
2. **Chấm điểm bất đồng cân bằng theo lớp hiếm (`src/hardsel/scoring/advanced.py`, `scripts/21_score_v3.py`):**
   - Tự ước lượng tần suất dự đoán không nhãn trên toàn kho `U` để gán trọng số nghịch đảo tần suất (kẹp trong `[1,0; 5,0]`, chuẩn hoá theo `car = 1,0`):
     `car=1,00`, `traffic light=3,05`, `traffic sign=3,16`, `pedestrian=3,25`, `truck=3,55`, `rider=3,74`, `bus=5,00`, `train=5,00`, `motorcycle=5,00`, `bicycle=5,00`.
3. **Tín hiệu TTA không cần thêm model (`orig` vs `hflip`):**
   - Ghép hộp dự đoán của `c4_yoloworld_l` giữa ảnh gốc và ảnh lật ngang để đo độ bất ổn vị trí & nhãn cục bộ (`s_tta`) tại vùng mờ, khuất, ban đêm.
4. **Phân tầng sáng / tối tự động không dùng metadata nhãn (`U_lighting_v3.parquet`):**
   - Ước lượng trực tiếp độ sáng/tương phản từng ảnh (hỗ trợ cả tùy chọn zero-shot CLIP lighting trong `scripts/cloud/colab/colab_utils.py`), phân bổ quota theo phân phối sáng/tối tự nhiên của `U` (~`38–40%` ban đêm) để **triệt tiêu lệch miền ngày/đêm** khi chọn.
5. **Đa dạng hoá theo cụm embedding `DINOv2 ViT-S/14` & Khử trùng lặp (`src/hardsel/selection/stratified.py`, `scripts/31_select_v3.py`):**
   - Trích embedding 384 chiều bằng `dinov2_vits14` (`scripts/13_embed.py`), chuẩn hoá tín hiệu từng tầng độc lập, lọc ứng viên điểm cao trong mỗi tầng rồi chọn đại diện phân bổ đều trên các cụm `k-means`, kết hợp cấm chọn trùng cặp ảnh có `pHash Hamming ≤ 4`.
   - Khoá SHA-256 trước khi huấn luyện tại [`data/splits/selections_v3/manifest.json`](data/splits/selections_v3/manifest.json) (`cb-strat-qbc-div_10000` & `cb-qbc-div-mildnight_10000`).

---

## 3. Quy trình Thực hiện & Hạ tầng Google Colab Đã xây dựng

Toàn bộ phần chạy GPU được đóng gói thành các notebook 1-click không cần GitHub token tại `notebooks/`, chạy bền bỉ trên **Google Colab Free T4 (`14,56 GB VRAM`)**:

- **Tách 2 môi trường độc lập (`/content/.venvs/select` và `/content/.venvs/rfdetr`):**
  - Giải quyết xung đột phiên bản giữa `ultralytics` / `open-clip-torch` / `transformers` (Bước 2) và `rfdetr[train]` (Bước 3) trên Colab Python `3.13.18` + `torch 2.14.1+cu130` bằng `uv venv --seed --no-managed-python --system-site-packages` và `pip install --upgrade-strategy only-if-needed`.
- **Tải checkpoint & ghi cache an toàn tuyệt đối (`src/hardsel/models/common.py`, `src/hardsel/data/predictions.py`):**
  - `download_verified_checkpoint(...)`: tải vào SSD `/tmp` có timeout & retry nối tiếp `Range`, kiểm tra đúng dung lượng byte (`yolox_m.pth = 203.114.461`, `dfine_m_obj2coco.pth = 79.117.378`) và `zipfile.is_zipfile(...)`, tự động xoá & tải lại file hỏng trên Drive trước khi copy atomic sang Drive.
  - `is_valid_parquet(...)`: kiểm tra metadata PAR1 & sidecar `.images.txt` trước khi skip cache.
- **Chia chặng nối tiếp qua nhiều phiên & Shared Drive (`MAX_EPOCHS_THIS_SESSION = 5`):**
  - Hỗ trợ cờ `--max-session-epochs` và `--out-dir` trong [`scripts/10_train.py`](scripts/10_train.py) + [`src/hardsel/models/rfdetr_adapter.py`](src/hardsel/models/rfdetr_adapter.py), dừng sạch sau mỗi 5 epoch với mã thoát `42`, ghi `status: "paused"` trong `RunContext` ([`src/hardsel/utils/run.py`](src/hardsel/utils/run.py)), tự dọn periodic checkpoint cũ (`prune_old_periodic_ckpts`) và **giữ nguyên lịch `EPOCHS = 20, LR_DROP = 15`** không bị sai lệch LR schedule.
  - Ngăn chặn skip nhầm phiên dở dang bằng `is_train_run_complete(...)` và `is_eval_cache_fresh(...)` trong [`scripts/cloud/colab/colab_utils.py`](scripts/cloud/colab/colab_utils.py).

### Diễn biến 2 mô hình đối chứng 20/20 Epoch trên Colab Tesla T4 (`seed=0`)

| Run | Mô tả | Chặng nối tiếp | Kết quả Val `V` & Test `T` |
|---|---|---|---|
| **`CB-Strat-QBC-Div-s0`** | Bộ chọn tối ưu v3 (`10.000` ảnh, `223.014` box) | 5 chặng (`Ep 1→2→7→12→15→20`, `status: ok`) | Best Val EMA **`0,3220`** (@ ep 17) · `eval_V = 0,2882` · **Test `T` = `0,2860`** |
| **`RND-s0` (Colab ctrl)** | Baseline ngẫu nhiên (`10.000` ảnh, `182.366` box) | 4 chặng × 5 ep (`Ep 1→5→10→15→20`, `status: ok`) | Best Val EMA **`0,2921`** (@ ep 9) · `eval_V = 0,2738` · **Test `T` = `0,2753`** |

---

## 4. Thông số kỹ thuật Model Downstream (`RF-DETR-M @ 576px`)

| Hạng mục | Thông số chính thức (`trainer_training_config.json` & `metrics.json`) |
|---|---|
| Kiến trúc | `RFDETRMedium` (`LWDETR`, Apache-2.0, `rfdetr 1.13.1`) |
| Backbone | `dinov2_windowed_small` (`patch_size = 16`, `num_windows = 2`, feature levels `[3, 6, 9, 12]`, `projector_scale = ["P4"]`) |
| Decoder & Detection Head | `4` layers (`hidden_dim = 256`, `dim_feedforward = 2048`, `sa_nheads = 8`, `ca_nheads = 16`, `dec_n_points = 2`), Two-stage, `300` queries, `group_detr = 13`, `ia_bce_loss = True`, `10` lớp |
| Số tham số & Trọng lượng | **`33,4 M`** trainable params (`~133,6 MB` FP32) |
| Độ phân giải đầu vào | **`576 × 576`** (`square_resize_div_64 = True`, `multi_scale = "per-batch"`, `expanded_scales = True`) |
| Optimizer & LR | `AdamW` (`fused = True`), `lr = 1e-4`, `lr_encoder = 1,5e-4`, `lr_vit_layer_decay = 0,8`, `lr_component_decay = 0,7`, `weight_decay = 1e-4`, `clip_max_norm = 0,1` |
| Lịch huấn luyện | **`20` epochs** (`12.500` steps), Step LR `lr_drop = 15` (`×0,1` từ epoch 16), `batch_size = 4 × grad_accum = 4` = **effective batch `16`**, AMP FP16, `seed = 0` |
| EMA & Inference | `use_ema = True` (`ema_decay = 0,993`, `ema_tau = 100`), `t_low = 0,05`, `top_n = 300` |
| Tài nguyên & Tốc độ (Tesla T4) | VRAM train tối đa **`4,13 GB`** · VRAM eval **`0,84 GB`** · Tốc độ suy luận **`58,26 img/s` (`17,0 ms/ảnh`)** *(RND-s0: `54,25 img/s`)* |

---

## 5. Bảng So sánh Chi tiết, Kiểm định Thống kê & Biểu đồ

### 5.1. Tổng hợp trên Test `T` (7.943 ảnh, 10 lớp) — Tất cả cùng `RF-DETR-M @ 576px`, 20/20 epoch

| Phương pháp / Run | `mAP@[.5:.95]` | `AP50` | `AP75` | `AP_small` | Chênh tuyệt đối vs `RND-s0 (Colab)` | Tăng tương đối vs `RND-s0` | Tổng box GT |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`RND-s0` (Colab đối chứng)** | **`0,2753`** | `0,5006` | `0,2562` | `0,0903` | gốc | gốc | `182.366` |
| `RND` TB (v2, 3 seed) | **`0,2755`** | — | — | — | `+0,02 pp` | `+0,07%` | `183.379` |
| `CMT-DIV` TB (v2, 2 seed) | **`0,2799`** | — | — | — | `+0,46 pp` | `+1,67%` | `237.558` |
| `CMT-DIV-s0` *(tốt nhất v2)* | **`0,2812`** | — | — | — | `+0,59 pp` | `+2,14%` | `237.558` |
| **`CB-Strat-QBC-Div` (Yusei)** | **`0,2860`** | **`0,5142`** | **`0,2652`** | **`0,0971`** | **`+1,07 pp`** | **`+3,89%`** | **`223.014` (`-6,12%`)** |

![So sánh mAP trên Test T](docs/analysis/v3_eval/test_t_comparison.png)

### 5.2. Kiểm định Paired Bootstrap 1.000× & Lát cắt Miền (`T`, Thắng 4/4 Lát cắt)

| Lát cắt trên Test `T` | `RND-s0 (Colab)` | **`CB-Strat-QBC-Div (Yusei)`** | Chênh (`pp`) | Tăng tương đối | Kiểm định 1.000× Paired Bootstrap |
|---|---:|---:|---:|---:|---|
| **Overall (`7.943` ảnh)** | `0,2753` | **`0,2860`** | **`+1,07 pp`** | **`+3,89%`** | **Mean `Δ = +1,06 pp` · 95% CI `[+0,73, +1,39] pp` · `p = 0,0000`** *(Đạt α = 0,05)* |
| **`Night` (`3.124` ảnh đêm)** | `0,2519` | **`0,2572`** | **`+0,53 pp`** | **`+2,10%`** | Mean `Δ = +0,55 pp` · 95% CI `[-0,17, +1,24] pp` · `p = 0,0580` *(Thắng 94,2% mẫu)* |
| **`Daytime` (ban ngày)** | `0,2873` | **`0,2988`** | **`+1,15 pp`** | **`+4,02%`** | Thắng vượt trội |
| **`Rainy / Snowy` (mưa/tuyết)** | `0,2716` | **`0,2738`** | **`+0,22 pp`** | **`+0,81%`** | Thắng ổn định |
| **`Dense Top 10%` (đông nhất)** | `0,2448` | **`0,2552`** | **`+1,04 pp`** | **`+4,24%`** | Vượt trội cảnh mật độ cao |
| **`AP_small` / `AP_medium` / `AP_rare`** | `0,0903` / `0,3180` / `0,1703` | **`0,0971` / `0,3330` / `0,1828`** | **`+0,68` / `+1,51` / `+1,26 pp`** | **`+7,56%` / `+4,74%` / `+7,39%`** | Vật thể nhỏ & lớp hiếm bứt phá mạnh |

![So sánh lát cắt miền trên Test T](docs/analysis/v3_eval/slice_comparison.png)

### 5.3. Chi tiết AP từng lớp trên Test `T` (Thắng 9/10 Lớp vs `RND-s0`) & Đường cong 20 Epoch

| Lớp | `RND-s0 (Colab)` | **Test `T` (`CB-Strat-QBC-Div`)** | Chênh vs `RND-s0` | Tăng tương đối | Val `V` (`CB-Strat`) |
|---|---:|---:|---:|---:|---:|
| `pedestrian` | `0,2852` | **`0,2972`** | **`+1,20 pp`** | `+4,20%` | `0,2908` |
| `rider` *(hiếm)* | `0,2270` | **`0,2458`** | **`+1,88 pp`** | **`+8,28%`** | `0,2044` |
| `car` | `0,4454` | **`0,4483`** | **`+0,29 pp`** | `+0,65%` | `0,4549` |
| `truck` | `0,3942` | **`0,3994`** | **`+0,53 pp`** | `+1,34%` | `0,3896` |
| `bus` | `0,3983` | **`0,4140`** | **`+1,57 pp`** | `+3,94%` | `0,4385` |
| `train` *(cực hiếm)* | `0,0015` | `0,0001` | `-0,14 pp` | — | `0,0375` |
| `motorcycle` *(hiếm)* | `0,2155` | **`0,2381`** | **`+2,26 pp`** | **`+10,49%`** | `0,2460` |
| `bicycle` *(hiếm)* | `0,2370` | **`0,2473`** | **`+1,03 pp`** | `+4,34%` | `0,2533` |
| `traffic light` | `0,2148` | **`0,2269`** | **`+1,21 pp`** | `+5,62%` | `0,2242` |
| `traffic sign` | `0,3341` | **`0,3431`** | **`+0,90 pp`** | `+2,69%` | `0,3425` |
| **Mean (`mAP@[.5:.95]`)** | **`0,2753`** | **`0,2860`** | **`+1,07 pp`** | **`+3,89%`** | **`0,2882`** |

![So sánh AP từng lớp vs RND-s0 trên Test T](docs/analysis/v3_eval/per_class_ap.png)

![Per-class AP Epoch 2 vs Epoch 20 trên Test T](docs/analysis/v3_eval/per_class_ap_T.png)

![Đường cong huấn luyện 20 epoch](docs/analysis/v3_eval/training_curve_20ep.png)

---

## 6. Cấu trúc File Mới / Cập nhật & Kiểm thử Tự động

| Nhóm | File chính | Vai trò |
|---|---|---|
| Chọn ảnh & Chấm điểm v3 | [`src/hardsel/scoring/advanced.py`](src/hardsel/scoring/advanced.py), [`src/hardsel/selection/stratified.py`](src/hardsel/selection/stratified.py), [`scripts/21_score_v3.py`](scripts/21_score_v3.py), [`scripts/31_select_v3.py`](scripts/31_select_v3.py) | Chấm điểm bất đồng cân bằng lớp hiếm + TTA + phân tầng sáng/tối + chọn cụm DINOv2 |
| Adapter & Safe Checkpoint | [`src/hardsel/models/yoloworld_adapter.py`](src/hardsel/models/yoloworld_adapter.py), [`src/hardsel/models/common.py`](src/hardsel/models/common.py), [`src/hardsel/models/rfdetr_adapter.py`](src/hardsel/models/rfdetr_adapter.py) | Tích hợp YOLO-World-L, tải checkpoint kiểm tra byte+ZIP, tạm dừng theo chặng `MAX_EPOCHS_THIS_SESSION` |
| Đánh giá Thống kê | [`scripts/40_compare_eval.py`](scripts/40_compare_eval.py) | Exact COCOeval Paired Bootstrap 1.000× viết bằng NumPy thuần + đa tiến trình (`p(Δ≤0)`, `Night 95% CI`, vẽ biểu đồ lát cắt) |
| Google Colab Pipeline | [`scripts/cloud/colab/colab_utils.py`](scripts/cloud/colab/colab_utils.py), [`notebooks/`](notebooks/), [`README_COLAB.md`](README_COLAB.md) | 1-click zero-token Colab, chia chặng 5 epoch, Shared Drive Editor check, xuất bundle zip |
| Dữ liệu & Báo cáo | [`data/splits/selections_v3/`](data/splits/selections_v3/), [`docs/analysis/REPORT_v3.md`](docs/analysis/REPORT_v3.md), [`docs/analysis/v3_eval/`](docs/analysis/v3_eval/), [`yusei.md`](yusei.md) | 2 bộ danh sách 10k ảnh khoá SHA-256, kết quả Bootstrap (`comparison_summary.json`, `comparison_table.md`) & biểu đồ PNG |
| Unit Tests | [`tests/test_v3_pipeline.py`](tests/test_v3_pipeline.py) | **`pytest tests/ -v` → 58 passed, 1 skipped** (bao gồm kiểm chứng bit-exact `abs <= 1e-12` của bộ tính bootstrap NumPy + đa tiến trình) |

---

## 7. Link Colab 1-Click Công khai & Trạng thái Hoàn thiện

| Notebook | Mục đích | Mở ngay trên Google Colab (không cần token) |
|---|---|---|
| [`00_all_in_one_colab.ipynb`](notebooks/00_all_in_one_colab.ipynb) | Chạy trọn gói từ đầu Bước 1 → Bước 4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/00_all_in_one_colab.ipynb) |
| [`05_resume_train_colab.ipynb`](notebooks/05_resume_train_colab.ipynb) | Resume train tiếp theo chặng 5 epoch (Shared Drive friendly) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/05_resume_train_colab.ipynb) |
| [`06_validate_100pct_colab.ipynb`](notebooks/06_validate_100pct_colab.ipynb) | Train đối chứng `RND-s0` / `Seed 1` & chạy **Paired Bootstrap 1.000×** + lát cắt `Night / Rare / Small` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/06_validate_100pct_colab.ipynb) |

- **Trạng thái kiểm chứng:** Đã hoàn tất 100% thực nghiệm đối chứng `RND-s0 (Colab)` (`0,2753`) vs `CB-Strat-QBC-Div` (`0,2860`), kiểm định **1.000× Paired Bootstrap Exact COCOeval** (`20261212-021054_compare_eval_T`, `p = 0,0000`, `95% CI = [+0,73, +1,39] pp`) và đầy đủ 4 lát cắt miền + 10 lớp. Nếu muốn mở rộng thêm kiểm định đa seed (`seed=1` cho `CB-Strat-QBC-Div`), có thể chạy [`06_validate_100pct_colab.ipynb`](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/06_validate_100pct_colab.ipynb) với `TASK_MODE = "2_train_ours_seed1_and_bootstrap"`.
