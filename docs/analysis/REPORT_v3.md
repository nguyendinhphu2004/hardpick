# Báo cáo v3 (`yusei-optimal`) vs `main` (`Q3` / `Q5`)

> **Nhánh:** `yusei-optimal` · **Ngày chạy Colab:** `2026-12-10` · **GPU:** `Tesla T4` (`14.56 GB VRAM`, Python `3.13.18`, PyTorch `2.14.1+cu130`, `rfdetr 1.13.1`)
> **Ủy ban chấm điểm v3 hoạt động:** `c4_yoloworld_l` (`orig` + `hflip`, `35.3` / `31.65 img/s`) + `c2_yolox` (`orig`, `66.93 img/s`), nhúng `DINOv2 ViT-S/14` (`79 img/s`), trọng số lớp ngược tần suất không dùng nhãn GT (run `20261210-112455_score_v3_U-v3`).
> **Run khoá danh sách:** `20261210-113414_select_v3_U-v3` · **Danh sách chính:** `data/splits/selections_v3/cb-strat-qbc-div_10000.txt` (`sha256: ff8543f71282074f3c928f1c5a2f0e6018e5856ea4f6db4258486fea67725987`) · **Biến thể phụ:** `cb-qbc-div-mildnight_10000.txt` (`sha256: cca33da1196fb0e4ddd766ed8ab1be0128c6001b9321b18b8a76afa061d21b4d`).
> **Ghi chú:** `c3_dfine (orig)` trên `U` cũng đã chạy xong (`20261210-093151_predict_c3_dfine-U-orig-v3`, `40.85 img/s`, `170.6 dets/img`) và vẫn được giữ trong cache Google Drive nếu sau này muốn chấm lại ủy ban 3 thành viên.

---

## 1. So sánh chất lượng bộ 10.000 ảnh (`yusei-optimal` vs `main` vs `T`)

Bảng dưới so sánh phân phối GT thực tế (chỉ đọc hậu kiểm để đánh giá, **không** dùng khi chọn ảnh) giữa hai danh sách v3 trên nhánh `yusei-optimal`, các danh sách v2 trên nhánh `main` (`data/splits/selections/stats.csv`), và phân phối chuẩn của tập đích `U` / `T` (`data/splits/summary.json`).

### 1a. Mật độ, thời tiết/ánh sáng và tổng số box

| Bộ dữ liệu / Phương pháp | Số ảnh | Tổng box GT | GT / ảnh | Ảnh đêm | Mưa / tuyết | Box nhỏ / ảnh | zero_gt |
|---|---:|---:|---:|---:|---:|---:|---:|
| `U` (toàn tập train chưa nhãn) | 70.000 | 1.288.405 | 18,41 | 40,04% | 15,22% | — | — |
| `T` (tập Test đích) | 7.943 | 147.695 | 18,59 | **39,33%** | 15,08% | — | — |
| `main` · `RND@10k` (TB `s0–s2`) | 10.000 | 183.379 | 18,34 | 40,48% | 15,08% | 10,11 | 0 |
| `main` · `CMT-DIV@10k` (chính v2) | 10.000 | 237.558 | 23,76 | 18,75% | 15,67% | 13,69 | 0 |
| `main` · `CMT@10k` | 10.000 | 256.772 | 25,68 | 16,02% | 14,55% | 15,07 | 0 |
| `main` · `CNT@10k` | 10.000 | 314.766 | 31,48 | 10,82% | 12,56% | 17,77 | 0 |
| `main` · `ENT@10k` | 10.000 | 143.005 | 14,30 | 85,51% | 17,32% | 8,96 | 0 |
| **`yusei-optimal` · `cb-strat-qbc-div_10000`** | **10.000** | **223.014** | **22,30** | **38,70%** | **17,06%** | **12,17** | **0** |
| `yusei-optimal` · `cb-qbc-div-mildnight_10000` | 10.000 | 223.771 | 22,38 | 31,83% | 17,41% | 12,15 | 0 |

### 1b. Phân bố 10 lớp vật thể

| Bộ dữ liệu | pedestrian | rider | car | truck | bus | train | motorcycle | bicycle | traffic light | traffic sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `main` · `RND@10k` (TB `s0–s2`) | 12.613 | 640 | 102.102 | 4.209 | 1.675 | 19,3 | 404 | 1.022 | 26.443 | 34.251 |
| `main` · `CMT-DIV@10k` | 22.440 | 1.305 | 126.059 | 7.220 | 2.918 | 21 | 835 | 2.094 | 35.553 | 39.113 |
| `main` · `CMT@10k` | 27.446 | 1.466 | 131.425 | 7.900 | 3.185 | 23 | 831 | 2.466 | 40.095 | 41.935 |
| `main` · `CNT@10k` | 41.374 | 1.744 | 165.411 | 6.776 | 2.800 | 37 | 792 | 2.760 | 48.156 | 44.916 |
| `main` · `ENT@10k` | 3.798 | 247 | 76.035 | 1.775 | 672 | 7 | 248 | 497 | 27.977 | 31.749 |
| **`yusei-optimal` · `cb-strat-qbc-div_10000`** | **26.073** | **1.920** | **95.890** | **6.110** | **2.866** | **39** | **1.098** | **3.016** | **38.998** | **47.004** |
| `yusei-optimal` · `cb-qbc-div-mildnight_10000` | 26.849 | 1.909 | 96.172 | 6.452 | 3.088 | 31 | 1.084 | 2.957 | 37.999 | 47.230 |

### 1c. Độ trùng lặp danh sách ảnh với `cb-strat-qbc-div_10000`

| Danh sách đối chiếu | Số ảnh trùng / 10.000 | Jaccard |
|---|---:|---:|
| `cb-qbc-div-mildnight_10000` | 4.827 | 0,3181 |
| `main` · `cmt-div_10000` | 2.275 | 0,1283 |
| `main` · `cnt_10000` | 2.255 | 0,1271 |
| `main` · `rnd-s0_10000` | 1.363 | 0,0731 |

**Nhận xét chất lượng chọn ảnh:**
1. **Khắc phục triệt để lệch miền ban đêm của `main`:** `CMT-DIV@10k` chỉ giữ `18,75%` ảnh đêm (tụt một nửa so với `T = 39,33%`), trong khi `cb-strat-qbc-div_10000` giữ đúng **`38,70%`** ảnh đêm và tăng ảnh mưa/tuyết lên **`17,06%`** (cao hơn `15,67%` của `CMT-DIV` và `15,08%` của `T`).
2. **Giàu lớp hiếm vượt trội dù tốn ít box gán nhãn hơn `CMT-DIV`:** Tổng box của `cb-strat-qbc-div_10000` là `223.014` (**ít hơn `-6,12%`** so với `237.558` của `CMT-DIV`), nhờ cắt bớt `23,93%` box `car` thừa (`95.890` vs `126.059`), nhưng tăng mạnh toàn bộ lớp hiếm & lớp nhỏ:
   - `rider`: **1.920** (**3,00×** `RND`, **`+47,13%`** vs `CMT-DIV`)
   - `bicycle`: **3.016** (**2,95×** `RND`, **`+44,03%`** vs `CMT-DIV`)
   - `motorcycle`: **1.098** (**2,72×** `RND`, **`+31,50%`** vs `CMT-DIV`)
   - `train`: **39** (**2,02×** `RND`, **`+85,71%`** vs `CMT-DIV`)
   - `pedestrian`: **26.073** (**2,07×** `RND`, **`+16,19%`** vs `CMT-DIV`)
   - `traffic sign`: **47.004** (**1,37×** `RND`, **`+20,17%`** vs `CMT-DIV`) và `traffic light`: **38.998** (**1,48×** `RND`, **`+9,69%`** vs `CMT-DIV`).
3. **Độc lập cao với phương pháp v2:** Độ trùng ảnh với `CMT-DIV@10k` và `CNT@10k` chỉ đạt `~22,6%` (`Jaccard ~0,128`), chứng tỏ tín hiệu nhạy lớp hiếm + TTA + phân tầng đêm/ngày tạo ra một tập huấn luyện khác hẳn về bản chất.

---

## 2. So sánh kết quả train downstream (`RF-DETR-M @ 576px`)

> [!WARNING]
> **Cảnh báo công bằng thực nghiệm:** Run `20261210-113520_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0` mới chạy xong **2 / 20 epoch** (khoảng `19,5 phút / epoch` trên Tesla T4, không có `summary.json` hoàn tất) thì phiên Colab bị ngắt. Do lỗi kiểm tra trạng thái cũ trong notebook (tưởng `checkpoint_best_ema.pth` lưu ở cuối mỗi epoch là đã train xong 20 epoch), run `20261210-125325_predict_ds_rfdetr_m-T-orig-colab-s0-cb-strat-qbc-div_10000` đã đem **checkpoint Epoch 2/20** đi chấm tập `T`. **Không được kết luận đây là kết quả cuối 20 epoch.**

### 2a. So sánh công bằng trên cùng Epoch (Val EMA trên `V`, 2.018 ảnh)

Đây là phép so sánh công bằng duy nhất hiện có ở cùng số epoch huấn luyện (`RF-DETR-M @ 576px`, effective batch = `16`, seed `0`):

| Phương pháp / Nhánh | Epoch | Val EMA `mAP@50:95` | `AP50` | `AP75` | `mAR@500` | `F1` (`Prec` / `Rec`) | Ghi chú |
|---|---:|---:|---:|---:|---:|---:|---|
| `main` · `RND-s0` (`Q4 pilot`) | **1/20** (epoch 0) | 0,260 | — | — | — | — | Best 20 ep = `0,2966` (ep 17) |
| **`yusei-optimal` · `cb-strat-qbc-div_10000`** | **1/20** (epoch 0) | **0,2764** (**+1,64 pp**) | 0,4948 | 0,2625 | 0,4192 | 0,5112 (0,6365 / 0,4369) | Cao hơn `RND-s0` ngay epoch đầu |
| **`yusei-optimal` · `cb-strat-qbc-div_10000`** | **2/20** (epoch 1) | **0,2868** | 0,5091 | 0,2820 | 0,4274 | 0,5312 (0,6431 / 0,4595) | Chỉ còn cách đỉnh 20 ep của `RND-s0` `0,98 pp` |

### 2b. Kết quả trên Test `T` (7.943 ảnh, 10 lớp) — Hiện trạng chưa đủ 20 epoch

| Nhánh / Bộ chọn | Trạng thái train | `mAP@[.5:.95]` | `AP50` | `AP75` | `AP_small` | `AP_medium` | `AP_large` | `AR100` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `main` · `RND-s0` | Đủ **20/20 ep** | 0,2763 | — | — | — | — | — | — |
| `main` · `RND-s1` | Đủ **20/20 ep** | 0,2748 | — | — | — | — | — | — |
| `main` · `RND-s2` | Đủ **20/20 ep** | 0,2755 | — | — | — | — | — | — |
| `main` · `RND` trung bình (3 seed) | Đủ **20/20 ep** | **0,2755** | — | — | — | — | — | — |
| `main` · `CMT-DIV-s0` | Đủ **20/20 ep** | **0,2812** | — | — | — | — | — | — |
| `main` · `CMT-DIV-s1` | Đủ **20/20 ep** | 0,2785 | — | — | — | — | — | — |
| `main` · `CMT-DIV` trung bình (2 seed) | Đủ **20/20 ep** | **0,2799** | — | — | — | — | — | — |
| `yusei-optimal` · `cb-strat-qbc-div_10000` | **Dở dang 2/20 ep** *(chưa so trực tiếp)* | **0,2685** | 0,4825 | 0,2532 | 0,0841 | 0,3127 | 0,5673 | 0,3580 |

### 2c. Per-class AP trên Test `T` của bản chụp Epoch 2/20 (`yusei-optimal`)

Trích từ `outputs/runs/20261210-125325_predict_ds_rfdetr_m-T-orig-colab-s0-cb-strat-qbc-div_10000/metrics.json`:

| Lớp | pedestrian | rider | car | truck | bus | train | motorcycle | bicycle | traffic light | traffic sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AP@[.5:.95] (Epoch 2/20) | 0,2840 | 0,2346 | 0,4327 | 0,3733 | 0,3998 | 0,0000 | 0,2111 | 0,2261 | 0,2037 | 0,3199 |

---

## 3. Nguyên nhân lỗi & Bước tiếp theo để hoàn tất 20 epoch

1. **Nguyên nhân lỗi đã được sửa triệt để trong repo:**
   - `rfdetr` ghi `checkpoint_best_ema.pth` ngay sau mỗi epoch có cải thiện trên `V` (kể từ epoch 0). Logic cũ trong `notebooks/00_all_in_one_colab.ipynb` và `notebooks/03_train_rfdetr_colab.ipynb` chỉ kiểm tra `(d / "checkpoint_best_ema.pth").exists()`, nên khi chạy lại sau ngắt kết nối đã skip `--resume checkpoint.pth` và đem checkpoint Epoch 2 đi eval `T`, tạo ra file cache `T_orig_colab-s0-cb-strat-qbc-div_10000.parquet`.
   - Đã bổ sung `is_train_run_complete(runs_dir, models_dir, run_key, min_epochs=EPOCHS)` trong `scripts/cloud/colab/colab_utils.py` (chỉ coi là xong khi có `summary.json` với `status == "ok"` và đủ `epochs`, kèm checkpoint hợp lệ) và kiểm tra `t_cache.stat().st_mtime >= best_ckpt.stat().st_mtime` trước khi skip eval `T`.
2. **Cách hoàn tất trên Colab:**
   - Upload lại file `notebooks/00_all_in_one_colab.ipynb` mới nhất và bấm **Runtime → Run all**.
   - Bước 1 và Bước 2 tự động `[SKIP]`; Bước 3 tự động `--resume` từ `checkpoint.pth` trên Google Drive để chạy nốt ~18 epoch còn lại (~`19,5 phút/epoch` ≈ `5,5–6 giờ`, chia qua 2–3 phiên Colab Free T4).
   - Khi đủ 20 epoch (`summary.json` báo `"ok"`), notebook tự động xoá cache `T` cũ của Epoch 2, chạy lại `11_predict.py --split T --eval`, chạy Bước 4 nếu có `>= 2` cache trên `T`, và xuất file `yusei_results_bundle.zip` mới để tổng hợp kết quả cuối.
