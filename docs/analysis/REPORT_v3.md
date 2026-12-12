# Báo cáo Chính thức v3 · `CB-Strat-QBC-Div` vs `RND` & `CMT-DIV` (20/20 Epoch + Paired Bootstrap 1.000×)

> **Repo:** `Yusei1708/ai20k-hardsel-optimal` (`main`) · **Hoàn tất:** `2026-12-12` · **GPU:** `Tesla T4` (`14,56 GB VRAM`)
> **Ủy ban chấm điểm v3:** `c4_yoloworld_l` (`orig` + `hflip`, `35,3` / `31,65 img/s`) + `c2_yolox` (`orig`, `66,93 img/s`), nhúng `DINOv2 ViT-S/14` (`79 img/s`), trọng số lớp ngược tần suất không dùng nhãn GT (`20261210-112455_score_v3_U-v3`).
> **Danh sách 10.000 ảnh chính:** [`data/splits/selections_v3/cb-strat-qbc-div_10000.txt`](../../data/splits/selections_v3/cb-strat-qbc-div_10000.txt) (`sha256: ff8543f71282074f3c928f1c5a2f0e6018e5856ea4f6db4258486fea67725987`).

> [!IMPORTANT]
> **Kết luận chính thức (20/20 epoch + Paired Bootstrap 1.000×):** Khi huấn luyện cùng kiến trúc downstream `RF-DETR-M @ 576px` (`effective batch = 16`, `lr_drop = 15`, `seed = 0`) trong thí nghiệm đối chứng trực tiếp trên Colab Tesla T4, bộ 10.000 ảnh **`CB-Strat-QBC-Div`** đạt **`mAP@[.5:.95] = 0,2860`** trên tập **Test `T` (7.943 ảnh, 10 lớp)**:
> - Vượt **`+1,07 pp`** (`+3,89%` tương đối) so với đối chứng **`RND-s0 (Colab)`** (`0,2753`) — kiểm định **1.000× Paired Bootstrap Exact COCOeval**: `mean Δ = +1,06 pp`, **`95% CI = [+0,73, +1,39] pp`**, **`p(Δ ≤ 0) = 0,0000`** (`1.000/1.000` mẫu thắng) → **Đạt ý nghĩa thống kê tuyệt đối (`α = 0,05`, `p < 0,001`)**.
> - Vượt **`+1,05 pp`** (`+3,82%`) so với trung bình 3 seed **`RND@10k` (v2)** (`0,2755`); vượt **`+0,62 pp`** (`+2,21%`) so với TB **`CMT-DIV@10k`** (`0,2799`); và vượt **`+0,48 pp`** (`+1,72%`) so với **`CMT-DIV-s0 = 0,2812`**, trong khi **giảm `-6,12%` số box GT phải gán nhãn** (`223.014` vs `237.558`).
> - Thắng **4/4 lát cắt miền** (`Night`, `Daytime`, `Rainy/Snowy`, `Dense Top 10%`) và thắng **9/10 lớp vật thể** so với `RND-s0 (Colab)`.

---

## 1. Thông số kỹ thuật đầy đủ của Model & Cấu hình Huấn luyện

Trích trực tiếp từ `outputs/runs/20261211-011947_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0/trainer_training_config.json`, `metrics.json`, `run.log` và `20261211-025419_predict_ds_rfdetr_m-T-orig-colab-s0-cb-strat-qbc-div_10000/metrics.json`.

### 1a. Kiến trúc & Siêu tham số Model Downstream

| Hạng mục | Giá trị |
|---|---|
| Kiến trúc / Model | `RFDETRMedium` (`LWDETR`, Apache-2.0, `rfdetr 1.13.1`) |
| Backbone | `dinov2_windowed_small` (`patch_size = 16`, `num_windows = 2`, feature levels `[3, 6, 9, 12]`, `projector_scale = ["P4"]`) |
| Decoder | `4` layers, `hidden_dim = 256`, `dim_feedforward = 2048`, `sa_nheads = 8`, `ca_nheads = 16`, `dec_n_points = 2` |
| Detection head | Two-stage, `num_queries = 300`, `num_select = 300`, `group_detr = 13`, `bbox_reparam = True`, `ia_bce_loss = True`, `10` lớp BDD100K |
| Số tham số | **`33,4 M`** trainable (`33,4 M` total, ~`133,6 MB` kích thước FP32) |
| Độ phân giải đầu vào | **`576 × 576`** (`square_resize_div_64 = True`, `multi_scale = "per-batch"`, `expanded_scales = True`) |
| Huấn luyện & Tối ưu | `AdamW` (`fused = True`), AMP FP16 (`precision 16-mixed`), `lr = 1e-4`, `lr_encoder = 1,5e-4`, `lr_vit_layer_decay = 0,8`, `lr_component_decay = 0,7`, `weight_decay = 1e-4`, `clip_max_norm = 0,1` |
| Lịch LR & Batch | **`20` epochs** (`12.500` steps), Step LR `lr_drop = 15` (giảm `×0,1` sau epoch 15 → `1e-5`), `batch_size = 4 × grad_accum = 4` (**effective batch = `16`**), `seed = 0` |
| EMA & Ngưỡng suy luận | `use_ema = True` (`ema_decay = 0,993`, `ema_tau = 100`), `t_low = 0,05`, `top_n = 300` |
| Phần cứng & Hiệu năng (Tesla T4) | `CB-Strat-QBC-Div-s0`: VRAM train **`4,13 GB`** · VRAM eval **`0,84 GB`** · suy luận **`58,26 img/s` (`17,0 ms/ảnh`)** · `RND-s0 (Colab)`: VRAM **`4,13 GB`** / **`0,84 GB`** · **`54,25 img/s` (`18,3 ms/ảnh`)** |

### 1b. Nhật ký các chặng resume nối tiếp (bảo toàn lịch `EPOCHS=20, lr_drop=15`)

- **`CB-Strat-QBC-Div` (`seed=0`, 5 chặng):**
  1. `20261210-113520_train_*`: Ep 1 → 2 (`Val EMA 0,2868`, ngắt kết nối)
  2. `20261210-134153_train_*`: Ep 3 → 7 (`paused 7/20ep`, Best EMA `0,3059`, 5.880,2 s)
  3. `20261210-152838_train_*`: Ep 8 → 12 (`paused 12/20ep`, Best EMA `0,3104`, 5.799,3 s)
  4. `20261210-170903_train_*`: Ep 13 → 15 (Best EMA `0,3201`, ngắt cuối chặng)
  5. `20261211-011947_train_*`: Ep 16 → 20 (**`ok`**, Best EMA **`0,3220`**, `eval_V = 0,2882`, 5.665,2 s)
  6. `20261211-025419_predict_*`: Test `T` (**`ok`**, `mAP = 0,2860`, `987.060` dets = `124,3 dets/ảnh`, 136,3 s)
- **`RND-s0` đối chứng cùng môi trường Colab T4 (`seed=0`, 4 chặng × 5 epoch):**
  1. `20261211-032116_train_*`: Ep 1 → 5 (`paused 5/20ep`, 5.794,2 s)
  2. `20261211-050445_train_*`: Ep 6 → 10 (`paused 10/20ep`, 5.628,9 s)
  3. `20261211-063904_train_*`: Ep 11 → 15 (`paused 15/20ep`, 5.628,2 s)
  4. `20261211-082943_train_*`: Ep 16 → 20 (**`ok`**, Best EMA **`0,2921`** @ ep 9, `eval_V = 0,2738`, 5.930,7 s)
  5. `20261211-100840_predict_*`: Test `T` (**`ok`**, `mAP = 0,2753`, `1.009.681` dets = `127,1 dets/ảnh`, 146,4 s)

---

## 2. So sánh chất lượng bộ 10.000 ảnh (`CB-Strat-QBC-Div` vs `RND` vs `CMT-DIV` vs `T`)

*(Các chỉ số GT bên dưới chỉ đọc hậu kiểm để đánh giá bộ ảnh, hoàn toàn **không** sử dụng khi chấm điểm & chọn ảnh từ `U`).*

### 2a. Mật độ, điều kiện ánh sáng/thời tiết và chi phí gán nhãn

| Bộ dữ liệu / Phương pháp | Số ảnh | Tổng box GT | GT / ảnh | Ảnh đêm | Mưa / tuyết | Box nhỏ / ảnh | zero_gt |
|---|---:|---:|---:|---:|---:|---:|---:|
| `U` (toàn tập train chưa nhãn) | 70.000 | 1.288.405 | 18,41 | 40,04% | 15,22% | — | — |
| `T` (tập Test đích) | 7.943 | 147.695 | 18,59 | **39,33%** | 15,08% | — | — |
| `RND@10k` (TB `s0–s2`) | 10.000 | 183.379 | 18,34 | 40,48% | 15,08% | 10,11 | 0 |
| `CMT-DIV@10k` (chính v2) | 10.000 | 237.558 | 23,76 | 18,75% | 15,67% | 13,69 | 0 |
| `CMT@10k` | 10.000 | 256.772 | 25,68 | 16,02% | 14,55% | 15,07 | 0 |
| `CNT@10k` | 10.000 | 314.766 | 31,48 | 10,82% | 12,56% | 17,77 | 0 |
| `ENT@10k` | 10.000 | 143.005 | 14,30 | 85,51% | 17,32% | 8,96 | 0 |
| **`CB-Strat-QBC-Div@10k` (chính)** | **10.000** | **223.014** | **22,30** | **38,70%** | **17,06%** | **12,17** | **0** |
| `CB-QBC-Div-MildNight@10k` | 10.000 | 223.771 | 22,38 | 31,83% | 17,41% | 12,15 | 0 |

### 2b. Phân bố 10 lớp vật thể

| Bộ dữ liệu | pedestrian | rider | car | truck | bus | train | motorcycle | bicycle | traffic light | traffic sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RND@10k` (TB `s0–s2`) | 12.613 | 640 | 102.102 | 4.209 | 1.675 | 19,3 | 404 | 1.022 | 26.443 | 34.251 |
| `CMT-DIV@10k` | 22.440 | 1.305 | 126.059 | 7.220 | 2.918 | 21 | 835 | 2.094 | 35.553 | 39.113 |
| **`CB-Strat-QBC-Div@10k`** | **26.073** | **1.920** | **95.890** | **6.110** | **2.866** | **39** | **1.098** | **3.016** | **38.998** | **47.004** |
| Chênh vs `CMT-DIV` | **+16,19%** | **+47,13%** | **-23,93%** | -15,37% | -1,78% | **+85,71%** | **+31,50%** | **+44,03%** | **+9,69%** | **+20,17%** |

---

## 3. Kết quả chính thức trên Test `T` (7.943 ảnh, 10 lớp)

Run kiểm định đối chứng & Paired Bootstrap 1.000×: `outputs/runs/20261212-021054_compare_eval_T` (`status: ok`, kết quả lưu tại [`comparison_table.md`](v3_eval/comparison_table.md) và [`comparison_summary.json`](v3_eval/comparison_summary.json)).

### 3a. So sánh tổng hợp với các baseline (cùng model `RF-DETR-M @ 576px`, 20/20 epoch)

| Phương pháp / Run | Trạng thái | `mAP@[.5:.95]` | `AP50` | `AP75` | `AP_small` | `AP_medium` | `AP_large` | `AR100` | vs `RND-s0 (Colab)` | vs `CMT-DIV-s0` | Box GT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RND-s0` (Colab đối chứng)** | 20/20 ep | **0,2753** | **0,5006** | **0,2562** | **0,0903** | **0,3180** | **0,5635** | **0,3707** | gốc | -0,59 pp | 182.366 |
| `RND-s0` (v2 server) | 20/20 ep | 0,2763 | — | — | — | — | — | — | +0,10 pp | -0,49 pp | 182.366 |
| `RND-s1` (v2 server) | 20/20 ep | 0,2748 | — | — | — | — | — | — | -0,05 pp | -0,64 pp | 183.836 |
| `RND-s2` (v2 server) | 20/20 ep | 0,2755 | — | — | — | — | — | — | +0,02 pp | -0,57 pp | 183.934 |
| `RND` TB (3 seed v2) | 20/20 ep | **0,2755** | — | — | — | — | — | — | +0,02 pp | -0,57 pp | 183.379 |
| `CMT-DIV-s1` (v2) | 20/20 ep | 0,2785 | — | — | — | — | — | — | +0,32 pp | -0,27 pp | 237.558 |
| `CMT-DIV-s0` (tốt nhất v2) | 20/20 ep | **0,2812** | — | — | — | — | — | — | +0,59 pp | gốc | 237.558 |
| `CMT-DIV` TB (2 seed v2) | 20/20 ep | **0,2799** | — | — | — | — | — | — | +0,46 pp | -0,13 pp | 237.558 |
| **`CB-Strat-QBC-Div` (Yusei)** | **20/20 ep** | **0,2860** | **0,5142** | **0,2652** | **0,0971** | **0,3330** | **0,5684** | **0,3723** | **`+1,07 pp`** | **`+0,48 pp`** | **223.014** |

![So sánh mAP trên Test T](v3_eval/test_t_comparison.png)

### 3b. Kiểm định Thống kê Paired Bootstrap 1.000× & Đánh giá Lát cắt Miền (`T`)

*(Thực hiện bởi `scripts/40_compare_eval.py` trực tiếp từ cache dự đoán Test `T` của 2 model cùng train `seed=0`, 20/20 epoch trên Colab Tesla T4).*

| Lát cắt / Nhóm chỉ số | `RND-s0 (Colab)` | **`CB-Strat-QBC-Div (Yusei)`** | Chênh (`pp`) | Tăng tương đối | Kết luận thống kê |
|---|---:|---:|---:|---:|---|
| **Overall `mAP@[.5:.95]` (7.943 ảnh)** | `0,2753` | **`0,2860`** | **`+1,07 pp`** | **`+3,89%`** | **Bootstrap 95% CI `[+0,73, +1,39] pp` · `p = 0,0000`** *(Ý nghĩa thống kê tuyệt đối)* |
| **Overall `AP50`** | `0,5006` | **`0,5142`** | **`+1,36 pp`** | `+2,72%` | Vượt rõ rệt |
| **Overall `AP75`** | `0,2562` | **`0,2652`** | **`+0,90 pp`** | `+3,51%` | Định vị box chặt hơn |
| **`Night` (ban đêm, 3.124 ảnh)** | `0,2519` | **`0,2572`** | **`+0,53 pp`** | **`+2,10%`** | **Night 95% CI `[-0,17, +1,24] pp` · `p = 0,0580`** *(Thắng điểm; giữ vững miền đêm)* |
| **`Daytime` (ban ngày)** | `0,2873` | **`0,2988`** | **`+1,15 pp`** | **`+4,02%`** | Thắng mạnh |
| **`Rainy / Snowy` (mưa / tuyết)** | `0,2716` | **`0,2738`** | **`+0,22 pp`** | **`+0,81%`** | Thắng ổn định |
| **`Dense Top 10%` (10% ảnh đông nhất)** | `0,2448` | **`0,2552`** | **`+1,04 pp`** | **`+4,24%`** | Vượt trội cảnh phức tạp |
| **`AP_small` (vật thể nhỏ)** | `0,0903` | **`0,0971`** | **`+0,68 pp`** | **`+7,56%`** | Hưởng lợi rõ từ `CB` + `TTA` |
| **`AP_medium` (vật thể trung bình)** | `0,3180` | **`0,3330`** | **`+1,51 pp`** | **`+4,74%`** | Cải thiện lớn |
| **`AP_rare` (`rider, moto, bike, train`)** | `0,1703` | **`0,1828`** | **`+1,26 pp`** | **`+7,39%`** | Trọng số ngược tần suất hiệu quả cao |

![So sánh theo lát cắt miền trên Test T](v3_eval/slice_comparison.png)

### 3c. Chi tiết AP từng lớp trên Test `T` (đối chứng trực tiếp vs `RND-s0`, thắng 9/10 lớp)

| Lớp vật thể | `RND-s0 (Colab)` | **`CB-Strat-QBC-Div` (Ep 20)** | Chênh vs `RND-s0` | Tăng tương đối | Tiến bộ từ Ep 2 → 20 |
|---|---:|---:|---:|---:|---:|
| `pedestrian` | `0,2852` | **`0,2972`** | **`+1,20 pp`** | `+4,20%` | `+1,32 pp` |
| `rider` *(hiếm)* | `0,2270` | **`0,2458`** | **`+1,88 pp`** | **`+8,28%`** | `+1,12 pp` |
| `car` | `0,4454` | **`0,4483`** | **`+0,29 pp`** | `+0,65%` | `+1,56 pp` |
| `truck` | `0,3942` | **`0,3994`** | **`+0,53 pp`** | `+1,34%` | `+2,61 pp` |
| `bus` | `0,3983` | **`0,4140`** | **`+1,57 pp`** | `+3,94%` | `+1,42 pp` |
| `train` *(cực hiếm)* | `0,0015` | `0,0001` | `-0,14 pp` | — | `+0,01 pp` *(~15 GT box toàn Test `T`)* |
| `motorcycle` *(hiếm)* | `0,2155` | **`0,2381`** | **`+2,26 pp`** | **`+10,49%`** | `+2,70 pp` |
| `bicycle` *(hiếm)* | `0,2370` | **`0,2473`** | **`+1,03 pp`** | `+4,34%` | `+2,12 pp` |
| `traffic light` | `0,2148` | **`0,2269`** | **`+1,21 pp`** | `+5,62%` | `+2,32 pp` |
| `traffic sign` | `0,3341` | **`0,3431`** | **`+0,90 pp`** | `+2,69%` | `+2,32 pp` |
| **Mean (`mAP@[.5:.95]`)** | **`0,2753`** | **`0,2860`** | **`+1,07 pp`** | **`+3,89%`** | **`+1,75 pp`** *(vs Ep 2 = `0,2685`)* |

![So sánh AP từng lớp vs RND-s0 trên Test T](v3_eval/per_class_ap.png)

![Per-class AP Epoch 2 vs Epoch 20 trên Test T](v3_eval/per_class_ap_T.png)

---

## 4. Diễn biến huấn luyện 20 Epoch trên Val `V` (2.018 ảnh)

- Trên đánh giá định kỳ cuối mỗi epoch của `rfdetr` (`val/ema_mAP_50_95`, `eval_max_dets=500`), **`CB-Strat-QBC-Div`** đạt đỉnh **`0,3220`** tại **epoch 17 (Epoch 18/20)** — cao hơn đỉnh đối chứng **`RND-s0 (Colab)` (`0,2921` @ epoch 9)** tới **`+2,99 pp`** (`+10,24%`), và cao hơn đỉnh `RND-s0` bản v2 (`0,2966` @ epoch 17) tới **`+2,54 pp`**.
- Trên `eval_V` chuẩn `pycocotools` (`maxDets=100`, `t_low=0,05`), `CB-Strat-QBC-Div` đạt **`0,2882`** (`AP50 = 0,5084`) so với **`0,2738`** (`AP50 = 0,4885`) của `RND-s0 (Colab)` (**`+1,44 pp`**).

| Epoch (1-based) | `CB-Strat` `train/loss` | `CB-Strat` Val EMA | `CB-Strat` `AP50` | `CB-Strat` `F1` | Ghi chú |
|---:|---:|---:|---:|---:|---|
| 1 (ep 0) | 7,683 | 0,2764 | 0,4948 | 0,5112 | Khởi đầu cao ngay epoch đầu |
| 2 (ep 1) | 7,385 | 0,2868 | 0,5091 | 0,5312 | Cuối chặng 1 |
| 4 (ep 3) | 7,266 | 0,3036 | 0,5388 | 0,5325 | Vượt mốc `0,30` ngay epoch 4 |
| 6 (ep 5) | 7,201 | 0,3059 | 0,5395 | 0,5346 | Best của chặng 2 (`3→7`) |
| 10 (ep 9) | 7,107 | 0,3104 | 0,5457 | 0,5449 | Best của chặng 3 (`8→12`) |
| 15 (ep 14) | 7,051 | 0,3201 | 0,5672 | 0,5510 | Trước `lr_drop=15` |
| 16 (ep 15) | 6,914 | 0,3172 | 0,5580 | 0,5486 | Sau `lr_drop=15` (loss giảm mạnh) |
| **18 (ep 17)** | **6,854** | **0,3220** | **0,5652** | **0,5541** | **Best EMA toàn run (`+2,99 pp` vs `RND-s0 Colab`)** |
| 20 (ep 19) | 6,838 | 0,3132 | 0,5542 | 0,5596 | Hoàn tất 12.500 steps |

![Đường cong huấn luyện 20 epoch](v3_eval/training_curve_20ep.png)
