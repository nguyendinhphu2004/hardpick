# Nhật ký quyết định v2

Quyết định D1–D19 của v1 nằm ở `../../v1/docs/decisions.md`. Các quyết định của v2 đánh số E1, E2, … để không trùng với v1.

### 2026-12-07 · E1 · Server GPU thuê (Vast.ai) để chạy v2

- **Bối cảnh:** người dùng thuê sẵn một instance Vast.ai và đưa địa chỉ SSH để chạy v2:
  - RTX A4000 16 GB, 16 nhân CPU, 125 GB RAM, 151 GB đĩa.
  - Ubuntu 24.04, driver 595.
- **Kết nối:** cấu hình trong `configs/server.env` (chỉ ở máy local, không commit; mẫu: `configs/server.env.example`) (host, cổng, user, đường dẫn key, thư mục gốc `/workspace/demo-proj-v2`).
  - Key SSH là `~/.ssh/vast_ed25519`, nằm ngoài repo (D14 của v1). Không có secret nào trong repo.
  - Lệnh SSH người dùng đưa kèm `-L 8080:localhost:8080`, tức là chuyển tiếp cổng Jupyter của instance. Mở bằng: `ssh -i ~/.ssh/vast_ed25519 -p <port> root@<server-host> -L 8080:localhost:8080`.
- **Điều khiển:** dùng `scripts/cloud/server.sh` với các lệnh `check`, `push-code`, `push-data`, `setup`, `run` (tmux), `logs`, `pull`.
  - Truyền file bằng luồng tar qua ssh, vì Git Bash trên Windows không có rsync.
  - Mỗi lần gọi đều ghi log vào `outputs/runs/<ts>_server_<lệnh>/`.
- **Môi trường:** `envs/setup_envs.sh` là bản Linux của `setup_envs.ps1`.
  - Cài đúng phiên bản trong file lock của máy local. Bỏ các gói chỉ có trên Windows (pywinpty, win32-setctime).
  - torch 2.14.1+cu126 lấy từ index chính thức của PyTorch.
  - Cả 5 venv dựng xong, CUDA nhận GPU, pytest 32/32 pass.
- **Dữ liệu:**
  - Ảnh và nhãn BDD100K (train + val) được đẩy từ bản local, vốn lấy từ file zip chính thức (D6 của v1).
  - Lý do: đo được tốc độ đẩy từ máy local khoảng 5 MB/s, còn server tải thẳng từ dl.yf.io chỉ khoảng 1 MB/s.
  - Ảnh của tập official test không đẩy lên vì không dùng.
- **Trọng số:** YOLOX-m và D-FINE-M được adapter tự tải từ GitHub release chính thức. SHA-256 trùng với bản local.
- **Rủi ro:** instance **không có volume lưu bền** (`workspace_is_volume = false`). Nếu destroy hoặc recycle thì mất hết, nên phải chạy `server.sh pull` sau mỗi job. Không đặt Kaggle token hay bất kỳ key nào lên server.

### 2026-12-07 · E2 · Duyệt PLAN v2, chốt preregistration, chạy trên server bằng tmux

- **Quyết định của người dùng:** "từ giờ chạy trên server nhưng ở tmux để tôi có thể dễ dàng nhìn thấy, ok bắt đầu thực hiện kế hoạch v2 trên server".
- **Bốn điểm đang chờ chốt trong PLAN được giữ nguyên như đề xuất:**
  - Ủy ban gồm C1 Faster R-CNN v2, C2 YOLOX-m, C3 D-FINE-M (COCO pretrain).
  - Model downstream là RF-DETR-M, không nằm trong ủy ban.
  - Phương pháp chính là CMT-DIV.
  - Ngân sách khoảng 40 giờ GPU.
- **Preregistration:** chốt cùng ngày, trước khi có bất kỳ dự đoán nào.
- **Tmux:** mỗi job chạy trong một phiên tmux riêng trên server, khởi động bằng `scripts/cloud/server.sh run <tên> <lệnh>`.
  - Xem job: vào VS Code Remote (host `vast-v2`), mở terminal rồi gõ `tmux ls` / `tmux attach -t <tên>`.
  - Log console được ghi thêm vào `outputs/console/<tên>.log`.
- **Hệ quả:** các giai đoạn trước đây ghi "Kaggle" (Q4–Q6) chuyển sang server A4000, nên không còn phụ thuộc quota Kaggle.

### 2026-12-07 · E3 · Cụ thể hoá phần chấm điểm Q3 (chốt trước khi có điểm trên U)

Preregistration chỉ viết ở mức nguyên tắc. Các chi tiết dưới đây được chốt **trước khi** tính điểm cho U; lúc chốt mới chỉ có smoke test trên 300 ảnh V.

- **Quantile matching = khớp đường cong số box/ảnh** (`hardsel/scoring/count_match.py`):
  - Ký hiệu N_m(s) là số box trung bình mỗi ảnh của model m có điểm ≥ s, tính trên U, không dùng nhãn.
  - N_ref(s) là trung bình của các N_m(s). Điểm mới của model m: s' = N_ref⁻¹(N_m(s)).
  - Kết quả: ở cùng một ngưỡng, ba model cho cùng số box trên mỗi ảnh (smoke test: 14,1 box/ảnh ở ngưỡng 0,5 với cả ba).
  - Giới hạn: một model không thể sinh thêm box. Ở vùng điểm thấp, YOLOX (19 box/ảnh) có ít box hơn mức tham chiếu.
- **CNT** = trung bình qua 3 model của số box có điểm đã khớp ≥ 0,5.
- **ENT:**
  - Chọn model C3 D-FINE vì có COCO AP công bố cao nhất (55,1, so với Faster R-CNN v2 46,7 và YOLOX-m 46,9). Không chọn theo mAP trên V, để bộ chọn không phải đọc nhãn V.
  - Điểm ENT là entropy nhị phân trung bình của các box D-FINE có điểm đã khớp ≥ 0,3.
  - Lý do bỏ S3 (top-5 entropy): với DETR 300 query, luôn có ít nhất 5 box quanh 0,5 nên điểm bão hoà ở ln 2. Smoke test: độ lệch chuẩn chỉ 0,03.
- **S_cmt:**
  - Chỉ tính trên 8 lớp ánh xạ đủ; dự đoán traffic sign (từ stop sign) bị bỏ.
  - Tham số giữ nguyên `configs/scoring.yaml` của v1: IoU 0,55, λ = 0,5, top-5 mean, t_low = 0,05 trên điểm đã khớp.
- **Chọn ảnh:**
  - Ảnh gần trùng (pHash Hamming ≤ 4) không bao giờ được chọn cùng nhau.
  - k-means: khởi tạo k-means++ seed 0, 30 vòng Lloyd, chạy trên GPU.
  - RND dùng seed 0, 1, 2. RND iso-box dùng seed 100.


### 2026-12-08 · E4 · Khoá danh sách ảnh của Q3 (trước khi train bất kỳ model downstream nào)

- Run khoá: `20261207-171006_select_U-q3` (server, tmux `q3`). Danh sách nằm ở `data/splits/selections/`.
- Từ thời điểm này các danh sách **không được sửa**. Q4–Q6 train đúng trên các file dưới đây và kiểm SHA-256 trước khi train.

| Danh sách | Số ảnh | SHA-256 |
|---|---|---|
| `rnd-s0_2500` | 2500 | `e4198c023bb51e2c88d9ed2cc3388a7c4e53b3d331f713d86cc5e9560051c17b` |
| `rnd-s1_2500` | 2500 | `f2960cc2ebdf6b3f2a76c6ee2cd36960c5ba3c9e4a1a6f8f74a5ab1294e397d2` |
| `rnd-s2_2500` | 2500 | `3fd62fb30c46627f84bdda581da83abc22525babe7d06ee78b0fad3d662be96d` |
| `cmt_2500` | 2500 | `728f294c6956f720bdf5ae9a2f894292491299fc609cdf485c1e1a41f6e365fe` |
| `ent_2500` | 2500 | `3494005d13e49aac50c3deefee2822747ade16cb0d0cff36a8c0cb203f6c5c01` |
| `cnt_2500` | 2500 | `aac2236a665a4cfa632888aa7d7d7fd65989f3e5a52c9bfd59524ec6849ee10e` |
| `cmt-div_2500` | 2500 | `842f46c3859ef735efec9fc395eac4d66b1e74a885f6650fe4d173a5d24faa83` |
| `div_2500` | 2500 | `9953d82131efe939e75ca93696cc6b47074cc88f03609e032f54a23b617117cf` |
| `rnd-s0_5000` | 5000 | `9d6b8a0de356cf95b896a9bb8aef5ad60b6e7f94e7a6d61b2892ca734dd3022b` |
| `rnd-s1_5000` | 5000 | `eb39a8c7af4a09ebc8e19fe043dcbb6adcf0f378b7476ab3f0cc70dff3fee422` |
| `rnd-s2_5000` | 5000 | `bd548af707505e2f07438b2f9eac6502680e8439c8d6947d3203023e9a05d1f3` |
| `cmt_5000` | 5000 | `ed77c7d8b3177afc6c7caf19ffe30806cc1303b5f06f35ed587933c2c610356d` |
| `ent_5000` | 5000 | `5aefe5fadafc7fd42b0b60f497455eaedaec7aecee14bea01926cba2a92ea57a` |
| `cnt_5000` | 5000 | `86a56fa4a6b83e1ca7cf1f589ab79283496290dfc98a0226d7fb85b030759383` |
| `cmt-div_5000` | 5000 | `bb3c149a06d7e88713a8f29c241808734e1638f8bbd52f13c4301c30bebd8fbe` |
| `div_5000` | 5000 | `5ec0b8a9b4e416b3729a4c7eec985589e7e20f6984298b311a495ae728cead92` |
| `rnd-s0_10000` | 10000 | `677a8548bbb6428d1a01249a378b8688352ae4d3a97d37cfd0b2534138663cea` |
| `rnd-s1_10000` | 10000 | `60cf3ff36a2b6e63a4680f666c389e852f1bf94f4e9a9c275e0f958331915788` |
| `rnd-s2_10000` | 10000 | `437a9304ac8f4570ee48aac5ac6c632b8d28a8a7769e0af0963bd34537f701e5` |
| `cmt_10000` | 10000 | `d100035ad4dabf91761a76788cb6ca4caa15e358a66113432b86fc1cde1e48af` |
| `ent_10000` | 10000 | `21c49f01c720c1d5ae2f9db64da7a25f6f96c8655bcc3f2d72696b494c15a575` |
| `cnt_10000` | 10000 | `4325eb3ed894c8ef12ef28a1638e300e7bc98175a1aed81a6e04166329847326` |
| `cmt-div_10000` | 10000 | `e34dd23d96001b81326e012c12d0e0a5c756bcff6092275937d50b8e69a5c36d` |
| `div_10000` | 10000 | `cd8cb7878617411ebcf74897212e9964ef47742b056e97d646760b741be01ec4` |
| `rnd-isobox_10000` | 12905 | `dce83cde6473015c025e07292fbe775bf45591c70b8fba1b0259dfa6f8bc77c9` |

### 2026-12-08 · E5 · Cấu hình model downstream và pilot Q4

- **Model:** `configs/models/ds_rfdetr_m.yaml`, RF-DETR-M khởi tạo từ checkpoint COCO chính thức, 10 lớp.
  - Độ phân giải 576, giống M1 của v1.
  - Batch 8 × accum 2 = 16, lr 1e-4, AMP, seed 0, 8 worker.
- **Cách train:** `scripts/10_train.py --train U --train-list data/splits/selections/<danh sách>.txt`.
  - Danh sách được kiểm SHA-256 với `manifest.json` (E4) trước khi train.
  - Chỉ danh sách ảnh thay đổi giữa các run.
- **Pilot Q4:** RND-s0@10k, 20 epoch, lr giảm ×0,1 sau epoch 15. Rfdetr eval trên V sau mỗi epoch; T không được dùng.
  - Số epoch cuối cùng sẽ chốt từ đường cong V của pilot này.
  - Nếu số epoch chốt vẫn là 20/15 thì run pilot được dùng luôn làm run RND-s0 của Q5, và chỉ eval T một lần ở cuối.
- **Đo trên A4000:**
  - Smoke test 2.500 ảnh × 1 epoch mất 136 giây (run `20261207-171645_train_ds_rfdetr_m-rnd-s0_2500-smoke`).
  - Pilot: khoảng 6 phút mỗi epoch cho 10k ảnh, dùng 10,3 GB VRAM.

### 2026-12-08 · E6 · Xếp hàng Q5 chạy qua đêm (yêu cầu của người dùng)

- **Yêu cầu:** "sau lần chạy này còn phần nào chạy nữa không mà có thể để ở hàng đợi để sau khi phần này chạy xong thì chạy luôn".
- **Số epoch:** chốt 20 epoch, lr drop sau epoch 15, cho mọi run (xem mục "Sửa đổi" trong preregistration).
- **Cách chạy:** tmux `q5` (`scripts/queue_q5.sh`) chờ pilot Q4 xong, rồi:
  - Eval T cho pilot (chính là run RND-s0).
  - Train theo thứ tự ưu tiên: CMT-DIV (seed 0), RND-s1, RND-s2, CNT, CMT-DIV (seed 1), RND iso-box, CMT, ENT, DIV.
  - Mỗi run: train → chọn checkpoint EMA tốt nhất trên V → eval T đúng một lần.
- **Thời gian:** khoảng 2 giờ mỗi run 10k (iso-box khoảng 2,6 giờ), tổng khoảng 19 giờ.
- **Vận hành:**
  - Run lỗi thì hàng đợi tự bỏ qua và chạy tiếp; muốn chạy lại thì khởi động lại tmux `q5`, các run đã xong sẽ được bỏ qua.
  - Checkpoint định kỳ bị xoá sau mỗi run để tiết kiệm đĩa.
