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

### 2026-12-08 · E7 · Đưa DIV-CMT vào kế hoạch làm hướng thăm dò (Q5b)

- **Người dùng chốt:** "ok chốt đây là 1 hướng, đưa vào plan đi", sau khi bàn về việc dùng embedding như một module bên cạnh bất đồng bbox.
- **Lập luận:** embedding không biết detector yếu ở đâu, còn bất đồng ủy ban thì không biết ảnh thuộc loại cảnh nào. DIV-CMT dùng
  embedding để phủ các loại cảnh của toàn U, rồi dùng S_cmt để chọn ảnh khó trong từng loại cảnh.
- **Khác CMT-DIV:** CMT-DIV lọc khó trước (top-2B) rồi mới đa dạng; DIV-CMT gom cụm toàn U trước, chia ngân sách cho cụm, rồi mới
  chọn khó. Cụm cảnh ít bất đồng (ví dụ ban đêm) vẫn có phần ngân sách.
- **Tham số:** K_c = 100, cắt 2% lạc loài, α = 0,5, 2 seed train. Lý do chọn: K_c đủ lớn để tách các loại cảnh nhưng mỗi cụm vẫn có
  khoảng 700 ảnh; α = 0,5 là điểm giữa giữa phủ thuần (α = 0) và gần CMT (α = 1); chỉ train một cấu hình để tránh chọn tham số theo kết quả.
- **Thứ tự:** sau Q5 và `Q5_main.md`, trước Q6. Chi tiết: PLAN mục 12; preregistration mục "Sửa đổi".
- **Chưa sửa code.**

### 2026-12-08 · E8 · Chạy Q5b (DIV-CMT) ngay sau ENT, trước phần còn lại của Q5

- **Yêu cầu:** "sau phần train hiện tại, có thể thử trước luôn DIV-CMT không ?" Thứ tự trong E7 (sau Q5) được đổi.
- **Code:** `select_div_cmt` / `select_cmt_in_clusters` / `allocate_budget` trong `hardsel/selection/select.py` (+ 2 unit test);
  `scripts/31_select_divcmt.py` chỉ **thêm** danh sách mới vào `manifest.json`, 25 danh sách Q3 giữ nguyên (đã kiểm tra).
- **Danh sách khoá:** `div-cmt_10000`, run `20261208-163153_select_U-divcmt-q5b` (chạy ở local, k-means trên CPU),
  sha256 `db7751859ae7f053e3f552c28fa8f4f5aaa4039e261f179e754bf141969ebd6e`. Tham số đúng PLAN mục 12 (K_c 100, cắt 2%, α 0,5, seed 0).
- **Thống kê (đọc GT sau khi khoá):** 23,20 GT/ảnh, 33,5% ảnh đêm, 15,7% mưa/tuyết, mean S_cmt 0,5725. So với CMT-DIV: 23,76 GT/ảnh,
  18,8% đêm, mean S_cmt 0,5658. Dự đoán ghi trước "GT/ảnh giảm về 19–22" **sai**: số box gần như không giảm; tỉ lệ đêm đúng dự đoán.
- **Vận hành:** tmux `q5x` chờ ENT xong, dừng `q5`/`q5r` trước khi DIV kịp chạy, rồi chạy `scripts/queue_q5b.sh`:
  DIV-CMT seed 0 → seed 1 (mỗi run tối đa 2 lần thử) → `queue_q5.sh` 2 lượt cho DIV, CNT, CMT.
- **Sự cố đã sửa trước khi chạy:** danh sách ghi trên Windows có CRLF nên SHA trên Linux sẽ không khớp; đã đổi sang LF và sửa script ghi LF.

### 2026-12-08 · E9 · Giữ backend mAP `vernier` khi train; quy tắc dự phòng nếu segfault lặp lại

- **Bối cảnh:** traceback (`PYTHONFAULTHANDLER`) cho thấy một segfault xảy ra khi rfdetr nạp `vernier` 0.6.0, backend mặc định để chấm
  mAP trên V trong lúc train. Run CMT trước đó cũng chết ngay sau một lần chấm V. Run CNT chết vì lỗi CUDA khác.
- **Người dùng hỏi:** "dùng cái nào tốt nhất cho tôi". Đề xuất được áp dụng: **giữ `vernier`**.
- **Lý do:** 7/10 run Q5 đã chọn checkpoint bằng `vernier`; đổi giữa chừng tạo khác biệt về quy trình giữa các phương pháp. Hàng đợi
  đã tự thử lại 2 lần mỗi run, thiệt hại dự kiến khoảng 1–2 giờ GPU.
- **Quy tắc dự phòng (chốt trước):** run nào lỗi cả 2 lần thử thì chạy lại riêng run đó với `--set train.eval_backend=faster_coco_eval`
  (adapter đã truyền tham số này cho rfdetr; mặc định không đặt nên các run khác không đổi) và ghi vào báo cáo. Backend chỉ ảnh hưởng việc chọn checkpoint trên V; mAP trên T luôn do
  `scripts/11_predict.py` (pycocotools) tính.

### 2026-12-09 · E10 · Cách chạy bootstrap Q5, công cụ COCO eval, và phân tích độ nhạy bỏ lớp `train`

- **Người dùng yêu cầu:** "Chạy bootstrap", rồi "chuyển sang chạy trên server rồi tải về local".
- **Cài đặt bootstrap (đúng preregistration mục 4):**
  - T được lấy mẫu lại 1.000 lần, seed 0, cùng các mẫu cho mọi run, mAP tính lại ở mỗi lần.
  - Để chạy nhanh: pycocotools `evaluate()` chạy một lần cho mỗi run; mỗi lần lấy mẫu là một vector trọng số ảnh; `accumulate` thành
    tổng tích luỹ có trọng số trên GPU (`src/hardsel/evaluation/coco_boot.py`).
  - Đã kiểm tra: trọng số 1 cho đúng mAP của pycocotools ở cả 12 run; trọng số 2 cho kết quả bằng việc nhân đôi ảnh; đường GPU bằng
    đường numpy (`tests/test_coco_boot.py`).
  - CI 95% kiểu percentile. p hai phía từ phân phối bootstrap, hiệu chỉnh Holm theo hai họ đã đăng ký.
  - Chạy trên server, 16 phút. Bảng kết luận tính ở local.
- **Sai lệch đã biết:** preregistration ghi COCO eval bằng "faster-coco-eval", nhưng từ đầu mọi mAP trên T đều do pycocotools tính
  (`scripts/11_predict.py`). Đây là cùng định nghĩa COCO mAP, áp dụng như nhau cho mọi run và cố định trước khi chấm T. Giữ
  pycocotools, ghi rõ trong báo cáo.
- **Phân tích độ nhạy thêm sau khi thấy số liệu (không đăng ký trước):**
  - Lớp `train` chỉ có 13 box trong 12 ảnh T. AP của nó nhảy từ 0 đến khoảng 0,3 giữa các lần lấy mẫu, làm CI 10 lớp rộng và lệch.
  - Đã làm lại họ H1, H2/H3 và các so sánh DIV-CMT trên mAP 9 lớp (bỏ `train`), giữ nguyên δ và quy tắc.
  - **Kết luận chính vẫn là kết quả 10 lớp đã đăng ký.** Bản 9 lớp chỉ được báo cáo như bằng chứng bổ trợ.
- **Kết quả:** xem [analysis/Q5_main.md](analysis/Q5_main.md) và [analysis/Q5b_divcmt.md](analysis/Q5b_divcmt.md).

### 2026-12-09 · E11 · Thăm dò DIV-E (e-means của Meta): bước 1 cho kết quả "dừng"

- **Người dùng yêu cầu:** thử một phương pháp "thuần DIV" dùng e-means mới của Meta, nghiên cứu tính khả thi trước, rồi "Làm bước 1".
- **Nguồn code:**
  - Thư mục `contrib/e_means` lấy từ GitHub chính thức của Faiss, commit `b36ac6d`, license MIT. Giữ nguyên, không sửa, đặt ở
    `third_party/faiss_e_means/`.
  - Không dùng `pip install faiss-cpu`, vì đó là bản đóng gói của cộng đồng (theo quy tắc chỉ tải từ nguồn chính thống).
  - Nhánh PyTorch được nạp mà không cần Faiss: `src/hardsel/selection/emeans.py`.
- **Đã chốt trước khi chạy** (preregistration "Sửa đổi 2026-12-09"): cấu hình mặc định, spherical, seed 0, quy tắc dừng hai điều kiện,
  dự đoán.
- **Kết quả:**
  - e-means cho MSE trong cụm thấp hơn Lloyd 4,7%, nhưng không giảm số cụm 1 ảnh (khoảng 1.530, tức khoảng 15% danh sách là ảnh lạc).
  - Danh sách khác DIV đúng bằng mức khác do đổi seed (trùng 18,8% so với 17,3%).
  - Điều kiện 1 không đạt nên **dừng, không train**. Chi tiết: [analysis/Q5c_dive.md](analysis/Q5c_dive.md).
- **Phát hiện phụ:** k-means K = 10.000 không tái lập được giữa các phần cứng. Lloyd seed 0 chạy lại ở local chỉ trùng 30% với danh
  sách DIV khoá trên server. Kết quả Q5 không bị ảnh hưởng vì mọi danh sách đã được khoá bằng SHA-256 trước khi train. Q7 phải ghi
  chú điểm này.

### 2026-12-09 · E12 · Thăm dò Q5d (4 hướng sau tra cứu tài liệu) và chạy Q6

- **Người dùng yêu cầu:** "Chạy Q6"; sau lượt tra cứu tài liệu về đánh giá dữ liệu, độ tương đồng và gom cụm thì "thử cả 4 hướng".
- **Đăng ký trước:** cấu hình, so sánh và dự đoán của 4 hướng ghi ở preregistration "Sửa đổi 2026-12-09 (Q5d)" trước khi khoá danh
  sách. Cả 4 là thăm dò, không thuộc họ kiểm định đã đăng ký; Holm chỉ áp trong họ 4 hướng so với RND.
- **Chọn model embedding:**
  - SigLIP 2 `google/siglip2-base-patch16-224` (Hugging Face, tài khoản chính thức của Google, Apache-2.0), bản base để chạy vừa A4000
    và để so một yếu tố với DINOv2 ViT-S/14.
  - Crop vật thể dùng lại DINOv2 ViT-S/14 (đã có), trung bình token patch, 112 px.
  - Không dùng DINOv3, Perception Encoder hay Grounding DINO/SAM 2: hoặc cần class name, hoặc nặng hơn nhiều so với lợi ích dự kiến.
- **Nơi tính:** bảng vật thể committee (`outputs/scores/U_objects_q3.parquet`, 6,39 triệu dòng, 1,27 triệu vật thể p_max ≥ 0,5) tính ở
  local và tái tạo S_cmt với sai số 2,6e-8. Embedding SigLIP 2 (70.000 ảnh) và crop vật thể (1,25 triệu crop) chạy trên server, song song
  với Q6 (GPU dư). CMT-N và DIV-CMT-H khoá ở local; DIV-CMT-S và OBJ-CMT khoá trên server. Manifest hai nơi đã đồng bộ, SHA khớp (31 danh
  sách).
- **Thứ tự chạy:** Q6 trước (4 run nhỏ), rồi `queue_q5d.sh` tự kiểm SHA 4 danh sách và train seed 0 của cả 4, sau đó seed 1. Mỗi run được
  thử tối đa 3 lần; lần 3 dùng `faster_coco_eval` theo quy tắc dự phòng E9.
- **Sự cố:** Q6 RND-s0 5k lần thử 1 chết do segfault ở worker DataLoader; lần thử 2 chạy được. Các run Q6 khác chạy được ngay lần đầu.
- **Kết quả đã kiểm ở mức danh sách:** DIV-CMT-S trùng DIV-CMT 81%, nên dự đoán "trùng < 50%" **sai**. Chi tiết ở PLAN mục 14.1.
