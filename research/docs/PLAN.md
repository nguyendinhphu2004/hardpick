# Kế hoạch v2: chọn ảnh khó bằng ủy ban detector pretrain, chứng minh bằng huấn luyện downstream

> **Trạng thái: ĐÃ DUYỆT (2026-12-07), rà lại 2026-12-08; cập nhật 2026-12-10 (Q6 và Q5d xong, đã có bootstrap, server đã huỷ).** Mọi điểm từng ghi "cần chốt" đã được chốt như đề xuất (decisions.md E2).
> Toàn bộ job chạy trên server GPU thuê (RTX A4000 16 GB, decisions.md E1), mỗi job một phiên tmux. Tiêu chí đánh giá chốt riêng trong
> [preregistration.md](preregistration.md); chi tiết kỹ thuật chốt trong [decisions.md](decisions.md) (E3 chấm điểm, E4 khoá danh sách,
> E5 cấu hình downstream, E6 hàng đợi Q5, E7 hướng thăm dò DIV-CMT, E11 DIV-E, E12 Q5d).
> Kết quả và hạ tầng của v1 xem [../../v1/ARCHIVED.md](../../v1/ARCHIVED.md).

## 1. Bài toán

Một doanh nghiệp có khoảng 70k ảnh dashcam **chưa có nhãn nào**, và chỉ đủ tiền gán nhãn khoảng 10k ảnh. Câu hỏi đặt ra:
nên chọn 10k ảnh nào để model train trên đó đạt kết quả tốt nhất?

Cách làm đề xuất gồm ba bước:

1. Cho một **ủy ban detector pretrain sẵn** (train trên COCO, không finetune) dự đoán toàn bộ kho ảnh.
2. Ảnh nào các thành viên ủy ban **bất đồng** nhiều thì coi là "khó", và được ưu tiên đưa đi gán nhãn.
3. **Chứng minh:** train cùng một model, với cùng cấu hình, trên 10k ảnh được chọn và trên 10k ảnh ngẫu nhiên, rồi so mAP trên
   cùng một tập test. Nếu bộ ảnh được chọn cho mAP cao hơn một cách đáng tin cậy, cách chọn có giá trị.

Trong giả lập, BDD100K đóng vai kho ảnh của doanh nghiệp. Bước "gán nhãn" chỉ là lấy GT có sẵn của các ảnh đã chọn. Bộ chọn
ảnh **không được nhìn GT** của kho ảnh ở bất kỳ bước nào.

**Khác biệt cốt lõi so với v1:** v1 finetune ủy ban trên L0 và đo "độ khó" bằng một detector tham chiếu R (lift@1000). v2 không
dùng nhãn nào trước khi chọn, và đo giá trị của ảnh được chọn bằng **mAP downstream**.

## 2. Dữ liệu và cách chia

Dùng lại bảng ảnh, nhãn và nhóm ảnh gần trùng của v1. Cách chia theo nhóm phiên ghi đảm bảo không rò rỉ giữa các tập (D7 của v1).

| Tập | Nguồn | Số ảnh | Vai trò trong v2 |
|---|---|---|---|
| **U** (kho chưa nhãn) | official train, gồm L0 + R_train + pool của v1 | 70.000 | Ủy ban dự đoán; các phương pháp chọn ảnh từ đây |
| **V** (dev) | official val | 2.018 | Chọn checkpoint và kiểm tra hội tụ cho model downstream. Không dùng để chọn ảnh |
| **T** (test) | official val | 7.943 | **Chỉ** để báo mAP cuối cùng |

- V và T giữ nguyên như v1 (`v1/data/splits/V.txt`, `T.txt`) để số liệu so sánh được với v1. U là hợp của ba tập train còn lại.
- Giả định thực tế: doanh nghiệp có sẵn một tập nhỏ đã gán nhãn để validate (V) và test (T). Hai tập này **không** dùng để chọn
  ảnh hay hiệu chỉnh ủy ban.
- 10 lớp BDD giữ như v1: pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign.

## 3. Ủy ban pretrain

### 3.1 Thành viên (đã chốt, Q1 xác nhận)

| Thành viên | Họ kiến trúc | Trọng số pretrain (nguồn chính thức) | Đã có trong dự án |
|---|---|---|---|
| C1 Faster R-CNN R50-FPN v2 | two-stage, anchor | COCO, `torchvision` (download.pytorch.org) | adapter; trọng số tự tải |
| C2 YOLOX-m | one-stage, anchor-free | COCO, GitHub release Megvii-BaseDetection | adapter + `yolox_m.pth` |
| C3 D-FINE-M | DETR | Objects365 → COCO, GitHub release Peterande | adapter + `dfine_m_obj2coco.pth` |

- Ba họ kiến trúc khác nhau giúp ủy ban "nghĩ khác nhau". Cả ba đều tận dụng được code và trọng số đã có.
- **RF-DETR-M không nằm trong ủy ban**, vì dành cho vai model downstream (mục 5). Nếu model đánh giá cũng là thành viên ủy ban,
  kết quả dễ bị thiên lệch: ảnh được chọn có thể chỉ khó với riêng model đó.
- Zero-shot trên V (Q1), mAP 8 lớp ánh xạ: C1 0,210 · C2 0,190 · C3 0,245; tốc độ trên A4000: 31 / 203 / 95 ảnh/giây.
- Mở rộng tuỳ chọn: thêm một detector open-vocabulary (OWLv2 hoặc Grounding DINO) để phủ lớp rider và traffic sign. Chỉ làm khi
  phần chính đã xong.

### 3.2 Ánh xạ lớp COCO → BDD

| BDD | COCO | Ghi chú |
|---|---|---|
| pedestrian | person | |
| car, truck, bus, train, motorcycle, bicycle | cùng tên | |
| traffic light | traffic light | |
| traffic sign | stop sign | chỉ dùng cho zero-shot 10 lớp ở Q1; **bỏ khỏi** S_cmt vì chỉ phủ một phần rất nhỏ |
| rider | (không có) | không có lớp tương ứng |

- Bất đồng được tính trên **8 lớp ánh xạ được** (mọi lớp trừ rider và traffic sign; decisions.md E3). Hệ quả: bộ chọn gần như "mù" với
  hai lớp này; đây là giới hạn cần nêu trong báo cáo.
- Model downstream vẫn train và đánh giá đủ **10 lớp**, vì nhãn mô phỏng có đủ 10 lớp.
- Biến thể không phân biệt lớp (class-agnostic) và biến thể S_TTA (dùng thêm dự đoán ảnh lật ngang đã có từ Q2) **chưa làm**; để tuỳ chọn.

### 3.3 Căn chỉnh điểm tin cậy không dùng nhãn

v1 hiệu chỉnh nhiệt độ trên V, tức là có dùng nhãn. v2 thay bằng **khớp đường cong số box/ảnh** trên chính U (một dạng quantile
matching, decisions.md E3; `hardsel/scoring/count_match.py`):

- N_m(s) là số box trung bình mỗi ảnh của model m có điểm ≥ s; N_ref là trung bình của các N_m. Điểm mới: s' = N_ref⁻¹(N_m(s)).
- Sau khi khớp, ở cùng một ngưỡng cả ba model cho cùng số box/ảnh (trên U: 13,81 box/ảnh ở ngưỡng 0,5). Không dùng nhãn nào.
- Biến thể dùng điểm thô: chưa làm, để tuỳ chọn.

## 4. Các phương pháp chọn ảnh

Mọi phương pháp chọn từ U, với ngân sách B ∈ {2.500, 5.000, **10.000**}. Khi đã chọn một ảnh, các ảnh gần trùng với nó (pHash
Hamming ≤ 4, `near_duplicates.parquet`) bị loại khỏi lượt chọn. "Điểm đã khớp" là điểm sau bước khớp ở mục 3.3.

| Mã | Phương pháp | Dùng gì |
|---|---|---|
| **RND** | Ngẫu nhiên, 3 lần rút độc lập (seed 0, 1, 2) | không dùng gì |
| **RND iso-box** | Ngẫu nhiên (seed 100), thêm ảnh cho đến khi tổng số box GT bằng CMT-DIV@10k (12.905 ảnh). Chỉ để so iso-box | không dùng gì |
| **CMT** | Top-B theo S_cmt (bất đồng ủy ban; gom cụm IoU ≥ 0,55, JSD; gộp về ảnh bằng trung bình top-k, như v1) | ủy ban |
| **CMT-DIV** (phương pháp chính) | Lấy top-2B theo S_cmt, nhúng DINOv2 ViT-S/14, k-means với K = B (k-means++ seed 0, 30 vòng, GPU); mỗi cụm chọn ảnh có S_cmt cao nhất | ủy ban + embedding |
| **ENT** | Bất định của một model: entropy nhị phân trung bình của các box D-FINE (C3) có điểm đã khớp ≥ 0,3. C3 chọn vì COCO AP công bố cao nhất, không xem V (E3) | 1 model |
| **CNT** | Trung bình qua 3 thành viên của số box có điểm đã khớp ≥ 0,5 | ủy ban |
| **DIV** | Chỉ đa dạng: k-means DINOv2 với K = B trên toàn U, chọn ảnh gần tâm cụm nhất (kiểu TypiClust) | embedding |
| **DIV-CMT** (thăm dò, Q5b) | Ngược thứ tự của CMT-DIV: k-means DINOv2 với K_c = 100 trên toàn U, cắt 2% ảnh xa tâm mỗi cụm, chia ngân sách cho cụm theo `n_c ∝ \|c\|^0,5 · mean_S_cmt(c)^0,5`, trong cụm chọn theo S_cmt. Chỉ chạy @10k, không thuộc H1 (mục 12) | embedding + ủy ban |
| DIV-E (thăm dò, Q5c) | DIV nhưng gom cụm bằng e-means của Meta. **Dừng ở bước 1, không train** (mục 13) | embedding |
| CMT-N (thăm dò, Q5d ③) | Như CMT-DIV nhưng điểm ảnh = trung bình bất đồng trên mỗi vật thể committee, không thưởng ảnh đông (mục 14) | ủy ban + embedding |
| DIV-CMT-H (thăm dò, Q5d ②) | k-means phân cấp 5.000/500/50 trên DINOv2, chia ngân sách cân bằng từ trên xuống, ở cụm lá chọn S_cmt cao nhất (mục 14) | embedding + ủy ban |
| DIV-CMT-S (thăm dò, Q5d ④) | DIV-CMT nhưng embedding SigLIP 2 thay DINOv2 (mục 14) | embedding + ủy ban |
| OBJ-CMT (thăm dò, Q5d ①) | Phủ "concept" vật thể: crop vật thể committee, gom cụm theo lớp giả, độ khó concept = bất đồng; chọn tham lam phủ rồi giảm rủi ro (mục 14) | ủy ban + embedding vật thể |

Lý do có CMT-DIV và DIV: nhiều nghiên cứu cho thấy khi bắt đầu từ con số 0 (cold-start), chọn thuần theo độ bất định có thể còn
thua ngẫu nhiên (Hacohen và cộng sự, 2022), vì các ảnh được chọn bị dồn vào cùng một kiểu khó. CNT là đối chứng quan trọng: nếu
CMT chỉ thắng nhờ chọn ảnh đông vật thể, CNT cũng sẽ thắng.

**Danh sách ảnh của mọi phương pháp được sinh và khoá (lưu hash SHA-256) trước khi bất kỳ model downstream nào được train.** Đã
khoá 25 danh sách ở Q3 (decisions.md E4): mỗi ngân sách 8 danh sách (RND × 3, CMT, CMT-DIV, ENT, CNT, DIV), cộng RND iso-box @10k. Các danh sách thăm dò được khoá riêng trước khi train: DIV-CMT (E8), DIV-E (E11, không train) và 4 danh
sách Q5d (E12). Manifest hiện có 31 danh sách.

## 5. Huấn luyện và đánh giá downstream

- **Model downstream (đã chốt): RF-DETR-M**, khởi tạo từ trọng số COCO chính thức, finetune 10 lớp BDD. Lý do chọn: không thuộc
  ủy ban, đã có adapter, và đã đạt mAP V 0,258 trên 3k ảnh ở v1.
- **Cấu hình** (`configs/models/ds_rfdetr_m.yaml`, decisions.md E5): độ phân giải 576, batch 8 × accum 2, lr 1e-4, AMP, 8 worker,
  **20 epoch, lr giảm ×0,1 sau epoch 15**. Trên A4000: khoảng 6 phút/epoch cho 10k ảnh, khoảng 2 giờ/run, 10,3 GB VRAM.
- **Cùng một cấu hình cho mọi phương pháp:** độ phân giải, lr, batch, số epoch, augmentation và seed giống hệt nhau. Chỉ danh sách
  ảnh train thay đổi.
- **Số epoch:** pilot RND@10k (Q4) eval trên V sau mỗi epoch. Số epoch 20/15 được chốt trước khi pilot chạy xong để xếp hàng Q5 qua
  đêm (preregistration mục "Sửa đổi"). Đường cong V của pilot gần phẳng sau khoảng 9 epoch, tốt nhất ở epoch 17, nên 20 epoch không
  bất lợi.
- **Seed train:** 0 cho mọi run; riêng CMT-DIV có thêm seed 1 để ước lượng dao động do train.
- **Checkpoint báo cáo:** checkpoint EMA tốt nhất trên V. Sau đó đánh giá trên T **đúng một lần**.
- **Chỉ số:**
  - Chính: mAP@[.5:.95] trên T, 10 lớp.
  - Phụ: AP50; AP từng lớp; AP lớp hiếm (rider, motorcycle, bicycle); mAP theo lát cắt (đêm, mưa/tuyết, ảnh đông vật thể).
  - Kiểm định: bootstrap ghép cặp trên ảnh của T, ngưỡng δ và hiệu chỉnh Holm theo preregistration.
- **So sánh công bằng theo chi phí gán nhãn:** ảnh khó thường nhiều box hơn, nên tốn tiền gán nhãn hơn. Vì vậy báo cáo cả hai cách:
  - Cùng số ảnh (iso-image): cách so chính, đúng như bài toán thầy đặt ra.
  - Cùng số box (iso-box): so với một bộ RND có thêm ảnh cho đến khi tổng số box GT bằng bộ được chọn.

## 6. Các giai đoạn

| Giai đoạn | Nội dung | Chạy ở | Sản phẩm / cổng |
|---|---|---|---|
| **Q0 Hạ tầng** | Split U/V/T; adapter chế độ "COCO pretrain" (giữ head 80 lớp, ánh xạ lớp); khớp điểm; các bộ chọn; unit test; tooling server | code ở local, split chạy trên server | pytest pass, `data/splits/*` |
| **Q1 Kiểm tra zero-shot** | Mỗi thành viên dự đoán V: mAP trên 8 lớp ánh xạ, tốc độ, VRAM | server | `docs/analysis/Q1_zeroshot.md`. Cổng: thành viên nào có AP trên 8 lớp dưới 0,10 thì thay thế |
| **Q2 Dự đoán U** | 3 thành viên × 70k ảnh × {gốc, lật ngang}; DINOv2 embedding cho U | server (khoảng 2 giờ) | cache dự đoán + embedding |
| **Q3 Chọn ảnh** | Mọi phương pháp × mọi ngân sách. Thống kê từng bộ: số box/ảnh, tỉ lệ đêm, phân bố lớp. Khoá danh sách | server | `docs/analysis/Q3_selection.md`, `data/splits/selections/*.txt` + hash |
| **Q4 Pilot epoch** | RND@10k, eval V mỗi epoch; xác nhận số epoch | server | `decisions.md` E5, preregistration "Sửa đổi" |
| **Q5 Thí nghiệm chính @10k** | 10 run: RND × 3, CMT-DIV × 2 seed, RND iso-box, CNT, CMT, ENT, DIV; mỗi run eval T một lần | server | `docs/analysis/Q5_main.md` |
| **Q5b Thăm dò DIV-CMT** | Biến thể "phủ cảnh trước, chọn khó sau" @10k, 2 seed (mục 12). Không thuộc H1 | server | `docs/analysis/Q5b_divcmt.md` |
| **Q5c Thăm dò DIV-E** | DIV với e-means; bước 1 chỉ so danh sách (mục 13) | local | `docs/analysis/Q5c_dive.md`. Kết quả: dừng |
| **Q6 Đường cong ngân sách** | RND và CMT-DIV @2,5k/5k (RND iso-box đã chuyển vào Q5) | server | `docs/analysis/Q6_budget.md` |
| **Q5d Thăm dò sau tra cứu** | 4 hướng CMT-N, DIV-CMT-H, DIV-CMT-S, OBJ-CMT @10k × 2 seed (mục 14). Chạy sau Q6 | server | `docs/analysis/Q5d_explore.md` |
| **Q7 Báo cáo** | Tổng hợp, sơ đồ luồng, kết quả âm cũng báo cáo | local | `docs/analysis/REPORT_v2.md/.html` (xong 2026-12-10) |

## 7. Ngân sách GPU (số đo trên RTX A4000)

| Hạng mục | Số run | Giờ / run | Tổng |
|---|---|---|---|
| Q1 zero-shot trên V | 3 | vài phút | khoảng 0,3 h |
| Q2 dự đoán U (3 model × gốc/lật) + DINOv2 | 6 + 1 | — | khoảng 2,1 h |
| Q4 pilot RND@10k | 1 | 2,05 h | 2 h |
| Q5: RND × 3, CMT-DIV × 2, CMT, ENT, CNT, DIV @10k + RND iso-box | 10 | khoảng 2,05 h (iso-box 2,6 h) | khoảng 21 h, cộng 2 run chạy lại |
| Q5b: DIV-CMT × 2 seed | 2 | khoảng 2,05 h | khoảng 4 h |
| Q6: RND, CMT-DIV × {2,5k; 5k} | 4 | đo được 0,6 h (2,5k), 1,1 h (5k) | 3,6 h (cộng 1 lần thử hỏng) |
| Q5d: 4 hướng × 2 seed + embedding SigLIP 2 và crop vật thể | 8 + 2 | khoảng 2,05 h | khoảng 17 h |
| **Tổng** | | | **khoảng 54 h GPU** |

- Run 10k ≈ 2 giờ (6 phút/epoch × 20 epoch, cộng eval V mỗi epoch); run nhỏ ước tính theo tỉ lệ số ảnh, phần eval V giữ nguyên.
- Nếu phải cắt: DIV → ENT → Q5b → ngân sách 2,5k. Không cắt RND, CMT-DIV và CNT.
- Upper bound tuỳ chọn: train trên toàn bộ 70k (ước tính khoảng 14 h). Chỉ chạy nếu còn thời gian.

## 8. Rủi ro và cách giảm

| Rủi ro | Giảm thiểu |
|---|---|
| Ủy ban COCO lệch miền dashcam (ảnh đêm, vật thể nhỏ), bất đồng chủ yếu là nhiễu | Q1 đo zero-shot trước; CNT để đối chứng; biến thể class-agnostic là tuỳ chọn (chưa làm) |
| Chọn trúng ảnh "rác" (mờ, tối, không có vật thể) | Thống kê ở Q3; CMT-DIV giới hạn số ảnh cùng kiểu; DIV-CMT cắt 2% ảnh lạc loài (mục 12) |
| Bộ chọn làm lệch miền (CMT-DIV 18,8% ảnh đêm, ENT 86%; pool 40%) | Phân tích theo lát ở Q5; hướng thăm dò DIV-CMT (mục 12) |
| Chênh lệch nhỏ hơn dao động giữa các seed | Nhiều lần rút RND; ngưỡng nhiễu đăng ký trước; bootstrap ghép đôi trên ảnh test |
| Server thuê không có ổ lưu lâu dài: hủy instance là mất hết | Kéo kết quả về máy (`server.sh pull`) sau mỗi giai đoạn |
| Run chết giữa chừng (Q5: CNT lỗi CUDA, CMT segfault; GPU 86–91 °C) | Hàng đợi bỏ qua run lỗi và chạy tiếp; `q5r` chạy lại tối đa 2 lượt với `PYTHONFAULTHANDLER=1`; lỗi lặp lại thì đổi instance |
| V chỉ có 2 box lớp `train`: AP của lớp này nhảy 0 ↔ 60 làm lệch mAP V khoảng 6 điểm, và chi phối việc chọn checkpoint (thấy ở OBJ-CMT, Q5d) | Báo cáo chỉ dựa trên T; Q7 ghi chú; nếu chạy xác nhận thì cân nhắc chọn checkpoint theo mAP 9 lớp (phải đăng ký trước) |
| Đĩa: local khoảng 18 GB trống, server 151 GB | Cache dự đoán lưu parquet nén; xoá checkpoint định kỳ sau mỗi run (chỉ giữ best EMA) |

## 9. Quy ước giữ nguyên từ v1

Mỗi lần chạy có `outputs/runs/<timestamp>_<tên>/` (config, run.log, env.json, metrics.json) và một dòng trong `outputs/runs/index.csv`. Quyết định
ghi vào `docs/decisions.md`, nhật ký thí nghiệm ghi vào `docs/experiment_log.md`. Tài liệu viết tiếng Việt, code tiếng Anh. Job server có script
trong `scripts/` và `scripts/cloud/server.sh`, chạy trong tmux, kết quả được tải về. Địa chỉ server chỉ nằm trong `configs/server.env`
(không commit). Dataset và kernel Kaggle (nếu dùng lại) để private. Không đưa ảnh BDD100K lên GitHub. Chỉ tải từ nguồn chính thức.

## 10. Các điểm đã chốt

1. Ủy ban gồm 3 thành viên C1–C3 (mục 3.1); Q1 xác nhận cả ba qua cổng.
2. Model downstream là RF-DETR-M, không nằm trong ủy ban (mục 5).
3. Phương pháp chính là CMT-DIV, có diversity. CMT ("chỉ bất đồng") là biến thể so sánh.
4. Chạy trên server GPU thuê thay cho Kaggle (decisions.md E1); ngân sách khoảng 37 giờ GPU (mục 7).
5. DIV-CMT là hướng thăm dò sau Q5, không thuộc H1 (mục 12, decisions.md E7).
6. DIV-E dừng ở bước 1 (mục 13, E11). Q5d gồm 4 hướng thăm dò, đăng ký trước, không thuộc họ kiểm định nào (mục 14, E12).

## 11. Trạng thái

- **Q0 xong (2026-12-07):**
  - Split U/V/T: [analysis/Q1_zeroshot.md](analysis/Q1_zeroshot.md) §1.
  - Chế độ `--checkpoint coco` cho C1–C3, ánh xạ lớp COCO → BDD trong `models/common.py`.
  - 34 unit test pass.
  - Tooling server: `scripts/cloud/server.sh`.
- **Q1 xong (2026-12-07):** zero-shot mAP trên 8 lớp ánh xạ lần lượt 0,210 / 0,190 / 0,245. Cổng đạt, giữ nguyên ủy ban.
- **Q2 xong (2026-12-07):** 6 lượt dự đoán U (3 model × gốc/lật), tổng khoảng 2 giờ GPU, cùng DINOv2 embedding (8 phút).
- **Q3 xong (2026-12-08):**
  - Đã khoá 25 danh sách ảnh (hash ở decisions.md E4).
  - CMT-DIV@10k có 23,8 GT/ảnh và 19% ảnh đêm, so với 18,3 GT/ảnh và 40% ảnh đêm của RND.
  - Chi tiết ở [analysis/Q3_selection.md](analysis/Q3_selection.md).
- **Q4 xong (2026-12-08):** pilot RND-s0@10k, 20 epoch, 123 phút; EMA mAP V tốt nhất 0,2966 theo eval nội bộ của rfdetr (epoch 17; eval COCO của dự án trên checkpoint đó: 0,2807), đường cong gần phẳng sau
  khoảng 9 epoch. Cấu hình ở decisions.md E5, số epoch ở preregistration mục "Sửa đổi".
- **Q5 xong (2026-12-09):**
  - Đủ 13 run 10k (gồm pilot Q4 = RND-s0) và 2 run Q5b. CNT, CMT chạy lại sau lỗi; DIV chạy lại sau khi bị dừng nhầm.
  - Bootstrap ghép cặp 1.000 lần trên T (`scripts/40_bootstrap.py`, `scripts/41_q5_tables.py`), chạy trên server.
  - Theo quy tắc đã đăng ký: **H1, H2, H3 đều "không phân biệt được"**. CMT-DIV hơn RND +0,43 điểm, dưới δ = 0,5. ENT kém RND −2,30.
  - Phân tích độ nhạy, không đăng ký trước: bỏ lớp `train` (13 box trong T) thì CMT, CMT-DIV, CNT đều hơn RND với CI dương.
    H2 vẫn không đạt.
  - Mọi bộ chọn committee kém RND ở lát đêm. Hơn rõ ở ảnh đông và lớp hiếm.
  - Báo cáo: [analysis/Q5_main.md](analysis/Q5_main.md).
- **Q5b xong (2026-12-09):** DIV-CMT đạt mAP T 28,24 (2 seed), cao nhất. E2 đạt; E1 (lát đêm) không xác nhận được.
  Báo cáo: [analysis/Q5b_divcmt.md](analysis/Q5b_divcmt.md).
- **Q5c bước 1 xong (2026-12-09):** DIV-E (e-means) dừng theo quy tắc, không train. Xem mục 13.
- **Q6 train xong (2026-12-09, 03:14–06:51 UTC):** 4 run, mỗi điểm 1 seed. T mAP (%):

  | Ngân sách | RND-s0 | CMT-DIV | Chênh |
  |---|---|---|---|
  | 2.500 | 24,86 | 26,52 | +1,66 |
  | 5.000 | 27,38 | 27,05 | −0,33 |
  | 10.000 (Q5, cùng seed 0) | 27,63 | 28,12 | +0,49 |
  | 10.000 (Q5, trung bình) | 27,55 (3 seed) | 27,99 (2 seed) | +0,43 |

  Bootstrap xong (2026-12-10): CMT-DIV − RND = +1,66 [+1,29; +2,04] ở 2.500; −0,33 [−2,13; +0,63] ở 5.000; +0,49 [−0,73; +0,89] ở 10.000 (seed 0).
  Báo cáo: [analysis/Q6_budget.md](analysis/Q6_budget.md).
- **Q5d (2026-12-09):** 4 danh sách đã khoá (mục 14). Train xong cả 2 seed của 4 hướng (seed 1 kết thúc 23:22 UTC ngày 2026-12-09); server đang rảnh.
- **Q5d bootstrap xong (2026-12-10, `scripts/42_q6_q5d_tables.py`):** so với RND: OBJ-CMT +1,16 [+0,69; +1,71] (p Holm 0,008, cả 2 seed trên RND); DIV-CMT-S +0,60 [−0,17; +0,84]; DIV-CMT-H −0,07 [−0,85; +0,17]; CMT-N −0,44 [−1,15; −0,19]. Tất cả là thăm dò, không có xác nhận. Báo cáo: [analysis/Q5d_explore.md](analysis/Q5d_explore.md).
- **Server Vast đã huỷ (2026-12-10)** sau khi kéo cache dự đoán, embedding và 28 checkpoint tốt nhất. Mọi phân tích còn lại chạy trên máy local; train thêm thì phải thuê lại máy.
- **Q7 xong (2026-12-10):** [analysis/REPORT_v2.md](analysis/REPORT_v2.md) và `.html` (tạo bằng `scripts/43_report_html.py`). Ghi rõ k-means không tái lập, V chỉ có 2 box `train`, các hướng thăm dò chưa xác nhận.
- **Tiếp theo:** không còn bước nào trong kế hoạch. Chưa duyệt: các run xác nhận DIV-CMT (Q5b_divcmt.md mục 6), sửa quy tắc DIV, chạy xác nhận OBJ-CMT (cần đăng ký mới và thuê máy).

## 12. Hướng thăm dò sau Q5: DIV-CMT ("phủ cảnh trước, chọn khó sau")

> Thí nghiệm **thăm dò**, thêm ngày 2026-12-08 sau khi đã thấy một phần kết quả T của Q5. Không thay đổi H1, phương pháp chính
> (CMT-DIV) hay quy tắc kết luận. Ghi trong preregistration mục "Sửa đổi" và decisions.md E7.

### 12.1 Động cơ

- CMT-DIV chỉ dùng embedding cho **đa dạng**, và chỉ gom cụm trên 2B ảnh đã lọc theo S_cmt. Các loại cảnh ít bất đồng bị loại ngay từ
  đầu: CMT-DIV@10k có 18,8% ảnh đêm (pool 40%) và 23,8 GT/ảnh (pool 18,4).
- Hệ quả có thể có: model yếu ở lát ban đêm của T, và một phần "độ khó" thực chất chỉ là đếm vật thể (ρ(S_cmt, CNT) = 0,62).
- Ý tưởng: dùng embedding để **phủ mọi loại cảnh của toàn U trước**, rồi dùng bất đồng của ủy ban để chọn ảnh khó **trong từng loại cảnh**.

### 12.2 Phương pháp (tham số chốt trước khi chạy)

1. **Gom cụm toàn U:** k-means trên embedding DINOv2 ViT-S/14 đã có của 70k ảnh, **K_c = 100** cụm (mỗi cụm là một "loại cảnh").
2. **Lọc lạc loài:** trong mỗi cụm, bỏ **2%** ảnh xa tâm cụm nhất (thường là ảnh hỏng, quá tối, loá; xem Karamcheti và cộng sự, 2021).
3. **Chia ngân sách B = 10.000 cho các cụm:** `n_c ∝ |c|^(1−α) · mean_S_cmt(c)^α`, với **α = 0,5** (cân bằng giữa phủ theo kích thước
   cụm và ưu tiên cụm khó). Làm tròn theo phương pháp phần dư lớn nhất; cụm nào cũng có ít nhất 1 ảnh.
4. **Trong mỗi cụm:** chọn n_c ảnh có S_cmt cao nhất, vẫn bỏ ảnh gần trùng (Hamming ≤ 4) như các bộ chọn khác.
5. Không dùng nhãn ở bất kỳ bước nào. Seed k-means = 0. Danh sách được khoá SHA-256 vào `manifest.json` trước khi train.

Chỉ chạy **một** cấu hình (K_c = 100, α = 0,5, cắt 2%) để tránh thử nhiều tham số rồi chọn cái đẹp. Thống kê danh sách với α ∈ {0; 1}
có thể được tính để mô tả (không train).

### 12.3 Dự đoán ghi trước

- Thống kê danh sách: tỉ lệ đêm tăng lên khoảng 30–40%, GT/ảnh giảm về khoảng 19–22.
- **E1:** trên lát ban đêm của T, DIV-CMT có mAP cao hơn CMT-DIV.
- **E2:** trên toàn T, DIV-CMT không thấp hơn CMT-DIV quá δ (cùng δ của preregistration).
- Nếu E1 và E2 cùng đúng, DIV-CMT là ứng viên tốt hơn cho bài toán thực tế; nếu DIV-CMT tiến về RND, kết luận là ở 10k ảnh việc ưu tiên
  độ khó quan trọng hơn độ phủ.

### 12.4 Chạy và đánh giá

- Downstream: đúng cấu hình Q5 (ds_rfdetr_m, 20 epoch, lr drop 15), **2 seed** (0 và 1) để so được với CMT-DIV s0/s1.
- So sánh: DIV-CMT với CMT-DIV và RND bằng bootstrap ghép cặp trên ảnh của T; lát đêm, mưa/tuyết, dày đặc; AP lớp hiếm.
- Báo cáo trong mục riêng "thăm dò", không gộp vào họ kiểm định Holm của H1.
- Chi phí: chọn ảnh vài phút (dùng lại S_cmt và embedding); train khoảng 2 giờ × 2 seed trên A4000.
- Code: `select_div_cmt` trong `src/hardsel/selection/select.py` (+ unit test), `scripts/31_select_divcmt.py`, hàng đợi
  `scripts/queue_q5b.sh`. Phân tích: [analysis/Q5b_divcmt.md](analysis/Q5b_divcmt.md) (xong 2026-12-09).
- Thứ tự: **chạy ngay sau ENT**, trước DIV và trước các run CNT/CMT chạy lại (đổi theo yêu cầu, decisions.md E8).
- Danh sách đã khoá (E8): 23,20 GT/ảnh, 33,5% ảnh đêm, mean S_cmt 0,5725 (CMT-DIV: 23,76 / 18,8% / 0,5658).

### 12.5 Cơ sở trong tài liệu

- Cluster-Margin (Citovsky và cộng sự, NeurIPS 2021): gom cụm toàn pool một lần, rồi xoay vòng qua các cụm. Khác DIV-CMT ở chỗ họ lọc
  ảnh bất định trước khi xoay vòng.
- Chọn có ràng buộc cân bằng (Bengar và cộng sự, WACV 2022); chuẩn hoá độ khó theo nhóm (PPAL, Yang và cộng sự, CVPR 2024).
- Ngân sách thấp ưu tiên ảnh điển hình (TypiClust, Hacohen và cộng sự, ICML 2022; ProbCover, Yehuda và cộng sự, NeurIPS 2022).
- AL với embedding foundation model, uncertainty vẫn có ích ở cold-start (Gupte và cộng sự, TMLR 2024).
- Outlier tập thể làm hại AL (Karamcheti và cộng sự, ACL 2021).

## 13. Thăm dò DIV-E: DIV với e-means của Meta (Q5c)

> Thêm ngày 2026-12-09 theo yêu cầu người dùng, sau khi đã có toàn bộ kết quả Q5. Đây là thí nghiệm **thăm dò**. Cấu hình, quy tắc dừng
> và dự đoán đã ghi ở preregistration mục "Sửa đổi 2026-12-09", trước khi chạy.

- **Ý tưởng:** giữ nguyên DIV (K = 10.000 trên toàn U, mỗi cụm lấy ảnh gần tâm nhất), chỉ thay Lloyd k-means bằng e-means.
  - e-means (Bessa và cộng sự, Meta FAIR, arXiv 2611.09501) tối ưu đúng mục tiêu của k-means, nhưng cập nhật tâm bằng EMA trên
    mini-batch.
  - Nó có cơ chế hồi sinh cụm: tách cụm lớn để thay cho cụm quá ít điểm.
  - Dùng chế độ `spherical` (cosine).
- **Code:**
  - Vendor `third_party/faiss_e_means/` từ GitHub chính thức của Faiss (commit `b36ac6d`, MIT).
  - Nạp nhánh PyTorch mà không cần cài Faiss: `src/hardsel/selection/emeans.py`.
  - Bộ chọn: `select_div_e` trong `select.py`. Script: `scripts/33_select_dive.py`.
- **Bước 1 (không tốn GPU):** khoá `div-e_10000`, so cấu trúc cụm và danh sách với DIV và với đối chứng Lloyd seed 1.
- **Bước 2 (chỉ khi đạt quy tắc dừng và người dùng duyệt):** train 2 seed với cấu hình Q5, rồi bootstrap.
- **Giới hạn đã biết:**
  - Scaling law của e-means được fit cho n ≥ 10⁵ và n/K ≥ 8. Ở đây n = 70.000, n/K = 7, nên phải ngoại suy.
  - Lợi thế về tốc độ không có ý nghĩa ở quy mô này: Lloyd chỉ mất 26 giây.
- **Kết quả bước 1 (2026-12-09):** dừng theo quy tắc đã chốt.
  - e-means có MSE trong cụm thấp hơn Lloyd 4,7%, nhưng vẫn để lại khoảng 1.530 cụm 1 ảnh.
  - Danh sách khác DIV chỉ bằng mức khác do đổi seed.
  - Báo cáo: [analysis/Q5c_dive.md](analysis/Q5c_dive.md). Decisions E11.

## 14. Thăm dò Q5d: 4 hướng sau tra cứu tài liệu

Đăng ký trước ở preregistration, sửa đổi 2026-12-09 (Q5d). Cả 4 đều là thăm dò; mỗi danh sách 10.000 ảnh được khoá SHA-256 rồi train
2 seed với cấu hình Q5 (khoảng 16 giờ GPU, chạy sau Q6 bằng `scripts/queue_q5d.sh`).

| Hướng | Danh sách | Ý tưởng | So với |
|---|---|---|---|
| ③ CMT-N | `cmt-n_10000` | S_cmt chuẩn hoá: trung bình bất đồng trên mỗi vật thể committee, không thưởng ảnh đông | CMT-DIV |
| ② DIV-CMT-H | `div-cmt-h_10000` | k-means 3 tầng (5.000/500/50) + chia ngân sách cân bằng (Vo và cộng sự), S_cmt ở cụm lá | DIV-CMT |
| ④ DIV-CMT-S | `div-cmt-s_10000` | DIV-CMT với embedding SigLIP 2 thay DINOv2 | DIV-CMT |
| ① OBJ-CMT | `obj-cmt_10000` | Phủ concept vật thể theo kiểu ConCore, độ khó concept = bất đồng committee | RND, DIV-CMT |

Code:
- `scripts/21_score_objects.py`: bảng vật thể committee, tái tạo S_cmt với sai số 3e-8.
- `scripts/13_embed.py --model siglip2_base`.
- `scripts/14_embed_objects.py`: crop vật thể, DINOv2.
- `src/hardsel/selection/q5d.py`.
- `scripts/34_select_q5d.py`.
- Hàng đợi: `scripts/queue_q5d_embed.sh` (SigLIP 2 và crop vật thể, đã xong), `scripts/queue_q5d.sh` (train, tag `q5d-<tên>`).

### 14.1 Thống kê danh sách đã khoá (2026-12-09)

| Danh sách | GT/ảnh | Ảnh đêm | Mưa/tuyết | Mean S_cmt | Ghi chú |
|---|---|---|---|---|---|
| RND-s0 (tham chiếu) | 18,24 | 40,7% | 15,0% | 0,431 | |
| CMT-DIV (tham chiếu) | 23,76 | 18,8% | 15,7% | 0,566 | |
| DIV-CMT (tham chiếu) | 23,20 | 33,5% | 15,7% | 0,573 | |
| CMT-N | 17,41 | 39,5% | 17,1% | 0,508 | trùng CMT-DIV 39%; ρ(S_mean, CNT) = −0,02 |
| DIV-CMT-H | 18,17 | 33,9% | 22,8% | 0,489 | trùng DIV-CMT 42% |
| DIV-CMT-S | 23,16 | 34,9% | 15,7% | 0,572 | trùng DIV-CMT **81%**: dự đoán "< 50%" sai |
| OBJ-CMT | 25,87 | 27,2% | 16,7% | 0,508 | 490 concept, phủ hết sau 39 ảnh; GT/ảnh cao nhất; số box rider, motorcycle, bicycle gấp khoảng 3,8×, 3,9×, 4,1× RND |

Dự đoán ở mức danh sách đã kiểm được: CMT-N có GT/ảnh thấp hơn CMT-DIV (đúng); OBJ-CMT có GT/ảnh cao hơn RND (đúng); DIV-CMT-S trùng
DIV-CMT dưới 50% (sai). Các dự đoán về mAP chờ kết quả train.

### 14.2 Trạng thái train

| Run | Trạng thái |
|---|---|
| OBJ-CMT s0 | xong: T mAP 28,76. mAP V 34,67 cao bất thường do V chỉ có 2 box lớp `train` (AP lớp này 60,2, các run khác khoảng 0); xem experiment_log |
| CMT-N s0 | xong: T mAP 27,20 (dưới RND-s0 0,43) |
| DIV-CMT-H s0 | xong: T mAP 27,43 (dưới DIV-CMT s0 0,85) |
| DIV-CMT-S s0 | xong: T mAP 27,98 (dưới DIV-CMT s0 0,30, trong ±δ) |
| OBJ-CMT s1 | xong: T mAP 28,67 (mAP V 32,74; AP `train` trên V 45,4). Trung bình 2 seed **28,72** |
| CMT-N s1 | xong: T mAP 27,03. Trung bình 2 seed **27,12** |
| DIV-CMT-H s1 | xong: T mAP 27,53. Trung bình 2 seed **27,48** |
| DIV-CMT-S s1 | xong: T mAP 28,33. Trung bình 2 seed **28,16** |

Chênh giữa 2 seed của từng hướng: OBJ-CMT 0,09; DIV-CMT-H 0,10; CMT-N 0,17; DIV-CMT-S 0,35. So với RND (3 seed, 27,55): OBJ-CMT +1,17,
DIV-CMT-S +0,61, DIV-CMT-H −0,07, CMT-N −0,43. Đây là số thô, chưa có bootstrap; cả 4 vẫn là thăm dò, không thuộc họ kiểm định nào.
