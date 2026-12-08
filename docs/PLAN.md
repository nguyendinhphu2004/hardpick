# Kế hoạch v2: chọn ảnh khó bằng ủy ban detector pretrain, chứng minh bằng huấn luyện downstream

> **Trạng thái: ĐÃ DUYỆT (2026-12-07).** Người dùng duyệt và cho bắt đầu, nên các mục **[cần chốt]** được giữ nguyên như đề xuất
> (decisions.md E2). Toàn bộ chạy trên server GPU (E1), mỗi job một phiên tmux. Tiêu chí đánh giá được chốt riêng trong [preregistration.md](preregistration.md).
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

### 3.1 Thành viên **[cần chốt]**

| Thành viên | Họ kiến trúc | Trọng số pretrain (nguồn chính thức) | Đã có trong dự án |
|---|---|---|---|
| C1 Faster R-CNN R50-FPN v2 | two-stage, anchor | COCO, `torchvision` (download.pytorch.org) | adapter; trọng số tự tải |
| C2 YOLOX-m | one-stage, anchor-free | COCO, GitHub release Megvii-BaseDetection | adapter + `yolox_m.pth` |
| C3 D-FINE-M | DETR | Objects365 → COCO, GitHub release Peterande | adapter + `dfine_m_obj2coco.pth` |

- Ba họ kiến trúc khác nhau giúp ủy ban "nghĩ khác nhau". Cả ba đều tận dụng được code và trọng số đã có.
- **RF-DETR-M không nằm trong ủy ban**, vì dành cho vai model downstream (mục 5). Nếu model đánh giá cũng là thành viên ủy ban,
  kết quả dễ bị thiên lệch: ảnh được chọn có thể chỉ khó với riêng model đó.
- Mở rộng tuỳ chọn: thêm một detector open-vocabulary (OWLv2 hoặc Grounding DINO) để phủ lớp rider và traffic sign. Chỉ làm khi
  phần chính đã xong.

### 3.2 Ánh xạ lớp COCO → BDD

| BDD | COCO | Ghi chú |
|---|---|---|
| pedestrian | person | |
| car, truck, bus, train, motorcycle, bicycle | cùng tên | |
| traffic light | traffic light | |
| traffic sign | stop sign | chỉ phủ một phần nhỏ |
| rider | (không có) | không có lớp tương ứng |

Bất đồng được tính trên **8 lớp ánh xạ được**. Có thêm một biến thể không phân biệt lớp (class-agnostic) để bù phần rider và
traffic sign. Model downstream vẫn train và đánh giá đủ **10 lớp**, vì nhãn mô phỏng có đủ 10 lớp.

### 3.3 Căn chỉnh điểm tin cậy không dùng nhãn

v1 hiệu chỉnh nhiệt độ trên V, tức là có dùng nhãn. v2 thay bằng **quantile matching** trên chính U: điểm của mỗi thành viên được
ánh xạ về phân phối điểm chung, sao cho cùng một mức điểm có cùng ý nghĩa thứ hạng ở cả ba model. Cách này không dùng nhãn nào.
Biến thể so sánh: dùng điểm thô.

## 4. Các phương pháp chọn ảnh

Mọi phương pháp chọn từ U, với ngân sách B ∈ {2.500, 5.000, **10.000**}. Khi đã chọn một ảnh, các ảnh gần trùng với nó bị loại
khỏi lượt chọn (dùng `near_duplicates.parquet`).

| Mã | Phương pháp | Dùng gì |
|---|---|---|
| **RND** | Ngẫu nhiên (3 lần rút độc lập) | không dùng gì |
| **CMT** | Top-B theo S_cmt (bất đồng ủy ban; gom cụm IoU ≥ 0,55, JSD; gộp về ảnh bằng trung bình top-k, như v1) | ủy ban |
| **CMT-DIV** (phương pháp chính) | Lấy top-2B theo S_cmt, nhúng DINOv2, k-means với K = B; mỗi cụm chọn ảnh có S_cmt cao nhất | ủy ban + embedding |
| **ENT** | Bất định của một model: entropy hoặc margin của thành viên tốt nhất (baseline S1 của v1) | 1 model |
| **CNT** | Số box dự đoán của ủy ban (BoxCnt không dùng nhãn) | ủy ban |
| **DIV** | Chỉ đa dạng: k-means DINOv2 với K = B trên toàn U, chọn ảnh gần tâm cụm nhất (kiểu TypiClust) | embedding |

Lý do có CMT-DIV và DIV: nhiều nghiên cứu cho thấy khi bắt đầu từ con số 0 (cold-start), chọn thuần theo độ bất định có thể còn
thua ngẫu nhiên (Hacohen và cộng sự, 2022), vì các ảnh được chọn bị dồn vào cùng một kiểu khó. CNT là đối chứng quan trọng: nếu
CMT chỉ thắng nhờ chọn ảnh đông vật thể, CNT cũng sẽ thắng.

**Danh sách ảnh của mọi phương pháp được sinh và khoá (lưu hash SHA-256) trước khi bất kỳ model downstream nào được train.**

## 5. Huấn luyện và đánh giá downstream

- **Model downstream [cần chốt]: RF-DETR-M**, khởi tạo từ trọng số COCO chính thức, finetune 10 lớp BDD. Lý do chọn: không thuộc
  ủy ban, đã có adapter và số đo tốc độ trên Kaggle (0,093 s/ảnh/epoch trên T4), và đã đạt mAP V 0,258 trên 3k ảnh ở v1.
- **Cùng một cấu hình cho mọi phương pháp:** độ phân giải, lr, batch, số epoch, augmentation và seed giống hệt nhau. Chỉ danh sách
  ảnh train thay đổi.
- **Số epoch:** chốt sau một lần chạy pilot RND@10k có eval trên V mỗi 2 epoch, xem đường cong hội tụ. Pilot chỉ dùng V và chạy trước
  khi có kết quả của phương pháp nào khác. Dự kiến khoảng 12 epoch.
- **Checkpoint báo cáo:** checkpoint EMA tốt nhất trên V. Sau đó đánh giá trên T **đúng một lần**.
- **Chỉ số:**
  - Chính: mAP@[.5:.95] trên T, 10 lớp.
  - Phụ: AP50; AP từng lớp; AP lớp hiếm (rider, motorcycle, bicycle); mAP theo lát cắt (đêm, mưa/tuyết, ảnh đông vật thể).
- **So sánh công bằng theo chi phí gán nhãn:** ảnh khó thường nhiều box hơn, nên tốn tiền gán nhãn hơn. Vì vậy báo cáo cả hai cách:
  - Cùng số ảnh (iso-image): cách so chính, đúng như bài toán thầy đặt ra.
  - Cùng số box (iso-box): so với một bộ RND có thêm ảnh cho đến khi tổng số box GT bằng bộ được chọn.

## 6. Các giai đoạn

| Giai đoạn | Nội dung | Chạy ở | Sản phẩm / cổng |
|---|---|---|---|
| **Q0 Hạ tầng** | Split U/V/T; adapter chế độ "COCO pretrain" (giữ head 80 lớp, ánh xạ lớp); quantile matching; các bộ chọn RND/CNT/DIV/CMT-DIV; unit test | local | pytest pass, `data/splits/*` |
| **Q1 Kiểm tra zero-shot** | Mỗi thành viên dự đoán V: mAP trên 8 lớp ánh xạ, tốc độ, VRAM | local | `docs/analysis/Q1_zeroshot.md`. Cổng: thành viên nào có AP trên 8 lớp dưới 0,10 thì thay thế |
| **Q2 Dự đoán U** | 3 thành viên × 70k ảnh (+ TTA lật ngang cho biến thể S_TTA); DINOv2 embedding cho U | local (qua đêm) | cache dự đoán + embedding |
| **Q3 Chọn ảnh** | Mọi phương pháp × mọi ngân sách. Thống kê từng bộ: số box/ảnh, tỉ lệ đêm, phân bố lớp, ảnh mẫu. Khoá danh sách | local | `docs/analysis/Q3_selection.md`, `data/splits/selections/*.txt` + hash |
| **Q4 Pilot epoch** | RND@10k, eval V mỗi 2 epoch → chốt số epoch | server | ghi vào `decisions.md` |
| **Q5 Thí nghiệm chính @10k** | 6 phương pháp, xem bảng ngân sách | server | `docs/analysis/Q5_main.md` |
| **Q6 Đường cong ngân sách + iso-box** | RND và CMT-DIV @2,5k/5k; RND iso-box | server | `docs/analysis/Q6_budget.md` |
| **Q7 Báo cáo** | Tổng hợp, sơ đồ luồng, kết quả âm cũng báo cáo | local | `docs/analysis/REPORT_v2.md/.html` |

## 7. Ngân sách GPU (ước tính, sẽ thay bằng số đo ở Q1/Q4)

| Hạng mục | Số run | Giờ / run | Tổng |
|---|---|---|---|
| Q2 dự đoán U, 3 model (+ TTA) | 1 | 8–10 h, chạy local | 0 h Kaggle |
| Q4 pilot RND@10k | 1 | khoảng 3,5 h | 3,5 h |
| Q5: RND × 3 lần rút; CMT-DIV × 2 seed train; CMT, ENT, CNT, DIV × 1 | 9 | khoảng 3,1 h (10k × 12 ep × 0,093 s) | khoảng 28 h |
| Q6: 4 run nhỏ (2,5k/5k) + 1 RND iso-box | 5 | 0,8–3,5 h | khoảng 10 h |
| **Tổng** | | | **khoảng 40 h Kaggle**, tức 2 tuần quota |

- DDP trên 2 × T4 (đã dùng cho R ở D12 của v1) có thể rút gần một nửa thời gian. Thử ở Q4.
- Nếu thiếu quota thì cắt theo thứ tự: DIV → ENT → seed thứ 2 của CMT-DIV → ngân sách 2,5k. Không cắt RND, CMT-DIV và CNT.
- Upper bound tuỳ chọn: train trên toàn bộ 70k (khoảng 21 h). Chỉ chạy nếu dư quota.

## 8. Rủi ro và cách giảm

| Rủi ro | Giảm thiểu |
|---|---|
| Ủy ban COCO lệch miền dashcam (ảnh đêm, vật thể nhỏ), bất đồng chủ yếu là nhiễu | Q1 đo zero-shot trước; có biến thể class-agnostic và CNT để đối chứng |
| Chọn trúng ảnh "rác" (mờ, tối, không có vật thể) | Thống kê ở Q3, xem ảnh mẫu; CMT-DIV giới hạn số ảnh cùng kiểu |
| Chênh lệch nhỏ hơn dao động giữa các seed | Nhiều lần rút RND; ngưỡng nhiễu đăng ký trước; bootstrap ghép đôi trên ảnh test |
| Thiếu quota Kaggle | Thứ tự cắt ở mục 7; mỗi job một run, resume được |
| Đĩa còn khoảng 19 GB | Cache dự đoán lưu parquet nén; xoá checkpoint trung gian sau khi đã eval (chỉ giữ best) |

## 9. Quy ước giữ nguyên từ v1

Mỗi lần chạy có `outputs/runs/<timestamp>_<tên>/` (config, run.log, env.json, metrics.json) và một dòng trong `outputs/runs/index.csv`. Quyết định
ghi vào `docs/decisions.md`, nhật ký thí nghiệm ghi vào `docs/experiment_log.md`. Tài liệu viết tiếng Việt, code tiếng Anh. Job cloud có script
trong `scripts/cloud/`, kết quả được tải về. Dataset và kernel Kaggle để private. Không đưa ảnh BDD100K lên GitHub. Chỉ tải từ nguồn chính thức.

## 10. Các điểm cần chốt trước khi bắt đầu Q0

1. Ủy ban gồm 3 thành viên C1–C3 (mục 3.1).
2. Model downstream là RF-DETR-M, không nằm trong ủy ban (mục 5).
3. Phương pháp chính là CMT-DIV, có diversity. Nếu thầy muốn đúng "chỉ bất đồng" thì CMT là phương pháp chính, CMT-DIV là biến thể.
4. Ngân sách khoảng 40 giờ GPU Kaggle, khoảng 2 tuần.

## 11. Trạng thái

- **Q0 xong (2026-12-07):**
  - Split U/V/T: [analysis/Q1_zeroshot.md](analysis/Q1_zeroshot.md) §1.
  - Chế độ `--checkpoint coco` cho C1–C3, ánh xạ lớp COCO → BDD trong `models/common.py`.
  - 34 unit test pass.
  - Tooling server: `scripts/cloud/server.sh`.
- **Q1 xong (2026-12-07):** zero-shot mAP trên 8 lớp ánh xạ lần lượt 0,210 / 0,190 / 0,245. Cổng đạt, giữ nguyên ủy ban.
- **Q2 xong (2026-12-07):** 6 lượt dự đoán U, tổng khoảng 2 giờ GPU, cùng DINOv2 embedding.
- **Q3 xong (2026-12-08):**
  - Đã khoá 25 danh sách ảnh (hash ở decisions.md E4).
  - CMT-DIV@10k có 23,8 GT/ảnh và 19% ảnh đêm, so với 18,3 GT/ảnh và 40% ảnh đêm của RND.
  - Chi tiết ở [analysis/Q3_selection.md](analysis/Q3_selection.md).
- **Q4 đang chạy (2026-12-08):**
  - Pilot RND-s0@10k chạy trong tmux `q4`, khoảng 6 phút mỗi epoch, ước tính xong khoảng 02:30 giờ Việt Nam.
  - Cấu hình model ghi ở decisions.md E5.
