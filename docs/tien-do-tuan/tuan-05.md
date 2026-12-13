# Nhật ký tuần 05 · 07/12 – 13/12/2026

**Người thực hiện:** Nguyễn Đình Phú
**Dữ liệu:** BDD100K (70.000 ảnh pool chưa dùng nhãn, 7.943 ảnh test, 2.018 ảnh val). Mã nguồn: repo này.

## Công việc

| # | Nội dung công việc | Hoàn thành | Ghi chú |
|---|---|---|---|
| 1 | Chấm điểm cả pool bằng ủy ban 3 detector COCO (Faster R-CNN v2, YOLOX-m, D-FINE-M) | ✅ 100% | 70.000 ảnh × (gốc + lật) |
| 2 | Khoá 31 danh sách chọn ảnh bằng 13 phương pháp, ngân sách 2.500 / 5.000 / 10.000 | ✅ 100% | Mỗi danh sách có SHA-256, khoá trước khi train |
| 3 | Train RF-DETR-M trên từng danh sách, đo trên tập test | ✅ 100% | 24 model, 49,1 giờ GPU |
| 4 | Q6: so sánh theo ngân sách (RND và CMT-DIV ở 2.500 / 5.000) | ✅ 100% | 1 seed mỗi ô |
| 5 | Q5d: thử 4 hướng mới (OBJ-CMT, CMT-N, DIV-CMT-H, DIV-CMT-S) × 2 seed | ✅ 100% | Thăm dò, chưa xác nhận |
| 6 | Webapp demo trên kết quả BDD100K thật (8 trang) | ✅ 100% | Ảnh chụp ở mục 4 |
| 7 | Kéo dữ liệu về máy và huỷ server thuê | ✅ 100% | Đã huỷ ngày 10/12 |
| 8 | Bootstrap khoảng tin cậy cho Q6 và Q5d (1.000 lần lấy mẫu ảnh test) | ✅ 100% | Kết quả ở mục 3 |
| 9 | Q7: báo cáo tổng hợp `REPORT_v2.md`, nêu cả kết quả âm và hạn chế | ✅ 100% | Xong 10/12 |
| 10 | Webapp chạy trên thư mục ảnh của người dùng: luồng 8 bước (nhập ảnh → ủy ban → chấm điểm → embedding → chọn → nhập nhãn → train → đánh giá) | ✅ 100% | Chạy trọn trên RTX 3050 4 GB; có bộ dữ liệu demo 300 ảnh COCO |
| 11 | Chọn nhiều phương pháp cùng lúc, so với một danh sách random chung; thêm phương pháp sau mà không train lại model cũ | ✅ 100% | PR #11, 9 test mới, đã chạy thật trên GPU |
| 12 | Mở mã nguồn HardPick trên GitHub, README tiếng Anh và tiếng Việt | ✅ 100% | github.com/nguyendinhphu2004/hardpick |
| 13 | Landing page và video giới thiệu 3 phút | ✅ 100% | hardpick.vercel.app |
| 14 | Slide thuyết trình 5 phút (bài toán, phương pháp, OBJ-CMT, kết quả, demo) | ✅ 100% | |
| 15 | Tài liệu kiến trúc, đặc tả và kiểm thử (`docs/ARCHITECTURE.md`, `SPEC.md`, `TESTING.md`) | ✅ 100% | PR #12; 206 test app và 50 test phương pháp đều qua |

Mức hoàn thành: ✅ xong · 🟡 đang làm · ⛔ bị chặn · ⬜ chưa bắt đầu

## Tổng kết

### 1. Thiết lập

| Mục | Giá trị |
|---|---|
| Ủy ban chấm điểm | Faster R-CNN R50-FPN v2, YOLOX-m, D-FINE-M (đều tiền huấn luyện COCO, không cần nhãn BDD) |
| Điểm khó của ảnh | Bất đồng giữa 3 model (JSD + lệch vị trí), trung bình 5 vật thể bất đồng nhất mỗi ảnh |
| Model downstream | RF-DETR-M từ trọng số COCO, 20 epoch, lr 1e-4, ảnh 576 |
| Đo kết quả | mAP@[.5:.95] trên 7.943 ảnh test, đo một lần mỗi model |
| Tổng | 24 model, 31 danh sách, 49,1 giờ GPU (1 máy A4000 16 GB thuê) |

### 2. Kết quả ở 10.000 ảnh (T mAP, %)

Trung bình theo số seed ghi trong cột. Khoảng tin cậy cho các hướng Q5d ở mục 3; các phương pháp Q5 chỉ ghi số thô.

| Phương pháp | Nhóm | Seed | T mAP | AP50 | So với random | GT/ảnh | Ảnh đêm |
|---|---|---|---|---|---|---|---|
| OBJ-CMT (phủ concept vật thể) | thăm dò | 2 | **28,72** | 51,67 | +1,17 | 25,9 | 27,2% |
| DIV-CMT (phủ cảnh, rồi khó) | Q5 | 2 | 28,24 | 51,15 | +0,69 | 23,2 | 33,5% |
| DIV-CMT-S (như trên, embedding SigLIP 2) | thăm dò | 2 | 28,16 | 51,17 | +0,61 | 23,2 | 34,8% |
| CNT (nhiều vật thể nhất) | đối chứng | 1 | 28,09 | 50,70 | +0,54 | 31,5 | 10,8% |
| CMT (bất đồng ủy ban) | Q5 | 1 | 28,02 | 50,66 | +0,47 | 25,7 | 16,0% |
| CMT-DIV (khó, rồi đa dạng) | Q5 | 2 | 27,98 | 50,82 | +0,43 | 23,8 | 18,8% |
| RND cùng số box | đối chứng | 1 | 27,62 | 50,11 | +0,07 | 18,4 | 40,4% |
| **RND (ngẫu nhiên)** | cơ sở | 3 | **27,55** | 50,05 | — | 18,2 | 40,7% |
| DIV-CMT-H (phủ cảnh phân cấp) | thăm dò | 2 | 27,48 | 50,17 | −0,07 | 18,2 | 33,9% |
| DIV (chỉ đa dạng) | Q5 | 1 | 27,34 | 49,90 | −0,21 | 18,0 | 32,8% |
| CMT-N (bất đồng trên mỗi vật thể) | thăm dò | 2 | 27,12 | 49,90 | −0,43 | 17,4 | 39,5% |
| ENT (độ bất định của 1 model) | Q5 | 1 | 25,25 | 46,96 | −2,30 | 14,3 | 85,5% |

Random lệch giữa 3 seed khoảng 0,15 điểm; ngưỡng nhiễu đăng ký trước là 0,5 điểm.

### 3. Q6 (ngân sách) và Q5d (hai seed)

Q6, T mAP (%), 1 seed mỗi ô:

| Ngân sách | Random | CMT-DIV | Chênh [khoảng tin cậy 95%] |
|---|---|---|---|
| 2.500 | 24,86 | 26,52 | **+1,66** [+1,29; +2,04] |
| 5.000 | 27,38 | 27,05 | −0,33 [−2,13; +0,63] |
| 10.000 | 27,63 | 28,12 | +0,49 [−0,73; +0,89] |

Q5d, T mAP (%) từng seed (mỗi run train khoảng 2 giờ):

| Hướng | Seed 0 | Seed 1 | Trung bình | Chênh so với random [khoảng tin cậy 95%] | Kết luận |
|---|---|---|---|---|---|
| OBJ-CMT | 28,76 | 28,67 | 28,72 | **+1,16** [+0,69; +1,71] | tốt hơn (thăm dò) |
| DIV-CMT-S | 27,98 | 28,33 | 28,16 | +0,60 [−0,17; +0,84] | chưa phân biệt được |
| DIV-CMT-H | 27,43 | 27,53 | 27,48 | −0,07 [−0,85; +0,17] | chưa phân biệt được |
| CMT-N | 27,20 | 27,03 | 27,12 | −0,44 [−1,15; −0,19] | chưa phân biệt được |

Khoảng tin cậy chỉ phản ánh việc chọn ảnh test, không phản ánh dao động giữa các lần train. Chỉ OBJ-CMT qua kiểm định (p Holm 0,008, cả 2 seed trên random).

Nhận xét ngắn:
- Chỉ OBJ-CMT hơn random rõ ràng (+1,16, hơn cả DIV-CMT 0,48 và CMT-DIV 0,73), mạnh nhất ở lớp hiếm (+2,51) và vẫn hơn ở ảnh đêm (+1,13). Cả 4 hướng Q5d vẫn là thăm dò, chưa phải kết luận.
- DIV-CMT-S đổi kết luận khi bỏ lớp `train` (+0,77, tốt hơn), nên kết quả của nó phụ thuộc cách xử lý lớp này.
- Dự đoán đăng ký trước sai ở DIV-CMT-H (kém DIV-CMT 0,76, ngoài ±0,5) và ở độ trùng 81% của DIV-CMT-S.
- Lợi thế rõ nhất ở ngân sách nhỏ (+1,66 ở 2.500 ảnh, khoảng tin cậy loại trừ 0), nhưng một phần có thể do danh sách khó chứa nhiều box hơn (64,8k so với 45,4k box). Ở 5.000 và 10.000 ảnh khoảng tin cậy chứa 0; mỗi ô mới có 1 seed.
- Ảnh đêm: pool có 40% ảnh đêm; hầu hết phương pháp dùng ủy ban chọn ít hơn (từ 10,8% đến 34,8%), trừ CMT-N (39,5%) và ENT (85,5%). Trên mAP đêm các phương pháp Q5 không hơn random.

### 4. Ảnh chụp webapp (demo trên kết quả thật)

Ba trang Kho ảnh, Concept vật thể và Duyệt ảnh không đưa lên đây vì có chứa ảnh BDD100K (giấy phép không cho phân phối lại).

**Tổng quan**: số liệu chính, phân bố độ khó, bảng phương pháp, sơ đồ quy trình.

![Tổng quan](anh-tuan-05/01-tong-quan.png)

**Ủy ban model**: 3 detector, thời gian chạy, ánh xạ lớp COCO sang BDD100K, cách tính độ khó.

![Ủy ban model](anh-tuan-05/03-uy-ban.png)

**Chọn ảnh**: chọn ngân sách, so sánh các phương pháp, thống kê danh sách đã khoá.

![Chọn ảnh](anh-tuan-05/04-chon-anh.png)

**Gán nhãn và xuất**: các danh sách đã khoá, tải danh sách ảnh và nhãn COCO.

![Gán nhãn và xuất](anh-tuan-05/07-gan-nhan.png)

**Train và đánh giá**: so từng phương pháp với random theo lát cắt và theo lớp.

![Train và đánh giá](anh-tuan-05/08-danh-gia.png)

## Vướng mắc

- mAP trên tập val của OBJ-CMT cao bất thường (34,67 so với khoảng 28): tập val chỉ có 2 box lớp `train` (tập test có 13), nên AP của lớp này nhảy giữa 0 và 60 và làm lệch mAP val. Báo cáo chỉ dựa trên tập test.
- Các phương pháp Q5 (không phải Q5d) chưa có bootstrap trong báo cáo này; Q6 và Q5d mỗi ô mới 1–2 seed, nên chưa xác nhận được hướng nào.
- Các danh sách dùng k-means không tái lập được giữa các phần cứng khác nhau; danh sách đã khoá và hash là bản duy nhất đáng tin.
- Trang Concept chỉ hiện số concept theo lớp và vật thể bất đồng nhất, vì thông tin vật thể thuộc concept nào không được lưu.

## Kế hoạch tuần 06

- Tập dượt thuyết trình 5 phút và chạy thử demo web trước Demo Day.
- Cân nhắc đăng ký lần chạy xác nhận OBJ-CMT (3 seed, đối chứng random cùng số box); cần thuê lại máy.
