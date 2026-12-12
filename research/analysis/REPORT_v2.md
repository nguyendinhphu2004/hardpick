# Báo cáo v2: chọn ảnh khó bằng ủy ban detector pretrain, đo bằng mAP downstream

> Tổng hợp cuối (Q7), 2026-12-10. Số liệu lấy từ các báo cáo con: [Q1](Q1_zeroshot.md), [Q3](Q3_selection.md), [Q5](Q5_main.md),
> [Q5b](Q5b_divcmt.md), [Q5c](Q5c_dive.md), [Q5d](Q5d_explore.md), [Q6](Q6_budget.md). Tiêu chí kết luận đã đăng ký trước ở
> [preregistration.md](../preregistration.md). Báo cáo này **nêu cả kết quả âm và kết quả không phân biệt được**, và tách rõ phần
> xác nhận với phần thăm dò.

## 1. Tóm tắt

**Câu hỏi:** có 70.000 ảnh dashcam chưa nhãn và chỉ đủ tiền gán nhãn 10.000 ảnh. Nếu dùng một ủy ban 3 detector pretrain COCO (không
finetune, không dùng nhãn BDD) để chọn ảnh "khó" theo mức bất đồng, model train trên 10.000 ảnh đó có tốt hơn model train trên 10.000
ảnh ngẫu nhiên không? Đo bằng mAP@[.5:.95] trên 7.943 ảnh test (T), downstream là RF-DETR-M.

**Câu trả lời ngắn:**

1. **Giả thuyết chính (H1) không được xác nhận.** CMT-DIV (chọn khó, rồi đa dạng) hơn random 0,43 điểm [−0,31; +0,69], dưới ngưỡng
   δ = 0,5 đã đăng ký, nên theo quy tắc là "không phân biệt được". Các bộ chọn khác dựa trên ủy ban (CMT, CNT) cũng chỉ hơn khoảng
   0,5 điểm.
2. **Chưa tách được "bất đồng ủy ban" khỏi "chọn ảnh nhiều vật thể" (H2).** Chọn ảnh theo số box (CNT) cho kết quả ngang CMT-DIV
   (−0,10 [−0,37; +0,20]).
3. **Một tín hiệu xấu đã được xác nhận:** độ bất định của một model (ENT) kém random 2,30 điểm [−3,12; −2,00], và nó chọn 85,5% ảnh đêm.
4. **Lợi thế có thật nhưng nhỏ, tập trung ở ảnh đông và lớp hiếm.** Ở lát 10% ảnh đông nhất: +0,76 [+0,34; +1,25]; ở lớp hiếm
   (rider, motorcycle, bicycle): +1,04 [+0,35; +1,66]. Ở ảnh đêm các bộ chọn này **kém hơn** random.
5. **Lợi thế lớn hơn ở ngân sách nhỏ:** ở 2.500 ảnh, CMT-DIV hơn random 1,66 điểm [+1,29; +2,04]. Ở 5.000 và 10.000 ảnh không
   phân biệt được. Mỗi ô chỉ có 1 seed.
6. **Hướng thăm dò tốt nhất: OBJ-CMT** (phủ theo concept vật thể, rồi chọn khó): +1,16 [+0,69; +1,71] so với random, cả 2 seed đều cao hơn.
   Đây là hướng được thiết kế **sau khi đã biết kết quả Q5** nên **chưa phải kết quả xác nhận**.

## 2. Quy trình

```
 70.000 ảnh chưa nhãn (U)
        │
        ├─► 3 detector COCO: Faster R-CNN v2, YOLOX-m, D-FINE-M  (ảnh gốc + ảnh lật)
        │        │
        │        └─► gom box giữa 3 model (IoU ≥ 0,55) ─► điểm bất đồng u = JSD/ln3 + 0,5·loc·p_max
        │                 │                             ─► S_cmt = trung bình 5 vật thể bất đồng nhất / ảnh
        │                 │                             ─► căn chỉnh điểm theo số box (không dùng nhãn)
        │
        ├─► DINOv2 ViT-S/14 (nhúng ảnh)  ─► k-means 100 cụm   (DIV, DIV-CMT)
        │
        └─► bộ chọn (CMT, CMT-DIV, DIV-CMT, CNT, ENT, DIV, RND, OBJ-CMT, …)
                 │
                 └─► danh sách 2.500 / 5.000 / 10.000 ảnh, khoá bằng SHA-256 TRƯỚC khi train
                          │
                          └─► lấy nhãn GT của các ảnh đã chọn ─► train RF-DETR-M (20 epoch)
                                   │
                                   └─► chấm 1 lần trên T (7.943 ảnh) ─► bootstrap ghép cặp 1.000 lần
```

Bộ chọn không bao giờ nhìn GT của kho ảnh. Nhãn chỉ được dùng ở bước train và đánh giá.

## 3. Thiết lập

| Mục | Giá trị |
|---|---|
| Dữ liệu | BDD100K, 10 lớp. U 70.000 ảnh (40,0% đêm), V 2.018 ảnh, T 7.943 ảnh (39,3% đêm) |
| Ủy ban | Faster R-CNN R50-FPN v2, YOLOX-m, D-FINE-M (COCO). mAP 8 lớp ánh xạ trên V: 0,210 / 0,190 / 0,245 |
| Model downstream | RF-DETR-M từ trọng số COCO, 20 epoch, lr 1e-4 giảm ×0,1 sau epoch 15, ảnh 576 |
| Chọn checkpoint | EMA tốt nhất trên V; chấm T đúng một lần |
| Máy | 1 × RTX A4000 16 GB thuê trên Vast, nay đã huỷ. Mỗi run 10k ảnh khoảng 121–123 phút |
| Tổng | 24 model, 31 danh sách khoá, 49,1 giờ GPU |
| Thống kê | bootstrap ghép cặp 1.000 lần lấy mẫu ảnh T (cùng mẫu cho mọi run), CI percentile 95%, Holm theo họ đã đăng ký |
| Ngưỡng ý nghĩa δ | max(0,5; 2 × SD của 3 seed random) = 0,50 điểm (SD thực của random chỉ 0,074) |
| Quy tắc "tốt hơn" | Δ ≥ δ, cận dưới CI > 0, p Holm < 0,05, và mọi seed cao hơn trung bình random |

## 4. Kết quả xác nhận (đã đăng ký trước), 10.000 ảnh

| Giả thuyết | Δ [CI 95%] | Kết luận |
|---|---|---|
| H1: CMT-DIV > RND | +0,43 [−0,31; +0,69] | **không phân biệt được** |
| H2: CMT-DIV > CNT | −0,10 [−0,37; +0,20] | **không phân biệt được** |
| H3: CMT-DIV > RND cùng số box | +0,37 [+0,03; +0,65], p Holm 0,07 | **không phân biệt được** |
| H4 (khám phá): lợi thế lớn hơn ở lát khó | đúng một phần | tốt ở ảnh đông, lớp hiếm; **sai ở ảnh đêm** |
| Họ H1 khác: CMT, CNT, DIV so với RND | +0,47 / +0,54 / −0,22 | không phân biệt được |
| Họ H1 khác: ENT so với RND | −2,30 [−3,12; −2,00], p Holm 0,010 | **kém hơn** |

Bảng mAP trên T (%), 10.000 ảnh:

| Phương pháp | Seed | mAP | AP50 | Đêm | Ảnh đông | Lớp hiếm |
|---|---|---|---|---|---|---|
| RND | 3 | 27,55 | 50,05 | 25,29 | 24,01 | 22,08 |
| CMT-DIV | 2 | 27,99 | 50,82 | 24,97 | 24,77 | 23,12 |
| CMT | 1 | 28,02 | 50,66 | 24,83 | 24,74 | 22,92 |
| CNT | 1 | 28,09 | 50,70 | 24,59 | 24,94 | 24,10 |
| DIV | 1 | 27,34 | 49,90 | 24,07 | 24,13 | 22,67 |
| ENT | 1 | 25,25 | 46,96 | 23,67 | 21,80 | 19,91 |
| RND cùng số box (12.905 ảnh) | 1 | 27,62 | 50,11 | 25,16 | 24,36 | 22,50 |

**Phân tích độ nhạy (không đăng ký trước):** lớp `train` chỉ có 13 box trong 12 ảnh T nên làm CI 10 lớp rộng và lệch. Bỏ lớp này
(mAP 9 lớp), CMT, CMT-DIV và CNT đều hơn random khoảng +0,6 điểm với CI dương và p Holm 0,010. Vì không đăng ký trước, đây chỉ là
bằng chứng bổ trợ; kết luận chính vẫn là bản 10 lớp. H2 vẫn không đạt ở bản 9 lớp (−0,11).

## 5. Kết quả thăm dò (thêm sau khi đã thấy kết quả T)

Mọi mục dưới đây **không thuộc họ kiểm định nào** và không được gọi là "đã xác nhận".

### 5.1 DIV-CMT: phủ cảnh trước, chọn khó sau (Q5b, 2 seed)

| So sánh | Δ [CI 95%] |
|---|---|
| DIV-CMT − RND | +0,69 [−0,07; +1,05]; bỏ lớp `train`: +0,82 [+0,57; +1,06] |
| DIV-CMT − CMT-DIV | +0,25 [−0,004; +0,58] |
| DIV-CMT − CNT | +0,15 [−0,16; +0,56] |
| Ảnh đêm, DIV-CMT − CMT-DIV | +0,16 [−0,39; +0,85] |

DIV-CMT có mAP cao nhất trong các bộ Q5, ổn định giữa 2 seed (28,28 / 28,20). Nhưng nó được thiết kế để sửa điểm yếu ở ảnh đêm
(tăng ảnh đêm từ 18,8% lên 33,5%), và **điểm đó không được xác nhận**: mAP đêm chỉ tăng 0,16 và vẫn ngang random.

### 5.2 Q5d: bốn hướng sau tra cứu tài liệu (2 seed mỗi hướng, so với RND)

| Hướng | mAP trung bình | Δ [CI 95%] | p Holm | Nhãn theo quy tắc |
|---|---|---|---|---|
| OBJ-CMT (phủ 490 concept vật thể, rồi chọn khó) | 28,72 | **+1,16** [+0,69; +1,71] | 0,008 | tốt hơn (thăm dò) |
| DIV-CMT-S (như DIV-CMT, embedding SigLIP 2) | 28,15 | +0,60 [−0,17; +0,84] | 0,24 | không phân biệt được |
| DIV-CMT-H (k-means phân cấp) | 27,48 | −0,07 [−0,85; +0,17] | 0,47 | không phân biệt được |
| CMT-N (bất đồng chuẩn hoá theo số vật thể) | 27,12 | −0,44 [−1,15; −0,19] | 0,008 | không phân biệt được (Δ chưa vượt −δ) |

- **OBJ-CMT** hơn random ở mọi lát cắt: đêm +1,13, mưa/tuyết +1,72, ảnh đông +1,23, lớp hiếm +2,51. Hơn cả DIV-CMT (+0,48) và CMT-DIV (+0,73).
  Lợi thế lớn ở motorcycle (+3,27), bicycle (+2,35), rider (+1,89).
- **Chưa thể gọi là xác nhận:** hướng này thiết kế sau khi biết kết quả Q5, mới có 1 danh sách, 2 seed, 1 ngân sách. Danh sách có 25,9 box/ảnh
  so với 18,2 của random, nên một phần lợi thế có thể chỉ đến từ việc nhiều box hơn; chưa có đối chứng cùng số box cho OBJ-CMT.
- **DIV-CMT-S** đổi nhãn khi bỏ lớp `train` (+0,77, "tốt hơn"), nên kết luận về nó phụ thuộc cách xử lý lớp này.

### 5.3 Q6: theo ngân sách (CMT-DIV − RND, 1 seed mỗi ô)

| Ngân sách | RND | CMT-DIV | Δ [CI 95%] | Đêm | Mưa/tuyết | Ảnh đông | Lớp hiếm |
|---|---|---|---|---|---|---|---|
| 2.500 | 24,86 | 26,52 | **+1,66** [+1,29; +2,04] | −0,01 | +2,20 | +1,41 | +3,84 |
| 5.000 | 27,38 | 27,05 | −0,33 [−2,13; +0,63] | +0,07 | +1,09 | +0,65 | +0,33 |
| 10.000 (seed 0) | 27,63 | 28,12 | +0,49 [−0,73; +0,89] | −0,30 | +0,61 | +1,01 | +1,43 |

Lợi thế rõ ở 2.500 ảnh, nhưng CMT-DIV khi đó có 64,8k box GT so với 45,4k của random (1,43 lần), nên chưa tách được với hiệu ứng số box.
Điểm 5.000 ảnh âm nhẹ và CI rất rộng; với 1 seed không phân biệt được nhiễu train với đường cong thật.

### 5.4 DIV-E (e-means của Meta): dừng, không train

e-means giảm MSE trong cụm 4,7% so với Lloyd k-means, nhưng không giảm số cụm 1 ảnh và danh sách trùng DIV chỉ 18,8% (mức đổi seed:
17,3%). Điều kiện dừng đã đăng ký được kích hoạt, không tốn GPU ([Q5c](Q5c_dive.md)).

## 6. Các dự đoán đã sai

| Dự đoán ghi trước | Thực tế |
|---|---|
| H1: CMT-DIV hơn random quá δ | Sai (+0,43) |
| H2: bất đồng ủy ban có giá trị ngoài việc đếm box | Chưa chứng minh được |
| H4: lợi thế lớn hơn ở ảnh đêm | Sai: các bộ chọn kém hơn random ở ảnh đêm (committee COCO cùng bỏ sót vật thể ban đêm nên không "bất đồng") |
| DIV-CMT: GT/ảnh giảm về 19–22 | Sai (23,2) |
| DIV-CMT: tăng mAP ảnh đêm | Không xác nhận được |
| DIV-CMT-S: trùng DIV-CMT dưới 50% | Sai (81%) |
| DIV-CMT-H: mAP trong ±δ quanh DIV-CMT | Sai (kém 0,76) |
| DIV-E: đổi danh sách đáng kể | Sai, dừng theo quy tắc |

## 7. Hạn chế

1. **Khoảng tin cậy chỉ phản ánh việc chọn ảnh test, không phản ánh dao động giữa các lần train.** Nhiễu train được kiểm bằng ngưỡng δ
   và điều kiện "mọi seed vượt". CMT, CNT, ENT, DIV và mọi ô Q6 chỉ có 1 seed; Q5d và DIV-CMT có 2; random có 3.
2. **Tập V chỉ có 2 box lớp `train`** (T có 13). AP lớp này trên V nhảy từ 0 đến 60, làm mAP V lệch (OBJ-CMT: 34,67 / 32,74 so với khoảng 28
   của các hướng khác) và chi phối việc chọn checkpoint. Mọi kết luận ở đây chỉ dựa trên T. Ngay trên T, lớp này cũng làm CI 10 lớp rộng và lệch.
3. **k-means K = 10.000 không tái lập được giữa các phần cứng** (E11): chạy lại cùng seed ở máy local chỉ trùng 30% danh sách DIV khoá trên
   server. Kết quả không bị ảnh hưởng vì mọi danh sách đã khoá SHA-256 trước khi train; nhưng người khác chạy lại thuật toán sẽ **không
   ra đúng danh sách**. Danh sách đã khoá (`data/splits/selections/`) mới là bản đáng tin.
4. **Các hướng thăm dò (DIV-CMT, Q5d, Q6) được chọn sau khi biết kết quả T**, nên có nguy cơ chọn hướng theo dữ liệu test. Chỉ một cấu
   hình mỗi hướng, không dò tham số; vẫn cần đăng ký mới và chạy lại để xác nhận.
5. **Một dataset, một model downstream, một ngân sách chính (10k).** Chưa biết kết quả có khái quát sang dữ liệu hay model khác không.
6. **Chưa tách được tác động của số box.** CNT, OBJ-CMT và CMT-DIV ở 2.500 ảnh đều có nhiều box hơn random; đối chứng cùng số box mới có ở 10k cho CMT-DIV.
7. **mAP dùng pycocotools**, không phải faster-coco-eval như preregistration ghi (cùng định nghĩa COCO, áp dụng như nhau cho mọi run, ghi ở E10).
8. **Server đã huỷ.** Checkpoint tốt nhất, cache dự đoán và embedding đã kéo về. Chạy thêm phải thuê máy mới.

## 8. Kết luận

- Với ngân sách 10.000 ảnh, chọn ảnh bằng bất đồng của ủy ban pretrain cho **cải thiện khoảng 0,4–0,7 điểm mAP, dưới ngưỡng đã chốt**,
  nên không kết luận được là hơn chọn ngẫu nhiên. Lợi ích có thật ở ảnh đông và lớp hiếm, và **không có ở ảnh đêm**.
- Lợi ích lớn hơn khi ngân sách nhỏ (2.500 ảnh), nhưng chưa tách khỏi hiệu ứng "nhiều box hơn".
- **Bất định của một model là tín hiệu tệ** (kém random 2,3 điểm). Ủy ban hữu ích hơn một model đơn lẻ.
- Hướng đáng kiểm tra tiếp là **phủ theo concept vật thể rồi chọn khó (OBJ-CMT)**, với dự đoán đăng ký trước và đối chứng cùng số box.

**Việc tiếp theo nếu có thêm ngân sách GPU (chưa được duyệt):**
1. Đăng ký trước và chạy xác nhận OBJ-CMT, kèm đối chứng random cùng số box, ít nhất 3 seed.
2. Thêm seed cho Q6 ở 2.500 và 5.000 ảnh, thêm điểm RND cùng số box ở 2.500.
3. Chạy xác nhận DIV-CMT ở ngân sách Q6 (xem [Q5b mục 6](Q5b_divcmt.md)).

## 9. Tái lập

| Việc | Lệnh / vị trí |
|---|---|
| Chia dữ liệu | `scripts/` (Q0), danh sách ở `data/splits/` |
| Ủy ban dự đoán và chấm điểm | Q1–Q3, cache ở `outputs/cache/` |
| Danh sách đã khoá và SHA-256 | `data/splits/selections/*.txt`, `manifest.json` |
| Train / chấm T | `outputs/runs/*` (mỗi run có log, config, metrics), bảng ở [tables/Q6_Q5d_runs.csv](tables/Q6_Q5d_runs.csv) |
| Bootstrap | `scripts/40_bootstrap.py` (`--out q5` và `--out q6q5d`) |
| Bảng kết luận | `scripts/41_q5_tables.py`, `scripts/42_q6_q5d_tables.py` → `docs/analysis/tables/*.csv` |
| Webapp xem kết quả | `webapp/` (xem [webapp/README.md](../../webapp/README.md)) |
