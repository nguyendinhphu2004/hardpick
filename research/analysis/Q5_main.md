# Q5: so sánh các bộ chọn ảnh ở ngân sách 10.000 ảnh

> **Train:** server A4000 (tmux `q5`, `q5b`), từ 2026-12-07 17:19 đến 2026-12-08 20:12 UTC. Có 13 run 10k, kể cả pilot Q4 (là
> RND-s0). Ngoài ra còn 2 run bị crash rồi chạy lại (CNT, CMT) và 1 run bị dừng (DIV); chi tiết ở experiment_log.
>
> **Phân tích:**
> - Bootstrap `20261209-020907_bootstrap_T-q5-B1000` (server, `scripts/40_bootstrap.py`).
> - Bảng kết luận `20261209-093131_analysis_q5-tables` (local, `scripts/41_q5_tables.py`).
> - Số liệu thô: `outputs/analysis/q5_bootstrap.parquet`. Bảng: `docs/analysis/tables/Q5_*.csv`.
>
> **Quy tắc kết luận:** theo đúng [preregistration.md](../preregistration.md) mục 4.
>
> **Phần thăm dò DIV-CMT** có báo cáo riêng ở [Q5b_divcmt.md](Q5b_divcmt.md). DIV-CMT chỉ xuất hiện ở đây trong các bảng mô tả,
> không nằm trong họ kiểm định nào.

## 1. Tóm tắt

| Giả thuyết | Kết luận theo quy tắc đã đăng ký | Ghi chú |
|---|---|---|
| **H1:** CMT-DIV > RND | **Không phân biệt được** | Δ = +0,43 điểm < δ = 0,5. CI 95% là [−0,31; +0,69] |
| **H2:** CMT-DIV > CNT | **Không phân biệt được** | Δ = −0,10. Chọn ảnh nhiều box cũng tốt như CMT-DIV |
| **H3:** CMT-DIV > RND iso-box | **Không phân biệt được** | Δ = +0,37, CI [+0,03; +0,65], nhưng p Holm = 0,07 và Δ < δ |
| **H4 (thăm dò):** lợi thế lớn hơn ở lát khó | **Đúng một phần** | Hơn rõ ở ảnh đông và lớp hiếm. **Kém hơn một chút ở ảnh đêm** |
| Các bộ chọn khác so với RND | ENT **kém hơn**. CMT, CNT, DIV không phân biệt được | Cùng họ Holm với H1 |

**Đọc nhanh:**

1. Mọi bộ chọn dựa trên committee (CMT, CMT-DIV, CNT) đều cao hơn RND khoảng **0,4–0,5 điểm mAP**. Mức này dưới ngưỡng
   δ = 0,5 điểm đã chốt, nên theo quy tắc **chưa được kết luận là tốt hơn**.
2. Phần lớn độ rộng của khoảng tin cậy đến từ lớp `train`, chỉ có **13 box trong 12 ảnh T** (mục 5). Phân tích độ nhạy bỏ lớp này
   cho thấy CMT, CMT-DIV và CNT đều hơn RND với CI hoàn toàn dương. Tuy vậy phân tích này **không được đăng ký trước** và được thêm
   sau khi đã thấy số liệu, nên chỉ dùng làm bằng chứng bổ trợ.
3. **H2 không đạt.** Hiện chưa tách được lợi ích của "bất đồng committee" khỏi lợi ích của "chọn ảnh đông vật thể". Đây là hạn chế
   chính của kết quả.
4. Bất định của **một** model (ENT) là tín hiệu xấu: kém RND **2,3 điểm**, rõ ràng trên mọi lát cắt.
5. Chỉ đa dạng (DIV) không hơn RND, và kém rõ ở ảnh đêm.

## 2. Thiết lập phân tích

**Chỉ số chính.** mAP@[.5:.95] trên T (7.943 ảnh, 10 lớp), dùng COCO eval của pycocotools (`scripts/11_predict.py`). Mỗi model
chỉ chấm T một lần, ở checkpoint EMA tốt nhất trên V.

**Bootstrap ghép cặp.** T được lấy mẫu lại có hoàn lại **1.000 lần**, seed 0, dùng **cùng các mẫu cho mọi run**. mAP được tính lại
ở mỗi lần lấy mẫu. Để chạy được nhanh:
- pycocotools `evaluate()` (ghép dự đoán với GT) chạy một lần cho mỗi run.
- Mỗi lần lấy mẫu được biểu diễn bằng trọng số ảnh: ảnh rút 2 lần thì đếm 2 lần. Bước `accumulate` thành tổng tích luỹ có trọng
  số, chạy trên GPU (`src/hardsel/evaluation/coco_boot.py`).
- Đã kiểm tra:
  - Với trọng số 1, kết quả trùng mAP của pycocotools cho **cả 12 run**.
  - Trọng số 2 cho kết quả giống hệt việc nhân đôi ảnh (`tests/test_coco_boot.py`).
  - Đường GPU cho kết quả bằng đường numpy, sai số dưới 1e-12.

**Quy tắc kết luận.**
- Phương pháp có nhiều seed được tính bằng trung bình các seed ở mỗi lần lấy mẫu. RND là trung bình của 3 lần rút.
- **δ** = max(0,5; 2 × SD của RND) = max(0,5; 2 × 0,074) = **0,50 điểm**. Ba lần rút RND rất sát nhau: 27,63 / 27,48 / 27,55.
- **"Tốt hơn"** khi thoả cả bốn điều kiện: Δ ≥ δ, cận dưới CI 95% (percentile) > 0, p hai phía sau Holm < 0,05, và mọi seed cao
  hơn trung bình RND. "Kém hơn" là trường hợp đối xứng.
- Có hai họ Holm:
  - {CMT, CMT-DIV, ENT, CNT, DIV} so với RND.
  - {H2, H3}.

## 3. mAP trên T của từng run

| Phương pháp | Run | mAP | AP50 | Đêm | Mưa/tuyết | 10% ảnh đông nhất | Lớp hiếm |
|---|---|---|---|---|---|---|---|
| RND | s0 / s1 / s2 | 27,63 / 27,48 / 27,55 | 50,05* | 25,29* | 27,00* | 24,01* | 22,08* |
| CMT-DIV | s0 / s1 | 28,12 / 27,85 | 50,82* | 24,97* | 27,48* | 24,77* | 23,12* |
| CMT | 1 run | 28,02 | 50,66 | 24,83 | 27,54 | 24,74 | 22,92 |
| CNT | 1 run | 28,09 | 50,70 | 24,59 | 27,64 | 24,94 | 24,10 |
| ENT | 1 run | 25,25 | 46,96 | 23,67 | 24,44 | 21,80 | 19,91 |
| DIV | 1 run | 27,34 | 49,90 | 24,07 | 26,61 | 24,13 | 22,67 |
| RND iso-box | 1 run (12.905 ảnh) | 27,62 | 50,11 | 25,16 | 26,87 | 24,36 | 22,50 |
| DIV-CMT (thăm dò) | s0 / s1 | 28,28 / 28,20 | 51,15* | 25,13* | 27,39* | 24,90* | 23,25* |

\* trung bình các seed.

Về các cột:
- **Lát cắt** theo nhãn thuộc tính của T: đêm có 3.124 ảnh, mưa/tuyết 1.198 ảnh, 10% ảnh đông nhất là 891 ảnh có ≥ 31 box GT.
- **Lớp hiếm** là trung bình AP của rider, motorcycle và bicycle.
- **Nhiễu do tập test:** độ lệch chuẩn bootstrap của mAP một run là khoảng 0,35–0,53 điểm. Độ lệch giữa các seed train là 0,07
  (RND) đến 0,27 (CMT-DIV) điểm.

## 4. Kiểm định xác nhận

### 4.1 Họ H1: so với RND (Holm trên 5 phép so sánh)

| Phương pháp | mAP | Δ | CI 95% | p | p Holm | Mọi seed > RND | Kết luận |
|---|---|---|---|---|---|---|---|
| CMT | 28,02 | +0,47 | [−0,31; +0,75] | 0,19 | 0,45 | có | không phân biệt được |
| **CMT-DIV** | 27,99 | **+0,43** | [−0,31; +0,69] | 0,17 | 0,45 | có (2/2) | **không phân biệt được** |
| CNT | 28,09 | +0,54 | [−0,15; +0,81] | 0,11 | 0,45 | có | không phân biệt được |
| ENT | 25,25 | −2,30 | [−3,12; −2,00] | 0,002 | 0,010 | dưới | **kém hơn** |
| DIV | 27,34 | −0,22 | [−0,96; +0,07] | 0,11 | 0,45 | dưới | không phân biệt được |

CNT đạt Δ ≥ δ nhưng CI vẫn cắt qua 0. CMT và CMT-DIV thì không đạt cả điều kiện Δ lẫn điều kiện CI.

### 4.2 H2 và H3 (Holm trên 2 phép so sánh)

| | So sánh | Δ | CI 95% | p | p Holm | Kết luận |
|---|---|---|---|---|---|---|
| H2 | CMT-DIV − CNT | −0,10 | [−0,37; +0,20] | 0,58 | 0,58 | không phân biệt được |
| H3 | CMT-DIV − RND iso-box | +0,37 | [+0,03; +0,65] | 0,036 | 0,072 | không phân biệt được |

**H3:** CMT-DIV có xu hướng hơn bộ ngẫu nhiên cùng tổng số box. Tức là ở cùng chi phí gán nhãn tính theo box, 10k ảnh do CMT-DIV
chọn vẫn tốt hơn 12.905 ảnh ngẫu nhiên. Nhưng p sau Holm chỉ đạt 0,07, và Δ vẫn dưới δ.

## 5. Phân tích độ nhạy: bỏ lớp `train` (không đăng ký trước)

**Lý do thêm.** Lớp `train` chỉ có 13 box trong 12 ảnh T. AP của lớp này ở mọi run gần như bằng 0 (0–1%). Riêng RND-s0 và
RND-s1 bắt được vài box, đạt 1,7% và 1,2%. Trong bootstrap, việc rút trúng hay trượt vài ảnh này làm AP lớp `train` nhảy từ 0 lên
tới khoảng 30%. Hệ quả:
- mAP 10 lớp bị kéo lệch: trung bình bootstrap của RND-s0 cao hơn giá trị điểm 0,19 điểm.
- Độ lệch chuẩn của RND-s0 tăng lên 0,53, so với khoảng 0,38 ở các run khác.
- CI của mọi so sánh với RND bị lệch hẳn về phía âm.

Vì vậy mọi kiểm định được làm lại trên mAP 9 lớp (bỏ `train`), giữ nguyên δ và quy tắc.

| So sánh | mAP 9 lớp (A / B) | Δ | CI 95% | p Holm | Kết luận (theo cùng quy tắc) |
|---|---|---|---|---|---|
| CMT − RND | 31,13 / 30,51 | +0,63 | [+0,32; +0,90] | 0,010 | tốt hơn |
| CMT-DIV − RND | 31,08 / 30,51 | +0,58 | [+0,33; +0,82] | 0,010 | tốt hơn |
| CNT − RND | 31,19 / 30,51 | +0,69 | [+0,36; +0,95] | 0,010 | tốt hơn |
| ENT − RND | 28,06 / 30,51 | −2,45 | [−2,82; −2,12] | 0,010 | kém hơn |
| DIV − RND | 30,37 / 30,51 | −0,13 | [−0,43; +0,16] | 0,32 | không phân biệt được |
| CMT-DIV − CNT (H2) | 31,08 / 31,19 | −0,11 | [−0,39; +0,20] | – | vẫn không phân biệt được |
| CMT-DIV − iso-box (H3) | 31,08 / 30,66 | +0,42 | [+0,11; +0,71] | – | CI dương, Δ < δ |

**Cách trình bày trong báo cáo cuối.** Kết luận chính vẫn là kết luận 10 lớp đã đăng ký (H1 không phân biệt được). Phân tích độ
nhạy được nêu rõ là bổ sung, kèm lý do. Nó cho thấy lợi thế khoảng **0,6 điểm** của các bộ chọn committee có thật trên 9 lớp có đủ
dữ liệu. Nó cũng cho thấy H2 vẫn không đạt dù bỏ lớp `train`.

## 6. H4 (thăm dò): lát cắt khó và lớp hiếm

Bảng dưới là Δ so với RND, kèm CI 95% không hiệu chỉnh. Mọi lát cắt vẫn tính trên 10 lớp, nên vẫn chịu nhiễu của lớp `train`.

| Lát cắt | CMT-DIV | CMT | CNT | DIV | ENT |
|---|---|---|---|---|---|
| Toàn T | +0,43 [−0,31; +0,69] | +0,47 | +0,54 | −0,22 | −2,30 |
| **Đêm** (3.124 ảnh) | **−0,32** [−1,32; +0,21] | −0,46 [−1,50; +0,13] | **−0,70** [−1,74; −0,09] | **−1,22** [−2,22; −0,68] | −1,62 |
| Mưa/tuyết (1.198 ảnh) | +0,48 [−0,27; +1,13] | +0,54 | +0,64 | −0,40 | −2,57 |
| **10% ảnh đông nhất** | **+0,76** [+0,34; +1,25] | +0,74 [+0,35; +1,30] | +0,93 [+0,42; +1,45] | +0,13 | −2,21 |
| **Lớp hiếm** | **+1,04** [+0,35; +1,66] | +0,84 [+0,04; +1,54] | **+2,01** [+1,16; +2,70] | +0,59 | −2,18 |
| AP50 | +0,78 [−0,06; +1,24] | +0,62 | +0,66 | −0,14 | −3,09 |

**Nhận xét:**
- **Ảnh đông và lớp hiếm.** Đây là chỗ các bộ chọn committee có lợi thế rõ, CI dương. Lợi thế ở lớp hiếm khớp với thống kê Q3: các
  bộ chọn này lấy được nhiều box rider, motorcycle, bicycle gấp 1,6–2 lần RND. CNT, bộ đếm box, hơn mạnh nhất ở lớp hiếm.
- **Ảnh đêm.** Mọi bộ chọn đều thấp hơn RND, trong đó CNT và DIV có CI hoàn toàn âm. Lý do khớp với thống kê Q3:
  - CMT-DIV chỉ có 18,8% ảnh đêm, trong khi pool có khoảng 40%. Model được train trên ít ảnh đêm hơn nên kém ở đêm.
  - Như vậy H4 dự đoán sai ở lát đêm: chọn "ảnh khó theo committee" **không** đồng nghĩa với chọn nhiều ảnh đêm khó. Committee
    pretrain COCO thường **bỏ sót đồng loạt** vật thể trong ảnh đêm. Khi cả 3 model cùng không thấy thì không có bất đồng, nên ảnh
    đêm bị đánh giá là "dễ".
  - Đây chính là động cơ của DIV-CMT ([Q5b_divcmt.md](Q5b_divcmt.md)).
- **Ngân sách 2.500 và 5.000 ảnh**, vế còn lại của H4, sẽ được trả lời ở Q6.

## 7. AP từng lớp (giá trị điểm, %)

| Lớp | Box trong T | RND | CMT-DIV | CMT | CNT | ENT | DIV | iso-box | DIV-CMT |
|---|---|---|---|---|---|---|---|---|---|
| pedestrian | 10.654 | 28,55 | 28,92 | 29,09 | 29,45 | 25,89 | 28,11 | 28,54 | 29,20 |
| rider | 513 | 22,39 | 22,99 | 24,15 | 23,36 | 19,72 | 22,65 | 22,13 | 23,61 |
| car | 81.575 | 44,80 | 44,76 | 44,51 | 44,58 | 43,32 | 44,28 | 44,99 | 45,14 |
| truck | 3.381 | 39,20 | 40,43 | 40,80 | 39,90 | 35,68 | 38,87 | 38,66 | 40,67 |
| bus | 1.264 | 40,09 | 40,61 | 41,60 | 39,03 | 35,33 | 39,59 | 40,24 | 40,86 |
| train | 13 | 0,98 | 0,12 | 0,00 | 0,16 | 0,00 | 0,01 | 0,25 | 0,44 |
| motorcycle | 390 | 20,97 | 22,28 | 21,04 | 23,79 | 19,07 | 23,42 | 22,16 | 21,98 |
| bicycle | 813 | 22,89 | 24,08 | 23,57 | 25,14 | 20,92 | 21,94 | 23,22 | 24,16 |
| traffic light | 21.380 | 22,04 | 22,16 | 21,95 | 22,23 | 20,54 | 21,41 | 22,17 | 22,50 |
| traffic sign | 27.712 | 33,63 | 33,52 | 33,50 | 33,28 | 32,03 | 33,10 | 33,86 | 33,85 |

- Lợi thế của các bộ chọn committee nằm ở các lớp vừa và hiếm: truck, bus, rider, motorcycle, bicycle, pedestrian.
- Với car, traffic light và traffic sign, những lớp có hàng chục nghìn box ở mọi bộ, không có khác biệt đáng kể.
- Lớp `train` thực chất bằng 0 ở mọi run. Mức 0,98 của RND chỉ đến từ vài box được bắt trúng.

## 8. Sai lệch so với kế hoạch và các ghi chú

1. **Công cụ COCO eval.** Preregistration ghi "faster-coco-eval", nhưng toàn bộ mAP trên T, cả chấm chính thức lẫn bootstrap, đều
   dùng **pycocotools** qua `scripts/11_predict.py`. Đây là cùng một định nghĩa COCO mAP. Áp dụng như nhau cho mọi run và đã chốt
   trước khi chấm T, nên không ảnh hưởng thứ hạng. Ghi ở decisions.md E10.
2. **Kiểu CI.** Preregistration không ghi kiểu CI, nên dùng **percentile**. Mục 5 cho thấy với mAP 10 lớp, CI percentile bị lệch
   do lớp `train`.
3. **CI chỉ phản ánh nhiễu của tập test**, không phản ánh nhiễu do seed train. Nhiễu do seed được kiểm soát bằng ngưỡng δ và điều
   kiện "mọi seed vượt RND". CMT, CNT, ENT và DIV chỉ có một seed, nên điều kiện seed với chúng yếu hơn.
4. **Số epoch (cam kết trong preregistration, sửa đổi ngày 2026-12-08).** Đường cong V của pilot RND tăng dần rồi đi ngang. Đỉnh
   là 0,2966 ở epoch 17, các epoch 18–19 vẫn ở mức 0,296, không giảm ở cuối. Vậy 20 epoch không bất lợi và không cần train lại.
   Các run khác đạt đỉnh V ở epoch 8–19.
5. **Run lỗi và chạy lại.** Có ba trường hợp, đều được chạy lại với đúng danh sách và cấu hình:
   - CNT bị lỗi CUDA (launch failure).
   - CMT bị segfault sau epoch 3.
   - DIV bị dừng do một lỗi script giám sát.

   Không run nào phải dùng backend dự phòng của E9. Chi tiết ở experiment_log.

## 9. Ý nghĩa cho các bước sau

- **Q6** (2.500 và 5.000 ảnh, RND và CMT-DIV) vẫn chạy như kế hoạch. Ở ngân sách nhỏ, lợi thế của chọn ảnh thường lớn hơn, nên đây
  là cơ hội để H4 có câu trả lời rõ hơn.
- Trong **Q7**, kết luận trung thực là:
  - Chọn ảnh bằng committee pretrain giúp khoảng +0,4–0,7 điểm mAP ở 10k ảnh. Mức này chưa vượt ngưỡng đã chốt.
  - Lợi ích chủ yếu đến từ ảnh đông vật thể và lớp hiếm, và hiện chưa tách được khỏi việc chỉ đếm box (H2).
  - Hướng "đa dạng trước, khó sau" (DIV-CMT) là phát hiện thăm dò đáng xác nhận tiếp.
