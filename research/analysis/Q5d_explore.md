# Q5d: bốn hướng thăm dò sau tra cứu tài liệu

> Cập nhật 2026-12-10. **Mọi kết quả ở đây là thăm dò**: 4 hướng được đăng ký sau khi đã biết kết quả Q5 và Q5b (preregistration, sửa đổi
> 2026-12-09), không thuộc họ kiểm định nào, và không hướng nào được gọi là "đã xác nhận" dù số có đẹp. Muốn xác nhận cần một lần đăng ký mới
> với ngân sách hoặc tập dữ liệu khác. Mã: `scripts/42_q6_q5d_tables.py`; bảng: `tables/Q5d_*.csv`.

## 1. Thiết kế

- 4 danh sách 10.000 ảnh (`obj-cmt`, `cmt-n`, `div-cmt-h`, `div-cmt-s`), mỗi danh sách khoá SHA-256 trước khi train. Mô tả từng hướng: PLAN mục 14.
- Train RF-DETR-M đúng cấu hình Q5, 2 seed (0 và 1), mỗi run khoảng 121–123 phút trên A4000. Eval trên T (7.943 ảnh) một lần.
- Bootstrap ghép cặp 1.000 lần lấy mẫu ảnh T, cùng các lần lấy mẫu với Q5. Mỗi hướng là trung bình 2 seed, so với RND (trung bình 3 seed). δ = 0,50 điểm
  (sàn đăng ký trước; 2 lần độ lệch chuẩn của 3 seed RND chỉ là 0,15). Holm trên 4 so sánh với RND. Nhãn "tốt hơn" theo quy tắc Q5: Δ ≥ δ, cận dưới CI > 0, p Holm < 0,05,
  cả 2 seed đều trên RND.
- Khoảng tin cậy chỉ phản ánh việc chọn ảnh test, không phản ánh dao động giữa các lần train; với 2 seed mỗi hướng, dao động seed chỉ được kiểm bằng điều kiện "cả 2 seed trên RND".

## 2. Kết quả chính (T mAP, %)

| Hướng | Seed 0 / seed 1 | Trung bình | Δ so với RND [CI 95%] | p Holm | Nhãn theo quy tắc |
|---|---|---|---|---|---|
| OBJ-CMT | 28,76 / 28,67 | 28,72 | **+1,16** [+0,69; +1,71] | 0,008 | tốt hơn (thăm dò) |
| DIV-CMT-S | 27,98 / 28,33 | 28,15 | +0,60 [−0,17; +0,84] | 0,24 | không phân biệt được |
| DIV-CMT-H | 27,43 / 27,53 | 27,48 | −0,07 [−0,85; +0,17] | 0,47 | không phân biệt được |
| CMT-N | 27,20 / 27,03 | 27,12 | −0,44 [−1,15; −0,19] | 0,008 | không phân biệt được (Δ chưa vượt −δ) |
| *RND (3 seed)* | 27,63 / 27,48 / 27,55 | 27,55 | | | |

So với phương pháp tham chiếu của từng hướng (chưa hiệu chỉnh đa so sánh):

| So sánh | Δ [CI 95%] | p |
|---|---|---|
| OBJ-CMT − DIV-CMT | +0,48 [+0,13; +1,15] | 0,012 |
| OBJ-CMT − CMT-DIV | +0,73 [+0,46; +1,39] | 0,002 |
| CMT-N − CMT-DIV | −0,87 [−1,10; −0,66] | 0,002 |
| DIV-CMT-H − DIV-CMT | −0,76 [−1,07; −0,56] | 0,002 |
| DIV-CMT-S − DIV-CMT | −0,09 [−0,39; +0,12] | 0,37 |

## 3. Lát cắt so với RND (chưa hiệu chỉnh, điểm)

| Hướng | Đêm | Mưa/tuyết | Ảnh dày | Lớp hiếm | AP50 |
|---|---|---|---|---|---|
| OBJ-CMT | +1,13 [+0,25; +2,04] | +1,72 [+0,35; +4,03] | +1,23 [+0,88; +1,75] | **+2,51** [+1,83; +3,11] | +1,63 [+1,02; +2,38] |
| DIV-CMT-S | −0,02 [−0,99; +0,52] | +0,76 [−0,08; +1,59] | +0,88 [+0,52; +1,38] | +1,55 [+0,90; +2,18] | +1,13 [+0,21; +1,52] |
| DIV-CMT-H | −0,48 [−1,47; +0,07] | +0,04 [−0,65; +0,66] | −0,07 [−0,48; +0,32] | +0,33 [−0,28; +0,87] | +0,13 [−0,87; +0,75] |
| CMT-N | −0,59 [−1,55; −0,10] | −0,12 [−0,90; +0,59] | −0,13 [−0,60; +0,32] | −0,42 [−1,11; +0,15] | −0,14 [−0,97; +0,34] |

AP từng lớp ([tables/Q5d_per_class.csv](tables/Q5d_per_class.csv)): OBJ-CMT hơn RND ở motorcycle (+3,27), bicycle (+2,35), pedestrian (+1,32), rider (+1,89), bus (+1,33); ngang hoặc thấp hơn ở car (−0,28) và traffic sign (−0,07).

## 4. Dự đoán đã đăng ký so với kết quả

| Hướng | Dự đoán | Kết quả |
|---|---|---|
| OBJ-CMT | GT/ảnh cao hơn RND; AP lớp hiếm cao hơn RND; lát đêm không thấp hơn RND | **Đúng cả ba**: 25,9 so với 18,2 GT/ảnh; lớp hiếm +2,51; đêm +1,13 (CI [+0,25; +2,04]) |
| CMT-N | mAP không cao hơn CMT-DIV quá δ | **Đúng**: thấp hơn CMT-DIV 0,87 |
| DIV-CMT-H | mAP trong ±δ quanh DIV-CMT | **Sai**: thấp hơn 0,76, CI [−1,07; −0,56] nằm ngoài ±0,50 |
| DIV-CMT-S | độ trùng với `div-cmt_10000` dưới 50%; mAP trong ±δ quanh DIV-CMT | độ trùng **sai** (81%, đã biết từ lúc khoá danh sách); mAP **đúng** (−0,09) |

## 5. Kiểm tra độ nhạy (không đăng ký trước): bỏ lớp `train`

Lớp `train` có 13 box trong 12 ảnh T (và chỉ 2 box trong V), AP của nó nhảy 0 đến 0,3 giữa các lần lấy mẫu và rất thấp ở mọi hướng (0 đến 1,28; RND 0,98), nên mAP 10 lớp nhiễu và lệch. Tính mAP trên 9 lớp còn lại ([tables/Q5d_sensitivity_no_train.csv](tables/Q5d_sensitivity_no_train.csv)):

| Hướng | Δ so với RND [CI 95%] | p Holm | Nhãn theo quy tắc |
|---|---|---|---|
| OBJ-CMT | +1,26 [+1,01; +1,49] | 0,008 | tốt hơn |
| DIV-CMT-S | +0,77 [+0,53; +1,02] | 0,008 | tốt hơn |
| DIV-CMT-H | −0,02 [−0,24; +0,19] | 0,75 | không phân biệt được |
| CMT-N | −0,40 [−0,66; −0,18] | 0,008 | không phân biệt được |

Kết luận không đổi cho OBJ-CMT, DIV-CMT-H và CMT-N. DIV-CMT-S đổi nhãn (từ "không phân biệt được" sang "tốt hơn") khi bỏ lớp `train`, nên kết quả của nó phụ thuộc vào cách xử lý lớp này. Bản 10 lớp vẫn là kết quả chính.

## 6. Nhận xét và hạn chế

- **OBJ-CMT là hướng duy nhất cho thấy cải thiện nhất quán**: cả 2 seed đều trên RND (chênh giữa 2 seed 0,09), hơn RND ở mọi lát cắt kể cả ban đêm, và hơn cả DIV-CMT (+0,48) và CMT-DIV (+0,73). Lợi thế tập trung ở lớp hiếm (motorcycle, bicycle, rider), phù hợp với việc phủ theo concept vật thể kéo ảnh có vật thể hiếm vào danh sách (GT/ảnh 25,9; số box GT của lớp hiếm gấp 3–4 lần danh sách RND).
- **Đây không phải xác nhận.** OBJ-CMT được thiết kế và đăng ký sau khi đã biết kết quả Q5; mới 1 danh sách, 2 seed, 1 ngân sách (10.000), 1 tập dữ liệu. Phần lợi thế có thể đến từ việc nhiều box hơn và nhiều ảnh dày hơn (GT/ảnh 25,9 so với 18,2): chưa chạy đối chứng cùng số box cho OBJ-CMT.
- **mAP trên V của OBJ-CMT bị phóng đại** (34,67 và 32,74, so với khoảng 28 của các hướng khác) vì V chỉ có 2 box `train`; AP lớp này trên V nhảy 0 đến 60 và chi phối cả việc chọn checkpoint. Mọi kết luận ở đây chỉ dựa trên T.
- **CMT-N** (chuẩn hoá điểm theo số vật thể) kém hơn CMT-DIV 0,87: bất đồng tự nó không thay được việc chọn ảnh đông vật thể.
- **DIV-CMT-H** (k-means phân cấp) kém DIV-CMT 0,76: dự đoán "trong ±δ" sai.
- **DIV-CMT-S** (SigLIP 2 thay DINOv2) ngang DIV-CMT dù chọn khác (độ trùng 81%): đổi embedding không đổi kết quả.
- k-means ở mọi hướng này không tái lập được giữa các phần cứng khác nhau (E11): danh sách đã khoá và SHA là bản duy nhất đáng tin, chạy lại thuật toán trên máy khác sẽ không cho đúng danh sách.
