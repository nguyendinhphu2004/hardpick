# Q5b (thăm dò): DIV-CMT, "phủ cảnh trước, chọn khó sau"

> **Thí nghiệm thăm dò.** Được thêm ngày 2026-12-08, sau khi đã thấy kết quả T của RND, CMT-DIV và RND iso-box. Vì vậy mọi kết luận ở
> đây chỉ là **gợi ý cần xác nhận**, không thuộc họ kiểm định của H1. Thiết kế ở [PLAN.md](../PLAN.md) mục 12. Lý do và thời điểm
> thêm ở preregistration mục "Sửa đổi" và decisions.md E7, E8.
>
> **Danh sách ảnh:** `div-cmt_10000`, run `20261208-163153_select_U-divcmt-q5b`.
>
> **Train trên server A4000:**
> - `20261208-095221_train_ds_rfdetr_m-div-cmt_10000-q5-div-cmt-s0`. Lần thử 1 segfault khi nạp `vernier`; lần thử 2 chạy bình thường.
> - `20261208-115707_train_ds_rfdetr_m-div-cmt_10000-q5-div-cmt-s1`.
>
> **Bootstrap:** dùng chung run với Q5 (`20261209-020907_bootstrap_T-q5-B1000`), cùng 1.000 mẫu T. Bảng: `docs/analysis/tables/Q5b_divcmt.csv`.

## 1. Tóm tắt

| Dự đoán ghi trước | Kết quả |
|---|---|
| Danh sách: tỉ lệ đêm khoảng 30–40% | **Đúng:** 33,5% (CMT-DIV 18,8%, RND 40,7%) |
| Danh sách: GT/ảnh giảm về khoảng 19–22 | **Sai:** 23,20 (CMT-DIV 23,76). Đã ghi ở E8 trước khi train |
| **E1:** DIV-CMT > CMT-DIV trên lát đêm của T | **Không xác nhận được:** +0,16 điểm, CI [−0,39; +0,85] |
| **E2:** DIV-CMT không thấp hơn CMT-DIV quá δ (0,5) trên toàn T | **Đạt:** Δ = +0,25, cận dưới CI −0,004 > −0,5 |

**Diễn giải ngắn:** DIV-CMT là bộ chọn có mAP trên T **cao nhất** trong mọi bộ của Q5, ở cả 2 seed. Nhưng nó thắng ở **toàn T và
ảnh đông**, chứ không thắng rõ ở ảnh đêm, tức là không đúng ở chỗ nó được thiết kế để sửa.

## 2. Danh sách ảnh (mô tả, tính sau khi khoá)

| Danh sách | GT/ảnh | Ảnh đêm | Mưa/tuyết | Mean S_cmt | rider | motorcycle | bicycle |
|---|---|---|---|---|---|---|---|
| RND-s0 | 18,24 | 40,7% | 15,0% | 0,431 | 629 | 390 | 1.065 |
| CMT | 25,68 | 16,0% | 14,6% | 0,585 | 1.466 | 831 | 2.466 |
| CMT-DIV | 23,76 | 18,8% | 15,7% | 0,566 | 1.305 | 835 | 2.094 |
| CNT | 31,48 | 10,8% | 12,6% | 0,520 | 1.744 | 792 | 2.760 |
| DIV | 17,97 | 32,8% | 16,0% | 0,430 | 681 | 496 | 1.041 |
| **DIV-CMT** | **23,20** | **33,5%** | 15,7% | **0,573** | 1.169 | 782 | 1.874 |

So với CMT-DIV, DIV-CMT:
- **giữ gần như nguyên độ khó trung bình**: S_cmt 0,573, còn hơi cao hơn CMT-DIV;
- **giữ số box mỗi ảnh**: 23,2;
- **tăng gần gấp đôi ảnh đêm**: 33,5% so với 18,8%.

Đổi lại, nó có ít box lớp hiếm hơn CMT-DIV 6–11%, nhưng vẫn gấp 1,8–2,0 lần RND (bicycle 1,76 lần). Danh sách trùng 61% với CMT-DIV và 74% với CMT.

## 3. Kết quả trên T

### 3.1 Từng seed

| Run | mAP | AP50 | Đêm | Mưa/tuyết | 10% ảnh đông nhất | Lớp hiếm |
|---|---|---|---|---|---|---|
| DIV-CMT s0 | 28,28 | 51,29 | 25,31 | 27,64 | 25,03 | 23,32 |
| DIV-CMT s1 | 28,20 | 51,01 | 24,94 | 27,14 | 24,77 | 23,18 |
| CMT-DIV s0 | 28,12 | 50,90 | 25,38 | 27,92 | 24,96 | 23,56 |
| CMT-DIV s1 | 27,85 | 50,74 | 24,56 | 27,05 | 24,57 | 22,67 |
| RND (TB 3 lần rút) | 27,55 | 50,05 | 25,29 | 27,00 | 24,01 | 22,08 |

Hai seed của DIV-CMT cách nhau **0,08 điểm**, ổn định hơn CMT-DIV (0,27). **Cả hai seed** của DIV-CMT đều cao hơn **cả hai seed**
của CMT-DIV trên toàn T.

### 3.2 So sánh ghép cặp (bootstrap, không hiệu chỉnh Holm)

| So sánh | Chỉ số | Δ | CI 95% | p | Mọi seed vượt |
|---|---|---|---|---|---|
| DIV-CMT − RND | mAP | **+0,69** | [−0,07; +1,05] | 0,084 | có |
| DIV-CMT − RND | mAP 9 lớp (bỏ `train`) | **+0,82** | [+0,57; +1,06] | 0,002 | có |
| DIV-CMT − CMT-DIV | mAP | +0,25 | [−0,004; +0,58] | 0,058 | có |
| DIV-CMT − CMT-DIV | mAP 9 lớp | +0,25 | [−0,01; +0,50] | 0,062 | có |
| DIV-CMT − CMT | mAP | +0,22 | [−0,02; +0,56] | 0,070 | – |
| DIV-CMT − CNT | mAP | +0,15 | [−0,16; +0,56] | 0,31 | – |
| DIV-CMT − CMT-DIV | đêm (E1) | +0,16 | [−0,39; +0,85] | 0,50 | không |
| DIV-CMT − CMT-DIV | mưa/tuyết | −0,09 | [−0,85; +0,80] | 0,91 | – |
| DIV-CMT − CMT-DIV | 10% ảnh đông nhất | +0,14 | [−0,28; +0,60] | 0,49 | – |
| DIV-CMT − CMT-DIV | lớp hiếm | +0,13 | [−0,50; +0,77] | 0,70 | – |
| DIV-CMT − CMT-DIV | AP50 | +0,32 | [−0,14; +0,90] | 0,19 | – |

Lý do có cột "mAP 9 lớp" được giải thích ở [Q5_main.md](Q5_main.md) mục 5: lớp `train` chỉ có 13 box và làm nhiễu bootstrap 10 lớp.

So với RND trên các lát cắt:

| Lát cắt | Δ | CI 95% |
|---|---|---|
| Đêm | −0,16 | [−1,14; +0,48] |
| 10% ảnh đông nhất | +0,90 | [+0,48; +1,47] |
| Lớp hiếm | +1,17 | [+0,50; +1,77] |
| AP50 | +1,10 | [+0,20; +1,70] |

## 4. Diễn giải

1. **"Đa dạng trước, khó sau" không làm mất độ khó.** Chia 100 cụm trên toàn U rồi lấy top S_cmt trong từng cụm vẫn giữ được mean
   S_cmt và số box như CMT-DIV, đồng thời lấy thêm được nhiều ảnh đêm. Nó cho mAP **cao nhất và ổn định nhất**, dù chênh với CMT-DIV
   (+0,25) chỉ ở sát ngưỡng ý nghĩa.
2. **Ảnh đêm vẫn chưa được cải thiện rõ.**
   - DIV-CMT có thêm 1.470 ảnh đêm so với CMT-DIV, nhưng mAP trên lát đêm chỉ tăng 0,16, và vẫn ngang RND (RND có 40,7% ảnh đêm).
   - Giải thích có khả năng nhất: các ảnh đêm được chọn là ảnh đêm có S_cmt cao *trong cụm của nó*, mà committee pretrain COCO
     thường bỏ sót đồng loạt vật thể ban đêm. Khi cả 3 model cùng không thấy thì không có bất đồng, nên S_cmt trong cụm đêm chưa
     chắc chỉ đúng ảnh có ích.
   - Lợi thế của DIV-CMT vì vậy có lẽ đến từ việc **phủ cảnh đều hơn nói chung**, chứ không riêng từ ảnh đêm.
3. **So với CNT.** DIV-CMT chỉ hơn CNT 0,15 điểm, CI cắt qua 0. Như vậy câu hỏi của H2 (bất đồng có giá trị riêng ngoài việc đếm
   box hay không) vẫn còn mở, cả với DIV-CMT.

## 5. Giới hạn

- Danh sách được thiết kế **sau khi** đã thấy một phần kết quả T. Chỉ chạy đúng một cấu hình (K_c = 100, α = 0,5, cắt 2%), không dò
  tham số, nhưng nguy cơ "chọn hướng theo dữ liệu test" vẫn còn.
- Chỉ có 2 seed, ở một ngân sách (10k), với một model downstream.
- Mọi CI chỉ phản ánh nhiễu của tập test, không phản ánh nhiễu do seed train.

## 6. Đề xuất xác nhận (chưa làm, cần người dùng duyệt)

Để biến phát hiện thăm dò này thành kết quả xác nhận, cần đăng ký trước một phép thử mới, ví dụ:
- chạy DIV-CMT ở **ngân sách Q6** (2.500 và 5.000 ảnh) với dự đoán ghi trước "DIV-CMT ≥ CMT-DIV"; hoặc
- thêm seed thứ 3 cho cả DIV-CMT lẫn CMT-DIV.

Chi phí khoảng 2 giờ GPU mỗi run trên A4000. Biến thể "chuẩn hoá S_cmt theo số box" (nhằm vào H2) cũng có thể đưa vào cùng đợt,
nhưng phải ghi là hướng thăm dò mới.
