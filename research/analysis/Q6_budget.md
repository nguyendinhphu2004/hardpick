# Q6: đường cong ngân sách

> Cập nhật 2026-12-10: đã có bootstrap ghép cặp (1.000 lần lấy mẫu ảnh T, cùng các lần lấy mẫu với Q5). **Mỗi ô là 1 run, 1 seed train.**
> Khoảng tin cậy chỉ phản ánh độ ngẫu nhiên của việc chọn ảnh test, không phản ánh dao động giữa các lần train (ở 10.000 ảnh,
> 3 seed của RND lệch nhau khoảng 0,15 điểm). Q6 thuộc H4 (khám phá, preregistration): không thuộc họ kiểm định Holm nào, không có kết luận xác nhận.

## 1. Thiết kế

- Phương pháp: RND (danh sách `rnd-s0_B`) và CMT-DIV (`cmt-div_B`), B ∈ {2.500; 5.000}. Danh sách đã khoá ở Q3 (E4).
- Train: RF-DETR-M, đúng cấu hình Q5 (20 epoch, lr giảm ×0,1 sau epoch 15), seed 0. Checkpoint EMA tốt nhất trên V, eval T một lần.
- Hàng đợi: `scripts/queue_q6.sh`, tmux `q6`, tag `q6-<tên>`. Chạy 03:14–06:51 UTC ngày 2026-12-09.
- Điểm 10.000 lấy từ Q5 (cùng danh sách, cùng cấu hình).

## 2. Thống kê danh sách

| Danh sách | GT/ảnh | Ảnh đêm | Mean S_cmt |
|---|---|---|---|
| rnd-s0_2500 | 18,15 | 41,8% | 0,431 |
| cmt-div_2500 | 25,93 | 11,2% | 0,625 |
| rnd-s0_5000 | 18,23 | 40,6% | 0,431 |
| cmt-div_5000 | 25,24 | 13,8% | 0,598 |
| rnd-s0_10000 | 18,24 | 40,7% | 0,431 |
| cmt-div_10000 | 23,76 | 18,8% | 0,566 |

Ngân sách càng nhỏ, CMT-DIV càng dồn vào ảnh đông vật thể và ban ngày.

## 3. Kết quả T mAP (%)

| Ngân sách | RND-s0 | CMT-DIV s0 | Chênh | Ghi chú |
|---|---|---|---|---|
| 2.500 | 24,86 | 26,52 | **+1,66** | |
| 5.000 | 27,38 | 27,05 | −0,33 | RND-s0 lần thử 1 segfault, lần 2 chạy được |
| 10.000 | 27,63 | 28,12 | +0,49 | từ Q5; trung bình RND 3 seed 27,55, CMT-DIV 2 seed 27,99 |

Thông số đầy đủ từng run (run id, seed, phút train, mAP V, AP từng lớp trên T): [tables/Q6_Q5d_runs.csv](tables/Q6_Q5d_runs.csv).

| Run | Train (phút) | mAP V | T mAP | T AP50 |
|---|---|---|---|---|
| RND-s0 2,5k | 34,9 | 24,85 | 24,86 | 45,65 |
| CMT-DIV 2,5k | 35,1 | 26,38 | 26,52 | 48,67 |
| RND-s0 5k (lần thử 2) | 69,9 | 26,82 | 27,38 | 49,58 |
| CMT-DIV 5k | 64,4 | 26,89 | 27,05 | 49,26 |

## 4. Bootstrap: CMT-DIV trừ RND theo ngân sách (điểm)

Nguồn: [tables/Q6_budget.csv](tables/Q6_budget.csv), tạo bởi `scripts/42_q6_q5d_tables.py`. p là p hai phía chưa hiệu chỉnh.

| Ngân sách | mAP | Chênh [CI 95%] | p | Đêm | Mưa/tuyết | Ảnh dày | Lớp hiếm |
|---|---|---|---|---|---|---|---|
| 2.500 | 26,52 vs 24,86 | **+1,66** [+1,29; +2,04] | 0,002 | −0,01 [−0,88; +0,89] | +2,20 [+0,97; +3,51] | +1,41 [+0,82; +2,14] | +3,84 [+2,82; +4,92] |
| 5.000 | 27,05 vs 27,38 | −0,33 [−2,13; +0,63] | 0,68 | +0,07 [−0,61; +0,78] | +1,09 [+0,40; +1,84] | +0,65 [+0,15; +1,40] | +0,33 [−0,41; +1,19] |
| 10.000 (seed 0) | 28,12 vs 27,63 | +0,49 [−0,73; +0,89] | 0,31 | −0,30 [−3,01; +0,73] | +0,61 [−0,79; +1,60] | +1,01 [+0,42; +1,87] | +1,43 [+0,49; +2,32] |

## 5. Nhận xét

- **2.500 ảnh:** CMT-DIV hơn RND 1,66 điểm, CI loại trừ 0 và vượt xa δ = 0,50. Lợi thế đến từ mưa/tuyết, ảnh dày và lớp hiếm (AP lớp hiếm +3,84),
  không phải ảnh đêm (chênh 0). Một phần do số box: cmt-div_2500 có 64.813 box GT, gấp 1,43 lần rnd-s0_2500 (45.381).
- **5.000 ảnh:** mAP tổng không phân biệt được (CI rộng, −2,13 đến +0,63), dù mưa/tuyết và ảnh dày vẫn nghiêng về CMT-DIV. Một seed nên
  chưa nói được đây là nhiễu train hay đường cong thật sự không đơn điệu.
- **10.000 ảnh (seed 0):** mAP tổng chênh +0,49, CI chứa 0. Lợi thế còn lại nằm ở ảnh dày (+1,01) và lớp hiếm (+1,43), khớp với kết quả Q5.
- **Tổng quan:** hướng chọn ảnh khó có lợi rõ nhất khi ngân sách nhỏ và thu hẹp khi ngân sách tăng; RND gần bão hoà từ 5.000 lên 10.000 ảnh
  (+0,25 điểm cùng seed) nhưng mất 2,5 điểm khi xuống 2.500.
- **Hạn chế:** 1 seed mỗi ô; chỉ 2 phương pháp; chưa có điểm RND iso-box ở 2.500 để tách hiệu ứng "nhiều box hơn". Muốn kết luận về hình dạng
  đường cong cần thêm seed ở 5.000 và 2.500 (cần đăng ký trước và thuê lại máy).
