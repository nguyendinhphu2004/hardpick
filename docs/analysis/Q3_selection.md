# Q2 + Q3: ủy ban dự đoán U, chấm điểm và khoá danh sách ảnh

> Chạy trên server A4000 (tmux `q2`, `embed`, `q3`), từ 2026-12-07 15:08 đến 17:10 UTC.
> Run: `*_predict_c{1,2,3}_*-U-{orig,hflip}-q2` (6 lượt), `20261207-151023_embed_dinov2_vits14-U`,
> `20261207-170717_score_U-q3`, `20261207-171006_select_U-q3`.
> Danh sách ảnh: `data/splits/selections/*.txt`, hash ở `manifest.json` và decisions.md E4.
> **Mọi số liệu dưới đây chỉ mô tả bộ ảnh được chọn, chưa nói lên phương pháp nào tốt hơn.** Câu trả lời đó đến từ Q5 (mAP downstream).

## 1. Q2: dự đoán trên U (70.000 ảnh, không dùng nhãn)

| Thành viên | Ảnh gốc | Ảnh lật | Box / ảnh (8 lớp, t_low 0,05) | Cache (mỗi view) |
|---|---|---|---|---|
| C1 Faster R-CNN v2 | 39 phút | 37 phút | 78,1 | khoảng 250 MB |
| C2 YOLOX-m | 11 phút | 6 phút | 18,9 | 39 MB |
| C3 D-FINE-M | 12 phút | 12 phút | 169,2 | 383 MB |

- DINOv2 ViT-S/14 nhúng 70.000 ảnh trong 8 phút.
- Tổng thời gian GPU khoảng 2 giờ, đúng như ước tính trong PLAN.

## 2. Chấm điểm (không dùng nhãn)

- **Khớp số box:** sau khi khớp, ở ngưỡng 0,5 cả 3 model đều cho 13,81 box/ảnh. Ở điểm thô, số box ở ngưỡng 0,05 là 78 / 19 / 169.
- **Tương quan Spearman giữa các điểm trên U:**

| | S_cmt | CNT | ENT | số cụm |
|---|---|---|---|---|
| S_cmt | 1 | 0,62 | −0,02 | 0,48 |
| CNT | | 1 | −0,27 | 0,58 |
| ENT | | | 1 | 0,32 |

S_cmt có liên quan đến mật độ vật thể nhưng không trùng với nó (ρ = 0,62), và gần như độc lập với ENT.

## 3. Mô tả các bộ 10.000 ảnh đã khoá

| Bộ | Ảnh | Box GT | GT / ảnh | Ảnh đêm | Mưa/tuyết | Box nhỏ / ảnh | rider | motorcycle | bicycle | bus | truck |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RND s0 | 10.000 | 182.366 | 18,2 | 40,7% | 15,0% | 10,0 | 629 | 390 | 1.065 | 1.676 | 4.115 |
| RND s1 | 10.000 | 183.836 | 18,4 | 41,1% | 15,0% | 10,2 | 630 | 407 | 1.014 | 1.587 | 4.281 |
| RND s2 | 10.000 | 183.934 | 18,4 | 39,6% | 15,2% | 10,1 | 661 | 416 | 986 | 1.761 | 4.232 |
| **CMT-DIV** (chính) | 10.000 | 237.558 | 23,8 | 18,8% | 15,7% | 13,7 | 1.305 | 835 | 2.094 | 2.918 | 7.220 |
| CMT | 10.000 | 256.772 | 25,7 | 16,0% | 14,6% | 15,1 | 1.466 | 831 | 2.466 | 3.185 | 7.900 |
| CNT | 10.000 | 314.766 | 31,5 | 10,8% | 12,6% | 17,8 | 1.744 | 792 | 2.760 | 2.800 | 6.776 |
| ENT | 10.000 | 143.005 | 14,3 | 85,5% | 17,3% | 9,0 | 247 | 248 | 497 | 672 | 1.775 |
| DIV | 10.000 | 179.661 | 18,0 | 32,8% | 16,0% | 9,8 | 681 | 496 | 1.041 | 1.685 | 4.427 |
| RND iso-box | 12.905 | 237.564 | 18,4 | 40,4% | 15,0% | 10,1 | 815 | 534 | 1.352 | 2.108 | 5.347 |

Không bộ nào có ảnh không có GT (`zero_gt = 0`). Bộ 2,5k và 5k cho xu hướng tương tự, xem `data/splits/selections/stats.csv`.

## 4. Nhận xét (chỉ mô tả)

1. **CMT-DIV chọn ảnh đông vật thể hơn ngẫu nhiên khoảng 30%** (23,8 so với 18,3 GT/ảnh). Số lớp hiếm cũng nhiều gấp đôi: rider, motorcycle và bicycle đều tăng khoảng 2,1×. Đây là dấu hiệu tốt cho AP lớp hiếm, nhưng phải chờ Q5 mới kết luận được.
2. **Bước đa dạng có tác dụng như thiết kế.** So với CMT thuần, CMT-DIV bớt dồn vào ảnh đông (25,7 → 23,8 GT/ảnh) và thêm ảnh đêm (16,0% → 18,8%).
3. **Thiên lệch cần theo dõi: các phương pháp dựa trên ủy ban ít chọn ảnh đêm** (CMT-DIV 19% so với 40% ở U). Có thể vì ban đêm các model pretrain thấy ít vật thể nên ít bất đồng. Kết quả mAP theo lát cắt đêm ở Q5 (H4) sẽ cho biết điều này có làm hại model hay không.
4. **ENT đi theo hướng ngược lại:** 86% ảnh đêm và ít vật thể. Nó đo "model không chắc chắn" chứ không đo "nhiều thứ để học", nên là một baseline đối chứng tốt.
5. **CNT là bộ đông nhất** (31,5 GT/ảnh). Vì vậy H2 (CMT-DIV so với CNT) là phép thử xem lợi ích có đến từ bất đồng hay chỉ từ mật độ vật thể.
6. **Chi phí gán nhãn của CMT-DIV cao hơn ngẫu nhiên khoảng 30%** (237.558 so với khoảng 183.000 box). Bộ RND iso-box cần 12.905 ảnh ngẫu nhiên để có cùng số box, dùng cho H3.
