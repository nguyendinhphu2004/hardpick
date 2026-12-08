# Q0 + Q1: split v2 và kiểm tra zero-shot của ủy ban pretrain

> Chạy trên server A4000 (E1), trong tmux phiên `q1` và `q1-dfine`, ngày 2026-12-07.
> Các run: `20261207-150454_make_splits_v2`, `20261207-150510_predict_c1_frcnn-V-orig-q1`,
> `20261207-150638_predict_c2_yolox-V-orig-q1`, `20261207-150731_predict_c3_dfine-V-orig-q1`.
> Run `20261207-150654_predict_c3_dfine-V-orig-q1` bị lỗi do một bug ánh xạ lớp với output dạng (batch, query, lớp). Bug đã sửa, có thêm test.

## 1. Split v2 (Q0)

U được lấy từ split theo nhóm của v1, nên không có nhóm ảnh nào (cùng phiên ghi hoặc gần trùng) nằm vắt qua hai tập.

| Tập | Số ảnh | Tỉ lệ ảnh đêm | Tỉ lệ mưa/tuyết | GT trung bình / ảnh | Tổng box GT |
|---|---|---|---|---|---|
| U (kho chưa nhãn) | 70.000 | 40,0% | 15,2% | 18,41 | 1.288.405 |
| V (dev) | 2.018 | 38,6% | 15,1% | 18,46 | 37.257 |
| T (test) | 7.943 | 39,3% | 15,1% | 18,59 | 147.695 |

- Ba tập có phân bố gần như nhau. 39 ảnh val bị loại vì cùng nhóm với ảnh train (`excluded_leak`), giống v1.
- Kiểm tra rò rỉ: `groups_spanning_splits = 0`.

## 2. Zero-shot trên V (Q1)

Cả 3 model dùng trọng số COCO chính thức, không finetune. Class vector COCO được ánh xạ sang 10 lớp BDD (PLAN mục 3.2).

| Thành viên | mAP (10 lớp) | **mAP 8 lớp ánh xạ** | AP50 | AP small | Tốc độ (A4000) | VRAM | Box / ảnh (t_low 0,05) |
|---|---|---|---|---|---|---|---|
| C1 Faster R-CNN v2 | 0,170 | **0,210** | 0,304 | 0,069 | 31 ảnh/s | 2,9 GB | 78,7 |
| C2 YOLOX-m | 0,154 | **0,190** | 0,264 | 0,029 | 203 ảnh/s | 0,5 GB | 19,0 |
| C3 D-FINE-M | 0,200 | **0,245** | 0,347 | 0,072 | 95 ảnh/s | 1,2 GB | 169,5 |

AP theo lớp, tính trên mAP@[.5:.95]:

| Lớp | C1 | C2 | C3 | Ghi chú |
|---|---|---|---|---|
| pedestrian | 0,262 | 0,224 | 0,292 | |
| rider | 0 | 0 | 0 | COCO không có lớp tương ứng |
| car | 0,339 | 0,345 | 0,421 | |
| truck | 0,272 | 0,249 | 0,317 | |
| bus | 0,330 | 0,331 | 0,383 | |
| train | 0,002 | 0,002 | 0,000 | V chỉ có rất ít box train |
| motorcycle | 0,180 | 0,169 | 0,202 | |
| bicycle | 0,160 | 0,136 | 0,203 | |
| traffic light | 0,140 | 0,067 | 0,142 | YOLOX yếu với vật thể nhỏ (AP small 0,029) |
| traffic sign | 0,018 | 0,015 | 0,042 | chỉ ánh xạ được từ "stop sign" |

## 3. Nhận xét

1. **Cổng Q1 đạt.** Cả 3 thành viên có mAP trên 8 lớp ánh xạ ≥ 0,10 (lần lượt 0,21 / 0,19 / 0,25), nên giữ nguyên ủy ban.
2. **Zero-shot chỉ kém finetune một khoảng vừa phải.** Ở v1, các model finetune trên 3k ảnh đạt mAP V từ 0,20 đến 0,27. Ủy ban pretrain đã "thấy" được phần lớn vật thể đường phố, nên sự bất đồng giữa các model có ý nghĩa, không chỉ là nhiễu.
3. **Ba model khác nhau rõ ràng.**
   - Số box mỗi ảnh chênh nhau 9 lần (19 với YOLOX, 170 với D-FINE), do D-FINE luôn trả 300 query, không qua NMS.
   - Kiểu sai cũng khác nhau: YOLOX yếu hẳn ở vật thể nhỏ và đèn giao thông.

   Hai điểm này chính là lý do PLAN dùng quantile matching để căn chỉnh điểm trước khi tính S_cmt. Nếu dùng điểm thô, D-FINE sẽ áp đảo về số box.
4. **Rider và traffic sign gần như không dự đoán được**, đúng như dự kiến ở PLAN mục 3.2. Model downstream vẫn được train và đánh giá đủ 10 lớp.
5. **Thời gian cho Q2.** 70k ảnh × 2 view ước tính hết khoảng 2 giờ trên server: C1 khoảng 75 phút, C2 khoảng 12 phút, C3 khoảng 25 phút. Đã bắt đầu chạy trong tmux phiên `q2`.
