# Đăng ký trước v2

> **Trạng thái: ĐÃ CHỐT (2026-12-07)**, cùng lúc người dùng duyệt [PLAN.md](PLAN.md). Chốt trước khi có bất kỳ dự đoán, danh sách
> ảnh hay model downstream nào.
>
> Sau khi đã chốt, nếu buộc phải sửa thì thêm mục "Sửa đổi" ghi ngày và lý do. Không xoá nội dung cũ.

## 1. Giả thuyết

- **H1 (chính):** với ngân sách 10.000 ảnh, model downstream train trên bộ **CMT-DIV** đạt mAP@[.5:.95] trên T **cao hơn** model
  train trên bộ **RND**, khi so cùng số ảnh.
- **H2:** CMT-DIV cao hơn **CNT**. Nếu H2 đúng thì lợi ích đến từ sự bất đồng của ủy ban, chứ không chỉ do chọn được ảnh đông vật thể.
- **H3:** CMT-DIV vẫn cao hơn RND khi so **cùng số box GT** (iso-box).
- **H4 (khám phá):** lợi thế của CMT-DIV so với RND lớn hơn ở các lát cắt khó (đêm, mưa/tuyết, lớp hiếm), và vẫn giữ ở ngân sách 2.500
  và 5.000 ảnh.

## 2. Những gì cố định

- **Dữ liệu:**
  - U = 70.000 ảnh official train.
  - V = 2.018 ảnh, T = 7.943 ảnh, cùng danh sách với v1.
  - Bộ chọn ảnh không đọc nhãn của U, V hay T.
- **Ủy ban:** C1 Faster R-CNN v2, C2 YOLOX-m, C3 D-FINE-M, đều dùng trọng số COCO pretrain, không finetune. Điểm tin cậy được căn chỉnh
  bằng quantile matching trên U.
- **S_cmt:** dùng y nguyên công thức của v1 (gom cụm IoU ≥ 0,55, t_low = 0,05, JSD, gộp về ảnh bằng trung bình top-k với k = 5), trên
  8 lớp ánh xạ được.
- **CMT-DIV:** lấy top-2B theo S_cmt, nhúng DINOv2 ViT-S/14, k-means với K = B (seed 0), mỗi cụm chọn ảnh có S_cmt cao nhất. Ảnh gần
  trùng với một ảnh đã chọn bị loại.
- **Model downstream:**
  - RF-DETR-M, khởi tạo từ trọng số COCO.
  - Cùng config cho mọi phương pháp. Số epoch chốt ở Q4 chỉ dựa trên đường cong V của RND.
  - Checkpoint EMA tốt nhất trên V được đánh giá trên T **một lần duy nhất**.
- Danh sách ảnh của mọi phương pháp được khoá bằng SHA-256 trước khi train. Hash được ghi vào `docs/decisions.md`.

## 3. Chỉ số

- **Chính:** mAP@[.5:.95] trên T, 10 lớp, COCO eval (faster-coco-eval), dùng quy tắc lọc GT như v1.
- **Phụ:** AP50; AP từng lớp; AP lớp hiếm (trung bình của rider, motorcycle, bicycle); mAP theo lát cắt đêm, mưa/tuyết và decile mật độ
  cao nhất.
- **Mô tả bộ chọn:** số box GT trung bình trên mỗi ảnh, tỉ lệ ảnh đêm, phân bố lớp. Các số này được tính sau khi đã khoá danh sách và chỉ
  dùng để mô tả.

## 4. Quy tắc kết luận

Ký hiệu Δ là mAP của phương pháp trừ mAP trung bình của RND, tính bằng điểm phần trăm (0–100).

- **Ngưỡng nhiễu:** δ = max(0,5 điểm; 2 × độ lệch chuẩn mAP giữa 3 lần rút RND).
- Một phương pháp được kết luận **tốt hơn RND** khi đạt **đủ cả ba** điều kiện:
  1. Δ ≥ δ.
  2. Cận dưới của khoảng tin cậy 95% bootstrap ghép đôi lớn hơn 0. Bootstrap lấy mẫu lại ảnh T 1.000 lần, dùng cùng chỉ số ảnh cho mọi
     run, và tính mAP lại ở mỗi lần.
  3. Khi phương pháp có nhiều seed train, mọi seed đều có mAP cao hơn trung bình của RND.
- **Kém hơn RND** nếu điều kiện đối xứng thỏa mãn. **Không phân biệt được** trong mọi trường hợp còn lại.
- **So sánh bội:** các phép so sánh phương pháp với RND ở ngân sách 10k (CMT, CMT-DIV, ENT, CNT, DIV) được hiệu chỉnh Holm. H2 và H3
  là hai phép so sánh xác nhận riêng, cũng hiệu chỉnh Holm.
- H4 là khám phá. Báo cáo khoảng tin cậy, không đưa ra kết luận xác nhận.

## 5. Cam kết báo cáo

- Báo cáo mọi phương pháp và mọi ngân sách đã chạy, **kể cả khi CMT-DIV không thắng RND**. Kết quả âm hoặc không phân biệt được cũng là
  kết quả.
- Không đổi phương pháp chính, chỉ số chính, model downstream hay tập test sau khi đã thấy kết quả trên T.
- Nếu phải cắt run vì thiếu quota, cắt theo thứ tự đã ghi trong PLAN mục 7 và nêu rõ trong báo cáo.
- Kèm mAP zero-shot của từng thành viên ủy ban (đo ở Q1) và, nếu có, upper bound train trên toàn bộ 70k, để người đọc thấy phạm vi
  mAP có thể đạt.

## Sửa đổi

### 2026-12-08: chốt số epoch trước khi pilot Q4 chạy xong

- **Lý do:** người dùng muốn xếp hàng toàn bộ Q5 để chạy qua đêm, nên không thể chờ đọc đường cong V của pilot rồi mới chọn số epoch.
- **Nội dung chốt:** mọi run downstream dùng **20 epoch, lr giảm ×0,1 sau epoch 15**, đúng cấu hình của pilot. Pilot (RND-s0) trở thành run RND-s0 của Q5.
- **Vì sao không ảnh hưởng tính khách quan:** quyết định được đưa ra trước khi có bất kỳ kết quả nào của phương pháp khác RND, và trước khi dùng T. Checkpoint báo cáo vẫn là EMA tốt nhất trên V.
- **Cam kết:** đường cong V của pilot vẫn được báo cáo. Nếu nó cho thấy 20 epoch rõ ràng bất lợi (mAP V giảm mạnh ở cuối), mọi run sẽ được train lại với số epoch mới, áp dụng như nhau cho mọi phương pháp, và ghi lại ở đây.
