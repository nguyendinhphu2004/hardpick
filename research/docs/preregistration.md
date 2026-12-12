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

### 2026-12-08: thêm thí nghiệm thăm dò DIV-CMT (Q5b)

- **Thời điểm (ghi trung thực):** thêm sau khi đã thấy kết quả T của RND s0/s1/s2, CMT-DIV s0/s1 và RND iso-box. Vì vậy DIV-CMT là
  thí nghiệm **thăm dò**, không phải kiểm định xác nhận.
- **Lý do:** thống kê Q3 cho thấy CMT-DIV lệch về ban ngày (18,8% ảnh đêm so với 40% của pool) và về cảnh đông. Muốn kiểm tra biến thể
  "phủ cảnh trên toàn U trước, chọn theo bất đồng trong từng cụm sau".
- **Không thay đổi:** H1, phương pháp chính (CMT-DIV), chỉ số chính, model downstream, tập T, δ và họ kiểm định Holm của H1.
- **Tham số chốt trước khi chạy:** K_c = 100 cụm DINOv2 trên toàn U, cắt 2% ảnh xa tâm nhất mỗi cụm, ngân sách cụm
  `n_c ∝ |c|^0,5 · mean_S_cmt(c)^0,5`, trong cụm chọn theo S_cmt, seed k-means 0, train 2 seed với đúng cấu hình Q5. Chỉ một cấu hình
  này được train. Chi tiết ở PLAN mục 12.
- **Dự đoán ghi trước:** E1 (DIV-CMT hơn CMT-DIV trên lát ban đêm của T) và E2 (trên toàn T, DIV-CMT không thấp hơn CMT-DIV quá δ).
- **Báo cáo:** trong mục riêng "thăm dò", kể cả khi kết quả âm.

### 2026-12-09: thêm thí nghiệm thăm dò DIV-E (Q5c), bước 1 không train

- **Thời điểm (ghi trung thực):** thêm sau khi đã có toàn bộ kết quả T của Q5 và Q5b. DIV-E là thí nghiệm **thăm dò**, không thuộc
  họ kiểm định nào đã đăng ký.
- **Yêu cầu của người dùng:** thử một bộ chọn "thuần DIV" dùng e-means (Meta FAIR, arXiv 2611.09501) thay cho Lloyd k-means.
- **Câu hỏi:** DIV kém (−0,22 so với RND) là do thuật toán phân cụm, hay do ý tưởng chọn ảnh điển hình? Đo trên U, Lloyd K = 10.000
  để lại 1.529 cụm chỉ có 1 ảnh. Ảnh đại diện của các cụm này là ảnh lạc loài, chiếm khoảng 15% danh sách DIV.
- **Không thay đổi:** H1–H4, phương pháp chính, chỉ số chính, model downstream, tập T, δ, các họ Holm, và 26 danh sách đã khoá.
- **Cấu hình chốt trước khi chạy:**
  - Code e-means lấy nguyên từ GitHub chính thức của Faiss (`contrib/e_means`, commit `b36ac6d`, license MIT), lớp `Emeans` nhánh
    PyTorch, chạy CPU FP32.
  - Tham số: `k = 10.000`, `spherical = True` (cosine, vì embedding đã chuẩn hoá L2), `seed = 0`. Mọi tham số khác để mặc định của
    thư viện: `nepochs = 5`, batch size và bước học theo scaling law, cơ chế hồi sinh cụm mặc định. Không dò tham số.
  - Nhãn cụm cuối lấy bằng `assign` vào tâm cuối cùng. Phần còn lại giống hệt DIV: mỗi cụm lấy ảnh gần tâm nhất, cụm lớn trước, bỏ
    ảnh gần trùng, thiếu thì lấp theo khoảng cách. Embedding DINOv2 ViT-S/14 như cũ.
- **Bước 1 (không train):** khoá danh sách `div-e_10000` bằng SHA-256, rồi mới so với DIV (Lloyd, seed 0) về:
  - (a) MSE trong cụm, tính lại tâm bằng trung bình thành viên cho cả hai cách chia, để so công bằng;
  - (b) số cụm chỉ có 1 ảnh;
  - (c) độ trùng danh sách;
  - (d) tỉ lệ ảnh đêm, GT/ảnh, lớp hiếm (đọc nhãn, chỉ để mô tả).

  **Đối chứng:** Lloyd với seed 1. Tính cùng các chỉ số nhưng không khoá và không train, để biết chênh lệch nào chỉ do seed.
- **Quy tắc dừng (chốt trước):** chỉ đề xuất bước 2 (train 2 seed) khi cả hai điều kiện sau cùng đúng:
  1. Độ trùng giữa `div-e_10000` và `div_10000` thấp hơn độ trùng giữa Lloyd seed 1 và Lloyd seed 0, và thấp hơn 85%.
  2. e-means khác Lloyd seed 0 về cấu trúc nhiều hơn mức khác do seed. Cụ thể: số cụm 1 ảnh giảm ít nhất 50%, hoặc MSE trong cụm
     thấp hơn Lloyd seed 0 một khoảng lớn hơn chênh lệch giữa hai seed Lloyd.

  Nếu không thì dừng, kết luận "đổi thuật toán phân cụm không làm thay đổi bộ chọn DIV một cách có ý nghĩa". Bước 2, nếu có, cần người
  dùng duyệt, và phải chốt dự đoán trước khi train.
- **Dự đoán ghi trước:** e-means giảm số cụm 1 ảnh và có MSE trong cụm không cao hơn Lloyd. Nếu bước 2 được chạy, mAP trên T của DIV-E
  nằm trong khoảng ±δ quanh DIV.

### 2026-12-09: thêm 4 thí nghiệm thăm dò sau tra cứu tài liệu (Q5d)

- **Thời điểm (ghi trung thực):** thêm sau khi đã có toàn bộ kết quả T của Q5, Q5b và bước 1 của Q5c, và sau một lượt tra cứu tài liệu
  (ConCore arXiv 2612.10905, OFDS arXiv 2412.10032, Vo và cộng sự arXiv 2405.15613, SigLIP 2). Cả 4 đều là thí nghiệm **thăm dò**,
  không thuộc họ kiểm định nào đã đăng ký. Người dùng yêu cầu thử cả 4 hướng.
- **Không thay đổi:** H1–H4, phương pháp chính, chỉ số chính, model downstream (RF-DETR-M, cấu hình Q5), tập T, δ = 0,50, các họ Holm
  cũ, và mọi danh sách đã khoá. Ngân sách 10.000 ảnh, bỏ ảnh gần trùng (pHash ≤ 4) như mọi bộ chọn khác. Không đọc nhãn khi chọn.
- **Đối tượng chung:** "vật thể committee" là một cụm box của committee (cùng cách gom IoU ≥ 0,55, cùng hiệu chỉnh count matching và
  ngưỡng sàn như S_cmt) có `p_max ≥ 0,5` (ít nhất một model tin ≥ 0,5). Box của vật thể là trung bình các box thành viên có trọng số
  theo điểm. Lớp giả là lớp có xác suất trung bình lớn nhất (bỏ nền). Độ bất đồng của vật thể là `u_c` như trong S_cmt.

**③ CMT-N: S_cmt chuẩn hoá theo số vật thể.**
- Điểm ảnh `S_mean` = trung bình `u_c` trên các vật thể committee của ảnh (0 nếu không có). Không còn thưởng cho ảnh có ≥ 5 cụm như
  top-5 có đệm 0.
- Chọn đúng như CMT-DIV (rút gọn 2× theo điểm, k-means 10.000 cụm seed 0, mỗi cụm lấy ảnh điểm cao nhất). So với CMT-DIV.
- Dự đoán: GT/ảnh thấp hơn CMT-DIV. mAP trên T **không** cao hơn CMT-DIV quá δ (tức bất đồng tự nó không thay được việc chọn ảnh đông).

**② DIV-CMT-H: k-means phân cấp + lấy mẫu cân bằng (Vo và cộng sự), chọn S_cmt ở cụm lá.**
- Embedding DINOv2 ViT-S/14 như cũ. Ba tầng k-means (code k-means của dự án, seed 0): tầng 1 có 5.000 cụm trên ảnh; tầng 2 có 500 cụm
  trên tâm tầng 1; tầng 3 có 50 cụm trên tâm tầng 2. Không làm bước "resampling" của bài gốc (đơn giản hoá, ghi rõ).
- Phân ngân sách cân bằng từ trên xuống: ở mỗi nút chia đều cho các con, con nhỏ hơn phần chia thì lấy hết và phần dư chia lại cho các
  con còn lại. Ở cụm lá lấy ảnh S_cmt cao nhất. Thiếu do ảnh gần trùng thì lấp theo S_cmt toàn cục. So với DIV-CMT.
- Dự đoán: mAP trên T nằm trong ±δ quanh DIV-CMT.

**④ DIV-CMT-S: DIV-CMT với embedding SigLIP 2.**
- Model `google/siglip2-base-patch16-224` (Hugging Face, tài khoản chính thức của Google, Apache-2.0). Ảnh resize 224×224, chuẩn hoá
  theo processor của model, embedding ảnh (pooled), chuẩn hoá L2. Mọi tham số khác giống hệt DIV-CMT (100 cụm, cắt 2%, α = 0,5, seed 0).
  Chỉ đổi embedding, nên đây là phép thử một yếu tố. So với DIV-CMT.
- Dự đoán: độ trùng với `div-cmt_10000` dưới 50%. mAP trên T nằm trong ±δ quanh DIV-CMT.

**① OBJ-CMT: phủ concept vật thể (theo ý ConCore, nhưng không dùng nhãn).**
- Crop mỗi vật thể committee có cạnh ngắn ≥ 8 px, nới 10% mỗi phía, resize 112×112, DINOv2 ViT-S/14, trung bình các token patch, chuẩn
  hoá L2.
- Concept: spherical k-means (k-means của dự án trên vector đã chuẩn hoá) **trong từng lớp giả**, `K_c = clip(round(√n_c / 4), 8, 128)`,
  seed 0. Cụm có < 10 vật thể được gộp vào cụm hợp lệ gần nhất.
- Trọng số khó của concept `D_u = 1 + hạng phần trăm của trung bình u_c trong concept` (∈ [1, 2]). ConCore dùng tỉ lệ bỏ sót so với GT;
  ở đây thay bằng bất đồng committee, không cần nhãn.
- Chọn tham lam hai bước như ConCore:
  1. Phủ: thêm ảnh có tổng `D_u` của các concept chưa phủ lớn nhất, đến khi mọi concept có ≥ 1 ảnh.
  2. Giảm rủi ro `R(S) = Σ_u D_u / h_u` (h_u = số ảnh đã chọn chứa concept u): thêm ảnh có `Σ_u a_iu · D_u / (h_u (h_u + 1))` lớn nhất
     (lazy greedy).
- So với RND và DIV-CMT.
- Dự đoán: GT/ảnh cao hơn RND. AP lớp hiếm (motorcycle, bicycle, rider) cao hơn RND. Trên lát ban đêm không thấp hơn RND.

**Chung cho cả 4:**
- Mỗi danh sách được khoá bằng SHA-256 trước khi train. Train 2 seed (0, 1) với đúng cấu hình Q5. Thứ tự: seed 0 của cả 4 trước, rồi
  seed 1.
- Phân tích bằng cùng bootstrap ghép cặp như Q5. Báo cáo Δ và CI so với RND (Holm trong họ 4 phương pháp mới) và so với phương pháp
  tham chiếu của từng hướng.
- Báo cáo trong mục riêng "thăm dò Q5d", kể cả khi kết quả âm. Không chọn hướng tốt nhất rồi gọi là xác nhận. Muốn xác nhận thì cần một
  lần đăng ký mới với ngân sách khác.
