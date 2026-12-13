# Đặc tả và thiết kế HardPick

Tài liệu này nói HardPick **phải làm gì** và **vì sao được thiết kế như vậy**. Cấu trúc hệ thống ở
[ARCHITECTURE.md](ARCHITECTURE.md), cách kiểm thử ở [TESTING.md](TESTING.md). Kế hoạch và nhật ký phát triển chi tiết ở
[WEBAPP_PLAN.md](WEBAPP_PLAN.md); nghiên cứu trên BDD100K ở [research/](../research/README.md).

## 1. Bài toán

Gán nhãn bounding box là phần tốn kém nhất khi làm detector. Người dùng có một kho ảnh lớn chưa nhãn và ngân sách chỉ đủ
gán nhãn một phần. HardPick chọn ra những ảnh đáng gán nhãn nhất, **không cần nhãn để chọn**, rồi đo xem cách chọn đó có
thật sự tốt hơn chọn ngẫu nhiên không.

Ý tưởng chính: ba detector pretrain COCO cùng dự đoán trên mỗi ảnh. Chỗ nào chúng bất đồng về lớp hoặc vị trí là chỗ khó.
Ảnh chứa nhiều chỗ khó, kết hợp với độ phủ đủ loại vật thể và cảnh, được ưu tiên gán nhãn.

## 2. Người dùng và tình huống sử dụng

| Người dùng | Cần gì |
|---|---|
| Nhóm làm detector (xe tự lái, camera giám sát…) | Chọn ảnh để gửi đi gán nhãn trong giới hạn ngân sách |
| Người gán nhãn | Nhận gói ảnh đã chọn ở định dạng quen thuộc (COCO JSON, CSV, TXT) |
| Người đánh giá phương pháp | So nhiều cách chọn với một đối chứng ngẫu nhiên công bằng, đọc được kết quả và giới hạn của nó |

Tình huống chính:
1. Tạo dự án từ một thư mục ảnh.
2. Chạy ủy ban, chấm điểm, nhúng ảnh, tạo danh sách.
3. Xem và loại ảnh không phù hợp.
4. Xuất gói cho người gán nhãn rồi nhập nhãn về.
5. Train và đánh giá.
6. Thêm phương pháp khác để so sánh sau đó.

## 3. Yêu cầu chức năng

| Mã | Yêu cầu | Trang / bước |
|---|---|---|
| F1 | Tạo dự án từ một thư mục ảnh: đọc mọi ảnh, báo ảnh hỏng, gom ảnh gần trùng, tách tập validation và tập test theo tỉ lệ chọn trước với seed cố định | New project, Import folder |
| F2 | Mở lại dự án đã có (kể cả thư mục dự án chép từ máy khác), đổi tên, nhân bản, xoá; nhiều dự án tách biệt hoàn toàn | Trang chủ, Settings |
| F3 | Chạy ủy ban 3 detector (Faster R-CNN v2, YOLOX-m, D-FINE-M) trên mọi ảnh của kho như một khối | Committee predicts |
| F4 | Chấm điểm bất đồng cho từng vật thể và từng ảnh; xem phân bố độ khó và các vật thể bị bất đồng | Score images, Model committee |
| F5 | Nhúng ảnh và vật thể bằng DINOv2; gom vật thể thành concept | Embeddings, Object concepts |
| F6 | Tạo cùng lúc danh sách cho 8 phương pháp và 3 danh sách ngẫu nhiên cùng kích thước; mỗi danh sách khoá bằng SHA-256 | Select images, Selection |
| F7 | Xem từng danh sách, loại ảnh không muốn gán nhãn | Review |
| F8 | Tick **một hoặc nhiều** phương pháp; xuất gói gán nhãn (COCO JSON, CSV, TXT) gồm các danh sách đã tick và danh sách ngẫu nhiên đối chứng | Labeling & export |
| F9 | Nhập nhãn COCO JSON, hoặc mô phỏng người gán nhãn từ một file COCO đã có nhãn (cho bộ dữ liệu thử) | Import labels |
| F10 | Train RF-DETR-M lần lượt trên từng danh sách và danh sách ngẫu nhiên; dừng và chạy tiếp từ epoch đã xong; train thêm epoch; xoá model để train lại từ đầu | Train model |
| F11 | Đánh giá mọi model trên tập test đã khoá: mAP, AP50, AP75, từng lớp; so từng phương pháp với danh sách ngẫu nhiên | Evaluate, Train & evaluate |
| F12 | Thêm phương pháp sau khi đã train: model đã train giữ nguyên nhãn và checkpoint, chỉ train model mới | Labeling & export, Train model |
| F13 | Chạy từng bước hoặc chạy liền các bước đến Select; theo dõi tiến độ và log trực tiếp; huỷ bước đang chạy | Run pipeline |
| F14 | Xem kết quả thật của nghiên cứu BDD100K (dự án demo, chỉ đọc) | Dự án "BDD100K demo" |

Các phương pháp chọn ảnh:

| Mã | Cách chọn |
|---|---|
| RND | Ngẫu nhiên, dùng làm đối chứng (3 lần rút) |
| CNT | Ảnh có nhiều vật thể nhất |
| CMT | Bất đồng của ủy ban |
| ENT | Độ bất định của một model |
| DIV | Chỉ đa dạng (phân cụm DINOv2) |
| CMT-DIV | Bất đồng, rồi đa dạng |
| DIV-CMT | Phủ cảnh trước, chọn khó sau |
| OBJ-CMT | Phủ concept vật thể trước, chọn khó sau |

## 4. Nguyên tắc bất biến

Các test liên quan liệt kê ở [TESTING.md](TESTING.md). Riêng nguyên tắc 1 hiện được bảo đảm bằng cách tách thư mục nhãn, chưa có test riêng.

1. **Không rò nhãn:** các bước 1–5 không đọc nhãn. Nhãn nằm trong `gt/` và `labels/`, chỉ bước nhập nhãn, train, đánh
   giá được cấp đường dẫn.
2. **Tập test tách trước khi chọn:** tách ngay lúc nhập ảnh, seed cố định, bộ chọn không thấy.
3. **Danh sách đã khoá không đổi:** mỗi danh sách có SHA-256 trong manifest; chạy lại với tham số khác tạo tên mới.
4. **So sánh công bằng:** mọi phương pháp trong một dự án so với **cùng một** danh sách ngẫu nhiên cùng kích thước, cùng
   cấu hình train, cùng tập test. Khác số epoch thì kết quả bị đánh dấu không công bằng.
5. **Bước nào cũng ghi log và chạy lại được:** kết quả một bước chỉ hợp lệ khi dấu vân tay đầu vào khớp; đổi đầu vào thì
   các bước sau chuyển sang "cũ".
6. **Chỉ mở cái đã đủ điều kiện:** nút bị khoá kèm lý do khi thiếu bước trước; server cũng kiểm tra và trả 409.
7. **Không làm hỏng dữ liệu của người dùng:** ảnh gốc chỉ đọc; model đã train không bị ghi đè khi thêm phương pháp.
8. **Chạy cục bộ:** server chỉ phục vụ trang của chính nó; lệnh con dựng bằng danh sách đối số, không qua shell.

## 5. Yêu cầu phi chức năng

| Mục | Yêu cầu |
|---|---|
| Phần cứng | Chạy trọn luồng trên laptop RTX 3050 4 GB, RAM 16 GB; không có GPU NVIDIA thì chạy bằng CPU |
| Tài nguyên | Một job một lúc, để GPU 4 GB và RAM không bị tràn |
| Bền vững | Tắt server hay mất điện giữa chừng: job dở được đánh dấu `interrupted`, chạy lại được, không để lại file dở |
| Tái lập | Seed cố định; danh sách đã khoá là bản đáng tin (k-means có thể lệch giữa các máy); mỗi bước ghi manifest với mã băm đầu vào, đầu ra, phiên bản code |
| Cài đặt | Runtime cài từ lockfile có mã băm; trọng số model kiểm SHA-256; chỉ tải từ nguồn chính thức |
| Trung thực | Giao diện ghi rõ khi một lần chạy không đủ để kết luận; không tô màu "thắng" khi chưa đủ bằng chứng |

## 6. Quyết định thiết kế

| # | Quyết định | Lý do | Cái giá |
|---|---|---|---|
| D1 | Ảnh đưa về khung 1280×720 có viền (letterbox), lưu phép biến đổi | Giữ nguyên logic ủy ban và IoU đã kiểm trên BDD100K | Ảnh quá dài dùng ít điểm ảnh hơn |
| D2 | Ủy ban giữ hệ 10 lớp đường phố | Đổi hệ lớp chạm tới gần như mọi module | Dữ liệu nên là cảnh đường phố |
| D3 | Trỏ tới ảnh tại chỗ, không sao chép | Tiết kiệm ổ đĩa | Ảnh bị di chuyển thì phải tìm lại |
| D4 | Một hàng đợi, một job | GPU 4 GB, RAM 15 GB | Không chạy song song |
| D5 | Server không có torch; bước nặng chạy trong tiến trình con | Server nhẹ, khởi động nhanh; một bước lỗi không kéo sập server | Mỗi bước tốn thời gian nạp model |
| D6 | Tạo danh sách cho mọi phương pháp một lần | Chọn chỉ mất vài giây, không cần nhãn | Người dùng phải chọn danh sách nào để gán nhãn |
| D7 | Nhiều phương pháp dùng chung một danh sách ngẫu nhiên | Công bằng, đỡ chi phí gán nhãn và train | Một lần rút ngẫu nhiên may hay rủi làm dịch mọi chênh lệch cùng lúc; giao diện có ghi chú |
| D8 | Thêm phương pháp sau thì giữ model đã train | Không train lại, đỡ giờ GPU | Phải chặn nhập nhãn khi đang train hoặc đánh giá |
| D9 | "Mô phỏng người gán nhãn" từ file COCO có nhãn | Chạy trọn vòng train và đánh giá khi chưa có người gán | Chỉ hợp lệ cho bộ dữ liệu thử |

## 7. Giới hạn đã biết

- Một lần train mỗi danh sách trên tập test nhỏ không đủ để kết luận phương pháp nào tốt hơn; giao diện nói rõ điều này.
- Ủy ban được thiết kế cho cảnh đường phố; dữ liệu khác loại có thể cho điểm bất đồng kém ý nghĩa.
- Trên BDD100K, hướng tốt nhất (OBJ-CMT, +1,16 mAP so với ngẫu nhiên) là kết quả thăm dò, chưa chạy xác nhận
  ([REPORT_v2.md](../research/analysis/REPORT_v2.md)).
