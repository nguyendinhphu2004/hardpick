# Kế hoạch: webapp chạy được trên thư mục ảnh mới

> Trạng thái: **đã duyệt (2026-12-11), M0 đến M6 xong**. Quyết định đã chốt: bộ thử COCO val2017, giữ hệ 10 lớp (D2), ảnh tham chiếu tại chỗ (D3), thử train trên GPU 4 GB ở M6.
> Mục tiêu: người dùng chọn một thư mục ảnh trên máy, bấm nút trên web để chạy từng bước của luồng
> (nhập ảnh, ủy ban dự đoán, chấm điểm, chọn ảnh, xuất để gán nhãn, train, đánh giá), mỗi bước kiểm thử được riêng.

## 1. Khảo sát: cái gì đang gắn cứng với BDD100K

| Thành phần | Hiện trạng | Hệ quả với thư mục mới |
|---|---|---|
| Danh sách ảnh | `research/data/splits/<split>.txt`, đường dẫn ảnh lấy qua `assignment.csv` (thư mục `train/val` của BDD) | Cần chỉ mục ảnh riêng của dự án |
| Kích thước ảnh | `W, H = 1280, 720` cố định (`models/common.py`, `data/coco.py`, adapter YOLOX). `ImageFiles` **không** resize | Ảnh khác kích thước cho toạ độ hộp sai khung. Phải chuẩn hoá khung (mục 4.3) |
| Bảng ảnh | `images.parquet` có `n_gt`, `timeofday`, `weather` (nhãn BDD) | Thư mục mới không có. Thống kê danh sách chỉ dùng được chỉ số không cần nhãn |
| Ảnh gần trùng | `near_duplicates.parquet` do `03_find_duplicates.py` sinh từ `images.parquet` của BDD | Cần bước nhập ảnh tự tính pHash |
| Chọn ảnh | `30_select.py`, `31_select_divcmt.py`, `34_select_q5d.py` đọc GT **sau khi khoá** để ghi thống kê | Phải bỏ bước này khi không có nhãn |
| Ngân sách | cố định 2.500 / 5.000 / 10.000; DIV-CMT dùng 100 cụm | Thư mục nhỏ hơn 70k ảnh phải co lại theo kích thước |
| Phân loại lớp | 10 lớp BDD, `MAPPED_CLASSES` 8 lớp, ánh xạ COCO→BDD cố định | Giữ nguyên làm hệ lớp của ủy ban (quyết định D2) |
| Webapp | `real.py` đọc hằng số đường dẫn của repo, `lru_cache` toàn cục; registry dự án nằm trong bộ nhớ | Phải tham số hoá theo "workspace" và lưu ra đĩa |
| Đường dẫn | `get_paths()` đã hỗ trợ ghi đè bằng biến môi trường `HARDSEL_PATH_*` | **Dùng được ngay**: chạy script cũ với workspace riêng, gần như không sửa logic |

Máy hiện tại: RTX 3050 Laptop **4 GB**, RAM 15,4 GB, ổ D còn 27 GB. Bốn venv (`torchvision`, `dfine`, `yolox`, `rfdetr`) đều thấy CUDA.
Trọng số của ủy ban đã có sẵn trên máy (Faster R-CNN, YOLOX-m, D-FINE-M, DINOv2), nên không cần tải thêm để chạy ủy ban.

## 2. Nguyên tắc bất biến (mỗi cái có một test, mục 7)

1. **Không rò nhãn:** các bước chọn ảnh không bao giờ đọc nhãn. Nhãn nằm trong thư mục `gt/` riêng, chỉ các bước nhập nhãn, train, đánh giá được cấp đường dẫn tới đó.
2. **Giữ tập test trước khi chọn:** tập test (và val nếu có train) được tách khỏi kho ngay lúc nhập ảnh, seed cố định, ghi lại. Bộ chọn không thấy chúng.
3. **Danh sách đã khoá là bất biến:** mỗi danh sách có SHA-256 trong `manifest.json`; chạy lại với tham số khác tạo tên mới, không ghi đè.
4. **Bước nào cũng ghi log và có thể chạy lại:** mỗi job có log riêng; kết quả bước chỉ được coi là hợp lệ khi vân tay đầu vào (danh sách ảnh, tham số, bước trước) khớp. Đổi đầu vào thì các bước sau chuyển sang "cũ".
5. **Giao diện chỉ kích hoạt cái đã đủ điều kiện:** nút bị khoá kèm lý do khi thiếu bước trước (server cũng kiểm tra và trả 409).
6. **Dữ liệu và dự án BDD hiện có không đổi:** dự án BDD thật và dự án mock vẫn chạy y như hiện nay (test hồi quy).
7. **Công cụ chạy cục bộ:** server chỉ nghe `127.0.0.1`; ảnh chỉ được phục vụ nếu nằm trong chỉ mục dự án; tham số bước đi qua danh sách trắng, lệnh con dựng bằng danh sách đối số, không qua shell.

## 3. Luồng và các bước

Mỗi dự án có thư mục `workspaces/<id>/`:

```
project.json        tên, thư mục nguồn, tham số, trạng thái từng bước (vân tay đầu vào)
images.parquet      image_id, đường dẫn tuyệt đối, w, h, scale, pad_x, pad_y, sha256, độ sáng, nhóm trùng, split (U/V/T)
splits/{U,V,T}.txt  danh sách theo split
cache/<member>/     dự đoán của ủy ban
scores/ embeddings/ điểm S_cmt, bảng vật thể, embedding ảnh và vật thể
selections/         danh sách đã khoá + manifest.json (SHA-256) + stats.csv
gt/                 nhãn (nếu có) — chỉ đọc bởi bước nhãn, train, đánh giá
labels/ exports/    nhãn đã nhập cho danh sách đã chọn, tệp xuất
models/ runs/ jobs/ checkpoint, log chạy, trạng thái job
```

| # | Bước (nút) | Đầu vào → đầu ra | Chạy ở | Điều kiện | Ước tính* |
|---|---|---|---|---|---|
| 0 | **Nhập thư mục** | thư mục ảnh → `images.parquet`, pHash, nhóm trùng, tách U/V/T | CPU | thư mục tồn tại, ≥ 1 ảnh đọc được | ~50 ảnh/s |
| 1 | **Ủy ban dự đoán** (3 nút con, hoặc "chạy cả ba") | U → `cache/<member>/U_orig.parquet` | GPU, venv `torchvision`/`dfine`/`yolox` | bước 0 xong | A4000: 31/95/203 ảnh/s; 3050 chậm hơn 3–4 lần |
| 2 | **Chấm điểm** | 3 cache → `U_scores.parquet`, `count_matching.json`, `U_objects.parquet` | CPU | cả 3 cache khớp danh sách ảnh | phút |
| 3 | **Embedding** | U → DINOv2 ảnh; sau bước 2 thêm embedding vật thể (OBJ-CMT) | GPU | bước 0 (ảnh), bước 2 (vật thể) | ~1 phút / 1.000 ảnh |
| 4 | **Chọn ảnh** | điểm + embedding + ngân sách → danh sách khoá | CPU | bước 2, 3 | giây đến phút |
| 5 | Duyệt, loại ảnh, xuất | danh sách → COCO/CSV | web | bước 4 | tức thì |
| 6 | **Nhập nhãn** | nhãn của người gán (COCO JSON) → `labels/` ; hoặc "mô phỏng người gán" bằng `gt/` | CPU | bước 4, có tệp nhãn | giây |
| 7 | **Train** | danh sách đã chọn **và** danh sách random cùng cỡ → RF-DETR-M | GPU, venv `rfdetr` | bước 6 và nhãn của random | giờ (mục 6) |
| 8 | **Đánh giá** | model → mAP trên T + bootstrap | GPU/CPU | bước 7, T có nhãn | phút |

\* Chỉ là ước tính từ số đo trên A4000; sẽ đo thật ở M1 và ghi vào log.

Phụ thuộc: 0 → 1 → 2 → 4; 0 → 3 → 4; 2 → 3 (vật thể); 4 → 5/6 → 7 → 8. Bước 4 gồm các phương pháp: RND, CNT, CMT, ENT, DIV, CMT-DIV, DIV-CMT, OBJ-CMT (CMT-N, DIV-CMT-H, DIV-CMT-S là hướng thăm dò, để ở mục nâng cao).

## 4. Kiến trúc

### 4.1 Bộ chạy job (`webapp/backend/jobs.py`)
- Một job = (dự án, bước, tham số). Chạy bằng `subprocess` với venv đúng, biến môi trường `HARDSEL_PATH_*` trỏ vào workspace, `HARDSEL_ROOT` giữ nguyên.
- **Một hàng đợi, một job tại một thời điểm** (GPU 4 GB, RAM 15 GB). Job mới vào hàng đợi, hiện vị trí.
- Trạng thái ghi ra `jobs/<id>.json`: `queued | running | done | failed | cancelled | interrupted`, tiến độ, thời gian, mã thoát, lệnh. Log ở `jobs/<id>.log`.
- Tiến độ lấy từ dòng log chuẩn hoá (`predicted 640/3000`, `embedded …`); các script hiện đã ghi dạng này, chỉ giảm `log_every` cho thư mục nhỏ.
- **Huỷ job:** kết thúc cả cây tiến trình (Windows: `taskkill /T /F`), đánh dấu `cancelled`, không ghi kết quả dở.
- **Khởi động lại server:** job đang `running` trở thành `interrupted`; kết quả bước chỉ công nhận khi tệp đầu ra hoàn chỉnh và vân tay khớp.
- Khi GPU hết bộ nhớ: tự thử lại một lần với batch nhỏ hơn.

### 4.2 API mới
`POST /api/projects/{id}/ingest`, `POST /api/projects/{id}/stages/{stage}/run`, `GET /api/projects/{id}/stages` (trạng thái, lý do khoá), `GET /api/jobs/{id}` (+ `?tail=`), `POST /api/jobs/{id}/cancel`, `GET /api/fs/list?path=` (duyệt thư mục phía server để chọn nguồn, chỉ trong ổ người dùng cho phép), `POST /api/projects/{id}/labels`.
Các API trang hiện có (`/api/pool`, `/api/committee`, `/api/methods`, …) giữ hình dạng JSON, nhưng đọc từ workspace của dự án hiện tại.

### 4.3 Khung toạ độ chung (quyết định D1)
Ủy ban cần mọi thành viên cùng một khung. Ảnh BDD đã là 1280×720. Với ảnh khác kích thước: **letterbox vào 1280×720** (giữ tỉ lệ, đệm xám), lưu `scale, pad_x, pad_y` cho từng ảnh. IoU không đổi khi co giãn đều và tịnh tiến, nên điểm bất đồng đúng; giao diện đổi hộp về toạ độ ảnh gốc khi hiển thị. Không dùng kéo giãn lệch tỉ lệ vì làm sai lệch ảnh (ví dụ KITTI 1242×375) và hạ chất lượng detector.
Ảnh BDD: phép biến đổi là đồng nhất, test chứng minh kết quả không đổi bit.

### 4.4 Tham số co theo kích thước kho
| Tham số | BDD (đã đăng ký) | Thư mục mới (mặc định, ghi là heuristic, chưa kiểm chứng) |
|---|---|---|
| Ngân sách | 2.500 / 5.000 / 10.000 | người dùng nhập; hợp lệ khi B ≤ n_U; CMT-DIV cần 2B ≤ n_U |
| Số cụm DIV-CMT | 100 | `clamp(B // 100, 5, 100)` |
| Tập test / val | 7.943 / 2.018 | người dùng chọn (mặc định 15% / 5%, tối thiểu 100 ảnh test nếu có nhãn) |
| Ngưỡng gần trùng | pHash ≤ 4 | giữ nguyên |

### 4.5 Giao diện
- **Tạo dự án:** ô nhập đường dẫn thư mục kèm nút "Duyệt" (liệt kê phía server), xem trước số ảnh/định dạng/kích thước, bước nhập ảnh chạy ngay từ đây. Bỏ tuỳ chọn upload/S3 vì là công cụ cục bộ.
- **Trang "Chạy luồng"** (mới): danh sách bước với trạng thái (chưa chạy, đang chạy, xong, cũ, lỗi), nút Chạy / Huỷ / Chạy lại, thanh tiến độ, xem log, thời gian, lý do khoá.
- Các trang Pool / Committee / Select / Review / Labeling / Evaluate đọc dữ liệu thật của dự án; chỗ nào cần nhãn thì ẩn hoặc ghi "cần nhãn", không bịa số.
- Thay độ phủ "ảnh đêm" (cần nhãn) bằng **độ sáng trung bình** tính lúc nhập ảnh, để vẫn thống kê được mà không cần nhãn.

## 5. Quyết định thiết kế đã cân nhắc

| # | Quyết định | Lý do | Cái giá |
|---|---|---|---|
| D1 | Letterbox 1280×720, lưu phép biến đổi | Giữ nguyên logic ủy ban và IoU | Ảnh quá dài tận dụng ít điểm ảnh hơn |
| D2 | Ủy ban giữ hệ 10 lớp đường phố | Đổi hệ lớp chạm vào gần như mọi module | Bộ dữ liệu thử nên là cảnh đường phố; lớp ngoài hệ chỉ dùng được khi train |
| D3 | Tham chiếu ảnh tại chỗ, không sao chép | Tiết kiệm ổ đĩa (còn 27 GB) | Ảnh bị di chuyển thì dự án hỏng: kiểm tra SHA khi mở |
| D4 | Tái dùng script hiện có qua biến môi trường, chỉ thêm cờ nhỏ | Giữ kết quả BDD không đổi, ít code mới | Script phải bỏ phần đọc GT: thêm chế độ không nhãn |
| D5 | Một hàng đợi, một job | GPU 4 GB, RAM 15 GB | Không chạy song song |
| D6 | "Mô phỏng người gán" bằng `gt/` của bộ thử | Chạy trọn vòng train/đánh giá mà không cần ai gán tay | Chỉ hợp lệ cho bộ thử; dự án thật dùng nhãn nhập vào |
| D7 | k-means không tái lập giữa phần cứng | Đã biết từ E11 | Danh sách đã khoá mới là bản đáng tin; ghi trong UI |

## 6. Rủi ro và giới hạn phần cứng

- **Train RF-DETR-M trên GPU 4 GB chưa chắc chạy được.** Trên A4000 một run 10k ảnh cần 7,55 GB VRAM và ~2 giờ. Cần thử ở M6 với batch 1–2 và `grad_accum` lớn, ảnh 576. Nếu không vừa, bước 7–8 chỉ hỗ trợ xuất nhãn/nhập kết quả, hoặc train ở máy thuê (cần bạn duyệt).
- Ủy ban trên 3050 chậm hơn nhiều so với A4000; với thư mục vài nghìn ảnh vẫn trong vài chục phút. Sẽ đo ở M1.
- Windows: DataLoader worker từng gây segfault trên server; dùng `workers ≤ 2` và thử lại.
- Kết luận thống kê: với thư mục nhỏ (vài trăm đến vài nghìn ảnh), chênh lệch giữa phương pháp nhỏ hơn nhiễu. Giao diện phải hiện khoảng tin cậy và ghi rõ khi không phân biệt được, không tô xanh kết quả mà không đủ bằng chứng.
- Tải bộ dữ liệu cần bạn đồng ý từng lần (tên tệp, nguồn, dung lượng).

## 7. Kế hoạch kiểm thử theo thành phần

Bốn tầng. Tầng 1–3 chạy tự động bằng `pytest`; tầng 4 chạy trên trình duyệt thật.

| Tầng | Thành phần | Test | Đạt khi |
|---|---|---|---|
| 1 Đơn vị (CPU, ảnh tổng hợp) | Nhập ảnh | ảnh hỏng, trùng SHA, đuôi lạ, thư mục rỗng, ảnh 1×1, tên có dấu | báo lỗi đúng, không dừng cả bước |
| | Letterbox | ảnh 1280×720 → phép đồng nhất; ảnh 1242×375, 640×480, dọc | hộp quy đổi khứ hồi sai < 1 px; IoU bất biến |
| | Tách U/V/T | seed cố định | cùng seed cùng kết quả; không giao nhau; đúng tỉ lệ |
| | Bộ chạy job | job giả: thành công, lỗi, huỷ, treo, tiến độ, khởi động lại | trạng thái đúng; cây tiến trình bị kết thúc; log đủ |
| | Trạng thái bước | đổi đầu vào, xoá một tệp | bước sau chuyển "cũ"; chạy khi thiếu bước trước bị từ chối |
| | Ngân sách | B > n, 2B > n, B = 0, âm | lỗi 400 kèm lý do |
| | Nhập nhãn | JSON thiếu trường, lớp lạ, hộp ngoài ảnh, ảnh không thuộc danh sách | từ chối hoặc báo cảnh báo cụ thể |
| | **Chống rò nhãn** | chạy các bước chọn khi `gt/` bị xoá và khi đặt thành thư mục không đọc được | bước vẫn chạy và cho cùng kết quả |
| | Đường dẫn | `../`, ổ khác, liên kết tượng trưng ở `/api/fs/list` và `/api/image` | bị chặn |
| 2 Bước thật (GPU) | Dự đoán | 30 ảnh cho từng thành viên | lược đồ cache đúng; số ảnh khớp; VRAM đỉnh và ảnh/s được ghi |
| | Chấm điểm | cache 30 ảnh | `s_cmt` trong [0, 1]; đúng số ảnh; có `count_matching.json` |
| | Embedding | 30 ảnh | đúng hình dạng, chuẩn L2 = 1, cùng thứ tự ảnh |
| | Chọn ảnh | mọi phương pháp, B nhỏ | đủ B ảnh, không trùng, không chứa gần trùng, SHA ghi đúng, **chạy hai lần cho cùng danh sách** (cùng máy) |
| | Hồi quy BDD | chạy lại điểm và chọn trên 200 ảnh BDD qua đường workspace | khớp số đã khoá khi cùng phần cứng (hoặc ghi rõ k-means lệch) |
| 3 API | Từng endpoint mới | `TestClient` | mã 200/400/404/409 đúng; hình dạng JSON không đổi với trang cũ (so ảnh chụp JSON trước/sau) |
| 4 Trình duyệt | Luồng đầy đủ | tạo dự án từ thư mục → bấm lần lượt từng nút → xem Pool/Committee/Select/Review | mỗi nút khoá/mở đúng; tiến độ chạy; log hiển thị; không lỗi console |
| | Huỷ và khởi động lại | huỷ giữa chừng; tắt rồi bật server | job `cancelled`/`interrupted`; chạy lại được; không còn tệp dở |
| | Hồi quy giao diện | trang BDD và mock | giống trước khi sửa |

Mỗi mốc ở mục 8 chỉ được coi là xong khi các test của nó qua, và kết quả được ghi vào `experiment_log.md`.

## 8. Lộ trình

| Mốc | Nội dung | Kiểm thử đạt khi | Cần GPU / tải dữ liệu |
|---|---|---|---|
| **M0** Nền ✅ | `Workspace` (tham số hoá `real.py`), lưu dự án ra đĩa, ảnh chụp JSON của API BDD để so hồi quy | API BDD/mock không đổi; dự án lưu và nạp lại | không |
| **M1** Nhập ảnh ✅ | bước 0, letterbox, tách U/V/T, pHash, độ sáng, chọn thư mục (API + UI) | tầng 1 của nhập ảnh/letterbox/tách; nhập thư mục thử thấy ảnh ở trang Pool | tải bộ thử |
| **M2** Bộ chạy job ✅ | hàng đợi, log, tiến độ, huỷ, trang "Chạy luồng" (chưa gắn bước thật) | tầng 1 bộ chạy job; huỷ/khởi động lại trên trình duyệt | không |
| ✅ **M3** Ủy ban + chấm điểm | bước 1 và 2 qua nút, đo tốc độ/VRAM trên 3050 | tầng 2 dự đoán/chấm điểm; Pool/Committee hiện số thật của dự án | GPU |
| ✅ **M4** Embedding + chọn ảnh | bước 3 và 4, chế độ không nhãn cho các script chọn, co tham số | tầng 2 embedding/chọn; Select/Review hiện danh sách thật | GPU |
| ✅ **M5** Xuất và nhập nhãn | bước 5, 6, mô phỏng người gán | tầng 1 nhập nhãn, chống rò nhãn | không |
| ✅ **M6** Train và đánh giá | bước 7, 8; thử VRAM 4 GB trước | train thử nhỏ (200 ảnh, 2 epoch) chạy xong; Evaluate hiện kết quả của dự án | GPU (có thể không vừa) |
| **M7** Hoàn thiện | tài liệu, script khởi chạy, chạy toàn bộ trên bộ thử, báo cáo thời gian | luồng đầy đủ trên trình duyệt từ thư mục trống đến Evaluate | GPU |

## 9. Bộ dữ liệu thử đề xuất (chưa tải)

Cần bộ **mới** (không phải BDD), có nhãn để thử trọn vòng, cảnh gần với hệ 10 lớp đường phố, và có ảnh khác kích thước 1280×720 để thử letterbox.

1. **Gợi ý chính để dựng và thử chức năng: tập con "cảnh đường phố" của COCO val2017.** 5.000 ảnh, nhãn COCO JSON, tải từ `images.cocodataset.org` (nguồn chính thức, không cần tài khoản), khoảng 1 GB ảnh và 241 MB nhãn (con số từ nguồn thứ cấp, chưa kiểm tra trên trang chính thức). Lọc các ảnh có ít nhất vài vật thể thuộc `person, car, bus, truck, motorcycle, bicycle, traffic light, stop sign` (dự kiến vài trăm đến khoảng 1.500 ảnh, sẽ đếm khi tải). Ưu điểm: không cần đăng ký, ảnh nhiều kích thước, định dạng nhãn trùng với bộ nhập nhãn. **Hạn chế:** ủy ban được train trên COCO train2017 (val2017 tách riêng, nhưng cùng phân phối), và đây không phải ảnh dashcam, nên kết quả chỉ dùng để kiểm tra chức năng, không để kết luận về chất lượng chọn ảnh.
2. **Để nghiệm thu thực tế: KITTI Object Detection** (7.481 ảnh có nhãn, 1242×375, đường phố châu Âu). Nguồn chính thức cvlibs.net, theo hiểu biết của tôi cần đăng ký tài khoản miễn phí để lấy liên kết tải, chưa kiểm tra; bạn tự tải. Cảnh dashcam thật, khác kích thước BDD, đặt ra bài toán ánh xạ lớp (Cyclist → rider…) cần quyết định.
3. **Để thử miền khác hẳn: VisDrone2019-DET val** (548 ảnh, ~70 vật thể/ảnh, ảnh từ drone). Kho chính thức là GitHub của VisDrone; gói tải của Ultralytics là bản sao của bên thứ ba nên tôi không dùng. Dự kiến ủy ban yếu ở miền này (vật thể rất nhỏ), hữu ích để xem điểm bất đồng phản ứng ra sao.

Đề nghị: dùng (1) để làm M1–M6, rồi (2) làm lượt nghiệm thu cuối.

## 10. Việc cần bạn chốt trước khi làm

1. Bộ thử: bắt đầu với COCO val2017 (mục 9.1)? Tôi chỉ tải sau khi bạn đồng ý.
2. Phạm vi train/đánh giá trong ứng dụng (M6): thử trên GPU 4 GB và giữ nếu vừa, hay chỉ làm đến xuất/nhập nhãn?
3. Ảnh tham chiếu tại chỗ (D3) hay sao chép vào workspace?
4. Chấp nhận giữ hệ 10 lớp đường phố cho ủy ban (D2) ở bản đầu?

## 11. Nhật ký thực hiện

### M0 (2026-12-11): nền workspace, lưu dự án, hồi quy

- **Đã làm:**
  - `webapp/backend/workspace.py`: lớp `Workspace` với hai bố cục (`bdd` đọc tại chỗ, `project` theo mục 3). Mọi bộ đọc được nhớ theo từng workspace.
  - `real.py` chỉ còn là lớp mỏng gọi workspace đang mở. `app.py` dùng `wscache` thay `lru_cache` để một dự án không bao giờ nhận kết quả của dự án khác.
  - `projects.py`: registry lưu vào `workspaces/registry.json` (ghi nguyên tử, giữ lại tệp hỏng để xem, luôn có dự án BDD và mock), thêm trường `kind`. `workspaces/` đã vào `.gitignore`.
  - Dự án chưa có dữ liệu trả `409 {"code": "no_data"}` thay vì lỗi 500. Các trang còn đọc bảng chỉ có ở BDD (số GT, thời tiết) trả 409 cho dự án thư mục mới cho tới M3–M6 (`_need_bdd_view`).
- **Lỗi bảo mật tìm thấy khi viết test, đã sửa:** đường dẫn dự phòng của giao diện (`/{path:path}`) cho phép đọc **bất kỳ tệp nào trên ổ đĩa** bằng `/..%2f..%2fbackend%2fapp.py` (đọc được mã nguồn backend). Chỉ nghe `127.0.0.1` nên rủi ro thấp, nhưng đã chặn bằng `resolve()` + `is_relative_to(dist)` và có test.
- **Thay đổi hành vi có chủ ý:** dự án mock "Urban dashcam" trước đây xuất danh sách ảnh BDD thật ở trang Labeling; nay trả 409 (không có dữ liệu). Trường `kind` được thêm vào `/api/projects`.
- **Kiểm thử:** 15 test `pytest webapp/tests` đều qua (registry, workspace, cô lập giữa các dự án, chặn đường dẫn, 409, hồi quy). Hồi quy: `webapp/tests/snapshot_api.py` ghi 51 phản hồi của API BDD và mock, so với bản chụp trước khi sửa (`snapshots/before.json`): 0 khác biệt ngoài hai thay đổi đã khai báo ở trên.
- **Chạy lại:** `.venvs/webapp/Scripts/python.exe -m pytest webapp/tests -q`.

### M1 (2026-12-11): nhập thư mục ảnh

- **Đã làm:**
  - `webapp/backend/ingest.py`: quét thư mục (jpg/png/bmp/webp, bỏ tệp ẩn và liên kết), đọc và giải mã đầy đủ từng ảnh (3 luồng), xoay theo EXIF, SHA-256, độ sáng, pHash 64 bit tự cài bằng DCT, bảng cặp gần trùng (Hamming ≤ 4, tìm chính xác bằng 5 khúc nên không bỏ sót), nhóm bằng union-find, chia U/V/T **theo nhóm** (cùng nhóm luôn cùng phía; kết quả chỉ phụ thuộc seed và nhóm, không phụ thuộc thứ tự tệp), `letterbox` kèm `to_frame/to_original`. Ghi `images.parquet`, `near_duplicates.parquet`, `splits/{U,V,T}.txt`, `project.json` (kèm SHA-256 ba danh sách) và `runs/<giờ>_ingest/{log.txt,summary.json}`. Không ghi vào thư mục nguồn, không sao chép ảnh (D3).
  - Từ chối nhập lại khi đã có đầu ra của bước sau (`scores/`, `selections/`, `cache/`, `labels/`, `models/`).
  - API: `GET /api/fs/list` (duyệt thư mục máy), `GET /api/fs/count`, `POST /api/projects` với `source.kind = "folder"` (tạo dự án `kind = workspace` rồi nhập ở luồng nền), `GET/POST /api/projects/{id}/ingest` (trạng thái, nhập lại). Khởi động lại làm trạng thái "đang chạy" thành "bị ngắt". `/api/pool` có bản cho dự án thư mục (không cần nhãn: độ sáng thay cho ban đêm, nhóm trùng).
  - Giao diện: ô chọn thư mục thật trong trình tạo dự án (thay nút "chọn thư mục" mô phỏng), tỉ lệ test/val theo phần trăm, trang Setup hiện tiến trình và kết quả nhập thật, trang Image pool hiện dữ liệu của thư mục.
- **Quyết định:** ảnh khác 1280×720 được letterbox bằng phép biến đổi lưu trong bảng (`scale, pad_x, pad_y`), chưa tạo ảnh mới; bước dự đoán ở M3 sẽ áp phép này khi nạp ảnh (và xoay EXIF giống lúc nhập). Dự án thư mục dùng tỉ lệ phần trăm thay cho số ảnh cố định của trình tạo cũ.
- **Kiểm thử:** `pytest webapp/tests` gồm 44 test qua. Tầng 1 (`test_m1_ingest.py`, 20 test): letterbox khôi phục đúng hộp và giữ IoU, pHash ổn định, cặp gần trùng khớp vét cạn, nhóm không bị tách, chia tái lập, EXIF, tệp hỏng/rỗng/trùng byte, thư mục nguồn không đổi (so SHA-256 trước và sau). Tầng 2 (`test_m1_api.py`, 9 test): luồng tạo → nhập → Pool → phục vụ ảnh, cô lập giữa hai dự án, nhập lỗi rồi nhập lại, từ chối nhập lại sau khi có điểm, khởi động lại, duyệt thư mục, 409 cho trang chưa có dữ liệu.
- **Thử trên ảnh thật:** COCO val2017 (`images.cocodataset.org`, 5.000 ảnh) lọc còn 616 ảnh có ≥ 3 đối tượng đường phố và ≥ 1 xe/đèn giao thông, thư mục `<datasets>/coco2017\street`. Nhập 616 ảnh trong 1,1–1,7 giây (360–560 ảnh/giây, vượt mức dự tính 50 ảnh/giây của kế hoạch): U 508, V 25, T 83, loại 0, 0 nhóm gần trùng, 5,5% ảnh tối, cả 616 ảnh cần letterbox. Duyệt trên trình duyệt: chọn thư mục, tạo dự án, xem tiến trình, xem trang Image pool (ảnh thật hiện đúng).
- **Hạn chế:** V = 25 và T = 83 là nhỏ, mAP trên T sẽ nhiễu (cần thư mục lớn hơn hoặc tỉ lệ test cao hơn để kết luận). COCO val không có ảnh gần trùng, nên đường gần trùng chỉ được kiểm bằng dữ liệu tổng hợp. Tập con lọc theo nhãn COCO nên vài ảnh không phải đường phố (ví dụ sân bóng có người và xe phía xa). Các trang cần bước sau (Committee, Selection, Review, Labeling, Evaluate) trả 409 cho dự án thư mục tới M3–M6.

### M2 (2026-12-11): bộ chạy job và trang "Run pipeline"

- **Đã làm:**
  - `webapp/backend/jobs.py`: một hàng đợi, một job tại một thời điểm, mỗi job là một tiến trình con có log riêng (`jobs/<id>.json` + `.log`, ghi nguyên tử). Trạng thái `queued → running → done | failed | cancelled`, thêm `interrupted`. Tiến độ đọc từ log (`@@progress done total lời` hoặc dạng `a/b` của script cũ). Huỷ job kết thúc cả cây tiến trình (`taskkill /T /F`). Hết thời gian chờ thì đánh hỏng. Gặp "out of memory" thì thử lại đúng một lần với môi trường batch nhỏ do bước định nghĩa. Khởi động lại: job `queued/running` thành `interrupted`; tiến trình mồ côi của server cũ bị dọn, **chỉ khi** dòng lệnh của nó mang đúng mã job (không đụng tiến trình lạ trùng PID).
  - `webapp/backend/pipeline.py`: danh sách 8 bước (nhập ảnh chạy thật, 7 bước còn lại hiện đủ nhưng ghi "chưa xây", kèm mốc dự kiến). Mỗi bước có phụ thuộc, lệnh, tệp đầu ra bắt buộc, vân tay đầu vào. Trạng thái: `locked, ready, queued, running, done, stale, failed, cancelled, interrupted, unavailable`. Bước chỉ là `done` khi có job `done` thật, tệp đầu ra còn đủ và vân tay đầu vào khớp; đổi đầu vào thì thành `stale` và lan xuống các bước sau. Bước báo xong mà thiếu tệp đầu ra bị đánh hỏng.
  - Bước nhập ảnh (M1) giờ chạy qua bộ chạy job như một tiến trình riêng (`ingest.py` có dòng lệnh), nên huỷ và khôi phục sau khởi động lại dùng chung một cơ chế.
  - API: `GET /api/projects/{id}/stages`, `POST /api/projects/{id}/stages/{stage}/run` (409 kèm lý do khi khoá, đang chạy, lưu trữ, chưa xây), `GET /api/jobs/{id}?tail=N`, `POST /api/jobs/{id}/cancel`.
  - Giao diện: trang **Run pipeline** (chỉ hiện với dự án thư mục): trạng thái từng bước, nút Run / Run again / Cancel, thanh tiến độ, thời gian, lý do khoá, log của lần chạy gần nhất, bảng job gần đây. Banner "dữ liệu mẫu Urban dashcam" không còn hiện trên dự án thư mục.
- **Lỗi thật tìm thấy khi viết test, đã sửa:** trên Windows `os.replace` bị từ chối khi API đang đọc đúng tệp job, làm job tưởng bị hỏng (xảy ra ngẫu nhiên). Nay ghi nguyên tử có thử lại tối đa ~3 giây (jobs và registry dự án). Thông báo lỗi của job từng lấy nhầm dòng `[runner]` khi script không in gì.
- **Kiểm thử:** `pytest webapp/tests` gồm 78 test, chạy nhiều lần liên tiếp đều qua. Tầng 1 (`test_m2_jobs.py`, 21 test, lệnh giả): tiến độ, lỗi, lệnh không tồn tại, môi trường và thư mục chạy, hai job không bao giờ chạy chồng, thứ tự, huỷ job đang chờ, huỷ job đang chạy (tiến trình cháu cũng chết), hết giờ, thử lại OOM đúng một lần và không thử lại lỗi khác, hook không phá hàng đợi, khởi động lại (dọn tiến trình mồ côi mà không đụng tiến trình lạ), tệp job hỏng. Tầng 2 (`test_m2_pipeline.py`, 13 test): danh sách bước, phụ thuộc mở/khoá, chạy hai lần 409, huỷ qua API, thiếu đầu ra, lỗi hiện lên thẻ dự án, `stale` lan xuống dưới, hai dự án dùng chung một hàng đợi, dự án lưu trữ, khởi động lại.
- **Thử trên trình duyệt với ảnh thật** (toàn bộ COCO val2017, 5.000 ảnh): nhập xong sau khoảng 9 giây; bấm Run again rồi Cancel giữa chừng (2,7 giây) thì job thành Cancelled và kết quả trước đó không bị tính là mới; tắt server giữa lúc nhập rồi bật lại: không còn tiến trình mồ côi, job thành Interrupted và cho chạy lại.
- **Hạn chế:** bước nhập ảnh ghi tệp ở cuối (không ghi dần), nên huỷ giữa chừng không để dữ liệu dở; chỉ một lần huỷ trúng đúng khoảnh khắc ghi (vài chục mili giây) có thể làm các tệp lệch nhau, nhập lại sẽ sửa. Dự án thư mục tạo ở M1 (trước khi có job) hiện "Ready" cho bước nhập ảnh cho tới khi chạy lại một lần. Bảy bước sau bước nhập ảnh chưa chạy được (M3 trở đi).

### M3 (2026-12-11): ủy ban dự đoán + chấm điểm qua nút

- **Làm:** bốn bước chạy được qua nút trên trang Run pipeline: `predict_c1_frcnn`, `predict_c2_yolox`, `predict_c3_dfine` (GPU, mỗi bước một venv) và `score` (CPU). Có thêm nút "Run all three detectors". Trang Committee hiện số thật của dự án (số hộp/ảnh sau hiệu chỉnh, biểu đồ độ khó, một lượt dự đoán thay vì hai, cỡ tập khó = 1/5 pool).
- **Cách làm:** `scripts/51_predict_workspace.py` nạp ảnh bằng bộ letterbox (`LetterboxFiles`: xoay EXIF, phóng theo `new_w/new_h`, đệm xám tại `pad_x/pad_y`) nên hộp nằm trong khung 1280×720 mà ủy ban chấm điểm; ảnh 1280×720 giữ nguyên (BDD không đổi). Cache ghi ra tệp phụ `_part/` rồi mới đổi tên vào chỗ, nên huỷ giữa chừng không để cache dở. `scripts/52_score_workspace.py` chạy lại nguyên `20_score.py` và `21_score_objects.py` của BDD qua biến môi trường `HARDSEL_PATH_*` trỏ vào workspace (không sao chép logic chấm điểm). Thử lại khi hết bộ nhớ: `HARDPICK_BATCH_SCALE=0.5` (một lần). Tệp đầu ra của dự án đặt tên `*_ws.*` để không lẫn với tệp BDD.
- **Đo thật trên RTX 3050 4 GB, 508 ảnh COCO street (640×480, letterbox lên 1280×720), một lượt dự đoán:**

| Thành viên | Tốc độ | Bộ nhớ GPU đỉnh | Hộp/ảnh | Thời gian tường |
|---|---|---|---|---|
| Faster R-CNN v2 (batch 8) | 7,3 ảnh/s | 2,92 GB | 53,5 | 70 s |
| YOLOX-m (batch 16) | 17,8 ảnh/s | 0,45 GB | 16,0 | 29 s |
| D-FINE-M (batch 16) | 13,8 ảnh/s | 1,22 GB | 132,9 | 37 s |

  Chấm điểm 508 ảnh (CPU, 4 tiến trình): 16,7 s. Cả bốn bước hết khoảng 2,5 phút; cả ba vừa 4 GB (không bước nào cần thử lại). Ngoại suy tuyến tính: 10.000 ảnh ≈ 50 phút cho ba thành viên + chấm điểm vài phút; 70.000 ảnh ≈ 6 giờ. Tốc độ này đo ở độ phân giải đầu vào 1280×720 và chỉ một lượt (BDD đã chạy thêm lượt lật ngang cho biến thể S_TTA; dự án thư mục chưa dùng).
- **Test:** `test_m3_committee.py` (5): bước chấm điểm bị khoá và nêu đúng thành viên còn thiếu; chấm điểm trên cache tổng hợp ra đủ ảnh, bảng đối tượng và `count_matching`; trang Committee trả số của dự án; 409 `no_data` trước khi chấm điểm; cache đổi thì bước chấm điểm thành `stale`; script báo thiếu cache bằng mã thoát 2; dự đoán YOLOX thật trên ảnh tổng hợp, hộp nằm trong khung. Tổng 83 test qua, hồi quy BDD/mock 51 phản hồi chỉ khác ở hai trường mới khai báo (`views`, `hard_n`).
- **Lỗi tìm ra khi làm:** id job sắp thứ tự theo giây nên hai job cùng giây có thể bị chọn nhầm "job mới nhất" (test huỷ rớt 3/12 lần); nay id có phần mili giây và luôn tăng nghiêm ngặt, 12/12 lần chạy lặp sạch.
- **Hạn chế:** chưa dùng lượt lật ngang; các hộp COCO của ảnh nhỏ bị phóng ~2 lần nên số hộp/ảnh không so trực tiếp được với BDD; trang Selection/Review vẫn trả 409 cho dự án thư mục cho tới M4–M6.

### M4 (2026-12-11): embedding + chọn ảnh qua nút

- **Làm:** hai bước mới chạy được qua nút: `embed` (GPU) và `select`. Trang Select, Review (và nút "Remove from list") hiện danh sách thật của dự án thư mục; trang Run pipeline có ô "Images to label" cho bước chọn (giới hạn 5 đến nửa pool, mặc định = min(`round_budget`, pool/5)). Chọn ngoài giới hạn bị từ chối với lời giải thích (409).
- **Cách làm:** `scripts/54_embed_workspace.py` tính DINOv2 ViT-S/14 cho ảnh (công thức `13_embed.py`) và cho các đối tượng ủy ban đồng ý (công thức `14_embed_objects.py`, cắt từ chính khung 1280×720 ủy ban đã thấy). `scripts/55_select_workspace.py` khoá một danh sách cho mỗi phương pháp (RND ×3 seed, CNT, CMT, ENT, DIV, CMT-DIV, DIV-CMT, OBJ-CMT) bằng đúng các hàm `hardsel.selection` của BDD, ghi `manifest.json` (SHA-256 từng danh sách, LF) và `stats.csv`. Co tham số theo pool: B ≤ n_U/2 (CMT-DIV lấy trước 2B ảnh), số cụm DIV-CMT = clamp(B/100, 5, 100). Gần-trùng không bao giờ cùng danh sách. Chọn lại thay hẳn các danh sách cũ, nhưng bị từ chối nếu `labels/` hoặc `models/` đã có nội dung. Tải ảnh dùng chung `hardsel.models.letterbox.LetterboxFiles` (tách từ script predict).
- **Không có nhãn thì thay số liệu:** "hộp GT" → số đối tượng ủy ban đồng ý (cận dưới của số hộp người gán nhãn sẽ vẽ), "đêm" → ảnh tối (độ sáng < 0,25), tỉ lệ lớp hiếm → tỉ lệ đối tượng so với danh sách ngẫu nhiên cùng cỡ (bỏ lớp mà danh sách ngẫu nhiên có dưới 5). Không có mAP: trang nói rõ cần huấn luyện (M6). Hộp trên trang Review đổi từ khung 1280×720 về phần trăm của ảnh gốc và cắt ở mép ảnh; ảnh hiển thị được xoay đúng chiều EXIF như ủy ban thấy.
- **Đo thật trên RTX 3050, 508 ảnh COCO street:** embedding 36 s (14 ảnh/s, đỉnh 0,55 GB GPU; 6.949 đối tượng); chọn 101 ảnh: 5 s. Danh sách nghiêng đúng hướng như BDD: số đối tượng/ảnh RND 12,3; CNT 28,3; CMT 23,1; CMT-DIV 20,5; DIV-CMT 21,9; OBJ-CMT 21,9; ảnh tối ENT 12,9% (pool 5,5%, giống BDD: ENT kéo ảnh đêm).
- **Test:** `test_m4_select.py` (10): khoá thứ tự bước; giới hạn ngân sách; mỗi phương pháp một danh sách đủ B ảnh duy nhất, nằm trong U, SHA-256 khớp byte tệp, không có CR; không có cặp gần-trùng; chọn lại thay danh sách và ngân sách mới làm lỗi thời; khoá khi đã có nhãn; Select/Review/forecast/remove cho dự án; chuyển hộp về ảnh hiển thị; DINOv2 thật trên ảnh tổng hợp. Tổng 94 test qua.
- **Lỗi tìm ra khi làm:** `20_score.py` lỗi với pool nhỏ (ít ảnh hơn số khối băm → khối rỗng, `KeyError: image_id`); đã bỏ khối rỗng, kết quả BDD không đổi. Trang Review BDD suýt đổi `lists` (hồi quy bắt được), đã giữ nguyên.
- **Hạn chế:** k-means chạy trên GPU nên danh sách DIV, CMT-DIV, DIV-CMT, OBJ-CMT không tái lập bit-by-bit giữa máy khác nhau (đã ghi từ BDD); SHA-256 khoá đúng danh sách đã tạo. Chưa có cmt-n, div-cmt-h, div-cmt-s (SigLIP cần tải thêm). Trang Concepts vẫn chỉ cho BDD. Xuất danh sách và nhập nhãn là M5.

### M5 (2026-12-11): xuất gói gán nhãn, nhập nhãn, mô phỏng người gán

- **Làm:** trang Labeling & export cho dự án thư mục và bước `labels` (CPU). Gói gửi người gán = danh sách đã chọn **cộng danh sách ngẫu nhiên cùng cỡ** (`rnd-s0_B`, để M6 so sánh công bằng), trừ ảnh người duyệt đã loại; tải về dạng COCO (có thể điền sẵn các hộp cả ba model đồng ý, `prefill=1&agree=3`), CSV (kèm đường dẫn ảnh trên máy) hoặc danh sách id. Nhập nhãn có hai chế độ: **từ người gán** (file COCO của họ) và **mô phỏng người gán** (file COCO đã có nhãn, ví dụ bộ thử; D6). Tệp được tải từ trình duyệt vào `labels/incoming/` của dự án (tối đa 300 MB).
- **Kiểm tra chặt khi nhập từ người gán** (mỗi lỗi nói rõ phải sửa gì, bước chạy thất bại và nhãn cũ giữ nguyên): không phải JSON/COCO; thiếu ảnh của gói (nêu số ảnh và ví dụ); tên lớp lạ (liệt kê và nêu 10 tên hợp lệ); hộp rỗng hoặc ngoài ảnh; chú thích trỏ tới ảnh không có trong file; không có hộp nào. Khớp ảnh theo `hardpick_id` rồi đường dẫn tương đối rồi tên tệp duy nhất (tên trùng giữa hai ảnh không được tin). Hộp được đổi sang khung 1280×720 bằng phép biến đổi lưu lúc nhập; hộp vượt mép ảnh bị cắt và đếm. Ở chế độ mô phỏng: lớp ngoài 10 lớp, hộp đám đông, hộp rỗng bị bỏ và đếm (COCO có 80 lớp; person→pedestrian, stop sign→traffic sign…).
- **Chống rò nhãn:** nhãn thật chỉ do `webapp/backend/labels.py` đọc và ghi vào `gt/` (toàn bộ ảnh khớp, kể cả V và T, dành cho M6) và `labels/` (chỉ danh sách đã chọn và đối chứng). Có test tĩnh: bốn script ủy ban/chọn ảnh (51, 52, 54, 55) không chứa `gt/`, `labels/`, `gt.parquet`. Sau khi có nhãn, chọn lại bị từ chối (đã có từ M4); đã có `models/` thì nhập lại nhãn cũng bị từ chối.
- **Thử thật trên COCO street (508 ảnh pool), nhãn mô phỏng từ `street_instances.json`:** 2.087 hộp trên 184 ảnh (101 của OBJ-CMT + 101 đối chứng, 18 ảnh trùng); bỏ 101 hộp đám đông và 1.555 hộp lớp ngoài 10 lớp. **OBJ-CMT 13,9 hộp/ảnh so với 8,8 của danh sách ngẫu nhiên (×1,6 công gán nhãn)**: đúng điều kỳ vọng "ảnh khó thì đông hộp" từ BDD, nay đo được trên dữ liệu mới. GT lưu cho 616 ảnh (U 508, V 25, T 83). Nhập mất vài giây.
- **Test:** `test_m5_labels.py` (13): tên lớp và từ đồng nghĩa; lỗi đọc file; khớp ảnh; đổi hộp sang khung, cắt mép, đám đông, lớp lạ; chế độ chặt từ chối hộp rỗng/ảnh lạ/bbox hỏng; script chọn không động tới GT; gói gửi người gán (txt/csv/json, loại ảnh đã bỏ, điền sẵn nằm trong ảnh); mô phỏng ra đúng nhãn và GT; vòng xuất→nhập, thiếu ảnh, lớp lạ, không hộp; yêu cầu sai bị từ chối trước khi chạy; tải lên; khoá chọn lại; nhãn thành `stale` khi danh sách đổi. Tổng 107 test qua.
- **Hạn chế:** chưa có chế độ nhập riêng nhãn cho tập T/V khi không dùng mô phỏng (M6 sẽ cần: dự án thật phải đưa file nhãn của tập thử); danh sách chọn và đối chứng gộp trong một gói (người gán gán cả hai); chưa có công cụ gán nhãn, chỉ trao đổi tệp COCO.

### M6 (2026-12-11): huấn luyện RF-DETR-M theo từng đoạn (bắt đầu, dừng, tiếp tục) và đánh giá

- **Kết luận về GPU 4 GB:** RF-DETR-M **vừa**. Cấu hình dùng: ảnh vào 576 px, batch 2 nhân tích lũy 4 (batch hiệu dụng 8), AMP, learning rate 1e-4 không đổi. Đỉnh bộ nhớ đo được **2,34 GB** (2,44 GB sau khi tiếp tục). Một epoch trên 101 ảnh mất khoảng 1,5 đến 1,8 phút; mỗi lần khởi động mất thêm khoảng 2 đến 3 phút (nạp model, tiến trình đọc dữ liệu kiểu spawn của Windows). Nếu hết bộ nhớ thì chạy lại một lần với batch giảm một nửa và tích lũy gấp đôi (batch hiệu dụng không đổi).
- **Logic huấn luyện (`scripts/56_train_workspace.py`):** hai "nhánh" theo thứ tự: danh sách đã chọn rồi danh sách ngẫu nhiên đối chứng của dự án. Tập huấn luyện = ảnh của danh sách có nhãn (trừ ảnh đã bị loại ở trang Review); tập validation = tách V cùng nhãn từ `gt/`; **tách T không bao giờ được đọc khi huấn luyện** (có test tĩnh). Số epoch người dùng nhập là **tổng** mỗi model cần đạt, không phải số epoch thêm: model đã có đủ hoặc hơn thì để nguyên; model có ít hơn thì **tiếp tục từ checkpoint** (Lightning khôi phục cả optimizer và bộ đếm epoch). Vì vậy: "1" rồi "3" train thêm 2 epoch; nhập lại "3" không làm gì; nhập số nhỏ hơn không xóa gì.
- **Bắt đầu, dừng, tiếp tục:** nút Train (chưa có gì), Resume (đã có vài epoch mà chưa tới số yêu cầu), Train more (đã xong, muốn thêm), Stop (hủy job: cây tiến trình bị kết thúc, GPU được giải phóng). Checkpoint ghi sau **mỗi epoch**; Stop chỉ mất epoch đang dở. Trong lúc chạy, `record_epochs` ghi số epoch đã xong vào `models/<nhánh>/state.json` mỗi 3 giây, nên dừng giữa chừng không mất thông tin. File checkpoint ghi dở (không phải zip hợp lệ) bị bỏ qua khi tiếp tục. Chỉ giữ checkpoint mới nhất của mỗi nhánh (mỗi cái khoảng 0,5 GB).
- **Tiến độ:** thanh tiến độ đếm epoch của cả hai model (`@@progress`), runner chỉ tin dòng `@@progress` cho bước này (`HARDPICK_STRICT_PROGRESS`), vì thanh của trình huấn luyện cũng in dạng "Epoch 3/3" và làm sai số đếm. Đã thử trên GPU: dừng giữa epoch, bộ nhớ GPU về 124 MiB, không còn tiến trình mồ côi.
- **Đánh giá (`scripts/57_eval_workspace.py`):** chạy cho mỗi nhánh đã huấn luyện trên **toàn bộ ảnh T** (cùng khung letterbox 1280×720), chấm COCO mAP, AP50, AP75 và AP từng lớp, ghi `evaluation/results.json` kèm số epoch của từng model. Trọng số dùng là bản EMA tốt nhất theo V. Kết quả có cờ `same_epochs`: nếu hai model khác số epoch, trang nói rõ "không công bằng". Evaluate cũ đi khi model được train thêm (vân tay gồm số epoch và giờ cập nhật). **Evaluate cần cả hai model đã có checkpoint và nhãn đủ cho T**; thiếu thì báo lý do và không chạy.
- **Một epoch rồi đánh giá:** hợp lệ: dùng để kiểm tra luồng và để xem model có bắt đầu học không; trang kết quả luôn kèm cảnh báo "một lần huấn luyện mỗi danh sách không đủ để kết luận".  Nếu dừng giữa chừng, đặt số epoch bằng số hai model đã đạt rồi bấm Train: bước coi như xong ngay (không train gì) và Evaluate mở ra.
- **Nhãn cho tập validation và test:** ở chế độ mô phỏng đã có từ M5. Cho dự án thật: trang Labeling có thẻ mới "Labels for checking the models": tải gói ảnh V và T (COCO, CSV, id), nhập file nhãn của chúng (`POST /testlabels`, chế độ `testset` của `labels.py`); file thiếu bất kỳ ảnh V/T nào bị từ chối và nêu ví dụ, không lưu gì. Đã có model thì không đổi nhãn test được: nút "Remove trained models…" (có bước xác nhận) xóa `models/` và `evaluation/` (nhãn giữ nguyên) và mở lại việc nhập nhãn hoặc chọn lại ảnh.
- **Giao diện:** nút Train, Evaluate, ô "Epochs per model (total)" và số epoch mỗi model ở tab chi tiết bên phải node; trang Train & evaluate (cho dự án thư mục) hiện bảng model, kết quả trên T, AP từng lớp, các cảnh báo (khác epoch, số cũ, ít ảnh test).
- **Đo thật trên COCO street (101 ảnh mỗi nhánh, 83 ảnh test, 819 hộp):**

| Số epoch mỗi model | OBJ-CMT (đã chọn) mAP / AP50 | Ngẫu nhiên mAP / AP50 | Hiệu |
|---|---|---|---|
| 1 | 6,6 / 8,9 | 4,3 / 6,6 | +2,2 mAP |
| 3 | 15,7 / 22,9 | 16,4 / 23,3 | −0,7 mAP |

  Dấu của chênh lệch **đảo** giữa 1 và 3 epoch: đây là nhiễu (một lần huấn luyện, 83 ảnh test, model vừa bắt đầu học), **không phải bằng chứng** cho hay chống OBJ-CMT. Đây là bài kiểm tra luồng chạy, không phải kết luận về phương pháp; việc đó thuộc về kết quả BDD100K đã đăng ký trước.
- **Hạn chế đã biết:** mới có một lần huấn luyện mỗi danh sách (không có nhiều seed, không có khoảng tin cậy bootstrap trong webapp); độ phân giải và batch cố định; chưa có bước chấm riêng "vùng khó" hay theo lát cắt như trang BDD; chạy hết một epoch rồi mới ghi, nên Stop luôn mất phần đang dở; "Run all" không bao gồm Train và Evaluate (tốn nhiều phút và cần người dùng chọn số epoch).
- **Test:** `test_m6_train.py` (10 test, dùng trình train và đánh giá giả lập ghi đúng các file thật): đếm epoch từ checkpoint và bỏ file hỏng, ghi epoch khi dừng giữa chừng, script không đọc T khi huấn luyện, kiểm tra yêu cầu (số epoch 1 đến 100, V có nhãn), 1 epoch rồi train thêm rồi nhập số nhỏ hơn, dừng giữa chừng rồi tiếp tục, Evaluate (cần đủ điều kiện, công bằng, cũ đi khi train thêm), thiếu nhãn T, nhập nhãn test và các lỗi, xóa model. Phần chạy thật trên GPU (huấn luyện, dừng, tiếp tục, đánh giá) được kiểm tra bằng tay như ghi ở trên.

### Làm liền mạch với trang BDD (2026-12-11)

- **Vấn đề:** sau khi chạy xong cả luồng, trang Overview của dự án thư mục vẫn là trang "Step 1: import the folder" (chỉ có phần nhập), còn dự án BDD có "Selection center". Thanh bên cũng khác: thiếu Object concepts và Findings & limits, và ô "Round 1" thay cho "10,000 images per list". Nguyên nhân: Overview chỉ có hai nhánh (có dữ liệu BDD hoặc mô phỏng thì hiện kết quả, còn lại thì hiện trang nhập), và hai trang kia bị ẩn cho dự án thư mục vì chưa có phiên bản không cần nhãn BDD.
- **Quy tắc mới:** dự án thư mục hiện **cùng trang Selection center** ngay khi pool đã được chấm điểm (giai đoạn `ready` hoặc `active`); trước đó mới hiện trang nhập và bước tiếp theo. `GET /api/project` trả dữ liệu thật của dự án: số ảnh pool/test, thời gian GPU (cả thời gian train), số model đã train và số list đã khóa, biểu đồ độ khó (nêu rõ "N ảnh khó nhất" = một phần năm pool), bảng các phương pháp (chỉ hai list đã train có mAP test, các list còn lại ghi "not trained"), sơ đồ workflow với số liệu thật của dự án, và mục "Needs attention" tính từ dữ liệu (lớp ngoài COCO, test set nhỏ, kết quả một lần chạy).
- **Thanh bên giống nhau:** Object concepts và Findings & limits hiện cho dự án thư mục; ô cạnh "Selection" ghi "N images per list". Chỉ còn "Run pipeline" là riêng của dự án thư mục (dự án BDD không chạy lại được).
- **Object concepts:** chạy cùng hàm gom nhóm mà bước chọn đã dùng (`scripts/58_concepts_workspace.py`, venv `torchvision` vì cần torch; kết quả lưu ở `selections/concepts.json`, xóa khi chọn lại). Ảnh cắt nhỏ được phóng tối đa 4 lần để nhìn thấy được; tọa độ đổi từ khung 1280×720 về ảnh gốc.
- **Findings & limits:** trang sinh từ file của dự án (khoảng độ khó, nội dung các list, kết quả đo nếu có, giới hạn: một lần chạy, test set nhỏ, lớp ngoài COCO, huấn luyện ngắn). Không dùng kết luận của thí nghiệm BDD100K.
- **Test:** `test_overview_project.py` (5 test): trước khi train, sau khi đánh giá, Findings, Object concepts từ bảng đã lưu, xóa bảng khi chọn lại.

### Kiểm tra trọn luồng từ bước tạo dự án (2026-12-11)

Tạo dự án mới "E2E street 200" qua giao diện trên 200 ảnh COCO đường phố (`<datasets>/coco2017\street_e2e`), rồi chạy đủ 10 bước trên GPU thật: import → 3 detector → chấm điểm → embedding → chọn ảnh (34 ảnh/list) → gán nhãn mô phỏng → train 1 epoch → evaluate. Sau mỗi giai đoạn, mở lại mọi tab ở thanh bên và so với trang BDD.

Lỗi tìm thấy và đã sửa:

- **Wizard tạo dự án:** dự án thư mục bị đề nghị "5,000 images per round" cho 200 ảnh. Nay chọn "Images to label" theo tỉ lệ pool (10/20/30/50%, mặc định 20%); "Round 1" và "night floor" (chỉ có nghĩa với BDD) bị ẩn. Backend nhận số ảnh bất kỳ ≥ 5 cho dự án thư mục.
- **Nhãn trạng thái thanh trên:** trước kẹt ở "Scoring · 0%". Nay hiện bước đang chạy kèm phần trăm, hoặc "Imported · not scored yet".
- **Đã chấm điểm nhưng chưa chọn ảnh:** Overview, Findings, Object concepts báo lỗi vì chưa có list. Nay hiện bình thường; Overview ghi "No images have been selected yet" thay vì "0 ways … 10,000".
- **Mô tả phương pháp:** trang Selection dùng số của BDD ("490 kinds", "100 scene types"). Nay dùng số của chính dự án (ví dụ 41 concept, 5 cụm cảnh), lấy từ manifest.
- **Review:** ô chọn list hiện `rnd-s0_34` khi đang xem `obj-cmt_34`. Đã sửa.
- **Model committee:** "BDD100K class" → "Your class"; nút Next dẫn tới Run pipeline khi chưa có list.
- **Khóa sau khi train:** server đã từ chối nhập lại nhãn hoặc chọn lại list, nhưng giao diện vẫn bật nút, và câu lỗi bảo "tạo dự án mới" (mâu thuẫn với nút "Remove trained models"). Nay bước Select/Import labels có `can_run=false` kèm lý do, trang Labeling tắt nút và hiện lý do; mọi câu báo đều chỉ tới "Remove trained models". File vừa tải lên (chưa import) không khóa list.
- **Cache trình duyệt:** `index.html` không có `Cache-Control`, nên sau khi build lại trình duyệt có thể giữ giao diện cũ (có thể là lý do thanh bên trên Brave khác với bản mới). Nay trả `Cache-Control: no-cache` cho trang.
- **Thanh bên:** dính theo màn hình, có thanh cuộn riêng, luôn cao đủ cửa sổ.
- **Findings:** "after 1 and 1 epochs" → "after 1 epoch each".

Kết quả đo (chỉ để kiểm tra luồng): sau 1 epoch, trên 22 ảnh test, list obj-cmt đạt 0,92 mAP, random 0,85 (+0,07). Đây là nhiễu, không phải bằng chứng cho phương pháp.

Test mới: `test_overview_project.py` (trang chạy được trước khi có list, số ảnh cần gán nhãn của dự án thư mục, header no-cache), `test_m5_labels.py` (lý do khóa list, file tải lên không khóa list), `test_m6_train.py` (lý do khóa nhãn khi đã có model). Test so ảnh chụp API của BDD khai báo thêm trường `hist/k` là thay đổi có chủ ý.

### Overview không còn sơ đồ workflow; bỏ tab Findings & limits (2026-12-11)

Theo yêu cầu: bỏ tab **Findings & limits** (cả trên thanh bên lẫn route `/findings`) và bỏ sơ đồ **Workflow** khỏi Overview. Overview được làm lại để chỉ còn thông tin có logic ở mọi giai đoạn.

**Dự án thư mục:** Overview hiện ngay sau khi import xong (trước đây phải chờ chấm điểm xong mới có, trước đó là trang import). Từ trên xuống:

1. **Next step:** đúng một việc cần làm tiếp, kèm nút. Tính từ trạng thái thật của pipeline theo thứ tự: đang chạy → bị lỗi → chấm điểm → chọn ảnh → gán nhãn → nhãn test/validation → train → evaluate → xong (`_project_next` trong `app.py`).
2. **Số liệu chính:** ảnh trong thư mục (pool/validation/test), kích thước list, số model đã train và số epoch, thời gian GPU. Ô chưa có dữ liệu ghi "not yet"/"none yet" kèm lý do, không hiện số 0 gây hiểu lầm.
3. **Kết quả trên ảnh test:** list chọn so với random (mAP, AP50, epoch, chênh lệch) kèm câu cảnh báo "một lần chạy". Khi chưa có thì nói rõ còn thiếu bước nào.
4. **Biểu đồ độ khó:** khi chưa chấm điểm thì ghi khi nào sẽ có.
5. **Bảng phương pháp:** chỉ hiện khi đã có list.
6. **Pipeline progress** và **Needs attention.** Cảnh báo "committee không thấy lớp …" giờ chỉ nêu các lớp mà dự án chọn; câu "chưa train model" chỉ hiện khi đã có list.

Nhãn trạng thái trên thanh trên cùng của dự án thư mục được đặt theo bước xa nhất đã xong ("Imported · not scored yet", "Scored · no lists yet", "Lists ready · not labeled", "Labeled · not trained", "Trained · not evaluated", "Evaluated"), thay cho tên giai đoạn của BDD ("Committee ready").

**BDD demo:** giữ số liệu chính, biểu đồ độ khó, bảng phương pháp và Needs attention; chỉ bỏ sơ đồ workflow.

Code bỏ đi: `components/Flow.tsx`, `pages/Findings.tsx`, các trường `flow`/`steps` của overview dự án thư mục. Endpoint `/api/findings` vẫn còn ở backend (test ảnh chụp API của BDD dùng nó) nhưng giao diện không gọi nữa.

Test: `test_overview_project.py` kiểm tra next step ở từng giai đoạn, kết quả sau evaluate, trang chạy được ngay sau import (không có số bịa), và cảnh báo lớp chỉ nêu lớp của dự án.

### Rà soát trường hợp biên của giao diện (2026-12-11)

**Cách chọn phương pháp (trả lời câu hỏi "người dùng chọn phương pháp ở đâu"):** Run pipeline không có chỗ chọn phương pháp, và đó là thiết kế có chủ ý. Bước *Select images* dựng cùng lúc list của cả 8 phương pháp (random, most objects, committee disagreement, one model's uncertainty, diversity only, hard-then-diverse, scene coverage-then-hard, object-concept coverage), cộng thêm 2 lần bốc random. Việc này chỉ mất vài giây và không cần nhãn. Người dùng chọn list để gán nhãn ở trang **Labeling** (mặc định chọn sẵn object-concept coverage); list đó được gán nhãn, train và so với một list random cùng kích thước. Trang Selection dùng để xem và so sánh các phương pháp. 5 trong 13 phương pháp của BDD không được dựng cho dự án thư mục: disagreement per object, hierarchical scene coverage, SigLIP 2 (cần thêm model), random same box count, e-means (đã dừng trong thí nghiệm). Nay mô tả của bước Select, trang Selection và trang Labeling đều nói rõ điều này.

**Labeling budget trên trang Selection:** dự án thư mục chỉ có đúng một kích thước list tại một thời điểm, vì chọn lại sẽ thay toàn bộ list. Nút "34 images" một lựa chọn trước đây là lựa chọn giả. Nay card hiện số ảnh như một thông tin (kèm % của pool) và nói rõ: nếu còn đổi được thì đổi ở Run pipeline, trong khoảng bao nhiêu ảnh; nếu đã khóa thì hiện lý do. `/api/methods` trả thêm `change {can, why, min, max}`.

Lỗi tìm thấy và đã sửa:

- **Tab không mở khóa khi pipeline chạy xong:** danh sách dự án ở frontend chỉ được tải một lần, nên khi bước chấm điểm hoặc chọn ảnh xong, thanh bên vẫn khóa cho tới khi tải lại trang. Nay khóa của dự án thư mục tính trực tiếp từ trạng thái pipeline (`NEEDS` trong `Layout.tsx`): Image pool cần Import, Model committee cần Score, Selection/Object concepts/Review/Labeling cần Select, Train & evaluate cần Import labels. Mỗi khi trạng thái pipeline đổi, danh sách dự án được tải lại, nên thanh bên, ô kích thước list và nhãn trạng thái tự cập nhật. Tooltip của tab khóa ghi bước còn thiếu. Đã kiểm tra trên GPU thật: đứng yên ở trang Model committee trong lúc chạy, trang và tab tự mở khi chấm điểm xong; khi chọn ảnh xong, 4 tab tự mở.
- **Trang đang khóa mở bằng URL quay "đang tải" mãi:** khi server trả 409, `useApi` ghi lỗi nhưng mọi trang chỉ kiểm tra `if (!data)`. Nay lỗi được ném ra cho một error boundary (`PageBoundary`) và hiện câu báo của server. Ngoài ra, trang của bước chưa xong hiện placeholder thống nhất (`NotYet` trong `components/Empty.tsx`) với ba biến thể: chưa chạy (nêu bước cần chạy và nút sang Run pipeline), đang chạy (nêu bước đang chạy; trang tự mở khi xong), bị lỗi (nêu lý do). Boundary thử lại khi pipeline đổi trạng thái mà không mount lại trang.
- **Trang không tồn tại** (ví dụ link cũ `/findings`) trước đây báo "not built in the prototype yet". Nay báo "There is no page at this address"; Settings, Labeling integrations và Run log ghi rõ là chưa xây và sẽ chứa gì.
- **Thời gian GPU dưới 1 phút** ở Model committee hiện "0 min"; nay hiện "< 1 min".
- **Hook gọi sau return sớm trong `Layout`** (`usePipeline` đứng sau `<Navigate>`) đã được chuyển lên trước để không vi phạm thứ tự hook của React.

Đã kiểm tra lại BDD và dự án mô phỏng (Urban): mọi trang vẫn mở bình thường, cách khóa theo giai đoạn của hai dự án này không đổi.

Test mới: `test_m5_labels.py::test_selection_page_says_whether_the_list_size_can_still_change`.

### Ủy ban 3 model là một khối trong Run pipeline (2026-12-11)

**Vấn đề:** trước đây Run pipeline có ba bước riêng (Faster R-CNN predicts, YOLOX-m predicts, D-FINE-M predicts), mỗi bước có nút chạy lại riêng. API còn nhận tham số `limit` cho từng model.

**Vì sao chạy lại từng model (hoặc từng cặp) là sai về logic:**

- Điểm bất đồng không phải tính chất của từng model mà là quan hệ giữa ba model. `research/scripts/20_score.py` trước hết hiệu chỉnh thang điểm tin cậy của ba model với nhau (count matching, fit chung trên phân phối điểm của cả ba, trên cùng một tập ảnh), rồi mới đo ba model bất đồng bao nhiêu trên từng ảnh. Đổi một model thì phép hiệu chỉnh của cả ba đổi theo, và điểm của mọi ảnh đều đổi. Đơn vị có nghĩa là kết quả của cả ủy ban, không phải của một model.
- Ba model là model pretrained, chạy ở chế độ suy luận, nên cho kết quả xác định. Chạy lại một model với cùng thiết lập chỉ ra đúng kết quả cũ, không thêm thông tin gì.
- Nếu thiết lập khác (ví dụ `limit` chỉ chạy một phần ảnh, phiên bản code hay trọng số khác), ủy ban thành một hỗn hợp của nhiều lần chạy, không truy được về một lần chạy nào. Với `limit`, những ảnh model đó không chạy sẽ có 0 box, nên hai model còn lại "thấy vật thể" còn model này "không thấy gì". Kết quả là điểm bất đồng cao giả tạo trên chính những ảnh đó.
- Chạy lại theo cặp gặp đúng vấn đề này.
- Nhu cầu chính đáng duy nhất là một model bị lỗi (hết bộ nhớ GPU, crash). Trường hợp này được xử lý bằng **Resume** của cùng một lần chạy: cùng ảnh, cùng thiết lập, nên không bị trộn.

**Thiết kế mới:**

- **Một bước duy nhất `committee` ("Committee predicts")**, cần Import folder. `scripts/50_committee_workspace.py` chạy lần lượt ba model, mỗi model trong môi trường riêng và mỗi lần chỉ một model trên GPU.
- **Staging:** mỗi model ghi vào `cache/_next/<model>/` kèm `stamp.json` (khóa của lần chạy = hash của pool + file config của từng model). Chỉ khi cả ba xong thì ba cache mới cùng được đưa vào `cache/<model>/`, và `cache/committee.json` được ghi (run, khóa, số ảnh, số liệu từng model).
  - Thứ tự ghi là: xóa `committee.json`, thay ba file, rồi ghi `committee.json` mới. Nhờ vậy, nếu bị ngắt giữa chừng, ủy ban sẽ hiện là chưa xong chứ không bị trộn.
- **Lỗi hoặc dừng giữa chừng:** ủy ban đang dùng (lần chạy trọn vẹn trước đó) giữ nguyên. Score, Embeddings và các bước sau vẫn hợp lệ, vì Stage có cờ `atomic` và trạng thái sau đó vẫn là "done".
- **Resume** (mặc định khi chạy lại sau lỗi) giữ những model mà chính lần chạy đó đã xong, nếu khóa khớp, và chỉ chạy phần còn lại. **Start over** (`fresh`) chạy lại cả ba. Khi runner tự chạy lại vì hết bộ nhớ (cùng job, batch nhỏ hơn), những model đã xong cũng được giữ.
- **Không còn cách chạy một model riêng:** `/stages/predict_<model>/run` trả 404, và tham số `limit` theo từng model đã bị bỏ.
- **Khóa:** sau khi đã nhập nhãn (`labels/labels.parquet`) hoặc đã có model train, Committee, Score và Embeddings không chạy lại được, vì các list đã gán nhãn được chọn từ chính các điểm này.
- **Chuyển đổi workspace cũ:** workspace có ba job `predict_<model>` đã xong trên đúng pool hiện tại (không dùng `limit`) được ghi nhận thành một lần chạy ủy ban. Bước này tạo một job `committee` "done" và một `committee.json` có `migrated: true`. Score vẫn "done", không bị "Out of date". Nếu có model chỉ chạy một phần thì không ghi nhận, và ủy ban phải chạy lại.
- **Giao diện:** Run pipeline có một node "Committee predicts" liệt kê ba model kèm trạng thái của từng model (Done / Running / Waiting / Kept / Not run). Khi có model được giữ lại, nút chính là "Resume" và menu có thêm "Start over (all three models)". Phần chi tiết giải thích vì sao ba model là một khối. Lịch sử job vẫn hiện các job cũ với nhãn "(old, single model)".

**Test:** `test_m3_committee.py` đã viết lại.

- Mới: chỉ có một bước, và chạy một model riêng thì trả 404.
- Mới: một lần chạy lỗi không làm thay đổi ủy ban đang dùng; Resume giữ model đã xong; ba cache được thay cùng lúc.
- Mới: Start over chạy lại cả ba.
- Mới: chuyển đổi workspace cũ, kể cả trường hợp có model chạy một phần thì không được ghi nhận.
- Mới: khóa sau khi đã nhập nhãn.
- Test GPU thật giờ chạy cả ủy ban (ba model) trên 8 ảnh.

### P0 của kiến trúc desktop: tầng nền tảng (2026-12-11)

Thiết kế đầy đủ ở `docs/DESKTOP_ARCHITECTURE.md`. Đợt này làm P0, ngay trong repo, chưa đóng gói gì.

**1. Một chỗ duy nhất chọn thiết bị: `src/hardsel/device.py`.**
- `pick()` đọc biến `HARDPICK_DEVICE` (`auto`, `cuda`, `cuda:N`, `mps`, `cpu`).
- Ở chế độ `auto`, module chạy thử một kernel nhỏ trên GPU trước khi chọn. GPU không chạy được (driver cũ, kiến trúc không hỗ trợ) thì lùi về CPU kèm cảnh báo.
- Có các hàm `autocast`, `no_autocast`, `grad_scaler`, `peak_vram_gb`, `synchronize`, `empty_cache`, `describe`. AMP chỉ bật trên CUDA.
- Mọi chỗ ghi cứng `"cuda"` trong adapter (Faster R-CNN, YOLOX, D-FINE, RF-DETR), `torch_utils`, `select.py` và các script 54, 56, 57 đã chuyển sang module này.
- RF-DETR nhận `device=` khi train. Script train và eval ghi thiết bị đã dùng vào kết quả.

**2. Thông tin máy, nằm trong Settings (tab Computer).** Ban đầu là trang riêng "This computer"; theo yêu cầu đã gộp vào Settings (xem mục 7). Địa chỉ cũ `/machine` chuyển thẳng sang `/settings?tab=computer`.
- Dò nhẹ (`webapp/backend/machine.py`) không cần torch: GPU NVIDIA qua `nvidia-smi`, CPU, RAM (qua ctypes, không cần psutil), dung lượng ổ, hệ điều hành. Chạy khi server khởi động.
- Dò sâu (`scripts/59_probe_device.py`) chạy trong runtime ML: phiên bản PyTorch và CUDA, GPU có dùng được thật không, tốc độ nhân ma trận.
  - Đo trên RTX 3050 Laptop 4 GB: 3,9 TFLOPS fp32, 11,7 TFLOPS fp16.
- Bảng quyết định nằm trong `decide()`, ngưỡng nằm trong `webapp/backend/compat.json` chứ không ghi trong code. Kết quả: chạy trên thiết bị nào, có cho train không, và lý do bằng lời.
- Người dùng chọn Automatic, NVIDIA GPU hoặc Processor ở tab Computer, và có thể bật train trên CPU.
- Lưu ở `%LOCALAPPDATA%\HardPick\machine\` (`hardware.json`, `settings.json`), không bao giờ ghi vào dự án.
- Mọi job nhận `HARDPICK_DEVICE` và `PYTHONUTF8=1`.
- Bước Train bị khóa, kèm lý do, khi máy không train được. Ví dụ chọn CPU mà chưa bật train trên CPU thì nút Train tắt và nói vì sao.

**3. Danh mục trọng số có SHA-256 (`configs/models/catalog.json`, `src/hardsel/model_store.py`).**
- Gồm 5 file: Faster R-CNN, YOLOX-m, D-FINE-M, DINOv2 ViT-S/14, RF-DETR-M. Mỗi file có URL chính thức, SHA-256, kích thước và license.
- File chỉ được dùng khi hash khớp. Hash đã kiểm được nhớ theo kích thước và mtime, nên file 400 MB chỉ băm một lần.
- File đã có trên máy ở chỗ cũ (`outputs/checkpoints`, cache của torch hub, cache của roboflow) được dùng tại chỗ, không tải lại.
- Thiếu file thì tải về `.part`, kiểm hash rồi mới đưa vào dùng. `HARDPICK_OFFLINE=1` cấm tải.
- DINOv2 không còn gọi `torch.hub.load("facebookresearch/dinov2")` lúc chạy.
  - Mã model được chép từ bản cache sẵn có vào `third_party/dinov2` (Apache-2.0, kèm các file license).
  - Trọng số lấy từ danh mục.
  - Đã kiểm: đầu ra giống hệt bản cũ (chênh lệch tối đa 0,0). Trọng số Faster R-CNN nạp qua danh mục cũng giống hệt từng tensor so với cách cũ.
- Tab Model weights của Settings có bảng trọng số: kích thước, license, trạng thái "Verified". D-FINE gắn nhãn "terms to check" vì trọng số Objects365.

**4. Giao thức sự kiện của worker (`src/hardsel/protocol.py`).**
- Mỗi sự kiện là một dòng `@@hp {"v": 1, "type": ...}`, gồm các loại `progress`, `metrics`, `artifact`, `warning`, `error`.
- Lỗi có mã máy đọc được: `oom`, `driver`, `weights`, `disk_full`, `bad_input`, `missing_input`, `cancelled`, `internal`.
- Các script 50–57, `ingest.py` và `labels.py` đã chuyển sang giao thức này.
- Job runner đọc được cả dòng cũ (`@@progress`, `@@metrics`), nên log cũ vẫn hiện đúng. Job lỗi giờ có `error_code`, và API trả về trường này.

**5. Phiên bản bố cục, manifest từng bước, nâng cấp dữ liệu.**
- Sau mỗi bước xong, server ghi `manifests/<bước>.json` và nối thêm vào `manifests/history.jsonl`. Manifest ghi:
  - run id và fingerprint đầu vào;
  - run id của các bước phía trước (lineage);
  - phiên bản code (git, có đánh dấu khi có thay đổi chưa commit);
  - runtime, thiết bị và tham số;
  - từng file đầu ra kèm kích thước và SHA-256, kể cả checkpoint khi train.
- `webapp/backend/migrations.py`: `schema_version` trong `project.json` của workspace (thiếu trường này nghĩa là v0).
  - Bước v0 → v1 sao lưu vào `.backup/`, ghi manifest cho các bước đã chạy từ trước (đánh dấu `backfilled: true`), rồi ghi `migrations.log`.
  - Workspace có phiên bản mới hơn app thì chỉ đọc: pipeline từ chối chạy.
- Đã chạy trên dữ liệu thật: `e2e-street-200` và `coco-street-test` có đủ 8 manifest, `coco-val-full` có manifest ingest. Mọi bước vẫn "Done".

**6. Thư viện dự án thay cho `registry.json`.**
- `workspaces/library.json` chỉ là danh bạ: id, thư mục, tên, favourite, archived, cùng dự án đang mở.
- Thông tin của dự án thư mục nằm trong thư mục của nó, ở file `hardpick-project.json` (có `schema_version`). Các trường riêng của BDD (`first_round`, `night_floor`) không bao giờ ghi vào file này.
- `registry.json` cũ được tách tự động khi khởi động, và giữ lại dưới tên `registry.v0-backup-<ngày>.json`. Tôi cũng chép thêm một bản vào scratchpad trước khi chuyển.
- Thư mục dự án bị mất (ổ rút ra, bị xóa) thì mục của nó vẫn giữ trong thư viện, kèm báo lỗi, chứ không bị xóa âm thầm.
- `POST /api/projects/open-folder {path}` mở một thư mục dự án chép từ máy khác. Đã test với đường dẫn có dấu tiếng Việt.
- `HARDPICK_DEMO=0` bỏ các dự án demo (BDD, mock), để bản phát hành không cần dữ liệu BDD.
- Overview của dự án thư mục trước khi import xong không còn hiện "Round 1" và "Night floor" của BDD.

**7. Trang Settings (thay trang "chưa xây" cũ).** Bố cục theo ảnh mẫu: tiêu đề lớn, hàng tab, rồi từng khối xếp theo hàng: tên và mô tả của khối ở trên, các trường trong một thẻ ngay bên dưới.
- **Project:** tên và mô tả (sửa và lưu được, ghi vào `hardpick-project.json`), nguồn ảnh, thư mục dự án, các lớp, tỉ lệ chia test/val và seed (chỉ đọc vì đã khóa sau import), favourite/archived.
- **Computer:** thiết bị chạy job, quyền train trên CPU, GPU, CPU, RAM, ổ đĩa, kiểm tra bằng PyTorch.
- **Model weights:** trọng số theo nhóm Committee, Embeddings, Training.
- **About:** phiên bản app và code, phiên bản bố cục dữ liệu, nơi lưu thư viện, thư mục dự án và dữ liệu của máy, trạng thái demo.
- Tab được giữ trong URL (`?tab=computer`), nên tải lại trang không mất tab đang xem.

**Kiểm tra trên GPU thật (dự án tạm 200 ảnh, đã xóa sau khi thử):** Import, Committee, Score, Embed và Select đều chạy xong, mỗi bước có manifest với lineage đúng, log dùng sự kiện `@@hp`. Sửa thêm hai lỗi tìm được:
- Manifest của Committee không ghi thiết bị thật đã dùng. Giờ mỗi model báo thiết bị, và Committee ghi `used: cuda:0` cùng đỉnh VRAM (2,92 GB trên RTX 3050).
- Trên Windows, thư mục tạm `cache/_next` đôi khi không xóa được ngay vì file vừa ghi còn bị khóa trong chốc lát. Giờ script thử xóa lại vài lần.

**Chưa làm trong P0, để sang P1:**
- Chưa dời file sang cấu trúc `stages/<bước>/` như trong thiết kế. Manifest đã có, nhưng file vẫn ở chỗ cũ (`cache/`, `scores/`, ...).
- Chưa tách mã BDD/mock (`real.py`, `mock.py`) ra khỏi backend; mới có công tắc `HARDPICK_DEMO`.
- Chưa có nút "Open project folder…" trên giao diện; mới có API.
- Chưa gom 6 venv.

Test mới: `webapp/tests/test_p0_platform.py` (25 test). Các test registry trong `test_m0_workspace.py` đã chuyển sang `library.json`.

### P1 của kiến trúc desktop: runtime và worker (2026-12-11)

Thiết kế ở `docs/DESKTOP_ARCHITECTURE.md`, mục 2.2 đến 2.4. Đợt này làm phần cơ chế. Chưa tải gì từ mạng, vì tạo lockfile có hash và cài runtime thật đều phải tải (xem mục "Còn chờ").

**1. Kiểm tra: gom 6 venv về 2 là làm được.**
- Bốn venv ML (torchvision, yolox, dfine, rfdetr) đã dùng chung torch 2.14.1+cu126, torchvision 0.29.1 và numpy 2.5.4.
- So 196 gói trong các lockfile cũ, chỉ có hai gói phụ lệch phiên bản: `regex` và `typer`. Không có xung đột thật.
- YOLOX, D-FINE và DINOv2 không cài như package: mã nguồn nằm trong `third_party/` và được đưa vào đường dẫn. Vì vậy một runtime `ml` duy nhất chứa được cả bốn.
- Hai venv `webapp` và `core` gộp thành runtime `core`, không có torch.

**2. Cấu hình runtime: `configs/runtimes.json`.**
- Có 3 runtime: `core` (app và các bước chạy trên CPU), `ml-cu126` (GPU NVIDIA) và `ml-cpu`.
- Mỗi runtime ghi file đầu vào (`envs/runtime/core.in`, `envs/runtime/ml.in`), lockfile, index chính thức (PyPI, download.pytorch.org), dung lượng ước tính và cách tự kiểm.
- Bảng `roles` ánh xạ tên mà pipeline dùng (torchvision, yolox, dfine, rfdetr, core) sang loại runtime.

**3. Tạo lockfile: `scripts/lock_runtimes.py --id <runtime>`.**
- Gọi `uv pip compile --generate-hashes`, ghi ra `envs/lock/runtime-<id>.txt`. Mỗi gói ghim một phiên bản, kèm SHA-256 của từng file được phép cài.
- Cần mạng để đọc index. Chưa chạy.

**4. Trình cài runtime: `scripts/60_install_runtime.py`.** Chỉ dùng thư viện chuẩn, chạy trong Python của app và điều khiển `uv`.
- Ghi `runtime.json` với `verified: false` ngay từ đầu, nên app không bao giờ dùng runtime đang cài dở.
- Tạo môi trường bằng `uv venv`. Nếu môi trường đã có thì giữ lại.
- `uv pip sync --require-hashes` cài đúng lockfile, file nào sai hash là bị từ chối.
- Nối mã của app (`src/`, và `third_party/YOLOX` cho runtime ml) bằng file `.pth`, không cài.
- Tự kiểm: runtime ml chạy probe thiết bị (torch, CUDA, phép nhân ma trận nhỏ); runtime core import các gói chính.
- Chỉ khi tự kiểm xong mới ghi `verified: true`, kèm hash của lockfile, phiên bản Python và torch.
- Chạy lại sau khi bị ngắt (mất mạng, tắt app) là tiếp tục: môi trường cũ được giữ, và các gói đã tải nằm sẵn trong cache của uv.
- Lỗi có mã máy đọc được: thêm mã `network` vào giao thức; ngoài ra có `disk_full` và `bad_input` (lockfile không có hash).
- Runtime được cài vào `%LOCALAPPDATA%\HardPick\runtimes\<id>`, ngoài thư mục cài đặt, nên cập nhật app không xóa runtime.

**5. Chọn runtime cho từng bước: `webapp/backend/runtimes.py`.**
- Thứ tự ưu tiên:
  1. runtime nên dùng nếu đã verified (`ml-cu126` khi job chạy trên GPU NVIDIA, ngược lại `ml-cpu`);
  2. venv phát triển cũ cùng tên;
  3. runtime khác cùng loại đã verified.
- Vì vậy máy phát triển hiện tại vẫn chạy như cũ cho tới khi cài runtime mới.
- Runtime đã verified nhưng lockfile đổi từ sau đó được đánh dấu "outdated": vẫn dùng được, và giao diện đề nghị cập nhật.
- Manifest của từng bước giờ ghi thêm runtime đã dùng (`runtime.id`, ví dụ `dev venv rfdetr` hoặc `ml-cu126`).

**6. Một điểm vào cho mọi job: `python -m hardsel.worker <task>`.**
- Các task: committee, predict, score, embed, select, train, evaluate, concepts, probe, install-runtime (`--list` để xem).
- Mọi bước pipeline, trang Object concepts và bài kiểm tra PyTorch giờ gọi task theo tên, không gọi đường dẫn script. Sau này dời script vào package thì app không phải đổi.
- Job nhận `PYTHONPATH` trỏ tới `src/`, nên chạy được trong bất kỳ runtime nào.

**7. Giao diện.**
- Settings, tab Computer có thêm khối **Runtimes**.
  - Mỗi runtime hiện trạng thái: Not installed, Not finished, Ready hoặc Update available.
  - Nút Install / Continue install / Update, thanh tiến trình theo từng dòng của uv, nút Stop và lý do nếu lần cài trước lỗi.
  - Có dòng cho biết mỗi bước đang dùng runtime nào.
  - Khi chưa có lockfile, nút Install bị tắt kèm lý do.
- API mới: `GET /api/runtimes`, `POST /api/runtimes/<id>/install`, hủy job, và xem log của job cài. Job cài bị ngắt do server khởi động lại sẽ được đánh dấu interrupted.
- Nút **Open project folder** ở trang Projects và trong menu dự án (dùng lại hộp chọn thư mục, tiêu đề riêng). Nút này mở được thư mục dự án chép từ máy khác.
- Canvas Run pipeline xếp thành hai hàng bốn bước, theo bản vẽ:
  - Hàng trên đi từ Import đến Embeddings. Dây đi xuống từ đáy Embeddings, chạy sang trái trong khoảng trống, rồi xuống đỉnh Select images.
  - Hàng dưới đi tiếp tới Evaluate.
  - Chỉ vẽ dây giữa các bước kề nhau; quan hệ Score → Select đã được ngầm hiểu qua Embeddings.

**Test:** `webapp/tests/test_p1_runtime.py`, 8 test, dùng `tests/fakeuv.py` thay cho uv nên không tải gì. Các test kiểm:
- chỉ dùng runtime sau khi verified;
- bị ngắt thì không dùng, chạy lại thì tiếp tục mà không tạo lại môi trường;
- lockfile không có hash thì bị từ chối;
- lockfile đổi thì runtime thành outdated;
- API cài, xem trạng thái và log;
- worker liệt kê task và từ chối task lạ;
- không bước nào còn gọi script trực tiếp.

**Đã tải và cài (2026-12-12, bạn đã cho phép):**
- Ba lockfile có hash do `scripts/lock_runtimes.py --all` tạo:
  - `envs/lock/runtime-core.txt`: 38 gói;
  - `runtime-ml-cu126.txt` và `runtime-ml-cpu.txt`: mỗi file 108 gói, torch 2.14.1 bản cu126 và cpu, rfdetr 1.13.0. numpy lên 2.5.5; `regex` và `typer` mỗi gói còn một phiên bản.
- Cài qua chính app (Settings, Computer, Runtimes), vào `%LOCALAPPDATA%\HardPick\runtimes\`:
  - `core` mất 10 giây;
  - `ml-cu126` mất 2 phút, chiếm 4,8 GB. Tự kiểm báo torch 2.14.1+cu126, CUDA dùng được, chọn `cuda:0`.
- Từ đó mọi bước tự chuyển sang runtime mới: committee, embed, select, train và evaluate dùng `ml-cu126`, score dùng `core`.

**Chạy trọn luồng trên runtime mới** (dự án tạm 200 ảnh, đã xóa sau khi thử, log ở `outputs/logs/p1_e2e.log`):
- Cả 8 bước Done. Manifest ghi `runtime.id = ml-cu126`; committee chạy trên `cuda:0`, đỉnh VRAM 2,92 GB; train 1 epoch đỉnh 1,87 GB.
- Kết quả trên 22 ảnh test sau 1 epoch: list chọn (obj-cmt_34) đạt mAP 0,92, random đạt 0,78. Chênh lệch này là nhiễu (1 epoch, 22 ảnh), không nói gì về phương pháp.
- Sửa thêm: manifest của bước Train giờ ghi thiết bị đã dùng.

**Còn lại:** chuyển sang P1b trong lộ trình (`docs/DESKTOP_ARCHITECTURE.md` mục 7.2). Gồm: dời script vào package, bố cục `stages/`, tách demo, chạy server bằng runtime `core`, lockfile cho Mac và cho CUDA mới hơn. Các venv cũ vẫn giữ cho các script nghiên cứu; app không còn dùng chúng cho các bước ML.

## Chuẩn bị repo mã nguồn mở (2026-12-12)

Tạm dừng lộ trình đóng gói (P1b–P4 trong `docs/DESKTOP_ARCHITECTURE.md`). Mục tiêu đổi thành: một repo người khác clone về,
cài bằng một lệnh và chạy được như một app mã nguồn mở. Đã chốt: app ở gốc repo, nghiên cứu BDD gọn vào `research/`;
license Apache-2.0; README tiếng Anh, kèm bản tiếng Việt.

**Phần P1b đã làm trước khi dừng:**
- Các script tác vụ 50–60 và `ingest.py`, `labels.py` của backend được dời vào package `src/hardsel/tasks/`. Mỗi module có
  `main(argv)`, và worker gọi thẳng hàm này, không còn chạy file script.
- Ingest và Labels giờ cũng chạy qua worker, bằng runtime `core`.
- Server chạy bằng runtime `core` qua `webapp/backend/serve.py`:
  - `--port 0` tự chọn cổng trống;
  - in dòng `@@hp {"type": "ready", "port": ...}` khi đã sẵn sàng;
  - `--data` chỉ định thư mục thư viện dự án.
- Mọi job nhận `HARDSEL_ROOT` để tìm `configs/` và `third_party/`.

**Bố cục mới:**
- Thí nghiệm BDD100K nằm trong `research/`:
  - `docs/`: PLAN, preregistration, decisions, experiment_log, references;
  - `analysis/`, `scripts/` (00–43, các queue, cloud), `envs/` (venv nghiên cứu), `data/splits/`.
- Dữ liệu BDD và output của thí nghiệm nằm ở `research/data/raw`, `research/data/processed` và `research/outputs`. Các thư mục này
  vẫn trên máy này nhưng không vào git.
- Các file tài liệu nghiên cứu được giữ nguyên làm bản ghi, nên đường dẫn bên trong chúng vẫn theo bố cục cũ.
  `preregistration.md` không bị sửa.
- Code, cấu hình (`configs/paths.yaml`), các queue script và `Workspace.bdd` đã trỏ sang đường dẫn mới.
- Log chạy cũ trong `outputs/runs` không còn được git theo dõi; bản trên máy đã dời vào `research/outputs/runs`.
- Ở gốc repo có thêm:
  - `LICENSE` (Apache-2.0), `NOTICE`, `THIRD_PARTY_NOTICES.md`, `CONTRIBUTING.md`;
  - `README.md` (tiếng Anh), `README.vi.md`, `research/README.md`.
- Bỏ `run_webapp.bat` và `run_webapp.ps1`. `scripts/61_lock_runtime.py` đổi tên thành `scripts/lock_runtimes.py`.

**Cài và chạy:** `hardpick.cmd` (Windows) và `hardpick` (Linux, macOS) gọi `scripts/hardpick.py` bằng `uv run --python 3.12`.
- `setup`: cài runtime `core` từ lockfile và build giao diện. Thêm `--ml auto` thì cài cả runtime model.
- `start`: chạy server và mở trình duyệt.
- `doctor`: cho biết những gì đã cài.
- `test`: chạy cả bộ test của app và test của phương pháp.

**Thay đổi hành vi:**
- Dự án demo BDD và các dự án mock chỉ hiện khi máy có output của thí nghiệm, hoặc khi đặt `HARDPICK_DEMO=1`. Bản clone mới
  mở vào trang Projects trống.
- Một bước cần model mà chưa có runtime model thì bị từ chối kèm lý do rõ ràng ("cài runtime model trong Settings"). Trước đây
  bước đó lỗi `No module named torch`.
- Test dùng runtime đã cài trên máy. Test cần runtime model hoặc dữ liệu BDD tự bỏ qua khi máy không có.

**Rà soát trước khi công khai:**
- Không có file lớn, file nhị phân hay ảnh, nhãn BDD trong phần sẽ đưa lên. Tổng cộng 866 file, 21 MB.
- Không có token, khóa hay mật khẩu.
- Đường dẫn cá nhân đã bỏ khỏi lockfile nghiên cứu (`-e .`) và khỏi docs.

**Sự cố:** khi dời thư mục, script đổi đường dẫn đã sửa cả `config.yaml` của các run cũ. Lệnh khôi phục từ git sau đó ghi đè
54 file này thành file rỗng, vì chúng chưa từng có trong git. Danh sách nằm ở `research/outputs/runs/CONFIG_YAML_LOST.md`.
Các file khác của mỗi run còn nguyên, và không có phân tích nào đọc `config.yaml`.

## Rà soát an toàn và bảo mật (2026-12-12, sau khi repo `hardpick` công khai)

**Lịch sử git:** đã quét 11 commit trên mọi nhánh, gồm cả `yusei-optimal`.
- Không có token, khóa API, mật khẩu, khóa riêng, file `.env`, `kaggle.json` hay `configs/server.env`.
- Không có đường dẫn cá nhân, IP hay email thật; email commit đều là địa chỉ noreply của GitHub.
- Không có ảnh, nhãn BDD hay trọng số model. Ảnh duy nhất là `dog.jpg` mẫu của YOLOX.
- Các file `env.json` của run trên nhánh `yusei-optimal` chỉ có tên máy container và phiên bản gói.

**Lỗ hổng đã sửa:** server không kiểm tra `Host` và `Origin`. Thử bằng `curl` trên server đang chạy cho thấy:
- một trang web dùng DNS rebinding đọc được toàn bộ API, gồm cả ảnh của người dùng;
- một trang web bất kỳ gửi được lệnh POST không có thân, như xóa dự án hay chạy job.

Giờ middleware `_only_local_pages` trong `webapp/backend/app.py`:
- chỉ nhận `Host` là `127.0.0.1`, `localhost` hoặc `[::1]`;
- từ chối mọi lệnh thay đổi dữ liệu có `Origin` lạ hoặc `Sec-Fetch-Site: cross-site`.

Thử lại sau khi sửa: hai kiểu tấn công trên đều nhận 403, còn giao diện của app vẫn chạy bình thường. Test nằm ở
`webapp/tests/test_security.py`. Test client dùng `HARDPICK_ALLOWED_HOSTS=testserver`.

**Các điểm khác đã kiểm, không cần sửa:**
- Ảnh chỉ được phục vụ theo id có trong bảng pool. Giao diện tĩnh không phục vụ file nào ngoài `dist`. Tên file nhãn tải lên
  được làm sạch và có giới hạn 300 MB.
- Không có `shell=True`, `eval`, giải nén archive hay `yaml.load` không an toàn.
- Hàm `torch.load(weights_only=False)` chỉ đọc trọng số đã kiểm SHA-256 hoặc checkpoint do chính app train ra.

**Còn lại:**
- `npm audit` báo `react-router-dom` 6.x có 4 lỗ hổng (1 mức high). Các lỗi này nhắm tới open redirect, SSR và ReDoS; với một
  SPA chạy cục bộ thì rủi ro thấp. Bản sửa là 7.18.7, phải lên một phiên bản lớn.
- GitHub chưa bật secret scanning, push protection hay Dependabot alerts.

Thêm `SECURITY.md`: hướng dẫn báo lỗi riêng tư và mô tả cách app bảo vệ máy người dùng.

## README có ảnh, và lỗi "Out of date" sau khi dời thư mục (2026-12-12)

- Thêm ảnh promo `docs/images/hardpick-banner.png` và 3 ảnh chụp giao diện ở chế độ tối (Selection center, Run pipeline,
  Model committee) vào `README.md` và `README.vi.md`. Không dùng ảnh trang Review vì trang đó hiện ảnh BDD100K.
- Lỗi: sau khi dời thư mục, các dự án đã chạy xong báo "1 of 8 steps done". Script đổi đường dẫn đã sửa một dòng chú thích
  trong `configs/models/c1_frcnn.yaml`. Dấu vân tay đầu vào của bước Committee lấy hash của nguyên file cấu hình, nên mọi bước
  sau bị coi là cũ. File đã được trả về đúng nội dung cũ.
- Lưu ý: sửa bất kỳ ký tự nào trong ba file cấu hình ủy ban, kể cả chú thích, đều làm mọi dự án cũ bị coi là cũ.

## Rà soát lần 2: trường hợp biên và logic (2026-12-12)

Cách kiểm tra: mở mọi trang của 5 dự án (giao diện tối, sáng, rộng 1024/1280/1440 px và 390 px), gửi khoảng 100 yêu cầu API sai
(kiểu dữ liệu sai, id lạ, đường dẫn leo thư mục, file nhãn hỏng) tới một server riêng với dữ liệu tạm, rồi chạy cả 8 bước trên GPU
cho một thư mục ảnh khó: tên tiếng Việt, đường dẫn có dấu cách, ảnh hỏng, ảnh rỗng, ảnh 1×1, ảnh xoay EXIF, ảnh xám, ảnh có kênh alpha,
ảnh panorama, file trùng, webp, và ảnh mà ủy ban không thấy vật thể nào.

Lỗi đã sửa (mỗi lỗi có test):
- Xoá dự án chỉ gỡ khỏi danh sách nhưng hộp thoại báo đã xoá dữ liệu. Tạo lại dự án cùng tên thì dùng lại thư mục cũ (job, điểm, danh sách).
  Nay xoá thư mục làm việc nằm trong vùng dữ liệu của app; thư mục mở từ nơi khác chỉ được gỡ khỏi danh sách; từ chối xoá khi có bước đang chạy;
  id mới không bao giờ trùng một thư mục còn trên đĩa.
- Thư mục nhỏ có thể ra tập validation rỗng (48 ảnh ở 5 %: khoảng 1 lần trong 12), và người dùng chỉ biết ở bước train, khi đã không import lại được.
  Nay nếu tập test hoặc validation rỗng thì nhóm ảnh gần ngưỡng nhất được chuyển vào. Thư mục đã có đủ hai tập thì chia y như cũ.
- Khi ủy ban không thấy vật thể nào: bước Score, bước Select (object concepts) và trang Review bị lỗi. Đã sửa cả ba.
- Danh sách object-concept có thể ngắn hơn budget khi ít ảnh có vật thể, nên không còn so sánh công bằng với nhóm random. Nay luôn đủ budget.
- Được chọn chính danh sách random `rnd-s0` làm danh sách cần gán nhãn, tức tự so với chính nó. Nay bị từ chối; giao diện ghi "control".
- Lỗi 500: tạo dự án với kiểu sai; `classes` là chuỗi bị tách thành từng chữ cái; `/api/crop` với nan, inf, size 0 hoặc ô ngoài ảnh;
  file COCO có id dạng list hoặc object. Đường dẫn `/api/...` không tồn tại nay trả 404 thay vì trang HTML.
- Giao diện: trang bị khoá không còn gọi API trước khi biết trạng thái các bước; dự án demo không gọi `/stages`; thẻ ảnh BDD không hiện
  "undefined"; mAP nhỏ hiện 2 chữ số thập phân để hiệu số khớp với hai con số.

Còn để lại: trang Object concepts khi không có vật thể vẫn ghi một lỗi 409 vào console (trang hiện đúng thông báo); thanh trên cùng
bị cắt nút đổi giao diện ở màn hình 390 px.
