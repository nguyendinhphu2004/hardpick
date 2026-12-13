# Kiểm thử HardPick

Tài liệu này mô tả cách HardPick được kiểm thử: chiến lược, các bộ test, cách chạy, kết quả mới nhất và phần kiểm thử thủ
công. Đặc tả mà các test kiểm tra nằm ở [SPEC.md](SPEC.md); cấu trúc hệ thống ở [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. Chiến lược: bốn tầng

| Tầng | Kiểm tra gì | Chạy trên | Tự động |
|---|---|---|---|
| 1. Đơn vị | Hàm thuần: nhập ảnh, letterbox, tách tập, chấm điểm ủy ban, bộ chọn, mAP, bootstrap, bộ chạy job | CPU, ảnh tổng hợp | Có (`pytest`) |
| 2. Bước pipeline | Từng bước chạy qua bộ chạy job thật, với model giả (`fakemodels.py`, `fakeembed.py`, `fakecache.py`) thay cho detector và DINOv2 | CPU | Có |
| 3. API | Mọi endpoint qua `TestClient` của FastAPI: mã trả về 200/400/404/409, hình dạng JSON, các lời từ chối | CPU | Có |
| 4. Trọn luồng | Trên trình duyệt thật và GPU thật: tạo dự án, bấm từng bước, train, đánh giá, đọc kết quả trên giao diện | RTX 3050 4 GB | Thủ công |

Model giả trả về kết quả cố định, nên test tầng 2–3 chạy nhanh, không cần GPU, và kiểm được cả những trường hợp hiếm gặp
(job lỗi, bị huỷ, server khởi động lại giữa chừng).

## 2. Các bộ test

### 2.1 Ứng dụng: `webapp/tests/`

| File | Số test | Kiểm tra |
|---|---|---|
| `test_m0_workspace.py` | 15 | Thư mục dự án, lưu danh mục dự án qua khởi động lại, **hai dự án không thấy dữ liệu của nhau**, hồi quy dự án BDD |
| `test_m1_ingest.py` | 15 | Nhập ảnh: ảnh hỏng, ảnh trùng, đuôi lạ, thư mục rỗng, ảnh 1×1, tên có dấu; letterbox khứ hồi sai dưới 1 px; tách tập cùng seed cùng kết quả |
| `test_m1_api.py` | 17 | API tạo dự án, nhập ảnh chạy nền, trang Image pool, duyệt thư mục, mở dự án chép từ máy khác |
| `test_m2_jobs.py` | 22 | Bộ chạy job với lệnh giả: thành công, lỗi, lệnh không tồn tại, quá giờ, tiến độ; job không chạy chồng nhau; huỷ dừng cả cây tiến trình; hết bộ nhớ GPU thì thử lại một lần với batch nhỏ hơn; server khởi động lại đánh dấu job dở là `interrupted` |
| `test_m2_pipeline.py` | 13 | Trạng thái bước, điều kiện chạy, bước chuyển "cũ" khi đầu vào đổi, huỷ và log qua API |
| `test_m3_committee.py` | 10 | Ủy ban 3 model chạy như một khối, chấm điểm, dữ liệu trang Model committee |
| `test_m4_select.py` | 10 | Embedding và chọn ảnh: mỗi phương pháp một danh sách với mã băm khớp; ảnh gần trùng không vào cùng danh sách; ngân sách sai bị từ chối; đổi ngân sách làm bước thành "cũ"; **danh sách bị khoá khi đã có nhãn dựa trên nó**; embedding DINOv2 thật trên dự án nhỏ |
| `test_m5_labels.py` | 17 | Gói gán nhãn, nhập nhãn COCO, mô phỏng người gán nhãn, các lời từ chối (file sai, lớp lạ, hộp ngoài ảnh) |
| `test_m6_train.py` | 10 | Train từng đoạn (bắt đầu, dừng, chạy tiếp), đánh giá, nhãn test, xoá model để làm lại |
| `test_m7_methods.py` | 9 | Nhiều phương pháp trong một dự án; thêm phương pháp sau khi đã train không đụng model cũ (xem mục 4) |
| `test_overview_project.py` | 10 | Trang Overview, Object concepts, Findings của dự án thư mục hiển thị đúng dữ liệu của chính nó |
| `test_canvas.py` | 4 | Sơ đồ Run pipeline: thông tin trên từng bước, đọc log trực tiếp, chạy liền các bước |
| `test_p0_platform.py` | 16 | File dự án và danh mục, nâng cấp bố cục thư mục, manifest, sự kiện worker |
| `test_p1_runtime.py` | 8 | Cài runtime từ lockfile có mã băm (dùng `fakeuv.py`, không tải gì), chọn runtime theo vai trò, điểm vào worker |
| `test_security.py` | 3 | Từ chối `Host` lạ (DNS rebinding) và yêu cầu đến từ trang web khác |

Một số test dùng tham số hoá, nên số test thực chạy (206) lớn hơn tổng ở bảng.

### 2.2 Phương pháp: `tests/`

| File | Kiểm tra |
|---|---|
| `test_committee_score.py` | Bốn test bắt buộc của điểm bất đồng (trước mọi lần chạy thật) và các trường hợp suy biến |
| `test_selection.py` | Các bộ chọn ảnh và việc căn chỉnh điểm không dùng nhãn |
| `test_clustering.py` | Gom box của 3 model thành cụm: box chồng nhau vào một cụm, mỗi model tối đa một box mỗi cụm |
| `test_coco_boot.py` | mAP tự cài khớp chính xác pycocotools; trọng số 2 tương đương ảnh lặp lại (cho bootstrap) |
| `test_metrics_labels.py` | Ghép box, F1, hiệu chỉnh nhiệt độ, hiệu chỉnh Holm, giá trị Shapley, chỉ số xếp hạng |
| `test_models_common.py` | Phần dùng chung của các adapter model: lọc box theo ngưỡng, lật ảnh, cắt box, ánh xạ lớp COCO sang lớp dự án |
| `test_data.py`, `test_infra.py` | Gom ảnh gần trùng, tách tập không cắt ngang nhóm, đọc nhãn; cache dự đoán, ghi đủ thông tin mỗi lần chạy, cấu hình |

Các test cần PyTorch tự bỏ qua nếu runtime không có PyTorch.

## 3. Cách chạy

```powershell
.\hardpick.cmd test                       # cả hai bộ, trên runtime của app
.\hardpick.cmd test -k m7                 # chỉ các test có "m7" trong tên
```

Khi chạy `pytest` trực tiếp bằng một venv phát triển, phải đặt `PYTHONPATH` trỏ tới `src/`, như `hardpick test` vẫn làm:

```powershell
$env:PYTHONPATH = "$PWD\src"; cd webapp; ..\.venvs\webapp\Scripts\python.exe -m pytest tests -q
```

Không đặt `PYTHONPATH` thì 4 test trong `test_p1_runtime.py` hỏng vì tiến trình con không tìm thấy package `hardsel`.
Đây là lỗi cách chạy, không phải lỗi code.

## 4. Kết quả mới nhất

Chạy ngày 2026-12-13 trên nhánh `main` (commit `ddb8072`), Windows 10, Python 3.12. Log:
`logs/test_docs_clean_20261213_2029.log` (thư mục `logs/` không đưa lên GitHub).

| Bộ | Môi trường | Kết quả |
|---|---|---|
| `webapp/tests` | venv `webapp`, có `PYTHONPATH=src` | **206 qua**, 0 hỏng, 0 bỏ qua |
| `tests` | venv `torchvision` (có PyTorch) | **50 qua**, 0 hỏng, 0 bỏ qua |

Bộ `webapp/tests` chạy khoảng 10 phút; phần lớn thời gian là các test chạy job thật qua tiến trình con.

## 5. Trường hợp biên đã kiểm

Ví dụ ở tính năng chọn nhiều phương pháp (`test_m7_methods.py`):

- Không tick phương pháp nào; tick danh sách ngẫu nhiên như một phương pháp; tick phương pháp không tồn tại; trộn danh
  sách khác kích thước: đều bị từ chối, kèm lý do.
- Mọi phương pháp đã tick đều đã có model: từ chối "không có gì mới để gán nhãn".
- Nhập nhãn khi đang train hoặc đang đánh giá: bị từ chối.
- Thêm phương pháp sau khi đã train: nhãn, checkpoint và trạng thái của model cũ giống từng byte; nhãn test không bị ghi
  lại; chỉ model mới được train.
- Gói gán nhãn chỉ chứa danh sách mới (và danh sách ngẫu nhiên nếu nó chưa train); ảnh có trong nhiều danh sách chỉ xuất
  hiện một lần.
- Đặt lại dự án rồi chọn phương pháp khác.
- File kết quả cũ chỉ có hai model vẫn hiển thị đúng.

Các nhóm khác: ảnh hỏng và ảnh trùng khi nhập, job bị huỷ hay treo, server tắt giữa chừng, dự án chép sang thư mục khác,
yêu cầu từ trang web lạ.

## 6. Kiểm thử thủ công trên trình duyệt và GPU

| Lần kiểm | Cách làm | Kết quả |
|---|---|---|
| Trọn luồng trên dự án thư mục | Tạo dự án từ 300 ảnh đường phố COCO, bấm lần lượt 8 bước trên giao diện | Mọi bước xong; nút khoá/mở đúng lúc; log hiện trực tiếp; không lỗi console |
| Thêm phương pháp sau khi đã train | Trên bản sao một dự án đã train OBJ-CMT, tick thêm "Scene coverage, then hard", nhập nhãn, bấm "Train the new ones", rồi Evaluate | Chỉ model mới được train (1 epoch, 1,1 phút trên RTX 3050); file của hai model cũ không đổi; trang Train & evaluate và Overview hiện đủ 3 model, xếp theo mAP |
| Huỷ và khởi động lại | Huỷ một bước đang chạy; tắt rồi bật server | Job ở trạng thái `cancelled` / `interrupted`; chạy lại được |

## 7. Kiểm thử phương pháp trên dữ liệu thật

Phương pháp chọn ảnh được đánh giá riêng trên BDD100K: 24 model RF-DETR-M, 49,1 giờ GPU, tiêu chí kết luận ghi trước
khi chạy, bootstrap ghép cặp 1.000 lần trên 7.943 ảnh test. Chi tiết và cả các kết quả âm ở
[REPORT_v2.md](../research/analysis/REPORT_v2.md).

## 8. Giới hạn

- Kiểm thử tầng 4 (trình duyệt, GPU) chưa tự động hoá.
- Train thật chỉ kiểm trên RTX 3050 4 GB và RTX A4000; chưa kiểm trên máy không có GPU NVIDIA.
- Chưa có CI chạy test tự động khi mở pull request.
