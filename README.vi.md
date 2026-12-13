<p align="center">
  <img src="docs/images/hardpick-banner.png" alt="HardPick: chọn đúng những ảnh đáng gán nhãn" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-E8804A"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB">
  <img alt="Windows tested" src="https://img.shields.io/badge/tested%20on-Windows-0078D4">
  <img alt="Runs locally" src="https://img.shields.io/badge/runs-locally-2E7D32">
</p>


**Chọn đúng những ảnh đáng gán nhãn.** HardPick cho ba detector pretrain xem một thư mục ảnh chưa có nhãn, tìm những ảnh mà
ba model bất đồng nhiều, rồi lập một danh sách ngắn để bạn gán nhãn. Sau đó nó train một detector trên danh sách đó và trên
một danh sách ngẫu nhiên cùng cỡ, để bạn thấy việc chọn có đáng hay không trên chính dữ liệu của bạn.

**Trang giới thiệu:** [hardpick.vercel.app](https://hardpick.vercel.app) · [English](README.md)

- Chạy trên máy của bạn. Ảnh và nhãn không rời khỏi máy.
- Giao diện web dẫn qua tám bước, từ nhập thư mục ảnh đến so hai model đã train.
- Không cần nhãn để chọn ảnh. Nhãn chỉ dùng để train và đo.

> **Nên kỳ vọng gì.** Trên BDD100K (70.000 ảnh dashcam), nghiên cứu chạy 12 cách chọn 10.000 ảnh, trong đó 2 cách ngẫu nhiên,
> rồi train RF-DETR-M trên từng danh sách. Cao nhất là phủ theo concept vật thể rồi chọn khó (OBJ-CMT): 28,72 mAP, hơn ngẫu nhiên
> 1,16 điểm [+0,69; +1,71]. Đây là hướng thăm dò (thiết kế sau khi có kết quả chính, danh sách có nhiều box mỗi ảnh hơn), nên
> cần một lần chạy xác nhận. Phương pháp chính đã đăng ký trước, chọn khó rồi đa dạng, chỉ hơn 0,43 điểm, nằm trong mức nhiễu.
> Chọn theo độ bất định của một model thì kém hẳn ngẫu nhiên (−2,30). Toàn bộ nghiên cứu, kể cả kết quả âm, ở
> [research/](research/README.md).

## Video

Video ba phút: ý tưởng, cách cài, một project từ thư mục ảnh đến bước so sánh, và kết quả trên BDD100K. Lồng tiếng Việt, có phụ đề.

[![HardPick, video giới thiệu ba phút](docs/images/video-thumb.jpg)](https://hardpick.vercel.app/#video)

## Ảnh giao diện

**Selection center.** Mức khó của từng ảnh với ủy ban, và từng cách chọn ảnh so với chọn ngẫu nhiên.

![Selection center](docs/images/screen-overview.png)

**Run pipeline.** Tám bước từ nhập thư mục ảnh đến đánh giá, kèm trạng thái và log của từng bước.

![Run pipeline](docs/images/screen-pipeline.png)

**Model committee.** Ba detector, cách lớp của chúng ánh xạ sang lớp của bạn, và cách tính điểm khó.

![Model committee](docs/images/screen-committee.png)

Ảnh chụp lấy từ dự án demo BDD100K và một dự án thử 200 ảnh. Ảnh BDD100K không nằm trong repo này.

## Yêu cầu

| | |
|---|---|
| Hệ điều hành | Windows 10 hoặc 11 (đã thử). Linux và macOS: đã có script nhưng chưa thử |
| GPU | Nên có GPU NVIDIA từ 4 GB bộ nhớ. Không có GPU thì bước chấm điểm chạy trên CPU (chậm) và việc train bị tắt trừ khi bạn cho phép |
| Ổ đĩa | Khoảng 1 GB cho app, 5 GB cho runtime model, 1 GB cho trọng số model, cộng với ảnh của bạn |
| Công cụ | [uv](https://docs.astral.sh/uv/getting-started/installation/) và [Node.js](https://nodejs.org) 20 trở lên (chỉ để build giao diện một lần). Không cần tự cài Python: uv tự mang Python 3.12 |

## Bắt đầu nhanh

```powershell
git clone https://github.com/nguyendinhphu2004/hardpick.git
cd hardpick
.\hardpick.cmd setup
.\hardpick.cmd start
```

Trên Linux hoặc macOS dùng `./hardpick setup` và `./hardpick start`.

`setup` cài runtime của app (khoảng 0,4 GB) từ lockfile có ghim phiên bản và kiểm hash, rồi build giao diện web. `start` mở
app trong trình duyệt ở http://127.0.0.1:8000.

Runtime model (PyTorch và các detector, khoảng 5 GB) được cài riêng vì nó tùy vào máy:

- trong app: **Settings → Computer → Runtimes → Install**, hoặc
- từ terminal: `hardpick setup --ml auto` (chọn bản CUDA 12.6 nếu có GPU NVIDIA, nếu không thì bản CPU).

Trọng số model (khoảng 950 MB) được tải từ nguồn chính thức vào lần đầu một bước cần đến, và được kiểm bằng hash SHA-256.
`hardpick doctor` cho biết những gì đã cài.

## Cách hoạt động

| Bước | Việc | Chạy trên |
|---|---|---|
| 1. Import | Đọc thư mục ảnh, tìm file hỏng và ảnh gần trùng, tách tập validation và tập test | CPU |
| 2. Ủy ban dự đoán | Faster R-CNN v2, YOLOX-m và D-FINE-M, đều pretrain trên COCO, phát hiện vật thể trên mọi ảnh. Ba model chạy như một khối | GPU |
| 3. Chấm điểm | Ghép box giữa ba model và đo mức bất đồng, theo từng vật thể và từng ảnh | CPU |
| 4. Embedding | DINOv2 mô tả từng ảnh và vật thể, để danh sách phủ được nhiều loại cảnh và vật thể | GPU |
| 5. Chọn ảnh | Lập các danh sách: vài phương pháp chọn, cộng danh sách ngẫu nhiên cùng cỡ làm đối chứng. Danh sách được khóa bằng hash trước khi train | CPU |
| 6. Gán nhãn | Bạn tick một hoặc nhiều phương pháp, gán nhãn danh sách của chúng, một danh sách ngẫu nhiên và ảnh test bằng công cụ của mình, rồi tải lên file COCO JSON. Có thể thêm phương pháp sau | bạn |
| 7. Train | Train RF-DETR-M lần lượt trên từng danh sách đã chọn và trên danh sách ngẫu nhiên, cùng thiết lập. Model đã train được giữ nguyên | GPU |
| 8. Đánh giá | Đo mọi model trên ảnh test (mAP, AP50, AP75, từng lớp) và so từng phương pháp với model ngẫu nhiên | GPU |

Việc chọn ảnh không bao giờ nhìn nhãn. Mỗi bước ghi một manifest gồm hash của đầu vào và đầu ra, phiên bản code và thiết bị,
và một bước có thể chạy tiếp sau khi bị ngắt.

Khi đọc kết quả: một lần train trên tập test nhỏ có nhiễu lớn. App có ghi rõ điều này ở trang kết quả; chênh lệch một hai điểm
mAP giữa hai danh sách rất có thể chỉ là ngẫu nhiên.

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Sơ đồ kiến trúc: thành phần, luồng dữ liệu 8 bước, cách một job chạy, nơi lưu dữ liệu |
| [docs/SPEC.md](docs/SPEC.md) | Đặc tả và thiết kế: bài toán, yêu cầu chức năng, nguyên tắc bất biến, yêu cầu phi chức năng, quyết định thiết kế |
| [docs/TESTING.md](docs/TESTING.md) | Kiểm thử: chiến lược, các bộ test, cách chạy, kết quả mới nhất, kiểm thử thủ công |
| [docs/WEBAPP_PLAN.md](docs/WEBAPP_PLAN.md), [docs/DESKTOP_ARCHITECTURE.md](docs/DESKTOP_ARCHITECTURE.md) | Kế hoạch và nhật ký phát triển; kiến trúc đích của bản desktop |
| [docs/tien-do-tuan/](docs/tien-do-tuan/README.md) | Nhật ký tiến độ theo tuần (tuần 4 và 5) |
| [research/analysis/REPORT_v2.md](research/analysis/REPORT_v2.md) | Nghiên cứu trên BDD100K và kết quả |

## Dữ liệu nằm ở đâu

| Gì | Ở đâu |
|---|---|
| Dự án của bạn (cache, danh sách, model, nhãn) | `workspaces/` trong repo, hoặc thư mục truyền cho `hardpick start --data` |
| Runtime, trọng số model, log | `%LOCALAPPDATA%\HardPick` (Windows), `~/.local/share/hardpick` (Linux), `~/Library/Application Support/HardPick` (macOS) |

Ảnh của bạn ở nguyên chỗ cũ; dự án chỉ lưu đường dẫn.

## Trọng số model và license

Mã của HardPick theo [Apache License 2.0](LICENSE). Trọng số mà app tải về giữ điều khoản riêng, liệt kê ở
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Cần chú ý một cái: **D-FINE-M** được pretrain trên Objects365, và tác giả
nói các checkpoint đó có thể chịu điều khoản của Objects365. Hãy kiểm tra trước khi dùng cho mục đích thương mại.

## Cấu trúc repo

```
hardpick.cmd, hardpick       lệnh chạy: setup, start, doctor, test
scripts/hardpick.py          phần lệnh chạy gọi tới
src/hardsel/                 phương pháp: model, chấm điểm, chọn ảnh, đánh giá; tasks/ chứa các bước pipeline
webapp/backend/              server FastAPI, hàng đợi job, pipeline
webapp/frontend/             giao diện React
configs/                     cấu hình model, danh mục trọng số, runtime
envs/                        đầu vào runtime và lockfile có hash
third_party/                 YOLOX, D-FINE, DINOv2, Faiss e-means (kèm license)
research/                    nghiên cứu trên BDD100K: kế hoạch, đăng ký trước, script, phân tích
docs/                        kiến trúc, đặc tả, kiểm thử, ghi chú thiết kế
tests/, webapp/tests/        test
```

## Phát triển

```powershell
.\hardpick.cmd test                         # bộ test của app, chạy trên runtime của app
cd webapp\frontend; npm run dev             # giao diện có hot reload (gọi API ở cổng 8000)
```

Xem [CONTRIBUTING.md](CONTRIBUTING.md).

## Ghi nhận

HardPick dựa trên [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), [D-FINE](https://github.com/Peterande/D-FINE),
[torchvision](https://github.com/pytorch/vision), [DINOv2](https://github.com/facebookresearch/dinov2),
[RF-DETR](https://github.com/roboflow/rf-detr), [Faiss e-means](https://github.com/facebookresearch/faiss) và
[uv](https://github.com/astral-sh/uv). Nghiên cứu dùng [BDD100K](https://bdd-data.berkeley.edu/), không có trong repo này.
