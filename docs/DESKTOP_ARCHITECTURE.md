# Kiến trúc HardPick cho bản desktop cài trên máy người dùng

Ngày viết: 2026-12-11. Trạng thái: **P0 đã làm**; **P1 đã làm phần chính** (2026-12-12: lockfile có hash cho `core`, `ml-cu126`, `ml-cpu`; `core` và `ml-cu126` đã cài và tự kiểm trên máy này; mọi bước chạy qua `hardsel.worker`). Chi tiết ở các mục cuối `docs/WEBAPP_PLAN.md`. P1b làm được một phần (tác vụ đã vào package `hardsel.tasks`, server chạy bằng runtime `core`), rồi tạm dừng từ 2026-12-12 để ưu tiên bản repo mã nguồn mở; P2–P4 chưa làm. Lộ trình chi tiết ở mục 7. Tài liệu này mô tả đích đến và lộ trình. Hiện tại webapp vẫn chạy như một server phát triển trên máy này.

Mục tiêu: sau này đóng gói HardPick thành một app desktop, người khác tải về, cài và dùng trên máy của họ. Máy đó có thể có GPU NVIDIA, chỉ có CPU, hoặc là Mac. App phải tự nhận ra phần cứng, chọn cách chạy phù hợp, không làm hỏng dữ liệu khi cập nhật, và mở được dự án cũ ở phiên bản mới.

---

## 1. Hiện trạng: những gì sẽ vỡ khi mang sang máy khác

Kết quả khảo sát code ngày 2026-12-11:

| # | Hiện trạng | Vì sao không chạy được trên máy khác |
|---|---|---|
| 1 | 6 venv (`core`, `torchvision`, `yolox`, `dfine`, `rfdetr`, `webapp`) tạo bằng `research/envs/setup_envs.ps1` từ cache uv offline của máy này, ghim CUDA 12.6 | Người dùng không có uv, cache hay repo. Đo bằng `du` ngày 2026-12-11, tổng khoảng 5,3 GB: `dfine` 4,3 GB, `core` 590 MB, `webapp` 293 MB, `rfdetr` 137 MB. `torchvision` và `yolox` chỉ còn 11–13 MB vì uv dùng hard link, nên `du` đếm torch một lần ở venv đầu tiên. Trên máy người dùng không có cache chung thì mỗi venv có torch sẽ tốn vài GB |
| 2 | `pipeline.py` tìm Python theo `REPO / ".venvs" / venv` | Đường dẫn gắn chặt vào cấu trúc repo |
| 3 | Adapter dùng `torch.device("cuda" if available else "cpu")` rải rác; AMP và `GradScaler("cuda")` giả định CUDA | Không có một chỗ chọn thiết bị. Không biết GPU đủ VRAM không, driver đủ mới không. Không có Apple MPS |
| 4 | DINOv2 nạp bằng `torch.hub.load("facebookresearch/dinov2", trust_repo=True)` | Mỗi lần chạy cần mạng, và chạy code tải từ GitHub. Không chấp nhận được trong app phát hành |
| 5 | Trọng số model lấy từ 3 nơi: cache torch hub, `outputs/checkpoints/*.pth` (YOLOX, D-FINE tải từ GitHub release), cache của rfdetr | Không có danh mục, không kiểm tra SHA-256, không biết license từng file |
| 6 | `workspaces/registry.json` chứa **toàn bộ** thông tin dự án, trùng với `project.json` | Hai nguồn sự thật. Dự án folder còn giữ trường của BDD (`round_budget: 5000`, `night_floor: true`) |
| 7 | Đường dẫn tuyệt đối trong dữ liệu dự án (ví dụ `labels.path`) | Chuyển thư mục dự án sang ổ khác hay máy khác là vỡ |
| 8 | Bước chấm điểm gọi script nghiên cứu (`20_score.py`) qua biến môi trường `HARDSEL_PATH_*`; `configs/paths.yaml` có nhánh kaggle/colab | Chế độ nghiên cứu và chế độ sản phẩm trộn vào nhau |
| 9 | Dữ liệu demo BDD và dữ liệu mô phỏng (`real.py`, `mock.py`) nằm trong backend sản phẩm | App phát hành không có BDD100K (license, dung lượng) |
| 10 | Server nghe `127.0.0.1:8000` không cần xác thực | Trang web độc hại trong trình duyệt của người dùng có thể gọi localhost (CSRF, DNS rebinding) |
| 11 | Console Windows dùng cp1252; đã gặp lỗi tiếng Việt ở stdin | Người dùng Việt Nam thường có tên user và thư mục có dấu |

Những phần **giữ được** vì đã thiết kế đúng hướng:
- Backend chỉ điều phối; việc nặng chạy trong tiến trình con.
- Một hàng đợi job, mỗi lúc một job GPU.
- Log riêng cho từng job.
- Hủy job bằng cách kill cả cây tiến trình.
- Khôi phục job sau khi app tắt đột ngột.
- Fingerprint đầu vào của từng bước để biết bước nào lỗi thời (stale).
- Giao thức `@@progress` / `@@metrics`.
- Ghi file ra chỗ tạm rồi `os.replace` để không bao giờ để lại file ghi dở.

---

## 2. Kiến trúc đích

```
┌──────────────────────────── HardPick.exe (Tauri v2) ────────────────────────────┐
│  WebView (WebView2 / WKWebView)   ←  giao diện React hiện tại, gần như giữ nguyên  │
│  Rust shell: khởi động/tắt backend, khóa một phiên bản, cập nhật app, hộp thoại   │
│  chọn thư mục                                                                     │
└───────────────┬──────────────────────────────────────────────────────────────────┘
                │ HTTP 127.0.0.1:<cổng ngẫu nhiên>  + token mỗi lần mở app
┌───────────────▼──────────── Backend "orchestrator" (Python, KHÔNG có torch) ─────┐
│ FastAPI · danh mục dự án · hàng đợi job · trạng thái pipeline · đọc parquet       │
│ hardware probe · cài/kiểm tra runtime · kho model                                 │
└───────────────┬──────────────────────────────────────────────────────────────────┘
                │ spawn tiến trình con, giao thức JSON lines qua stdout
┌───────────────▼──────────── Worker (Python + torch, runtime "ml") ───────────────┐
│ hardpick-worker <task> --project <dir> --params <json>                             │
│ task: ingest · committee · score · embed · select · train · evaluate · probe       │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 Vỏ app: Tauri v2, không dùng Electron

- Tauri dùng WebView có sẵn của hệ điều hành (WebView2 trên Windows 10/11), nên bộ cài nhỏ, khoảng vài chục MB. Electron mang theo cả Chromium, nặng hơn 100 MB.
- Giao diện React hiện tại chạy được gần như nguyên vẹn. Chỉ thay việc gọi `fetch('/api/...')` cùng origin bằng một base URL do vỏ app cung cấp.
- Backend Python chạy như một **sidecar**: Tauri khởi động nó khi mở app và tắt nó khi đóng ([Tauri sidecar](https://v2.tauri.app/develop/sidecar)).

### 2.2 Python: KHÔNG đóng băng torch bằng PyInstaller

Cách phổ biến trên mạng là dùng PyInstaller đóng FastAPI thành một file exe. Với app này thì không nên:
- torch có CUDA nặng vài GB. File onefile phải giải nén mỗi lần chạy, nên khởi động chậm.
- Exe do PyInstaller tạo hay bị antivirus báo nhầm.
- Mỗi biến thể phần cứng (CUDA 12, CUDA 13, CPU, Mac) sẽ cần một bộ cài riêng nhiều GB.
- Có báo lỗi installer NSIS giữ lại sidecar cũ khi cài đè ([tauri#15134](https://github.com/tauri-apps/tauri/issues/15134)).

Thay vào đó, chia làm hai tầng:

1. **Trong bộ cài:** Python portable (python-build-standalone, chính là bản `uv` dùng) và runtime **`core`**. `core` gồm FastAPI, uvicorn, pandas, pyarrow, numpy, pillow, scikit-learn, nhưng không có torch. Bộ cài nhỏ, mở app được ngay, xem được dự án cũ, import ảnh và quản lý dự án.
2. **Cài lần đầu theo phần cứng:** runtime **`ml`** (torch, torchvision và các adapter).
   - App tự chọn bản CUDA hay CPU theo kết quả dò phần cứng (mục 3).
   - Tải từ nguồn chính thức (PyPI, download.pytorch.org) theo **lockfile ghim phiên bản và hash** (`uv pip sync --require-hashes`).
   - Cài vào thư mục dữ liệu của người dùng, có thanh tiến trình, tiếp tục được nếu mất mạng giữa chừng.
   - Có thể làm thêm một gói "offline" chứa sẵn wheel cho nơi không có mạng.

Mỗi runtime là một thư mục có `runtime.json`:

```json
{
  "schema_version": 1,
  "id": "ml-cu126",
  "python": "3.11.11",
  "lock_sha256": "…",
  "accelerator": "cuda",
  "torch": "2.x.y+cu126",
  "installed_at": "2026-12-11T10:00:00Z",
  "verified": true
}
```

App chỉ dùng runtime đã `verified`, tức là đã chạy xong bài tự kiểm (`hardpick-worker probe`).

### 2.3 Gom 6 venv còn 2 runtime

Hiện có 6 venv vì YOLOX, D-FINE và rfdetr kéo phụ thuộc xung đột nhau. Mục tiêu là còn **`core` + `ml`**:
- Vendor phần suy luận của YOLOX và D-FINE (`third_party/`, Apache-2.0) thành module trong `hardsel`, chỉ giữ code dự đoán. Không cài cả repo của họ như một package.
- Kiểm tra rfdetr và torchvision cùng một phiên bản torch. Nếu còn xung đột không gỡ được, giữ runtime riêng nhưng khai báo trong `runtime.json` để app biết bước nào cần runtime nào. Không ngầm định.
- Một runtime thay vì năm giúp tiết kiệm vài GB ổ đĩa cho người dùng, và mỗi lần cập nhật chỉ phải kiểm thử một tổ hợp phụ thuộc.

### 2.4 Worker: một entry point duy nhất

Thay các script đánh số (`50_…`, `51_…`, `52_…` gọi tiếp `20_score.py`) bằng một CLI `hardpick-worker <task>`. Nó gọi hàm thư viện trong `hardsel`, không đi qua biến môi trường `HARDSEL_PATH_*`. Các script nghiên cứu giữ nguyên cho repo nghiên cứu, nhưng không đóng gói vào app.

Giao thức stdout chuyển từ `@@progress a b msg` sang JSON lines có phiên bản:

```json
{"v":1,"type":"progress","done":120,"total":170,"stage":"committee","member":"c2_yolox","msg":"YOLOX-m 120/170"}
{"v":1,"type":"metric","name":"peak_vram_gb","value":2.34}
{"v":1,"type":"artifact","path":"committee/c1_frcnn.parquet","sha256":"…","rows":4210}
{"v":1,"type":"warning","code":"cpu_slow","msg":"…"}
{"v":1,"type":"result","ok":true}
```

Lỗi trả về có `code` máy đọc được, ví dụ `oom`, `driver_too_old`, `disk_full`, `image_unreadable`, `cancelled`. Giao diện dựa vào `code` để đưa ra câu báo và cách xử lý, không đoán từ chữ trong log.

---

## 3. Dò phần cứng và chọn cách chạy

### 3.1 Hai lần dò, cả hai trong tiến trình con

**Dò nhẹ khi mở app, không cần torch.** Backend `core` chạy lần dò này mỗi khi khởi động, mất dưới 2 giây:

| Thứ cần biết | Cách lấy |
|---|---|
| GPU NVIDIA, tên, VRAM, phiên bản driver, compute capability | NVML (`nvidia-ml-py`) hoặc `nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv` |
| Apple Silicon | `platform.machine() == "arm64"` trên macOS |
| GPU AMD hoặc Intel (Windows) | Liệt kê qua DXGI/WMI. Chỉ để thông báo; torch trên Windows không chạy được trên các GPU này |
| CPU: số nhân, AVX2 | `os.cpu_count()`, `cpuinfo` |
| RAM tổng và RAM trống | `psutil` |
| Dung lượng trống ở ổ chứa dự án và ổ chứa runtime | `shutil.disk_usage` |
| Hệ điều hành, đường dẫn có ký tự không phải ASCII không | `platform`, kiểm tra `str.isascii()` |

**Dò sâu sau khi đã cài runtime `ml`** (`hardpick-worker probe`):
- Kiểm tra `torch.cuda.is_available()` và `torch.backends.mps.is_available()`.
- Chạy một phép tính nhỏ trên thiết bị để bắt lỗi driver hoặc kernel không khớp kiến trúc GPU.
- Đo nhanh một batch của từng model ủy ban để ước lượng thời gian.

Kết quả ghi vào `machine/hardware.json` (ví dụ ở mục 4.3).

### 3.2 Bảng quyết định

| Tình huống | Runtime cài | Ủy ban dự đoán | Train RF-DETR | Báo người dùng |
|---|---|---|---|---|
| NVIDIA, compute ≥ 7.5, driver đủ mới, VRAM ≥ 4 GB | `ml-cuda` (bản CUDA mới nhất mà driver hỗ trợ) | GPU | GPU, 576 px, batch 2 × accumulation 4 (đã đo trên RTX 3050 4 GB: đỉnh 2,34 GB) | – |
| NVIDIA, VRAM 2–4 GB | `ml-cuda` | GPU, batch nhỏ | GPU, ảnh nhỏ hơn, có cảnh báo | "GPU ít bộ nhớ, sẽ chậm hơn" |
| NVIDIA đời cũ (Maxwell, Pascal, Volta; compute < 7.5) | `ml-cu126`, ghim torch ≤ 2.14 | GPU | GPU nếu đủ VRAM | Bản CUDA 12.6 là bản cuối còn hỗ trợ dòng GPU này ([PyTorch notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)) |
| Driver NVIDIA quá cũ | `ml-cpu` tạm thời | CPU | Tắt | "Cập nhật driver NVIDIA lên ≥ X để dùng GPU", kèm nút dò lại |
| Chỉ có CPU (kể cả GPU AMD hoặc Intel trên Windows) | `ml-cpu` | CPU, có ước lượng thời gian trước khi chạy | Mặc định tắt; cho bật kèm ước lượng giờ | "Train trên CPU có thể mất nhiều giờ" |
| Mac Apple Silicon | `ml-mps` (torch bản macOS) | MPS, có danh sách op chuyển sang CPU | MPS nếu ổn định, không thì tắt | – |

Ngưỡng driver và bản CUDA không ghi cứng trong code. Chúng nằm trong file `compat.json` đi kèm từng phiên bản app, để cập nhật được mà không sửa logic. Phiên bản driver tối thiểu cho các bản CUDA 13.x tôi chưa tra được nguồn chính thức; phải kiểm tra trong CUDA Compatibility Guide trước khi phát hành.

### 3.3 Một module chọn thiết bị duy nhất

Tạo `hardsel/device.py` làm nơi **duy nhất** được nói "cuda":

```python
@dataclass(frozen=True)
class DeviceProfile:
    kind: Literal["cuda", "mps", "cpu"]
    index: int            # GPU number
    vram_gb: float | None
    amp: bool             # only True for CUDA with compute >= 7.0
    max_batch: dict[str, int]   # per model: learned, starting from compat.json
    workers: int          # DataLoader workers = min(cpu_count // 2, 4); 0 on macOS if needed

def resolve(profile_path) -> DeviceProfile: ...
def autocast(p: DeviceProfile): ...   # replaces torch.autocast("cuda", ...) everywhere
```

- Mọi adapter nhận `DeviceProfile` qua tham số. Không adapter nào tự gọi `torch.cuda.is_available()`.
- Khi tràn bộ nhớ (OOM), runner đã có cơ chế chạy lại với nửa batch. Nay ghi batch chạy được vào `machine/tuning.json`, để lần sau dùng luôn mà không phải OOM lại. File này theo máy, không theo dự án.
- Ước lượng thời gian trước khi chạy = số ảnh ÷ tốc độ đo được ở lần dò sâu. Giao diện hiện con số này trên nút "Run".

### 3.4 Giới hạn tài nguyên để máy người dùng không treo

- Mỗi lúc chỉ một job dùng GPU; job CPU nặng cũng chỉ một (hàng đợi hiện có).
- Trước mỗi bước, kiểm tra dung lượng trống so với ước lượng đầu ra (embeddings, checkpoint, ảnh chuẩn hóa). Thiếu thì từ chối trước khi chạy, đừng để chết giữa chừng.
- Theo dõi RAM khi chạy. Nếu RAM trống dưới 10 % thì giảm `workers` ở lần chạy sau.
- Giữ máy không ngủ khi có job dài (Windows `SetThreadExecutionState`, macOS `caffeinate`), và hiện rõ điều đó trên giao diện.
- Khi đóng app lúc job còn chạy: hỏi "Dừng job hay để chạy nền?". Bản đầu chỉ nên có lựa chọn **dừng**. Job đã lưu checkpoint (train) thì Resume được, như hiện nay.

---

## 4. Cấu trúc dữ liệu

### 4.1 Ba nơi, tách bạch

```
<thư mục cài app>            chỉ đọc; bị thay khi cập nhật app
  HardPick.exe, ui/, python/, runtimes/core/, compat.json, models/catalog.json

<dữ liệu app của người dùng> Windows: %LOCALAPPDATA%\HardPick
                             macOS:   ~/Library/Application Support/HardPick
                             Linux:   ~/.local/share/hardpick   (dùng platformdirs)
  settings.json              thiết lập người dùng (ngôn ngữ, thư mục dự án mặc định, ...)
  library.json               danh sách dự án đã biết: CHỈ id, đường dẫn, lần mở cuối
  machine/hardware.json      kết quả dò phần cứng
  machine/tuning.json        batch chạy được theo model trên máy này
  runtimes/ml-cu126/…        runtime ML đã cài, kèm runtime.json
  models/sha256/<hash>.bin   kho trọng số, đặt tên theo nội dung
  models/installed.json
  logs/app-YYYYMMDD.log      log app, xoay vòng, giữ 14 ngày
  cache/thumbs/…             có thể xóa bất cứ lúc nào

<thư mục dự án>              người dùng chọn chỗ, mặc định Documents\HardPick\<tên>
  hardpick-project.json      ...
```

Nguyên tắc:
- **Dự án tự chứa và di chuyển được.** Chép cả thư mục sang máy khác vẫn mở được.
- Mọi thứ phụ thuộc máy (thiết bị, batch, đường dẫn runtime) **không bao giờ** ghi vào dự án.
- `library.json` chỉ là danh bạ. Xóa nó thì không mất dự án nào; dùng "Open project folder…" là thêm lại được.
- Ảnh gốc **không chép** vào dự án; dự án chỉ trỏ tới chúng (mục 4.4). Có thể thêm tùy chọn "chép ảnh vào dự án" cho ai cần mang dự án đi.

### 4.2 Bên trong một dự án

```
<dự án>/
  hardpick-project.json        định danh + thiết lập của dự án (mục 4.3)
  project.db                   SQLite (WAL): jobs, events, image index, labels, lịch sử
  source/images.parquet        chỉ mục ảnh: image_id, đường dẫn tương đối, kích thước, mtime, hash nhanh, transform
  source/near_duplicates.parquet
  splits/{U,V,T}.txt + splits/manifest.json        (sha256 từng split, seed, tỉ lệ)
  stages/
    committee/manifest.json    + c1_frcnn.parquet, c2_yolox.parquet, c3_dfine.parquet
    score/manifest.json        + images.parquet, objects.parquet, count_matching.json
    embed/manifest.json        + images.npy, objects.npy, keys.parquet
    select/manifest.json       + lists/<method>_<budget>.txt, concepts.json, stats.csv
    labels/manifest.json       + labels.parquet, incoming/<file gốc>
    train/<arm>/manifest.json  + checkpoint_best.pth, history.json
    evaluate/manifest.json     + results.json
  logs/<job_id>.log
  exports/                     file người dùng xuất ra (list ảnh, COCO, báo cáo)
```

So với hiện tại: mỗi bước có **một thư mục và một `manifest.json`**, thay vì file rải ở `cache/`, `scores/`, `embeddings/`, `selections/`. Job chuyển từ hàng trăm file JSON sang bảng SQLite; log vẫn là file text.

### 4.3 Các file chính, có `schema_version`

**`hardpick-project.json`** (người dùng có thể đọc, app ghi):

```json
{
  "schema_version": 1,
  "id": "6f1c2a9e-4b7d-4c1e-9a52-0d3b8f7e21aa",
  "name": "E2E street 200",
  "created_at": "2026-12-11T09:25:50Z",
  "created_with": "hardpick 0.3.0",
  "last_written_with": "hardpick 0.3.0",
  "source": { "kind": "folder", "root": "D:/datasets/street", "recursive": true, "root_fingerprint": "…" },
  "classes": [ { "name": "pedestrian", "coco": ["person"] }, { "name": "car", "coco": ["car"] } ],
  "splits": { "test_frac": 0.15, "val_frac": 0.05, "seed": 0 },
  "selection": { "budget": 34, "chosen_list": "obj-cmt_34" },
  "train": { "epochs": 1, "image_size": 576 }
}
```

- `id` là UUID, không phải tên viết thường, để đổi tên dự án không làm vỡ gì.
- Chỉ có trường đúng với loại dự án. Hết cảnh dự án folder mang `round_budget` hay `night_floor` của BDD.

**`stages/<bước>/manifest.json`**: phần lõi của tính tái lập.

```json
{
  "schema_version": 1,
  "stage": "committee",
  "run_id": "20261211-162825-2bf0",
  "state": "complete",
  "inputs": { "splits/U.txt": "sha256:b02f…" },
  "input_fingerprint": "sha256:…",
  "code": { "app": "0.3.0", "worker": "0.3.0", "git": "1d7fbfc" },
  "runtime": { "id": "ml-cu126", "torch": "2.x.y+cu126" },
  "device": { "kind": "cuda", "name": "RTX 3050 Laptop", "vram_gb": 4.0 },
  "models": [ { "id": "c1_frcnn", "weights_sha256": "…", "batch_size": 4 } ],
  "params": {},
  "outputs": [ { "path": "c1_frcnn.parquet", "sha256": "…", "rows": 4210 } ],
  "started_at": "…",
  "finished_at": "…",
  "duration_s": 61.2
}
```

- Bước sau đọc `input_fingerprint` của bước trước để biết mình có lỗi thời (stale) không. Đây là điều code hiện làm bằng mtime; hash tin cậy hơn khi chép dự án sang máy khác, vì mtime thay đổi.
- `state: complete` chỉ được ghi khi **tất cả** output đã nằm đúng chỗ. Ủy ban 3 model cũng theo luật này: cả khối hoặc không gì cả.
- Ghi vào thư mục tạm `stages/<bước>/.next/`, xong mới đổi tên thư mục. Nếu chạy lại thất bại, kết quả cũ vẫn nguyên.

**`machine/hardware.json`**:

```json
{
  "schema_version": 1,
  "probed_at": "…",
  "os": { "name": "Windows", "version": "10.0.19045", "non_ascii_home": false },
  "cpu": { "model": "…", "cores": 8, "avx2": true },
  "ram_gb": 15.4,
  "gpus": [ { "vendor": "nvidia", "name": "RTX 3050 Laptop GPU", "vram_gb": 4.0, "driver": "5xx.xx", "compute": "8.6" } ],
  "torch": { "runtime": "ml-cu126", "cuda": true, "mps": false, "smoke_test": "ok" },
  "benchmarks": { "c1_frcnn_img_per_s": 3.1, "c3_dfine_img_per_s": 4.0 },
  "decision": { "device": "cuda", "train_enabled": true, "reasons": [] }
}
```

**`models/catalog.json`** (đi kèm app) và **`models/installed.json`** (trên máy):

```json
{ "id": "c2_yolox", "name": "YOLOX-m", "role": "committee", "runtime": "ml",
  "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.pth",
  "sha256": "…", "size_mb": 101, "license": "Apache-2.0", "redistributable": true }
```

- Tải trọng số **từ nguồn chính thức**, kiểm tra SHA-256, rồi lưu theo hash. Không file nào được dùng khi chưa khớp hash.
- DINOv2 nạp từ file trọng số trong kho, không qua `torch.hub` (mục 1 hàng 4).
- Mỗi trọng số có trường `license` và `redistributable`, xem mục 6.

### 4.4 Ảnh nguồn: trỏ tới, không chép, và tìm lại được khi bị di chuyển

`source/images.parquet` cho mỗi ảnh lưu:
- `image_id`: hash nhanh = SHA-256 của kích thước file và 64 KB đầu tiên. Không đổi khi file đổi chỗ.
- `rel_path` tương đối với `source.root`.
- `size`, `mtime`, `width`, `height`, `exif_orientation`, và phép letterbox như hiện nay.

Khi mở dự án, app kiểm tra mẫu ảnh. Nếu `source.root` không còn (ổ khác, máy khác), app hiện "Tìm lại thư mục ảnh". Người dùng chọn thư mục mới, app khớp theo `rel_path` rồi xác nhận bằng `image_id`. Ảnh bị sửa nội dung sẽ bị đánh dấu, không âm thầm dùng tiếp.

### 4.5 Nâng cấp dữ liệu (migration)

- Mỗi file JSON và `project.db` (bảng `meta`) có `schema_version`.
- Module `migrations/` có các bước `v1 → v2 → …`. Mỗi bước là một hàm thuần và có test với file mẫu cũ.
- Trước khi nâng cấp, app chép `hardpick-project.json` và `project.db` sang `.backup/<thời điểm>/`.
- App cũ gặp dự án có `schema_version` mới hơn thì **mở chỉ đọc** và báo "Dự án này được tạo bằng HardPick bản mới hơn". Không bao giờ ghi đè.
- Workspace hiện tại (`workspaces/<id>/` với `cache/`, `scores/`, …) được chuyển sang cấu trúc mới bằng một migration `v0 → v1`. Migration này cũng là bài kiểm tra tự nhiên cho cơ chế.

### 4.6 Thiết lập xếp lớp

Thứ tự ưu tiên tăng dần: mặc định của app → `compat.json` → `machine/tuning.json` → `settings.json` của người dùng → thiết lập dự án → tham số của lần chạy. Mỗi job ghi lại **giá trị cuối cùng** đã dùng vào manifest, để biết chính xác bước đó chạy với gì.

---

## 5. Vận hành trên máy người khác

| Vấn đề | Cách xử lý |
|---|---|
| **Bảo mật localhost** | Backend nghe `127.0.0.1` ở cổng ngẫu nhiên. Mỗi lần mở app sinh một token, vỏ app gắn token vào mọi request (`Authorization`), backend từ chối request không có token. Kiểm tra header `Host`, tắt CORS |
| **Chỉ một phiên bản app** | Plugin single-instance của Tauri; mở lần hai thì đưa cửa sổ cũ lên |
| **Đường dẫn tiếng Việt, có dấu cách, dài** | Đặt `PYTHONUTF8=1` và `PYTHONIOENCODING=utf-8` cho mọi tiến trình con (đã gặp lỗi cp1252). Test tự động với thư mục `C:\Users\Nguyễn Văn A\Ảnh dự án\`. Giữ đường dẫn nội bộ ngắn vì giới hạn 260 ký tự trên Windows |
| **Antivirus, SmartScreen** | Ký số bộ cài và exe (chứng chỉ code signing). Trên macOS thì notarize. Không dùng PyInstaller onefile |
| **Cập nhật app** | Tauri updater có chữ ký. Runtime `ml` có phiên bản riêng: cập nhật app không bắt tải lại vài GB nếu lockfile không đổi |
| **Gỡ cài đặt** | Gỡ thư mục cài. Hỏi người dùng có xóa runtime và kho model (vài GB) không. **Không bao giờ** xóa thư mục dự án |
| **Chẩn đoán lỗi** | Nút "Export diagnostics" tạo file zip gồm `hardware.json`, phiên bản, log app, log job lỗi, manifest. Không kèm ảnh hay nhãn. Người dùng tự gửi; app không tự gửi gì |
| **Telemetry** | Không có. Nếu sau này có thì phải tắt mặc định và hỏi trước |
| **Mạng** | Chỉ cần mạng khi cài runtime và tải trọng số, từ nguồn chính thức. Sau đó chạy hoàn toàn offline |
| **Mất điện hoặc tắt máy giữa job** | Đã có `recover()`. Thêm: manifest `state` chỉ `complete` khi output đã nằm đúng chỗ, và thư mục `.next/` dở dang bị dọn khi mở lại |

---

## 6. License: phải giải quyết trước khi phát hành

| Thành phần | License | Phân phối kèm app? |
|---|---|---|
| Code HardPick | (cần chọn) | – |
| Faster R-CNN v2 (torchvision, trọng số COCO) | BSD-3 (code) | Không đóng kèm; tải từ nguồn torchvision |
| YOLOX-m `yolox_m.pth` | Apache-2.0 | Tải từ GitHub release chính thức |
| **D-FINE-M `dfine_m_obj2coco.pth`** | Code Apache-2.0, nhưng trọng số pretrain trên **Objects365** | **Chưa rõ.** README chính thức của D-FINE nói các checkpoint `_obj365` và `_obj2coco` có thể chịu điều khoản của Objects365, không mặc định được dùng thương mại ([D-FINE](https://github.com/Peterande/D-FINE)). Cần thay bằng trọng số chỉ train trên COCO, hoặc bắt người dùng tự chấp nhận điều khoản khi tải |
| DINOv2 ViT-S/14 | Apache-2.0 | Tải từ nguồn chính thức |
| RF-DETR-M | Apache-2.0 | Tải từ nguồn chính thức |
| BDD100K (demo) | Chỉ dùng nghiên cứu, không phân phối lại | **Không** đưa vào app; demo dùng ảnh có license cho phép, hoặc bỏ hẳn |

Nếu thay D-FINE bằng một model khác, ủy ban thay đổi. Kết quả của thí nghiệm BDD (pre-registered) chỉ áp dụng cho ủy ban cũ; tài liệu sản phẩm phải ghi rõ điều đó.

---

## 7. Lộ trình

Cập nhật 2026-12-12. Khối lượng ghi bằng ngày công cho một người, chỉ là ước lượng thô để so các phần với nhau, chưa phải cam kết.

### 7.1 Tổng quan

| Giai đoạn | Mục tiêu | Trạng thái | Khối lượng | Cần từ bạn |
|---|---|---|---|---|
| **P0** Tầng nền tảng | Thiết bị, dò phần cứng, danh mục trọng số, manifest, migration, thư viện dự án | Xong 2026-12-11 | – | – |
| **P1** Runtime | 2 runtime thay 6 venv, lockfile có hash, trình cài, worker một điểm vào | Phần chính xong 2026-12-12 (`core` và `ml-cu126` đã cài và tự kiểm trên máy này) | – | – |
| **P1b** Dọn nốt | Bỏ phụ thuộc vào repo và venv phát triển, để app chạy được khi không có repo | Chưa làm | 6–9 ngày | Không |
| **P2** App desktop | Một bộ cài Windows, người dùng không cần Python hay terminal | Chưa làm | 15–25 ngày | Chứng chỉ ký số, nơi đăng bản phát hành, tên và license của app |
| **P3** Phần cứng khác | Chấm điểm (không train) trên CPU, GPU AMD/Intel và Mac qua ONNX Runtime | Chưa làm | 10–15 ngày | Có máy (hoặc máy ảo) AMD/Intel và Mac để kiểm |
| **P4** Phát hành 1.0 | License sạch, demo hợp lệ, tài liệu, chẩn đoán lỗi, beta với người dùng thật | Chưa làm | 12–20 ngày | Quyết về D-FINE, người dùng beta |

Thứ tự bắt buộc: P1b → P2 → P4. P3 có thể làm song song với P2 sau khi P1b xong, vì nó chỉ đụng tới worker.

### 7.2 P1b: dọn nốt để app không còn cần repo

Hiện app vẫn đọc mã và script trực tiếp từ thư mục repo, và lùi về venv phát triển khi thiếu runtime. Bản cài trên máy người khác không có repo, nên phải bỏ hai chỗ dựa này trước khi đóng gói.

| # | Việc | Xong khi |
|---|---|---|
| 1 | **Chạy E2E trên runtime mới.** Đủ 8 bước trên 200 ảnh bằng `core` + `ml-cu126` | Mọi bước Done; manifest ghi `runtime.id = ml-cu126/core`; mAP cùng cỡ với lần chạy bằng venv cũ |
| 2 | **Dời script 50–59 vào package** `hardsel.tasks.*`, mỗi task là một hàm `run(args, events)`. `hardpick-worker` gọi hàm, không còn `runpy`. Bỏ biến `HARDSEL_PATH_*`: đường dẫn đi theo tham số | `scripts/5x_*.py` chỉ còn là lớp mỏng gọi package (giữ cho nghiên cứu); test pipeline chạy không cần thư mục `scripts/` |
| 3 | **Mã bên thứ ba thành module**: YOLOX, D-FINE và DINOv2 trong `third_party/` chỉ giữ phần suy luận và train cần dùng, kèm file LICENSE; nạp qua import thường, không qua `.pth` hay `sys.path` | Runtime `ml` chạy được khi chỉ có package `hardsel` (cài như wheel), không có repo |
| 4 | **Bố cục `stages/<bước>/`** trong thư mục dự án (mục 4.2): migration v1 → v2 dời `cache/`, `scores/`, `selections/`, `models/` vào từng bước, kèm `manifest.json` cạnh output | Ba dự án thật nâng cấp xong, sao lưu có sẵn, mọi bước vẫn Done; test migration trên bản sao |
| 5 | **Tách demo pack**: `real.py`, `mock.py` và dữ liệu mock vào `webapp/backend/demo/`, chỉ nạp khi `HARDPICK_DEMO=1` | Bản build không có demo không import gì của BDD; test chạy cả hai chế độ |
| 6 | **Server chạy bằng runtime `core`** thay venv `webapp`; script khởi động một lệnh (`hardpick-server --port 0 --data <dir>`) in ra cổng thật | Bỏ được 6 venv khỏi luồng của app (vẫn giữ cho các script nghiên cứu) |
| 7 | **Lockfile còn thiếu**: `ml-mps` (Mac) và một bản CUDA mới hơn 12.6 cho GPU đời mới. Tra driver NVIDIA tối thiểu từ tài liệu chính thức trước khi thêm vào `compat.json` | Lockfile có hash; bảng quyết định chọn đúng runtime theo driver |

Rủi ro: bước 2 và 3 đụng vào mọi adapter. Mỗi bước phải giữ nguyên kết quả: so `s_cmt` của 200 ảnh trước và sau, sai khác phải bằng 0 (cùng runtime, cùng trọng số).

### 7.3 P2: app desktop cho Windows

Mục tiêu: người dùng tải một file cài, bấm vài lần là dùng được, không cần biết Python. Chỉ Windows 10/11 64-bit trước; Mac sau P3.

| # | Việc | Chi tiết | Xong khi |
|---|---|---|---|
| 1 | **Backend làm sidecar an toàn** | Nghe `127.0.0.1` ở cổng ngẫu nhiên. Token mới mỗi lần mở, mọi request phải có. Kiểm `Host`, tắt CORS. Tự tắt khi vỏ app mất | Test: request thiếu token bị từ chối; hai app mở song song không lẫn nhau |
| 2 | **Giao diện nhận base URL và token** từ vỏ app thay vì dùng cùng origin | Một chỗ trong `api.ts` | Giao diện chạy được cả trong trình duyệt (dev) lẫn trong vỏ app |
| 3 | **Vỏ Tauri v2** trong thư mục mới `desktop/` | Khởi động và tắt sidecar (tắt cả cây tiến trình job), plugin single-instance, hộp thoại chọn thư mục gốc của hệ điều hành thay cho `FolderPicker`, menu, cửa sổ nhớ kích thước | Mở/đóng 20 lần không để lại tiến trình Python nào |
| 4 | **Python đi kèm**: Python portable (bản python-build-standalone mà uv dùng) + runtime `core` + `uv.exe` nằm trong bộ cài | Khoảng 150–250 MB nén | Máy ảo Windows sạch (không có Python) mở được app, tạo dự án, import ảnh |
| 5 | **Trình hướng dẫn lần đầu** | Dò phần cứng → đề nghị runtime `ml` phù hợp (kèm dung lượng, thời gian ước tính) → tải runtime và trọng số, có tiến trình, dừng/tiếp tục, báo lỗi theo mã (`network`, `disk_full`...) → kiểm tra bằng PyTorch | Cài xong trên máy có GPU và máy chỉ có CPU; rút mạng giữa chừng rồi tiếp tục được |
| 6 | **Gói offline** (tùy chọn) | Một file chứa sẵn wheel của runtime `ml` và trọng số, cho nơi không có mạng | Cài được trên máy ảo không có mạng |
| 7 | **Bộ cài NSIS cài theo user** (không cần quyền admin) | Cài vào `%LOCALAPPDATA%\Programs\HardPick`; dữ liệu ở `%LOCALAPPDATA%\HardPick`. Gỡ cài hỏi có xóa runtime và trọng số không, **không bao giờ** xóa thư mục dự án | Cài, cập nhật, gỡ trên máy ảo sạch; user có dấu; ổ D: |
| 8 | **Ký số** | Ký exe và bộ cài bằng chứng chỉ code signing (OV, hoặc dịch vụ ký trên cloud; khóa riêng bắt buộc nằm trên phần cứng hoặc HSM). Thiếu chữ ký thì SmartScreen cảnh báo và antivirus dễ chặn nhầm | Bộ cài đã ký, SmartScreen không chặn (danh tiếng chứng chỉ tăng dần theo số lượt tải) |
| 9 | **Cập nhật** | Tauri updater với cặp khóa riêng của updater (khác chứng chỉ ký số), kênh stable và beta, file mô tả bản phát hành đặt trên nơi đăng (ví dụ GitHub Releases). Runtime `ml` cập nhật riêng, chỉ khi lockfile đổi | Từ bản 1.0.0 lên 1.0.1 không phải tải lại runtime |
| 10 | **Test trên máy sạch** | Ma trận ở mục 7.6, mỗi máy chạy luồng E2E 200 ảnh | Không lỗi nào chặn luồng |

Cần cài trên máy phát triển trước khi bắt đầu (sẽ hỏi trước khi tải): Rust toolchain, Tauri CLI, NSIS (Tauri tự tải khi build). WebView2 có sẵn trên Windows 10/11 cập nhật; bộ cài vẫn kèm bootstrapper cho máy thiếu.

Cần bạn quyết:
- **Chứng chỉ ký số**: loại nào và ai đứng tên (cá nhân hay tổ chức). Phải mua, tôi không mua thay được.
- **Nơi đăng bản phát hành**: repo GitHub công khai hay riêng, hoặc web riêng.
- **Tên app, biểu tượng, license của mã HardPick.**

### 7.4 P3: chấm điểm trên phần cứng khác qua ONNX

Hiện chỉ máy có GPU NVIDIA chạy ủy ban nhanh. ONNX Runtime chạy được trên CPU (nhanh hơn PyTorch CPU), GPU AMD và Intel trên Windows (DirectML) và Mac (CoreML). Train RF-DETR vẫn cần PyTorch.

| # | Việc | Xong khi |
|---|---|---|
| 1 | **Xuất 4 model sang ONNX**: Faster R-CNN, YOLOX-m, D-FINE-M, DINOv2 ViT-S/14. Kích thước ảnh cố định 1280×720 đã letterbox; hậu xử lý (NMS, ngưỡng) giữ trong Python để giống hệt bản PyTorch | 4 file `.onnx` có SHA-256 trong danh mục trọng số |
| 2 | **Kiểm độ khớp** với PyTorch trên 200 ảnh: so từng box và điểm, rồi so kết quả cuối cùng | Tương quan hạng của `s_cmt` ≥ 0,99 và list chọn được trùng ≥ 95%. Không đạt thì model đó ở lại PyTorch |
| 3 | **Runtime `onnx`** mới: `core` + onnxruntime theo từng nhà cung cấp (CPU, DirectML, CoreML), vài trăm MB thay vì 5 GB | Máy không có NVIDIA chấm điểm được mà không cần torch |
| 4 | **Manifest và fingerprint ghi backend** (`torch` hay `onnx-dml`...). Đổi backend thì committee tính là một lần chạy khác, không trộn với lần cũ (giống luật "ủy ban là một khối") | Test: đổi backend làm committee "Out of date" |
| 5 | **Bảng quyết định mở rộng**: thêm DirectML, CoreML; đo tốc độ thật bằng probe; chọn PyTorch CUDA nếu có, ONNX cho phần còn lại | Mỗi loại máy trong ma trận chọn đúng |
| 6 | **Train khi máy không có NVIDIA**: giữ cấm mặc định trên CPU (đã có), cho phép MPS trên Mac nếu đo thấy chạy được; nêu rõ thời gian ước tính | Trang Train nói thẳng máy này train được không và mất bao lâu |

Rủi ro: một số phép của D-FINE và Faster R-CNN có thể không xuất sạch sang ONNX hoặc chạy chậm trên DirectML. Phương án dự phòng: model đó chạy PyTorch CPU, chậm hơn nhưng đúng.

### 7.5 P4: phát hành bản 1.0

| # | Việc | Xong khi |
|---|---|---|
| 1 | **License D-FINE**: thay trọng số `obj2coco` (pretrain Objects365) bằng trọng số chỉ train trên COCO, hoặc một model khác cùng họ DETR. Ủy ban mới phải chạy lại trên BDD để có số so sánh; tài liệu ghi rõ kết quả pre-registered chỉ áp dụng cho ủy ban cũ | Mọi trọng số trong danh mục được phép phân phối hoặc tải theo điều khoản rõ ràng |
| 2 | **Thông báo bên thứ ba** sinh tự động từ lockfile (tên gói, phiên bản, license) và từ danh mục trọng số; hiện trong Settings > About | File `THIRD_PARTY_NOTICES` đi kèm bộ cài |
| 3 | **Demo pack hợp lệ**: thay BDD100K bằng một bộ ảnh nhỏ có license cho phép phân phối lại (kiểm từng ảnh), có sẵn kết quả để người mới xem ngay | Bản phát hành không chứa ảnh hay nhãn BDD |
| 4 | **Chẩn đoán lỗi**: nút "Export diagnostics" tạo zip gồm `hardware.json`, phiên bản, log app, log job lỗi, manifest; không kèm ảnh hay nhãn. Mỗi mã lỗi có câu giải thích và cách xử lý | Người dùng beta gửi được file chẩn đoán mà không lộ dữ liệu |
| 5 | **Dữ liệu an toàn**: xuất và nhập dự án (không kèm ảnh), tìm lại ảnh khi thư mục nguồn bị dời (mục 4.4), sao lưu trước mỗi migration (đã có) | Dời thư mục ảnh rồi mở lại dự án: app tìm lại được hoặc hỏi chỗ mới |
| 6 | **Tài liệu người dùng** tiếng Việt và tiếng Anh: cài đặt, luồng 8 bước, đọc kết quả (kèm cảnh báo về nhiễu khi test set nhỏ), câu hỏi thường gặp; giao diện có thể chuyển ngôn ngữ | Người chưa từng dùng làm trọn luồng chỉ với tài liệu |
| 7 | **Beta** với 3–5 người dùng thật trên máy của họ, ít nhất một máy không có NVIDIA | Không còn lỗi chặn luồng; các lỗi còn lại có ghi chú trong bản phát hành |
| 8 | **Quy trình phát hành**: số phiên bản (semver), changelog, test migration từ mọi `schema_version` cũ trên bản sao dự án thật, checklist ký số và cập nhật | Bản 1.0.0 phát hành theo checklist; bản 1.0.1 thử đường cập nhật |

Sau 1.0 (chưa xếp lịch): nhiều vòng chọn ảnh cho dự án thư mục (vòng 2 dùng model đã train làm thêm một thành viên), kết nối công cụ gán nhãn (CVAT, Label Studio), train trên máy thuê khi máy người dùng không đủ, bản Mac.

### 7.6 Ma trận kiểm thử trước khi phát hành

Mỗi máy chạy luồng E2E 200 ảnh như ngày 2026-12-11, cộng thêm: user có dấu, dự án trên ổ khác, rút mạng sau khi cài, tắt app giữa lúc train, mở một dự án chép từ máy khác.

| Máy | Kỳ vọng |
|---|---|
| Windows 11 + NVIDIA đời mới | `ml-cu*` mới nhất, train được |
| Windows 10 + NVIDIA 4 GB (máy hiện tại) | `ml-cu126`, train batch nhỏ, cảnh báo VRAM |
| Windows + NVIDIA đời Pascal | Runtime CUDA còn hỗ trợ Pascal, hoặc lùi về CPU có giải thích |
| Windows chỉ CPU | Chấm điểm qua ONNX (sau P3), train bị khóa trừ khi bật |
| Windows + GPU AMD hoặc Intel | DirectML cho chấm điểm (sau P3) |
| macOS Apple Silicon | Sau P3, CoreML hoặc MPS |

### 7.7 Việc cần bạn quyết, gom lại

1. Chứng chỉ ký số: loại, người đứng tên, mua (P2).
2. Nơi đăng bản phát hành và kênh cập nhật (P2).
3. Tên app, biểu tượng, license của mã HardPick (P2, P4).
4. D-FINE: thay trọng số hay thay model, và có chạy lại thí nghiệm BDD cho ủy ban mới không (P4).
5. Có hỗ trợ Mac ở 1.0 không, hay để sau (P3).
6. Người dùng beta (P4).

### 7.8 Rủi ro chính

| Rủi ro | Ảnh hưởng | Giảm thiểu |
|---|---|---|
| Runtime `ml` 5 GB, tải lâu hoặc hỏng giữa chừng | Người dùng bỏ cuộc ở lần đầu | Tiếp tục khi ngắt (đã có), gói offline, ước tính thời gian trước khi tải |
| Driver NVIDIA quá cũ so với bản CUDA | GPU không dùng được | Dò sâu báo rõ (đã có), có runtime CUDA cũ hơn hoặc lùi về CPU/ONNX |
| Antivirus chặn tiến trình con Python | Job không chạy | Ký số, không dùng PyInstaller onefile, hướng dẫn thêm ngoại lệ |
| ONNX không khớp PyTorch | Chọn ảnh khác đi | Kiểm độ khớp là điều kiện bắt buộc (7.4 bước 2) |
| Đổi ủy ban vì license | Kết quả BDD không còn áp dụng | Ghi rõ trong tài liệu; chạy lại thí nghiệm nếu cần số mới |
| Test set nhỏ trong dự án của người dùng | Kết luận sai về phương pháp | Giao diện đã cảnh báo; tài liệu giải thích nhiễu |
