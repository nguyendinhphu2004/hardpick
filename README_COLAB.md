# Hướng dẫn chạy 1-Click trên Google Colab (`Yusei1708/ai20k-hardsel-optimal`)

Repo **Public** chính thức (`https://github.com/Yusei1708/ai20k-hardsel-optimal`, nhánh **`main`**) chứa toàn bộ pipeline **CB-Strat-QBC-Div** (`selections_v3/`) và hỗ trợ **mở 1-click trên Google Colab mà KHÔNG cần GitHub token**.

## 🌟 Các notebook chính khuyên dùng

| Notebook | Chức năng | Mở ngay trên Colab (không cần token) |
|---|---|---|
| [`06_validate_100pct_colab.ipynb`](notebooks/06_validate_100pct_colab.ipynb) | **Kiểm chứng 100% thống kê**: train `RND-s0` (chia chặng 5 ep) / `Seed 1` & tự chạy **Paired Bootstrap 1.000×** + biểu đồ Night / Rare / Small, xuất `yusei_results_100pct_bootstrap.zip` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/06_validate_100pct_colab.ipynb) |
| [`05_resume_train_colab.ipynb`](notebooks/05_resume_train_colab.ipynb) | **Train tiếp theo từng chặng (`MAX_EPOCHS_THIS_SESSION = 5`)** & hỗ trợ Shared Drive (Editor). Tự động resume tới **20/20 epoch**, chấm lại `T` và **chỉ tải `yusei_results_final_20ep.zip` khi hoàn tất** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/05_resume_train_colab.ipynb) |
| [`00_all_in_one_colab.ipynb`](notebooks/00_all_in_one_colab.ipynb) | **Chạy trọn gói từ Bước 1 → Bước 4**, tự tách 2 venv (`select` & `rfdetr`), tự sao lưu/resume trên Drive, đóng gói `yusei_results_bundle.zip` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/00_all_in_one_colab.ipynb) |

**Cách sử dụng nhanh (cho mọi tài khoản Google Colab):**
1. Bấm nút **Open in Colab** ở bảng trên, chọn **Runtime → Change runtime type → T4 GPU** (hoặc `L4` / `A100`). **Không cần thêm `GITHUB_TOKEN`**.
2. Dữ liệu và checkpoint lưu tại `/content/drive/MyDrive/ai20k_hardsel` (`DRIVE_ROOT`). Nếu luân phiên nhiều tài khoản/thành viên để chạy nối tiếp bằng [`05_resume_train_colab.ipynb`](notebooks/05_resume_train_colab.ipynb), chỉ cần share thư mục `ai20k_hardsel` với quyền **Editor** và *Add shortcut to Drive* vào `My Drive` (hoặc dán đường dẫn Shared Drive vào ô `DRIVE_ROOT`).
3. Bấm **Runtime → Run all**:
   - [`05_resume_train_colab.ipynb`](notebooks/05_resume_train_colab.ipynb) mặc định chạy mỗi chặng `MAX_EPOCHS_THIS_SESSION = 5` (~1h40p trên T4), giữ nguyên lịch `EPOCHS = 20, LR_DROP = 15`, tự dọn periodic checkpoint cũ và chỉ tải zip kết quả cuối `yusei_results_final_20ep.zip` sau khi đủ 20/20 epoch + chấm lại Test `T`.
   - [`00_all_in_one_colab.ipynb`](notebooks/00_all_in_one_colab.ipynb) có mặc định tối ưu cho Colab Free T4 (`FAST_MODE = True`, `INCLUDE_YOLOX = True`, `EMBED_MODEL = "dinov2_vits14"`), tự skip bước đã xong trên Drive và kiểm tra byte + zip mọi checkpoint tải về.

---

## 🧩 Hoặc chạy từng bước riêng lẻ (tuỳ chọn)

| Bước | Notebook | Chức năng | Link mở nhanh |
|---|---|---|---|
| **1** | [`01_setup_bdd100k_drive.ipynb`](notebooks/01_setup_bdd100k_drive.ipynb) | Tải BDD100K (`aria2c`) về Drive & chuẩn bị bảng/split (chỉ chạy **1 lần**) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/01_setup_bdd100k_drive.ipynb) |
| **2** | [`02_committee_predict_and_select.ipynb`](notebooks/02_committee_predict_and_select.ipynb) | Chạy ủy ban + TTA + DINOv2 → **khoá 10.000 ảnh tối ưu** (`selections_v3/`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/02_committee_predict_and_select.ipynb) |
| **3** | [`03_train_rfdetr_colab.ipynb`](notebooks/03_train_rfdetr_colab.ipynb) | Train `RF-DETR-M` / `RF-DETR-L @ 704px`, giải nén nhanh 20k ảnh (~25s), auto-resume Drive, eval 1 lần trên `T` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/03_train_rfdetr_colab.ipynb) |
| **4** | [`04_evaluate_and_report.ipynb`](notebooks/04_evaluate_and_report.ipynb) | Kiểm định **Paired Bootstrap 1.000×** trên `T`, vẽ biểu đồ per-class & lát cắt Night / Rare / Small | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/04_evaluate_and_report.ipynb) |
