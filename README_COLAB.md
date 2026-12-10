# Hướng dẫn chạy 1-Click trên Google Colab (Nhánh `yusei-optimal`)

Toàn bộ pipeline chọn **10.000 ảnh khó tối ưu nhất (`CB-Strat-QBC-Div`)** và huấn luyện model downstream trên Google Colab được hỗ trợ trên nhánh **`yusei-optimal`** (tách biệt hoàn toàn với nhánh `main`).

## 🌟 Cách khuyến nghị: Dùng 1 file All-in-One duy nhất

| Notebook | Chức năng | Mở trên Colab |
|---|---|---|
| [`00_all_in_one_colab.ipynb`](notebooks/00_all_in_one_colab.ipynb) | **Chạy trọn gói từ Bước 1 → Bước 4**, tự tách 2 venv (`select` & `rfdetr`), tự sao lưu/resume trên Drive, đóng gói `yusei_results_bundle.zip` tải thẳng về máy (không cần push Git từ Colab) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyendinhphu2004/ai20k-final-project/blob/yusei-optimal/notebooks/00_all_in_one_colab.ipynb) |

**Cách sử dụng nhanh:**
1. Tải file [`notebooks/00_all_in_one_colab.ipynb`](notebooks/00_all_in_one_colab.ipynb) lên Google Colab (hoặc bấm nút **Open in Colab** ở trên, nhớ tick *"Include private repos"*).
2. Vào **Runtime → Change runtime type → T4 GPU** (hoặc `L4` / `A100`), lưu secret **`GITHUB_TOKEN`** vào **🔑 Secrets** để clone nhánh `yusei-optimal`.
3. Chọn các tuỳ chọn ở Cell 1 — mặc định đã tối ưu sẵn cho **Colab Free T4** (`FAST_MODE = True`, `INCLUDE_YOLOX = True`, `EMBED_MODEL = "dinov2_vits14"`, `RUN_CLIP_LIGHTING = False`, `RUN_STEP3_TRAIN_RND = False` vì nhánh `main` đã có sẵn kết quả đối chứng `RND@10k`), rồi bấm **Runtime → Run all**.
   - Nếu chạy Colab Pro (`L4`/`A100`), bạn có thể bỏ tick `FAST_MODE = False` để chạy đủ cả 4 kiến trúc (`C1+C2+C3+C4`) và chọn `EMBED_MODEL = "dinov2_vitb14"`.
   - Mọi cache `.parquet` và pretrained checkpoint (`yolox_m.pth`, `dfine_m_obj2coco.pth`) đều được kiểm tra toàn vẹn byte + zip tự động; file hỏng sẽ tự động xoá và tải lại về SSD `/tmp` rồi sao lưu sang Drive.
4. Cuối notebook (hoặc bất kỳ khi nào chạy lại riêng Cell cuối), Colab sẽ lưu và tải về **`yusei_results_bundle.zip`** (chứa `data/splits/selections_v3/`, `outputs/runs/`, `docs/analysis/v3_eval/`) để bạn gửi lại đẩy lên GitHub.

---

## 🧩 Hoặc chạy từng bước riêng lẻ (tuỳ chọn)

| Bước | Notebook | Chức năng | Link mở nhanh |
|---|---|---|---|
| **1** | [`01_setup_bdd100k_drive.ipynb`](notebooks/01_setup_bdd100k_drive.ipynb) | Tải BDD100K (`aria2c`) về Drive & chuẩn bị bảng/split (chỉ chạy **1 lần**) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyendinhphu2004/ai20k-final-project/blob/yusei-optimal/notebooks/01_setup_bdd100k_drive.ipynb) |
| **2** | [`02_committee_predict_and_select.ipynb`](notebooks/02_committee_predict_and_select.ipynb) | Chạy ủy ban 4 model + TTA + DINOv2-B/14 + CLIP Lighting → **khoá 10.000 ảnh tốt nhất** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyendinhphu2004/ai20k-final-project/blob/yusei-optimal/notebooks/02_committee_predict_and_select.ipynb) |
| **3** | [`03_train_rfdetr_colab.ipynb`](notebooks/03_train_rfdetr_colab.ipynb) | Train `RF-DETR-M` / `RF-DETR-L @ 704px`, giải nén nhanh 20k ảnh (~25s), auto-resume Drive, eval 1 lần trên `T` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyendinhphu2004/ai20k-final-project/blob/yusei-optimal/notebooks/03_train_rfdetr_colab.ipynb) |
| **4** | [`04_evaluate_and_report.ipynb`](notebooks/04_evaluate_and_report.ipynb) | Kiểm định **Paired Bootstrap 1.000×** trên `T`, vẽ biểu đồ per-class & lát cắt Night / Rare / Small | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyendinhphu2004/ai20k-final-project/blob/yusei-optimal/notebooks/04_evaluate_and_report.ipynb) |
