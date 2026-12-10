# Hướng dẫn chạy 1-Click trên Google Colab (Nhánh `yusei-optimal`)

Toàn bộ pipeline chọn **10.000 ảnh khó tối ưu nhất (`CB-Strat-QBC-Div`)** và huấn luyện model downstream trên Google Colab đã được đóng gói sẵn thành 4 notebook liên hoàn trên nhánh **`yusei-optimal`** (tách biệt hoàn toàn với nhánh `main`).

## 🚀 Bấm link để mở trực tiếp trên Google Colab

| Bước | Notebook | Chức năng | Link mở nhanh |
|---|---|---|---|
| **1** | [`01_setup_bdd100k_drive.ipynb`](notebooks/01_setup_bdd100k_drive.ipynb) | Tải BDD100K siêu tốc (`aria2c`) về Drive & chuẩn bị bảng/split (chỉ chạy **1 lần**) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyendinhphu2004/ai20k-final-project/blob/yusei-optimal/notebooks/01_setup_bdd100k_drive.ipynb) |
| **2** | [`02_committee_predict_and_select.ipynb`](notebooks/02_committee_predict_and_select.ipynb) | Chạy ủy ban 4 model (gồm `YOLO-Worldv2-L` phủ đủ 10 lớp) + TTA + DINOv2-B/14 + CLIP Lighting → **khoá 10.000 ảnh tốt nhất** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyendinhphu2004/ai20k-final-project/blob/yusei-optimal/notebooks/02_committee_predict_and_select.ipynb) |
| **3** | [`03_train_rfdetr_colab.ipynb`](notebooks/03_train_rfdetr_colab.ipynb) | **Train Model chính:** chọn bộ 10k & model (`RF-DETR-M` hoặc `RF-DETR-L @ 704px`), giải nén nhanh 20k ảnh (~25s), auto-resume Drive, eval 1 lần trên `T` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyendinhphu2004/ai20k-final-project/blob/yusei-optimal/notebooks/03_train_rfdetr_colab.ipynb) |
| **4** | [`04_evaluate_and_report.ipynb`](notebooks/04_evaluate_and_report.ipynb) | Chạy kiểm định **Paired Bootstrap 1.000×** trên `T`, vẽ biểu đồ per-class & lát cắt Night / Rare / Small | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyendinhphu2004/ai20k-final-project/blob/yusei-optimal/notebooks/04_evaluate_and_report.ipynb) |

---

## ⚙️ Chuẩn bị 1 lần trước khi bấm link

1. **Vì repo đang để Private:** Khi mở Colab lần đầu hoặc bấm `File → Open notebook → GitHub`, nhớ tick vào ô **"Include private repos"** và cấp quyền GitHub cho Colab.
2. **Lưu GitHub Token vào Colab Secrets (khuyến nghị để không phải dán tay nhiều lần):**
   - Trong Colab, bấm biểu tượng chìa khoá **🔑 Secrets** ở thanh bên trái.
   - Tạo secret tên **`GITHUB_TOKEN`** với giá trị là GitHub Personal Access Token của bạn và bật gạt **Notebook access**.
3. **Chọn GPU Runtime:** Trong mỗi notebook (trừ NB 04), vào `Runtime → Change runtime type → T4 GPU` (hoặc `L4` / `A100` nếu dùng Colab Pro).

---

## 🏆 Thứ tự chạy khuyến nghị để đạt kết quả tốt nhất

1. Chạy **NB 01** (~12 phút, chỉ chạy 1 lần duy nhất).
2. Chạy **NB 02** để tạo và khoá SHA-256 bộ **`selections_v3/cb-strat-qbc-div_10000.txt`** (nếu dùng Colab Free T4 muốn nhanh ~45 phút có thể bật `FAST_MODE = True`; nếu có thời gian/L4/A100 nên để `FAST_MODE = False` để chạy đủ cả 4 kiến trúc).
3. Chạy **NB 03**:
   - **Lần 1 (Chuẩn so sánh 1-1 với `main`):** chọn `cb-strat-qbc-div_10000.txt` + `ds_rfdetr_m.yaml`.
   - **Lần 2 (Đối chứng):** chọn `selections/rnd-s0_10000.txt` + `ds_rfdetr_m.yaml`.
   - **Lần 3 (Đẩy mAP tuyệt đối cao nhất nhóm — tuỳ chọn):** chọn `cb-strat-qbc-div_10000.txt` + `ds_rfdetr_l_704.yaml`.
4. Chạy **NB 04** để xuất bảng so sánh Paired Bootstrap 95% CI và biểu đồ hoàn chỉnh.
