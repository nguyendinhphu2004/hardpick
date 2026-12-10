# Nhật ký thí nghiệm v2

| Ngày | Run / việc | Nội dung | Kết quả |
|---|---|---|---|
| 2026-12-07 | docs | Soạn nháp PLAN.md và preregistration.md cho v2 (ủy ban pretrain C1–C3, model downstream RF-DETR-M, CMT-DIV so với RND @10k) | chờ duyệt |
| 2026-12-07 | restructure_v2 | Thu gọn cây thư mục v2 (15 → 9 thư mục cấp 1; hardsel 11 → 6 gói con). Run: `outputs/runs/20261207-212736_restructure_v2` | pytest 32 pass, 5 venv import OK |
| 2026-12-07 | server setup (E1) | Server Vast.ai A4000: đẩy code + dữ liệu (70k/10k ảnh, nhãn, parquet), 5 venv Linux, trọng số chính thức. Run: `outputs/runs/*_server_*`, server: `outputs/runs/*_setup_envs_*` | 5 venv CUDA OK, pytest 32 pass, số file và SHA-256 khớp |
| 2026-12-07 | Q0 split | U/V/T = 70.000/2.018/7.943 từ split v1, không rò rỉ. Run `20261207-150454_make_splits_v2` (server, tmux q1) | ok |
| 2026-12-07 | Q1 zero-shot | C1/C2/C3 trên V, trọng số COCO: mAP 8 lớp = 0,210 / 0,190 / 0,245. Chi tiết: [analysis/Q1_zeroshot.md](analysis/Q1_zeroshot.md) | cổng đạt |
| 2026-12-07 | Q1 lỗi | `20261207-150654_predict_c3_dfine-V-orig-q1`: ánh xạ lớp sai trục với output 3D của D-FINE → sửa `coco_to_project_probs` (trục cuối), thêm test | đã chạy lại ok |
| 2026-12-07 | Q2 bắt đầu | 3 thành viên × U × {orig, hflip}, tmux `q2` (`scripts/queue_q2.sh`) | đang chạy |
| 2026-12-07 | Q2 embed | DINOv2 ViT-S/14 cho U (`scripts/13_embed.py`), tmux `embed` | đang chạy |
| 2026-12-07 | Q3 code | Khớp số box (count matching), CNT/ENT, 6 bộ chọn + RND iso-box (`20_score.py`, `30_select.py`, `hardsel/selection`); smoke test trên V (`20261207-151504_score_V-smoke`, `20261207-151554_select_V-smoke`); 40 test pass | ok |
| 2026-12-07 | Q3 xếp hàng | tmux `q3` tự chạy chấm điểm U + khoá danh sách khi Q2 và embedding xong (`scripts/queue_q3.sh`) | chờ |
| 2026-12-07 | Q2 | 3 thành viên × U × {orig, hflip}: 6 lượt ok, tổng khoảng 2 giờ; DINOv2 cho U 8 phút | ok |
| 2026-12-08 | Q3 | Chấm điểm U (`20261207-170717_score_U-q3`, ρ(S_cmt, CNT) = 0,62) và khoá 25 danh sách (`20261207-171006_select_U-q3`). Chi tiết: [analysis/Q3_selection.md](analysis/Q3_selection.md) | ok |
| 2026-12-08 | Q4 smoke | ds_rfdetr_m, rnd-s0_2500, 1 epoch: 136 s, mAP V(200) 0,229. Run `20261207-171645_train_ds_rfdetr_m-rnd-s0_2500-smoke` | ok |
| 2026-12-08 | Q4 pilot | ds_rfdetr_m trên rnd-s0_10000, 20 ep (lr drop 15), eval V mỗi epoch; tmux `q4`. Epoch 0: 6 phút, EMA mAP V = 0,260. Xong 7.409 s, best EMA V 0,2966 (epoch 17), đường cong phẳng sau khoảng 9 epoch | ok |
| 2026-12-08 | Q5 xếp hàng | tmux `q5` (`scripts/queue_q5.sh`) chờ pilot Q4, sau đó eval T cho RND-s0 và train/eval 9 run còn lại theo thứ tự ưu tiên (decisions.md E6). Lần khởi động đầu lỗi vì script có ký tự xuống dòng CRLF (do sửa bằng Python trên Windows); đã đổi sang LF và thêm `.gitattributes` | chờ |
| 2026-12-08 | Q5 (đợt 1) | Eval T xong (mAP 10 lớp): RND-s0 0,2763; RND-s1 0,2748; RND-s2 0,2755; CMT-DIV-s0 0,2812; CMT-DIV-s1 0,2785 (run `*_predict_ds_rfdetr_m-T-orig-q5-<tên>`). Kết quả sơ bộ, chưa bootstrap | ok |
| 2026-12-08 | Q5 CNT | Run `20261208-013726_train_ds_rfdetr_m-cnt_10000-q5-cnt` lỗi sau 62 phút: `CUDA error: unspecified launch failure` trong backward. Các run sau đó (CMT-DIV-s1, RND iso-box) chạy bình thường trên cùng GPU, nên nghi là lỗi GPU thoáng qua. Đã xếp chạy lại: tmux `q5r` chờ "Q5 done" rồi chạy lại `queue_q5.sh` (idempotent, chỉ chạy các run chưa xong) | chạy lại |
| 2026-12-10 | v3 select (`yusei-optimal`) | Chấm điểm & khoá `selections_v3/` trên Colab T4 (`c4_yoloworld_l` orig+hflip + `c2_yolox` orig, `DINOv2 ViT-S/14`, class-balanced stratified QBC+Div). Run: `20261210-112455_score_v3_U-v3`, `20261210-113414_select_v3_U-v3` | ok: night `38,70%` (khớp `T`), `rider 1.920` (`3,0×` RND), `bicycle 3.016`, `train 39` |
| 2026-12-10 | v3 train/eval sơ bộ (`yusei-optimal`) | Train `ds_rfdetr_m` trên `cb-strat-qbc-div_10000` (seed 0, Tesla T4) bị ngắt sau **2/20 epoch** (`20261210-113520_train_*`); `20261210-125325_predict_*` chấm tạm checkpoint epoch 2 do lỗi skip cũ (đã sửa bằng `is_train_run_complete`). Chi tiết: [analysis/REPORT_v3.md](analysis/REPORT_v3.md) | dở dang 2/20 ep: Val EMA ep 0 `0,2764`, ep 1 `0,2868`; Test `T` tạm `0,2685` |
