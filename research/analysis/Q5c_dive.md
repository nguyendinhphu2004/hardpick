# Q5c bước 1 (thăm dò): DIV-E, tức DIV dùng e-means của Meta thay cho Lloyd k-means

> **Thiết kế:** [PLAN.md](../PLAN.md) mục 13. Cấu hình, quy tắc dừng và dự đoán đã ghi ở preregistration mục "Sửa đổi 2026-12-09" trước
> khi chạy.
>
> **Run:** `20261209-100927_select_U-dive-q5c` (local, CPU, 88 giây). Lệnh: `scripts/33_select_dive.py`.
>
> **Danh sách đã khoá:** `div-e_10000`, sha256 `1fb5b52f…f7e5`. 26 danh sách cũ không đổi (đã kiểm tra).
>
> **Bảng:** `docs/analysis/tables/Q5c_dive_step1.csv`, `Q5c_dive_step1_rule.json`.
>
> **Không train.**

## 1. Kết quả

| Cách chia (K = 10.000 trên 70k ảnh U) | MSE trong cụm | Cụm 1 ảnh | Ảnh lạc trong danh sách | Trùng với DIV đã khoá | GT/ảnh | Ảnh đêm | Box lớp hiếm |
|---|---|---|---|---|---|---|---|
| **e-means**, spherical, seed 0 | **0,2162** | 1.531 | 1.530 | 18,8% | 18,08 | 28,4% | 2.195 |
| Lloyd seed 0, chạy lại ở local | 0,2268 | 1.529 | 1.528 | 29,9% | 17,92 | 33,5% | 2.206 |
| Lloyd seed 1 (đối chứng) | 0,2267 | 1.543 | 1.543 | 17,3% | 17,94 | 32,4% | 2.149 |
| DIV đã khoá (Lloyd seed 0, server, Q3) | – | – | – | 100% | 17,97 | 32,8% | 2.218 |

Giải thích các cột:
- **MSE trong cụm** được tính lại với tâm = trung bình các ảnh trong cụm, áp dụng như nhau cho mọi cách chia, để so công bằng.
- **Ảnh lạc trong danh sách** là số ảnh được chọn mà chính nó là một cụm 1 ảnh.

e-means dùng batch 4.096, α₀ = 0,128, 5 vòng, theo scaling law mặc định của thư viện.

## 2. Áp quy tắc dừng đã chốt

| Điều kiện | Giá trị | Đạt? |
|---|---|---|
| 1. Độ trùng DIV-E so với DIV < độ trùng Lloyd s1 so với Lloyd s0, và < 85% | 18,8% so với 17,3% | **không** |
| 2. Cụm 1 ảnh giảm ≥ 50%, hoặc MSE thấp hơn Lloyd nhiều hơn mức chênh do seed | cụm 1 ảnh 1.531 so với 1.529 (không giảm). MSE −0,0106 so với mức seed 0,00001 | **có** (nhờ MSE) |

**Kết luận theo quy tắc: dừng, không đề xuất train.**

## 3. Diễn giải

1. **e-means tối ưu tốt hơn thật.** MSE trong cụm thấp hơn Lloyd 4,7%, trong khi hai seed Lloyd gần như bằng nhau. Điều này khớp với
   bài báo: e-means đạt loss thấp hơn Lloyd. Dự đoán "MSE không cao hơn Lloyd" đúng.
2. **Nhưng nó không sửa được vấn đề ảnh lạc.** Cả ba cách chia đều có khoảng 1.530 cụm 1 ảnh, và gần như toàn bộ các ảnh này đều lọt vào
   danh sách, chiếm khoảng 15% bộ DIV. Dự đoán "e-means giảm cụm 1 ảnh" **sai**.
   - Lý do: cơ chế hồi sinh của e-means chỉ di chuyển những cụm "vô dụng", tức là xoá đi mà loss gần như không tăng. Một ảnh nằm xa mọi
     ảnh khác thì xoá cụm của nó lại làm loss tăng mạnh, nên cụm đó được giữ.
   - Vậy 15% ảnh lạc là hệ quả của **luật chọn DIV với K = n/7**, không phải của thuật toán tối ưu.
3. **Danh sách DIV với K = 10.000 vốn rất bất ổn.** Chỉ đổi seed Lloyd thì danh sách đã thay khoảng 83%. Chạy lại đúng seed 0 trên GPU
   local, thay vì GPU A4000 của server, cũng chỉ trùng 30% với danh sách đã khoá, vì sai số dấu phẩy động khác nhau làm k-means rẽ
   nhánh khác. Mức khác biệt của e-means (81%) nằm trong đúng mức nhiễu này.
   - Cả bộ thống kê vẫn gần như giữ nguyên: khoảng 18 GT/ảnh, 28–34% ảnh đêm, khoảng 2.200 box lớp hiếm.
   - Nên train DIV-E nhiều khả năng chỉ cho thêm một mẫu ngẫu nhiên nữa của "DIV". Dự đoán của Q5 là mAP nằm trong khoảng ±δ quanh DIV.
4. **Trả lời câu hỏi ban đầu:** DIV kém không phải do thuật toán phân cụm. Nó kém do **ý tưởng chọn ảnh điển hình** (ảnh dễ, ít vật thể:
   18 GT/ảnh, ngang RND), cộng thêm 15% ảnh lạc mà mọi cách chia K = 10.000 đều sinh ra.

## 4. Ghi chú về tính tái lập

- Các danh sách dùng k-means với K lớn (DIV, CMT-DIV) không tái lập được bit-by-bit giữa các phần cứng khác nhau.
- Điều này không ảnh hưởng tới kết quả Q5: mọi danh sách đã được khoá bằng SHA-256 trước khi train, và model được train đúng trên danh
  sách đã khoá.
- Nhưng báo cáo Q7 cần ghi rõ: "chạy lại script chọn ảnh trên máy khác có thể cho danh sách khác; danh sách gốc nằm ở
  `data/splits/selections/`".

## 5. Nếu vẫn muốn đi tiếp (chưa làm, cần người dùng duyệt)

- Quy tắc đã chốt nói dừng. Muốn train DIV-E thì phải ghi đó là quyết định đi ngược quy tắc dừng, và chi phí khoảng 4 giờ GPU cho 2 seed.
- Một hướng có cơ sở hơn là sửa **luật chọn**, không phải thuật toán phân cụm. Ví dụ: bỏ các cụm 1 ảnh trước khi chọn, hoặc dùng K nhỏ
  hơn với nhiều ảnh mỗi cụm (như cách DIV-CMT cắt 2% ảnh xa tâm).
