# HardPick web app (demo trên kết quả BDD100K thật)

Ứng dụng web cho bài toán doanh nghiệp: chọn ảnh đáng gán nhãn từ kho ảnh chưa có nhãn bằng ủy ban 3 detector.

- `backend/`: FastAPI. `real.py` đọc kết quả thật của v2 (điểm ủy ban, danh sách đã khoá, bảng Q5/Q6/Q5d, ảnh BDD100K cục bộ). Dự án "BDD100K demo" dùng dữ liệu thật; các dự án mẫu khác (`projects.py`) vẫn giả lập. Cần `data/processed`, `outputs/cache` và ảnh trong `data/raw/bdd100k` có sẵn trên máy.
- `frontend/`: React + TypeScript (Vite), 8 trang: Tổng quan, Kho ảnh, Ủy ban model, Chọn ảnh, Concept, Duyệt ảnh, Gán nhãn & xuất, Train & đánh giá.

## Chạy

Cài một lần (từ thư mục `v2`):

```powershell
python -m venv .venvs/webapp
.venvs/webapp/Scripts/python.exe -m pip install fastapi==0.115.* "uvicorn[standard]==0.32.*" pandas pyarrow pillow numpy httpx
cd webapp/frontend; npm install; npm run build; cd ../..
```

Chạy (backend phục vụ luôn bản build của frontend), rồi mở http://localhost:8000:

```powershell
.venvs/webapp/Scripts/python.exe -m uvicorn app:app --app-dir webapp/backend --port 8000
```

Khi sửa giao diện: chạy thêm `npm run dev` trong `webapp/frontend` và mở http://localhost:5173 (tự chuyển `/api` sang cổng 8000).
