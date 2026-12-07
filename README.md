# Đồ án KAN: Kolmogorov–Arnold Networks

Nhóm 2 · Lớp 24HMT3 · 12/2026

- **Học phần:** CSC14005 — Nhập môn học máy.
- **Bài báo:** Liu và cộng sự, *KAN: Kolmogorov–Arnold Networks* (ICLR 2025). [arXiv v5](https://arxiv.org/abs/2404.19756v5)

**Giảng viên**

- Lê Hoàng Thái
- Nguyễn Thanh Tình
- Dương Thái Bảo
- Nguyễn Ngọc Đức
- Võ Thanh Lâm

Nhóm tái lập một panel của Hình 3.1 trên hàm $f(x,y)=\exp(\sin(\pi x)+y^2)$ và khảo sát lịch lưới KAN từ $G=3$ đến $G=50$. Bộ kết quả gồm **75 checkpoint** và **55 nhóm thống kê**. Ở cặp 45 tham số, 600 lần gọi LBFGS và ba seed, Test RMSE trung bình ± độ lệch chuẩn mẫu là **0,361543 ± 0,308396** cho KAN và **0,025604 ± 0,004540** cho MLP SiLU.

## Đọc báo cáo, chạy thực nghiệm và dựng Manim

| Phần | Đường dẫn |
|---|---|
| Báo cáo | [Hướng dẫn xuất Report.pdf](report/README.md) |
| Mã huấn luyện và kiểm thử | [Source](Source/README.md) |
| Kết quả và cách chạy lại | [Hướng dẫn tái lập](results/README.md) · [CSV chính thức](results/official/runs.csv) · [Bảng tổng hợp](results/exports/table.md) |
| Kiểm tra độc lập | [CSV đối chiếu 75 checkpoint](results/verification/tv1_comparison.csv) |
| Mã dựng ba cảnh | [Hướng dẫn Manim](Manim/README.md) |
| Phân công và tiến độ | [Kế hoạch nhóm](report/docs/Project-Plan.md) |

Từ thư mục gốc, cài môi trường Source và chạy kiểm thử nhanh:

```powershell
python -m pip install -r Source/requirements.txt
python -m pytest -q Source/tests
```

Lệnh chạy đầy đủ và cách xuất lại bảng/hình nằm trong hướng dẫn tái lập. Lệnh dựng từng cảnh và các phụ thuộc nằm trong hướng dẫn Manim.

## Thành viên

| Thành viên | MSSV | Phụ trách |
|---|---|---|
| Tạ Bỉnh Phong | 24127100 | Dữ liệu, MLP, Chương 1, tóm tắt và Cảnh 1 |
| Trịnh Khánh Linh | Chưa xác nhận | Adapter KAN, Chương 2 và Cảnh 2 |
| Nguyễn Trần Phương Thuý | Chưa xác nhận | Huấn luyện LBFGS, lịch lưới, Chương 3 và kết quả thực nghiệm |
| Lâm Gia Hưng | 24127389 | Chương 4, biểu đồ, Cảnh 3 và kịch bản/phụ đề |
| Đỗ Đăng Nhật Tiến | 23127269 | Chương 5, phụ lục, âm thanh và hậu kỳ video |
