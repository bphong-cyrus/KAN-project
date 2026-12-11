# Đồ án KAN: Kolmogorov–Arnold Networks

**Bài báo** [KAN: Kolmogorov-Arnold Networks](https://arxiv.org/abs/2404.19756v5)

Nhóm tái lập một panel của Hình 3.1 trên hàm $f(x,y)=\exp(\sin(\pi x)+y^2)$ và khảo sát lịch lưới KAN từ $G=3$ đến $G=50$. Bộ kết quả gồm **75 checkpoint** và **55 nhóm thống kê**. Ở cặp 45 tham số, 600 lần gọi LBFGS và ba seed, Test RMSE trung bình ± độ lệch chuẩn mẫu là **0,361543 ± 0,308396** cho KAN và **0,025604 ± 0,004540** cho MLP SiLU.

## Đọc báo cáo, chạy thực nghiệm và dựng Manim

| Phần | Đường dẫn |
|---|---|
| Báo cáo | [Hướng dẫn xuất Report.pdf](report/README.md) |
| Mã huấn luyện và kiểm thử | [Source](Source/README.md) |
| Kết quả và cách chạy lại | [Hướng dẫn tái lập](results/README.md) · [CSV chính thức](results/official/runs.csv) · [Bảng tổng hợp](results/exports/table.md) |
| Kiểm tra độc lập | [CSV đối chiếu 75 checkpoint](results/verification/tv1_comparison.csv) |
| Mã dựng ba cảnh | [Hướng dẫn Manim](Manim/README.md) |
| Video | [Mạng Kolmogorov–Arnold trên YouTube](https://youtu.be/NGjCkFNw46I) |
| Phân công và tiến độ | [Kế hoạch nhóm](report/docs/Project-Plan.md) |

## Cài môi trường để tự chạy

Từ thư mục gốc, chạy các lệnh sau trong môi trường Python của dự án trên Windows hoặc Linux:

```powershell
python -m pip install -r Source/requirements.txt
python -m pytest -q Source/tests Manim/tests
```

Hướng dẫn tái lập có lệnh nạp bộ dữ liệu đã khóa, chạy mốc trọng tâm, chạy đủ 75 checkpoint và xuất bảng/hình. Hướng dẫn Manim ghi phụ thuộc và lệnh dựng ba cảnh.

Nếu mở từ gói nộp, tệp `submission_source.json` ghi phiên bản mã nguồn để trình chạy lưu cùng kết quả.

## Thành viên

| Thành viên | MSSV | Phụ trách |
|---|---|---|
| Tạ Bỉnh Phong | 24127100 | Dữ liệu, MLP, Chương 1, tóm tắt và Cảnh 1 |
| Trịnh Khánh Linh | 24127437 | Adapter KAN, Chương 2 và Cảnh 2 |
| Nguyễn Trần Phương Thuý | 24127248 | Huấn luyện LBFGS, lịch lưới, Chương 3 và kết quả thực nghiệm |
| Lâm Gia Hưng | 24127389 | Chương 4, biểu đồ, Cảnh 3 và kịch bản/phụ đề |
| Đỗ Đăng Nhật Tiến | 23127269 | Chương 5, phụ lục, âm thanh và hậu kỳ video |
