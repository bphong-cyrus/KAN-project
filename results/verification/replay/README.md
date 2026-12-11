# Kiểm tra từ checkout sạch

## Checksum, kiểm thử và dữ liệu

Windows với `core.autocrlf=true` và Ubuntu WSL2 với `core.autocrlf=false` đều lấy mã nguồn `a3def6a` vào thư mục mới và đạt **50/50** với `python -m pytest -q Source/tests Manim/tests`. SHA-256 của `results/official/runs.csv` là `a3678f8672dcff2cfc24445a04c4a30fe7302f46ebc28023f7566ff85f75beec` trên cả hai hệ. Hai bản checkout cũng khớp hash `summary.json` đã ghi trong chỉ mục hình và hash manifest của bộ dữ liệu đã khóa.

Các lần chạy panel được thực hiện từ checkout `9ee517b`. Windows dùng Python 3.10.0, PyTorch 2.5.1+cu121 ở chế độ CPU. Linux dùng Python 3.12.3 và PyTorch 2.5.1+cpu trên Ubuntu WSL2. Cả hai dùng NumPy 2.1.3, SciPy 1.15.2, pykan 0.2.8 và một luồng PyTorch. Hash của file manifest dữ liệu trong nhật ký lần chạy là hash byte của thời điểm chạy; chuẩn LF cho manifest được bổ sung sau checkpoint mã này. Các hash tensor và tệp `.pt` đã được xác minh trong cả hai phiên bản.

Dùng cờ `--splits results/official/splits` để nạp cả đầu vào và nhãn. Với cách sinh lại trên Linux, đầu vào của cả ba hạt giống khớp chính xác, còn nhãn đổi hash ở cả ba tập, sai khác tối đa `1.7763568394002505e-15`. Khi nạp snapshot, cả 18 fingerprint khớp manifest gốc.

## Đối chiếu số đo

| Kiểm tra | Windows | Linux WSL2 |
|---|---:|---:|
| Định danh khớp CSV gốc | 75/75 | 75/75 |
| Checkpoint khớp đúng cả ba RMSE | 75/75 | 0/75 |
| Checkpoint khớp số closure | 75/75 | 0/75 |
| Trung vị chênh lệch tuyệt đối test RMSE | 0 | 0,001143 |
| Chênh lệch lớn nhất test RMSE | 0 | 10309,96184 |
| KAN 45 tham số, hạt giống 42, 600 bước | 0,539014 | 0,439151 |
| MLP 45 tham số, cùng hạt giống và ngân sách | 0,023484 | 0,022340 |

Xem toàn bộ [75 dòng Windows](windows/checkpoints.csv), [75 dòng Linux](linux/checkpoints.csv) và [kiểm chứng riêng G=50](grid50-linux.json). Tại hạt giống 42 trên Linux, trị tuyệt đối lớn nhất của hệ số spline tăng từ khoảng 191 ở `G=20` lên `1,37e7` ngay sau chuyển sang `G=50`. Test RMSE đã lên `9866,05` ở chính thời điểm chuyển lưới và đạt `10310,81` sau tối ưu. Đây là bằng chứng về thời điểm xuất hiện sai lệch lớn trong lượt đo. Phép kiểm chưa tách riêng ảnh hưởng của nền tảng, bản dựng PyTorch và bộ giải số.

## Xuất kết quả và dựng hình

Từ các tệp đầu ra Windows và Linux, `analysis/export_results.py` xuất 75 checkpoint thành 55 nhóm. `analysis/build_tv4_artifacts.py` đọc các JSON đã xuất và dựng bảng trọng tâm, bốn hình và chỉ mục nguồn. Các kết quả chạy lại tách riêng khỏi bộ kết quả dùng trong báo cáo và video.

Checkout Windows `9ee517b` dựng đủ ba cảnh theo lệnh preview `-ql` ghi tại [hướng dẫn Manim](../../../Manim/README.md). FFprobe đọc được lần lượt **110,467 giây**, **149,933 giây** và **190,000 giây**. Video nộp có thời lượng khác tổng các cảnh độc lập do phần ghép và xuất bản.

Các bước chạy lại và xuất kết quả nằm trong [hướng dẫn tái lập](../../README.md#tự-chạy-lại).
