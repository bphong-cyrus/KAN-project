# Ước lượng RMSE từ Hình 3.1

Nguồn là [Hình 3.1 bản v5](https://arxiv.org/html/2404.19756v5#S3.F1), ô thứ hai cho hàm $\exp(\sin(\pi x)+y^2)$. Các dấu chấm và vạch chia được đọc dưới dạng đường vector từ [PDF bản v5](https://arxiv.org/pdf/2404.19756v5), trang 14. SHA-256 của PDF đã đọc là `c04339e34ac3f4a8695a74c59e2a0a4f332cfdcb3831a12696d5192cec2ed713`. Các giá trị là ước lượng từ đồ thị.

Tọa độ PDF tính bằng pt, từ góc trên trái. Trên trục ngang, x = 207,49414 ứng với 10 tham số và mỗi 13,28539 pt tăng một bậc thập phân. Trên trục dọc, y = 89,03485 ứng với RMSE $10^{-1}$ và mỗi 8,80498 pt đi xuống làm RMSE giảm một bậc thập phân.

| Điểm | x (pt) | y (pt) | Số tham số từ đồ thị | RMSE từ đồ thị | ID dòng nhóm |
|---|---:|---:|---:|---:|---|
| KAN G=3 | 206.88623 | 95.502197 | 9 | 0.018428494 | `kan_d2_w1_seq_g3_s42_step200` |
| KAN G=5 | 209.83357 | 99.464386 | 15 | 0.006538766 | `kan_d2_w1_seq_g5_s42_step400` |
| KAN G=10 | 213.83289 | 109.688538 | 30 | 0.000451146 | `kan_d2_w1_seq_g10_s42_step600` |
| KAN G=20 | 217.83218 | 118.065964 | 60 | 0.000050452 | `kan_d2_w1_seq_g20_s42_step800` |
| KAN G=50 | 223.11896 | 128.877533 | 150 | 0.000002985 | `kan_d2_w1_seq_g50_s42_step1000` |
| MLP hai lớp | 217.83218 | 97.244522 | 60 | 0.011684506 | `mlp_d2_w11_g_s42_step600` |

Các điểm KAN màu xanh được ghép với năm mức lưới đầu theo thứ tự của Mục 3.1; vị trí ngang của chúng tương ứng $3G$. Đây là số đọc từ trục, khác cách nhóm đếm toàn bộ tham số học được. Kiến trúc KAN là $[2,1,1]$ ở hai bên. Điểm MLP màu cam thuộc đường hai lớp của tác giả, có khoảng 60 tham số và 1.800 bước. MLP nhóm là `[2,11,1]` SiLU, 45 tham số và 600 bước. Chiều rộng của điểm MLP tác giả và cách chia dữ liệu từng điểm chưa được xác nhận từ Hình 3.1.

Độ lệch tương đối lấy `(RMSE nhóm − RMSE tác giả) / RMSE tác giả`, sử dụng [CSV nhóm](../official/runs.csv) và tọa độ vector trước khi làm tròn hiển thị. Bảng mô tả khoảng cách quan sát giữa hai thiết lập.
