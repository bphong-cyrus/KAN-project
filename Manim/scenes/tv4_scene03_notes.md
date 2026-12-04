# Cảnh 3: kết quả thực nghiệm chính thức

TV4: Lâm Gia Hưng, MSSV 24127389. Cập nhật 04/12/2026.

`03_results.py`, class `ResultsScene`, đã dựng tám đoạn, tổng 190 giây,
1920×1080, 60 fps. Video chưa có audio và chưa nhúng phụ đề.
`tv4_scene03_official.srt` dùng cho bản đủ 190 giây; Tiến (TV5) cần ghép
lời đọc và đồng bộ lại theo audio. File `tv4_scene03_demo.srt` chỉ giữ làm
lịch sử thử bố cục, không dùng cho bản chính thức.

## Nguồn và cách ghép số liệu

- Mặc định đọc `results/exports/summary.json`, schema 2.1, đối chiếu
  `results/official/runs.csv`: 75 dòng checkpoint, 55 nhóm thống kê.
  Đây là kết quả TV3 cung cấp qua PR #9, không phải lần huấn luyện mới của TV4.
- Bộ đọc hỗ trợ cả 2.0/2.1. Với 2.1, task lấy từ từng điểm và phải thống nhất;
  kiểm SHA-256 CSV, manifest complete, số dòng, commit, split và mean/SD.
  Khi mã chạy có tệp chưa commit, kiểm các hash trong `source_snapshot.zip`.
  Giữ nguyên CSV/JSON gốc, không sửa metadata để ép tương thích.
- Mỗi khung tổng quan dùng riêng seed 42 ở cùng mốc 200/400/600/800/1000
  và max_iter=20. Sau tổng quan, khung trọng tâm dùng cặp 45 tham số tại
  600 outer steps, đủ ba seed 42/43/44 ở cả hai phía.
- Đường tăng lưới dùng raw seed 42 ở mọi G, không trộn với mean ba seed.
  G, số tham số và số bước cùng thay đổi nên không quy kết nhân quả cho G.
- Cặp trọng tâm: KAN test RMSE 0.361543 ± 0.308396; MLP SiLU
  0.0256041 ± 0.00454025. Đây là mean ± SD mẫu (ddof=1), không phải CI 95%.
  Giữ cả seed KAN thuận lợi lẫn bất lợi; không khẳng định ưu thế phổ quát.
- Thời gian lấy từ cùng máy CPU, 1 thread, cùng timer/phạm vi đo. Bao gồm
  tạo optimizer, học/closure/line search, chấm train/val và refine; loại khởi
  tạo model/dữ liệu, chấm test, log và ghi file. Máy có tải nền/kiểm thử đồng
  thời ở đoạn đầu: các giây chỉ mô tả lần chạy, không là benchmark cách ly.

## Timecode và nội dung bàn giao lời đọc

Mốc tương đối trong riêng Cảnh 3; chưa phải timecode video ghép.
Phụ đề chính thức kèm theo cung cấp lời đọc nháp cho từng đoạn.

| Timecode | Nội dung |
|---|---|
| 00:00–00:15 | Câu hỏi sai số, số tham số và chi phí KAN–MLP. |
| 00:15–00:35 | Hàm exp(sin(πx1)+x2²); train/val/test 1000/200/1000; RMSE. |
| 00:35–01:20 | Tổng quan seed 42 cùng budget; kết thúc bằng mean ba seed ở cặp 45P/600 bước. |
| 01:20–01:50 | Train/test seed 42 qua G=3,5,10,20,50; ngân sách cùng tăng. |
| 01:50–02:15 | Cặp trọng tâm theo sai số/thời gian; nêu rõ tải nền. |
| 02:15–02:40 | Tác giả: năm hàm/G tới 1000/1800 bước; nhóm: một hàm/G tới 50/1000 bước. |
| 02:40–03:00 | Dữ liệu tổng hợp, chưa kiểm ngoại suy; số seed và biến thiên. |
| 03:00–03:10 | Mean ± SD thật; MLP sai số trung bình thấp hơn trong cặp đã xét. |

## Render và kiểm tra lại

Chạy từ gốc repo; môi trường riêng có thể cài bằng
`python -m pip install -r Manim/requirements-scene3.txt`.

```powershell
Remove-Item Env:KAN_SCENE3_DEMO -ErrorAction SilentlyContinue
Remove-Item Env:KAN_SCENE3_QUICK -ErrorAction SilentlyContinue
Remove-Item Env:KAN_SCENE3_SUMMARY -ErrorAction SilentlyContinue
.venv/Scripts/python.exe -m manim -qh Manim/scenes/03_results.py ResultsScene --media_dir Manim/media -o ResultsScene_OFFICIAL --disable_caching
```

Đầu ra: `Manim/media/videos/03_results/1080p60/ResultsScene_OFFICIAL.mp4`.
Bản bàn giao ngoài repo: `../output/KAN_Canh3_OFFICIAL_1080p60.mp4`
và `../output/KAN_Canh3_OFFICIAL.srt`.
Manifest: `Manim/media/tv4_scene03_official_manifest.json` lưu hash mã cảnh,
JSON/CSV, run ID, timing, tám đoạn và kiểm vượt khung. Media được gitignore.

Preview dùng `-ql`. Đặt `KAN_SCENE3_QUICK=1` nếu muốn tua thời lượng còn
19 giây để kiểm chuyển cảnh; không dùng phụ đề 190 giây cho bản này.
`KAN_SCENE3_DEMO=1` mới bật fixture giả và nhãn DEMO. Thiếu dữ liệu thật
ở chế độ mặc định sẽ dừng, không tự chuyển sang fixture.
`KAN_SCENE3_SUMMARY`/`KAN_SCENE3_CSV` cho phép chỉ nguồn khác; đường dẫn
tương đối tính từ gốc repo. Budget trọng tâm mặc định 600, max_iter=20;
không đổi budget theo kết quả test thuận lợi.

## Công thức, kiểm tra và giới hạn bàn giao

Nếu có `latex` và `dvisvgm`, cảnh dùng MathTex. Nếu thiếu, dùng SVG vector
sinh bằng Matplotlib mathtext trong `assets/tv4/`, không cắt từ bài báo.
Có thể sinh lại bằng `.venv/Scripts/python.exe Manim/assets/tv4/generate_math_assets.py`.

Môi trường render/test: Python 3.11, Manim 0.19.1, NumPy 2.1.3;
khác môi trường huấn luyện trong manifest của TV3. Đợt này không huấn luyện
lại mô hình. Các kiểm tra mã dùng pytest; video được kiểm stream và xem
ảnh đại diện cả tám đoạn. Đó là kiểm tra bằng công cụ, chưa là xác nhận
rà soát nội dung của TV3/TV5 và chưa có giọng đọc người thực hiện.
