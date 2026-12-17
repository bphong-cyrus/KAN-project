# Kết quả thí nghiệm KAN–MLP

Tài liệu này hướng dẫn lấy số liệu cho báo cáo, tự chạy lại thí nghiệm và kiểm tra nguồn gốc kết quả. Cài môi trường theo [README gốc](../README.md#cài-môi-trường-để-tự-chạy) trước khi chạy các lệnh Python. Tất cả lệnh dưới đây thực hiện từ thư mục gốc repo.

## Lấy số liệu cho báo cáo

Bộ kết quả đã lưu nằm trong `results/official/`; các bản xuất tương ứng nằm trong `results/exports/`.

| File | Nội dung |
|---|---|
| [official/runs.csv](official/runs.csv) | Từng cấu hình, seed và checkpoint: train/val/test RMSE, tham số, thời gian, split, bước, closure và commit |
| [exports/table.csv](exports/table.csv) | Bảng mean/std theo cấu hình và mốc huấn luyện |
| [exports/table.md](exports/table.md), [exports/table.tex](exports/table.tex) | Bảng dùng trong Markdown và LaTeX |
| [exports/summary.json](exports/summary.json) | Thống kê kèm run_ids để truy ngược từng điểm |
| `exports/scaling_step*.png/pdf` | Biểu đồ test RMSE theo số tham số, tách riêng từng mốc huấn luyện |
| [official/manifest.json](official/manifest.json) | Trạng thái, cấu hình, lệnh chạy, commit, thời điểm, môi trường và fingerprint split |
| [official/splits/manifest.json](official/splits/manifest.json) | SHA-256 của tệp dữ liệu và dấu vân tay của sáu tensor train/validation/test cho mỗi hạt giống 42, 43, 44 |
| [official/requirements-actual.txt](official/requirements-actual.txt) | Phiên bản package thực cài khi chạy |
| [official/source_snapshot.zip](official/source_snapshot.zip) | Mã nguồn và cấu hình thực dùng để tạo CSV |

`results/runs.csv` và `results/summary.json` là bản sao bàn giao của CSV gốc và JSON xuất. Khi cần đối chiếu nguồn số liệu, dùng bộ `official/` và `exports/` tương ứng; không trộn nhiều đợt chạy.

## Đối chứng cập nhật vị trí knot

Phép thử bổ sung ghép cặp KAN bật/tắt `update_grid_from_samples` theo seed trên lịch \(G=3,5,10\), 200 lần gọi LBFGS mỗi mức. Nhánh bật gọi cập nhật trước các bước đánh số từ 0 là 0, 5, …, 45 ở mỗi mức, theo lịch mặc định của pykan 0.2.8. Hai nhánh dùng chung dữ liệu train, khởi tạo, cách chuyển sang lưới dày và PyTorch LBFGS. MLP SiLU 45 tham số được chạy lại trên cùng split để đối chiếu.

~~~powershell
.\.venv\Scripts\python.exe -m Source.scripts.run_grid_update_bonus --splits results/official/splits --output results/bonus_grid_update_replay
~~~

Bằng chứng của lần chạy gồm [CSV checkpoint](bonus_grid_update/runs.csv) và [manifest](bonus_grid_update/manifest.json). Cột `wall_seconds` đo thời gian thực, còn `cpu_seconds` đo thời gian CPU của tiến trình. Cả hai đều loại thời gian chấm test và ghi tệp.

Phép thử bổ sung [tách khởi tạo và cách chia](seed_controls/runs.csv) dùng cặp gốc `(42, 42)`, cặp giữ dữ liệu `(42, 45)` và cặp giữ khởi tạo `(46, 42)`. Số đầu là hạt giống chia dữ liệu. Trong mỗi cặp, hai nhánh dùng cùng 600 bước và lưới `3,5,10`. Có thể dùng lại [bộ dữ liệu bổ sung](seed_controls/alternate_split.pt) và xem [manifest](seed_controls/manifest.json) để đối chiếu nguồn và môi trường.

```bash
python -m Source.scripts.run_seed_controls --alternate-data results/seed_controls/alternate_split.pt --output results/seed_controls_replay
python -m Source.scripts.run_author_fit --output results/author_fit_replay.json
```

Lệnh thứ hai chạy `pykan.fit()` 0.2.8 theo từng mức lưới trên split 42 đã khóa. Giá trị Hình 3.1 và cách đọc tọa độ được ghi trong [nhật ký đối chiếu](verification/figure31.md).

## Tự chạy lại

Dùng Python trong môi trường đã cài `Source/requirements.txt`. Chạy kiểm thử trước, rồi thử cặp 45 tham số (6 checkpoint) trước khi chạy toàn bộ panel:

```bash
python -m pytest -q Source/tests Manim/tests
python -m Source.scripts.run_official --config Source/configs/official_panel.yaml --splits results/official/splits --focal-check --output results/reproduction_focal
python analysis/compare_replay.py results/reproduction_focal --subset --output results/reproduction_focal_comparison
python -m Source.scripts.run_official --config Source/configs/official_panel.yaml --splits results/official/splits --output results/reproduction
python analysis/compare_replay.py results/reproduction --output results/reproduction_comparison
```

Chọn thư mục output mới hoặc rỗng; runner từ chối ghi vào thư mục đã có dữ liệu. Giữ nguyên `results/official/` để đối chiếu với kết quả bàn giao. Nếu đã chạy vào `results/reproduction/`, dùng tên khác cho lần tiếp theo và đổi cả `--input`/`--output` khi xuất báo cáo.

`--splits` nạp cả đầu vào và nhãn đã ghi nhận bằng `DatasetBundle.load` trên CPU. Runner xác minh SHA-256 và dấu vân tay trước khi dùng dữ liệu. Khi sinh lại trên Linux để kiểm tra chéo, đầu vào khớp từng byte, còn nhãn khác tối đa $1.78\cdot10^{-15}$ trong môi trường đã đo. Dữ liệu đã khóa khớp toàn bộ 18 dấu vân tay trong manifest gốc. Khi kết thúc, kiểm tra:

```powershell
Get-Content -Raw results/reproduction/manifest.json | ConvertFrom-Json | Select-Object status,n_rows
```

Bộ mặc định hoàn tất phải có `status=complete`, `n_rows=75`. Nếu trạng thái là `running` hoặc `failed`, không dùng các dòng đã ghi như một panel hoàn chỉnh. Runner chưa hỗ trợ resume từ trọng số; nếu bị ngắt, kiểm tra trường `error` khi có và chạy lại ở thư mục mới.

Sau khi hoàn tất:

```bash
python analysis/export_results.py --input results/reproduction --output results/reproduction_exports
python analysis/build_tv4_artifacts.py --summary results/reproduction_exports/summary.json --output results/reproduction_exports/figures --table results/reproduction_exports/core_results.tex --facts results/reproduction_exports/report_facts.json
```

Công cụ xuất kiểm tra trạng thái, số dòng, commit/split, dữ liệu smoke test, seed trùng và các giá trị không hợp lệ trước khi tạo bảng/hình/JSON. Thư mục xuất riêng giúp giữ nguyên các hình đã dùng cho báo cáo cũ.

Các CSV được ghi theo LF để phép kiểm SHA-256 dùng cùng dãy byte trên Windows và Linux. Khi kiểm từ checkout sạch, giữ nguyên bản CSV chính thức làm mốc. Tệp kết quả đối chiếu tách RMSE và số closure khỏi thời gian chạy.

[Biên bản tái lập](verification/replay/README.md) ghi kết quả đối chiếu 75 checkpoint trên Windows và Linux, lần dựng ba cảnh cùng các sai khác đo được.

## Cấu hình huấn luyện

- **File cấu hình chung:** `Source/configs/official_panel.yaml`.
- **KAN:** kiến trúc `[2,1,1]`, B-spline bậc 3, tăng lưới lần lượt qua `G=3,5,10,20,50`.
- **Ngân sách KAN:** 200 lần gọi `optimizer.step(closure)` ở mỗi mức lưới; tạo optimizer mới sau mỗi lần refine.
- **MLP:** 10 cấu hình trong `Source/configs/mlp_panel.yaml`; giữ optimizer liên tục trong 1000 outer steps.
- **Mốc ghi kết quả MLP:** `200,400,600,800,1000` outer steps, tương ứng ngân sách tích lũy của KAN.
- **Optimizer:** LBFGS, `max_iter=20`, line search `strong_wolfe`.
- **Regularization:** không sử dụng.
- **Lưới KAN:** không cập nhật vị trí lưới trong optimizer; refine chỉ nhận dữ liệu train.

## Bộ dữ liệu và seed

- **Bài toán:** `exp_sin_y2`, hàm mục tiêu $f(x,y)=\exp(\sin(\pi x)+y^2)$.
- **Miền đầu vào:** lấy mẫu đều trên `[-1,1]²`.
- **Tập train:** 1000 mẫu.
- **Tập validation:** 200 mẫu.
- **Tập test:** 1000 mẫu.
- **Kiểu dữ liệu:** `float64`; không chuẩn hóa đầu vào hoặc đầu ra.
- **Dữ liệu tái lập:** dùng ảnh chụp train/validation/test đã khóa; chương trình sinh dữ liệu theo cấu hình và seed vẫn dùng được cho phép thử có split mới.
- **Seed 42:** chạy KAN và cả 10 cấu hình MLP.
- **Seed 43 và 44:** chạy KAN và MLP trọng tâm `mlp_d2_w11`.
- **Split:** mỗi seed điều khiển cả khởi tạo và split; hai mô hình cùng seed dùng cùng split, được nhận diện bằng `split_id` trong CSV.
- **Đánh giá test:** chỉ chấm tại các mốc khóa trước; không dùng để tối ưu, chọn cấu hình hoặc dừng sớm.

## Số lượng kết quả

- **KAN:** 15 dòng, gồm 5 mốc × 3 seed.
- **MLP seed 42:** 50 dòng, gồm 10 cấu hình × 5 mốc.
- **MLP trọng tâm seed 43/44:** 10 dòng, gồm 2 seed × 5 mốc.
- **Tổng cộng:** 75 dòng, thuộc 15 quá trình huấn luyện liên tục.
- **Sau tổng hợp:** 55 nhóm thống kê.
- **Phạm vi lặp seed:** chỉ cặp trọng tâm có ba seed; các cấu hình MLP còn lại chỉ có seed 42.

## Môi trường thực chạy và mã nguồn

“Môi trường thực chạy” là máy và phần mềm thực sự tạo ra CSV, được ghi nhận khi bắt đầu chạy. Đọc trường `environment` trong manifest của đợt chạy cần kiểm tra.

Bộ kết quả đã lưu sử dụng:

- **CPU:** Intel Core i3-1215U.
- **RAM:** khoảng 8 GB.
- **Hệ điều hành:** Windows 11.
- **Python:** 3.12.10.
- **PyTorch:** 2.5.1+cpu.
- **Thiết bị tính toán:** CPU.
- **Độ chính xác:** `float64`.
- **Số thread PyTorch:** 1.

Các file phục vụ kiểm tra và tái lập:

- **`official/manifest.json`:** lệnh chạy, cấu hình, commit gốc, trạng thái Git, SHA-256 mã nguồn, thông tin CPU/RAM/OS/Python/PyTorch/CUDA, dtype, thread và package thực cài.
- **`Source/requirements.txt`:** các dependency yêu cầu để cài môi trường.
- **`official/requirements-actual.txt`:** phiên bản package thực tế tại thời điểm chạy.
- **`official/source_snapshot.zip`:** mã nguồn và cấu hình thực dùng; cần đối chiếu cùng `git_status` và SHA-256 nếu lúc chạy có thay đổi chưa commit.
- **Khi chạy trên máy khác:** dùng thông tin manifest mới thay cho mô tả máy của bộ đã lưu.
- **Khi dùng snapshot:** giải nén vào thư mục riêng, tạo môi trường mới rồi chạy lệnh trong manifest với đường dẫn Python/output phù hợp máy mới.

## Cách đo thời gian

- **Công cụ đo:** `time.perf_counter()`, đo thời gian thực trôi qua (wall time) trên CPU.
- **Cách chạy:** tuần tự; `time_s` cộng dồn trong mỗi quá trình huấn luyện liên tục.
- **Phạm vi được tính:** tạo optimizer, optimizer/closure/line search, đánh giá train/validation sau mỗi outer step và refine KAN.
- **Phần không tính:** khởi tạo model/dữ liệu, chấm test, in log và ghi file.
- **Ví dụ cộng dồn:** thời gian KAN tại `G=10` bao gồm cả hai giai đoạn `G=3` và `G=5`.
- **`steps`:** số lần gọi `optimizer.step(closure)`.
- **`max_iter`:** giới hạn vòng lặp nội bộ LBFGS trong mỗi lần gọi optimizer.
- **`closure_evals`:** tổng số lần đánh giá closure thực tế, bao gồm line search.
- **Điều kiện đo lại:** dùng cùng máy và số thread, chờ kiểm thử kết thúc và hạn chế tải nền.
- **Điều kiện của bộ đã lưu:** máy vẫn được sử dụng, có kiểm thử chạy đồng thời trong đoạn đầu; đây không phải benchmark trên máy cách ly tải nền.
- **Diễn giải std thời gian:** độ lệch chuẩn giữa các seed không thay thế phép đo lặp trên cùng một quá trình huấn luyện.
- **Thiết bị:** chương trình hiện chỉ hỗ trợ CPU. Nếu bổ sung GPU, cần synchronize trước/sau đoạn đo, ghi rõ thiết bị và không gộp thời gian các môi trường khác nhau vào một nhóm.

## Cách tính mean và độ lệch chuẩn

- **Khóa nhóm:** `(experiment_id, task, model, config_id, activation, architecture, G, k, steps, max_iter)`.
- **Đơn vị quan sát:** mỗi seed chỉ đóng góp một quan sát vào một nhóm; các checkpoint của cùng lần huấn luyện không phải các lần lặp độc lập.
- **Mean:** trung bình các giá trị trong cùng nhóm.
- **Std:** độ lệch chuẩn mẫu, sử dụng `ddof=1`.

```text
mean = sum(x) / n
std  = sqrt(sum((x - mean)^2) / (n - 1))
```

- **Nếu chỉ có một seed:** std là `null` trong JSON, ô trống trong CSV và không vẽ thanh sai số.
- **Thanh sai số:** biểu diễn ±1 std, không phải khoảng tin cậy.
- **Nguồn biến thiên:** phản ánh cả khởi tạo và dữ liệu vì mỗi seed tạo một split mới.

## Kết quả đã lưu

Tại mốc trọng tâm 600 outer steps, KAN G=10 và MLP `mlp_d2_w11` đều có 45 tham số. Test RMSE qua ba seed:

| Mô hình | Mean ± độ lệch chuẩn mẫu | Số seed |
|---|---|---|
| KAN | 0.361543 ± 0.308396 | 3 |
| MLP SiLU `[2,11,1]` | 0.0256041 ± 0.00454025 | 3 |

Đợt chạy này có chênh lệch lớn giữa các seed của KAN và chưa xác nhận ưu thế độ chính xác của KAN ở cặp trọng tâm. Khi viết báo cáo, giữ đầy đủ các seed và giới hạn diễn giải này. Nếu kiểm tra nguyên nhân hoặc thử biến thể, tạo một đợt chạy riêng và chỉ dùng train/validation để tinh chỉnh.

## Hình/bảng Chương 4 và Cảnh 3 (TV4, 04/12/2026)

Hai tệp runner/config thiếu trước đây trong cây main đã khôi phục local
từ source snapshot, kiểm đúng hash. Các alias `results/runs.csv` và
`results/summary.json` hiện khớp byte với nguồn official/exports.

```powershell
.venv/Scripts/python.exe analysis/build_tv4_artifacts.py
.venv/Scripts/python.exe -m pytest -q Source/tests Manim/tests
```

Lệnh đầu chỉ đọc bộ kết quả đã kiểm, sinh bốn hình tại `report/figures/tv4/`,
`report/tables/core_results.tex`, `results/tv4_report_facts.json` và chỉ mục
run ID/hash `report/figures/tv4/source_index.json`.
Tổng quan dùng raw seed 42 ở 600 bước; bảng trọng tâm dùng ba seed cùng
45 tham số/600 bước. Không ghép mean ba seed của KAN với một seed của MLP.
Lịch G và thời gian dùng seed 42 cố định; thời gian có tải nền chỉ mang
tính mô tả. Cảnh 3 đọc trực tiếp bản xuất schema 2.1; xem
[ghi chú cảnh](../Manim/scenes/tv4_scene03_notes.md).
