# Nguồn và trạng thái Chương 4

Lâm Gia Hưng, TV4, MSSV 24127389. Cập nhật 04/12/2026.

Chương 4 đã chuyển từ bản thảo 4.1–4.4 sang nội dung 4.1–4.7 có kết quả
chính thức trong `sections/tv4_experiments_results.tex`. Mục thí nghiệm bổ
sung chưa chạy đã bỏ. Chương này không còn TODO/ô trống; các chương khác
vẫn còn chỗ cần nhóm hoàn thiện. Đây chưa phải xác nhận sẵn sàng nộp toàn báo cáo.

## Truy nguồn

| Nội dung | Nguồn | Cách dùng |
|---|---|---|
| Năm hàm, kiến trúc, công thức f100/f4, lịch/budget tác giả | [KAN v5 §3.1](https://arxiv.org/html/2404.19756v5#S3.SS1), Hình 3.1 | Tác giả công bố; không coi split/seed nhóm là thiết lập tác giả. Kiến trúc f4 trong danh sách là [4,4,2,1]; đoạn cuối nguồn có cách viết khác, nhóm không tái lập panel này. |
| Số liệu thực nghiệm nhóm | `results/official/runs.csv`, `manifest.json`, `requirements-actual.txt` | 75 dòng checkpoint của 15 quỹ đạo, không phải 75 lần lặp độc lập. |
| Thống kê đã công bố | `results/exports/summary.json`, `analysis/export_results.py` | 55 nhóm; mean/SD mẫu ddof=1 kiểm lại từ CSV; một seed std=null. |
| Nguồn bàn giao GitHub | [main f00b3c9](https://github.com/bphong-cyrus/KAN-project/tree/f00b3c966c7de94d5e214f60cea9b06f068a3bf6), [PR #9](https://github.com/bphong-cyrus/KAN-project/pull/9) | TV3 cung cấp kết quả và snapshot; không ghi TV4 là người tạo kết quả huấn luyện. |
| Mã thực chạy | Base commit `976c6e396a4523911cdf73352227960293344a4a` + `results/official/source_snapshot.zip` | Lúc chạy có tệp chưa commit. Đã đối chiếu 22 hash snapshot; không coi checkout base commit đơn lẻ là đủ tái tạo. |
| Runner/config chính thức | `Source/scripts/run_official.py`, `Source/configs/official_panel.yaml` | TV4 khôi phục đúng byte/hash từ ZIP đã bàn giao vì trước đó cây main thiếu hai tệp này. |
| Dữ liệu, optimizer, kiến trúc | YAML và `Source/src/` trong snapshot, manifest | CPU float64; 1000/200/1000, uniform [-1,1]²; seed cùng đổi split và khởi tạo. |
| Máy thực chạy | `results/official/manifest.json` | i3-1215U, khoảng 8 GB, Python 3.12.10, Torch 2.5.1+cpu, một thread. Khác máy/môi trường render của TV4. |
| Timing | `time_scope` JSON và `timing` manifest | Học/refine/chấm train-val; không gồm test/khởi tạo/log/IO. Có tải nền và kiểm thử đồng thời ở đoạn đầu; chỉ mô tả chi phí quan sát. |
| Hình và bảng TV4 | `analysis/build_tv4_artifacts.py`, `report/figures/tv4/source_index.json` | Sinh từ bộ đọc đã kiểm CSV, lưu run ID từng hình/bảng; không hard-code RMSE vào hình. |

## Phạm vi và kết luận đã điền

- 4.1–4.4: phân biệt thiết lập tác giả với thực chạy, quy tắc cùng budget,
  seed/split, tham số và SD mẫu; số thực thay cho thiết kế dự kiến.
- 4.5: `rmse_params.pdf` dùng riêng seed 42 ở 600 bước cho toàn bộ panel;
  `core_results.tex` dùng ba seed ở cặp 45P/600 bước. KAN test mean
  0.361543, SD 0.308396; MLP mean 0.0256041, SD 0.00454025.
- `seed_variability.pdf` giữ đủ cả ba seed. KAN seed 44 tốt hơn MLP tương
  ứng, nhưng seed 42/43 sai số cao; không loại kết quả bất lợi.
- 4.6: `rmse_grid.pdf`, `rmse_time.pdf` giữ raw seed 42 qua các checkpoint.
  G, budget và số tham số cùng đổi; chưa chứng minh G gây overfitting.
- 4.7: đối chiếu xu hướng/điều kiện với bài báo; không dựng đường số liệu
  tác giả từ ước lượng không có nguồn và không báo phần trăm sai khác giả.
  Giả thuyết về tối ưu/khởi tạo/split được ghi là hướng cần thí nghiệm tiếp.

## Tái tạo và kiểm tra

Từ gốc repo:

```powershell
.venv/Scripts/python.exe analysis/build_tv4_artifacts.py
.venv/Scripts/python.exe -m pytest -q Source/tests Manim/tests
```

Hình/bảng có chỉ mục nguồn ở `report/figures/tv4/source_index.json`;
`results/tv4_report_facts.json` lưu số đã tính để đối chiếu nội dung.
Bản sao canonical `results/runs.csv` và `results/summary.json` khớp byte
với nguồn gốc. Bộ kết quả official/exports không bị sửa.

PDF trích Chương 4 và tài liệu tham khảo:
`../output/pdf/KAN_Chuong4_ket_qua_chinh_thuc.pdf` (từ gốc repo).
PDF giữ số chương/trang của báo cáo chung. Build bằng Tectonic và kiểm
toàn bộ trang trích, công thức, bảng, hình, tiếng Việt. Các kiểm tra là
công cụ do trợ lý chạy, không phải xác nhận rà soát thủ công của sinh viên.

## Còn cần phối hợp

- TV3/Thúy rà lại diễn giải, setup và giới hạn, nhất là biến thiên seed và timing.
  Dữ liệu hiện đủ để hoàn thành phạm vi Chương 4 đã viết; không chờ thêm CSV.
- TV5/Tiến rà kết luận chung, thu/ghép audio, đồng bộ phụ đề và ghép các cảnh.
- Chưa chạy thí nghiệm mới về fixed-G, nhiều seed cố định split, dữ liệu
  nhiễu/ngoại suy hay benchmark máy rảnh; các mục này chỉ là đề xuất.
- Chưa có xác nhận rà soát TV3/TV5. Bộ thay đổi TV4 được bàn giao trên nhánh
  `tv4/chapter4`; đối chiếu lịch sử commit/remote để xác định phiên bản đã nhận.

## Kiểm tra trước commit ngày 04/12/2026

- Bộ kiểm tra TV4 riêng: 29 passed.
- Full suite lần đầu: 49 passed, 1 failed tại
  `test_refinement_independent_of_last_evaluation_and_default_dtype`.
  Lần đối chiếu sau: 50 passed. Không sửa test để bỏ qua lỗi.
- Mã adapter và test KAN này giống nguyên bản main f00b3c9. Bản main
  trích riêng chạy Source/tests: 21 passed; test nói trên chạy riêng năm
  lần đều qua. Chưa xác định được tác nhân gây lần thất bại không ổn định.
- Môi trường kiểm tra dùng Torch 2.7.1+cu118, khác Torch 2.5.1+cpu của
  thực nghiệm chính thức. Kết quả kiểm tra không thay phép tái lập trong
  môi trường huấn luyện; không thay đổi mã KAN hay số liệu bàn giao.
