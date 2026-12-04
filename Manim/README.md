# Manim (`Manim/`)

Mã nguồn dựng video minh họa bằng **Manim Community v0.19.1**.

## Cài đặt môi trường chạy độc lập

Scene Cảnh 1 sử dụng trực tiếp dữ liệu từ `Source/src/data.py` và huấn luyện `MLPBaseline` trong PyTorch nên cần đủ cả dependency của `Source/` và `manim==0.19.1`:

```powershell
pip install -r Manim/requirements.txt
```

## Hiện có (TV1)

- `scenes/style.py`: Bảng màu nền tối (`#0F172A`), font tiếng Việt (`Segoe UI` trên Windows, `Noto Sans` trên Linux) và các helper dựng tiêu đề/nguồn trích dẫn.
- `scenes/01_problem_mlp.py`: `ProblemAndMLPScene` (**1 phút 50 giây** ở `1080p60`) giới thiệu bài toán xấp xỉ hàm trên $[-1,1]^2$, quỹ đạo học của `MLPBaseline([2, 11, 1], float64)` trong 200 bước demo, sơ đồ MLP `[2, 4, 1]` và câu nối sang KAN.
- `scenes/tv1_scene01_notes.md`: Bảng timecode đo chính xác và ghi chú lời thoại cho Cảnh 1.

## Lưu ý khi dựng thêm cảnh

- Dùng `apply_shared_theme()` và `make_citation_badge()` từ `style.py` để đồng bộ khung hình 16:9 và nguồn trích dẫn.
- Đặt chữ tiếng Việt trong `Text(..., font=FONT_SANS)` và ghép `MathTex(...)` cho mọi ký hiệu toán học có chỉ số dưới/trên (không viết plain-text như `f_θ` hay `w_ij`).
- Mọi sơ đồ và đồ thị đều dựng trực tiếp bằng Manim, không cắt ảnh từ PDF bài báo.

## Lệnh render Cảnh 1

Các công thức cần `latex` và `dvisvgm` trên PATH. Chạy từ thư mục gốc `KAN-project/` và giữ `--media_dir` là đường dẫn tương đối. Trên Windows với MiKTeX, đường dẫn tuyệt đối có thể khiến `dvisvgm` báo lỗi 87 khi chuyển DVI sang SVG.

```powershell
# Preview 480p15
manim -ql Manim/scenes/01_problem_mlp.py ProblemAndMLPScene --media_dir Manim/media

# Xuất 1080p60
manim -qh Manim/scenes/01_problem_mlp.py ProblemAndMLPScene --media_dir Manim/media
```

## Cảnh 2: KAN và spline (TV2)

- `scenes/02_kan_spline.py`, class `KANSplineScene`: 150 giây thiết kế, gồm kiến trúc `[2,1,1]`, hàm cạnh SiLU + spline, cơ sở B-spline có hỗ trợ cục bộ và trực giác tăng lưới.
- Dùng cùng `style.py` với Cảnh 1. Các đồ thị là minh họa xác định, không dùng log hoặc checkpoint huấn luyện KAN.
- `scenes/tv2_scene02_notes.md`: timecode, lời thoại gợi ý, nguồn và giới hạn của ví dụ.
- `scenes/tv2_scene02.srt`: phụ đề nháp để TV4–TV5 hiệu chỉnh khi ghép lời đọc.

```powershell
.\.venv\Scripts\python.exe -m manim -ql Manim/scenes/02_kan_spline.py KANSplineScene --media_dir Manim/media
.\.venv\Scripts\python.exe -m manim -qh Manim/scenes/02_kan_spline.py KANSplineScene --media_dir Manim/media
```

Đầu ra cuối: `Manim/media/videos/02_kan_spline/1080p60/KANSplineScene.mp4`.
Ví dụ tăng lưới dùng `3→6→12` để chèn knot chính xác trên lưới lồng nhau;
lịch thực nghiệm `3→5→10→20→50` vẫn theo đặc tả chung. Video render chưa có audio và chưa nhúng phụ đề.


## Cảnh 3: kết quả và giới hạn (TV4)

- `scenes/03_results.py`, class `ResultsScene`: tám đoạn, **190 giây**,
  đã dựng bản chính thức 1080p60, chưa audio/chưa nhúng phụ đề.
- Mặc định đọc `results/exports/summary.json` (2.1), kiểm CSV/hash/manifest
  và snapshot mã nguồn bằng `scenes/results_data.py`; vẫn hỗ trợ schema 2.0.
- Tổng quan và đường tăng lưới dùng seed 42 cố định. Kết luận trọng tâm
  dùng đủ ba seed cho cả KAN và MLP tại 45 tham số, 600 outer steps.
  Thời gian chỉ mô tả đợt chạy có tải nền, không xếp hạng tốc độ tổng quát.
- `scenes/tv4_scene03_official.srt`: lời đọc/phụ đề nháp cho bản chính thức.
  `scenes/tv4_scene03_notes.md`: nguồn, timecode, giới hạn và cách bàn giao.
- `requirements-scene3.txt` cho phép dựng từ kết quả mà không chạy trainer.
  Thiếu bộ TeX, cảnh dùng SVG toán vector trong `assets/tv4/`.
- Fixture và `tv4_scene03_demo.srt` chỉ dùng khi bật `KAN_SCENE3_DEMO=1`.

```powershell
Remove-Item Env:KAN_SCENE3_DEMO -ErrorAction SilentlyContinue
Remove-Item Env:KAN_SCENE3_QUICK -ErrorAction SilentlyContinue
Remove-Item Env:KAN_SCENE3_SUMMARY -ErrorAction SilentlyContinue
.venv/Scripts/python.exe -m manim -qh Manim/scenes/03_results.py ResultsScene --media_dir Manim/media -o ResultsScene_OFFICIAL --disable_caching
```

Đầu ra: `Manim/media/videos/03_results/1080p60/ResultsScene_OFFICIAL.mp4`.
Manifest `Manim/media/tv4_scene03_official_manifest.json` lưu hash nguồn,
run ID, timecode và kiểm vượt khung. Để preview, thay `-qh` bằng `-ql`;
thêm `KAN_SCENE3_QUICK=1` nếu chỉ cần bản kiểm nhanh 19 giây.
Thay số liệu phải dựng lại cảnh và cập nhật lời đọc/phụ đề.
