# Báo cáo đồ án KAN: Kolmogorov–Arnold Networks

Nhóm 2 · Lớp 24KHMT3 · 12/2026

**Giảng viên**

- Lê Hoàng Thái
- Nguyễn Thanh Tình
- Dương Thái Bảo
- Nguyễn Ngọc Đức
- Võ Thanh Lâm

Báo cáo trình bày kiến trúc KAN, cơ sở B-spline, huấn luyện LBFGS, mở rộng lưới và kết quả tái lập thu gọn Hình 3.1 của Liu và cộng sự. [Bộ kết quả và hướng dẫn tái lập](../results/README.md)

## Xuất PDF

Dùng TeX Live hoặc MiKTeX có **XeLaTeX** và **BibTeX**. Từ thư mục gốc repo trên Windows:

```powershell
powershell -ExecutionPolicy Bypass -File report/build.ps1
```

Trên Linux hoặc macOS:

```bash
cd report
bash build.sh
```

Các lệnh tạo `report/Report.pdf`. Với Overleaf, tải nội dung thư mục `report/`, chọn `main.tex` làm tài liệu chính và chọn XeLaTeX. Danh mục tham khảo dùng BibTeX.

## Mã nguồn báo cáo

| Phần | Tệp |
|---|---|
| Thông tin bìa và nhóm | [config/metadata.tex](config/metadata.tex) |
| Tóm tắt và chương 1 — Tạ Bỉnh Phong | [abstract.tex](frontmatter/abstract.tex) · [Giới thiệu và baseline](sections/tv1_introduction_related.tex) |
| Chương 2 — Trịnh Khánh Linh | [Lý thuyết và kiến trúc KAN](sections/tv2_kan_theory.tex) |
| Chương 3 — Nguyễn Trần Phương Thuý | [Huấn luyện và phân tích mã](sections/tv3_training_code.tex) |
| Chương 4 — Lâm Gia Hưng | [Thiết lập và kết quả](sections/tv4_experiments_results.tex) |
| Chương 5 — Đỗ Đăng Nhật Tiến | [Đánh giá và kết luận](sections/tv5_evaluation_conclusion.tex) |
| Phụ lục | [Đóng góp và AI](appendices/tv5_contributions_ai.tex) · [Tái lập](appendices/reproducibility.tex) |
| Tài liệu tham khảo | [references.bib](references.bib) |
