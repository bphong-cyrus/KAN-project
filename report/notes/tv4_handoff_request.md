# Checklist bàn giao TV4 sau tích hợp kết quả

Người nhận: Lâm Gia Hưng, TV4. Cập nhật 04/12/2026.
Checklist này ghi nhận tệp/mã đã kiểm tra, không thay xác nhận của thành viên
và chưa được gửi tự động tới ai.

## Gói TV3 đã đủ cho phạm vi hiện tại

- [x] CSV thật: 75 dòng, run ID duy nhất, train/val/test RMSE, tham số,
  timing, budget, seed/split, commit; 15 quỹ đạo và 55 nhóm thống kê.
- [x] KAN G=3/5/10/20/50, 200 bước/mức; mười cấu hình MLP, năm checkpoint.
- [x] Cặp 45P ở 600 outer steps đủ ba seed 42/43/44, split chung trong mỗi seed.
- [x] Môi trường thực, phạm vi timing và ghi chú máy có tải nền.
- [x] Commit base, trạng thái dirty, ZIP mã/config và 22 hash kiểm khớp.
- [x] Exporter, mean/SD ddof=1, seed/split/run ID; schema 2.1 kiểm được.
- [x] Runner/config thiếu trong cây main đã khôi phục local đúng snapshot;
  bản sao canonical CSV/JSON đã được tạo đúng nguồn.

## Phần TV4 đã xử lý

- [x] Bộ đọc 2.0/2.1 kiểm CSV/hash/manifest/snapshot, không sửa dữ liệu gốc.
- [x] Bốn hình riêng cho báo cáo, bảng cặp trọng tâm và chỉ mục run ID.
- [x] Chương 4 mục 4.1–4.7 với kết quả, phân tích, giới hạn và PDF trích.
- [x] Cảnh 3 thật, 190 giây/1080p60, manifest, phụ đề/lời đọc nháp chính thức.
- [x] Tách seed 42 tổng quan với ba seed ở bảng/kết luận, giữ kết quả bất lợi.
- [x] Kiểm tự động và kiểm ảnh PDF/video; chưa thu hoặc tạo giọng nói.

## Nội dung còn cần thành viên thực hiện

- [ ] **TV3/Thúy:** đọc lại Chương 4, xác nhận cách mô tả thiết lập, kết quả,
  biến thiên seed và timing; báo nếu có đợt chạy/CSV mới thay thế.
- [ ] **TV5/Tiến:** rà Chương 4 với Chương 5, thu lời đọc từ nội dung/phụ đề
  chính thức, đồng bộ audio–SRT và ghép ba cảnh; kiểm video hoàn chỉnh.
- [ ] **Cả nhóm:** hoàn thiện các chương còn ô trống, rà trích dẫn/phân công,
  chốt bản báo cáo và gói nộp cuối. Bản Chương 4 không thay toàn bộ báo cáo.

Không cần bổ sung kết quả để tiếp tục phạm vi hiện tại. Nếu muốn kết luận
mạnh hơn về tốc độ/độ ổn định hoặc nguyên nhân sai lệch, cần TV3 chạy đối chứng
trên máy rảnh, giữ split cố định và thêm seed/fixed-G; đây là công việc mới,
chưa được ghi thành kết quả đã làm.
