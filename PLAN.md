# Trình tự tái lập thí nghiệm

1. Đọc nguồn UCI, đối chiếu tiêu chí rời rạc hóa với CSV nguyên bản.
2. Kiểm tra 29 cột, nhãn, ô trống, dòng trùng, min/max, số 0 và số 5. Chốt mốc tuần 1.
3. Chia phân tầng và thử hai nhóm biến trên 5 fold train. Chốt nhóm và tham số trước khi đo test.
4. Fit lại ba mô hình, tạo artifact, đối chiếu API và chạy tất cả kiểm thử.
5. Chạy notebook từ đầu, thao tác từng chức năng trên trình duyệt, chụp kết quả thật.
6. Đối chiếu các số liệu trong PowerPoint và hai tài liệu Word với run_info.json; render từng trang.

Xem PROGRESS.md để tra những gì đã hoàn thành và các giới hạn còn lại.
