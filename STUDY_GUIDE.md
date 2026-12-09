# Hướng dẫn trình bày

[Bài nói theo từng phần của 17 slide, giải thích thuật ngữ ngay trong lời nói](Tai_lieu_bao_cao/Bai_trinh_bay_theo_17_slide.docx)

- **Slide 1–4.** Giới thiệu câu hỏi tuần 1, nhãn mô học 1–4, 1.385 dòng và hai nhóm biến. Giải thích vì sao grading và các lần đo theo dõi bị loại.
- **Slide 5–9.** Phân biệt số tham số thử, tham số học được và chỉ số đánh giá. KNN lưu điểm; OvR học W/b; Random Forest lưu ngưỡng, nhánh và số đếm lá. Demo trang Huấn luyện: dòng CSV 6 cho 9 láng giềng và đường đi thực qua cây 1. Chỉ số đường cong OvR đo trước mỗi lần cập nhật.
- **Slide 10.** So sánh cùng 277 dòng. KNN đúng 56, OvR đúng 78 và rừng đúng 66. Lớp đa số đúng 72. Giải thích vì sao Macro F1 khác accuracy.
- **Slide 11–13.** Có thể bốc mẫu bất kỳ hoặc lọc theo giai đoạn. Dòng 864 được cả ba mô hình nhận đúng; dòng 1318 có nhãn thật 3 nhưng cả ba đoán 4. Khi nhập tay không biết nhãn thật.
- **Slide 14–17.** OvR bỏ sót 63/67 mẫu Giai đoạn 1. Một lần chia không đủ để suy rộng. Trình bày bước kiểm định ngoài nguồn như đề xuất tương lai.

Sổ tay chi tiết gồm thuật ngữ, công thức, hướng dẫn từng slide, thách thức và 50 câu hỏi có đáp án trong `Tai_lieu_bao_cao/So_tay_bao_cao_HCV_Egyptian.docx`.

## Mã hóa và thống nhất tên nhãn

Cột Baselinehistological staging ghi giai đoạn mô bệnh học ban đầu. CSV chỉ có các số 1–4. Tệp tiêu chí liệt kê năm mức F0:F4; phần tóm tắt của Nasr và cộng sự (2017) xác nhận mục tiêu đánh giá xơ hóa, nhưng chưa xác minh được từ toàn văn bảng ghép mã của CSV với METAVIR. Đồ án dùng tên theo số giai đoạn. [Bộ dữ liệu và tệp tiêu chí của UCI](https://doi.org/10.24432/C5989V) · [Tóm tắt bài nghiên cứu gốc](https://doi.org/10.1109/ICENCO.2017.8289800)

| Nhãn CSV | Mã mô hình | Tên tiếng Anh | Tên tiếng Việt | Tên rút gọn | Màu |
|---:|---:|---|---|---|---|
| 1 | 0 | Fibrosis Stage 1 | Giai đoạn xơ hóa gan 1 | Giai đoạn 1 | #2563EB |
| 2 | 1 | Fibrosis Stage 2 | Giai đoạn xơ hóa gan 2 | Giai đoạn 2 | #CA8A04 |
| 3 | 2 | Fibrosis Stage 3 | Giai đoạn xơ hóa gan 3 | Giai đoạn 3 | #EA580C |
| 4 | 3 | Fibrosis Stage 4 | Giai đoạn xơ hóa gan 4 | Giai đoạn 4 | #DC2626 |

Mã 0 đại diện cho giai đoạn đầu tiên trong CSV. Màu chỉ giúp phân biệt các lớp. Điểm thứ ba trong mảng thuộc giai đoạn 3.

- **Label (Nhãn phân loại)**. Giá trị đích của một mẫu. Nhãn CSV của dòng 1318 là 3.
- **Class (Lớp phân loại)**. Nhóm mà mô hình có thể chọn. Có bốn lớp giai đoạn xơ hóa gan.
- **Label Encoding (Mã hóa nhãn)**. Đổi nhãn CSV sang chỉ số dùng trong NumPy. Nhãn gốc 3 thành mã 2.
- **Label Mapping (Ánh xạ nhãn)**. Bảng nối nhãn gốc, mã mô hình và tên hiển thị. Cùng một dòng ánh xạ dùng cho cả ba thuật toán.
- **Label Decoding (Giải mã nhãn)**. Tra mã dự đoán để lấy lại giai đoạn. Mã 2 hiển thị Giai đoạn xơ hóa gan 3.
- **Standardization (Chuẩn hóa thang đo)**. Trừ trung bình rồi chia độ lệch chuẩn của đặc trưng. Chỉ áp dụng cho X; y giữ mã nguyên 0–3.
- **Histological Staging (Phân giai đoạn mô bệnh học)**. Đánh giá giai đoạn trên mẫu mô. CSV ghi kết quả ban đầu làm nhãn đối chiếu.
