# Phạm vi đồ án

Tên đăng ký: **Dự đoán bệnh gan liên quan đến viêm gan C bằng Machine Learning**. Đại học Duy Tân, ngành Khoa học máy tính, GVHD Nguyễn Dũng.

Đích là cột `Baselinehistological staging` của HCV Egyptian Patients, mã CSV 1–4. Cột Baselinehistological staging ghi giai đoạn mô bệnh học ban đầu. CSV chỉ có các số 1–4. Tệp tiêu chí liệt kê năm mức F0:F4; phần tóm tắt của Nasr và cộng sự (2017) xác nhận mục tiêu đánh giá xơ hóa, nhưng chưa xác minh được từ toàn văn bảng ghép mã của CSV với METAVIR. Đồ án dùng tên theo số giai đoạn. Ước lượng nhãn mô học ban đầu khi đã có xét nghiệm tuần 1; chưa xác minh ngày lấy mẫu riêng cho từng người.

## Hợp đồng thí nghiệm

1. Giữ nguyên hai CSV từ ZIP. Chuẩn hóa tên cột và lỗi chính tả khi đọc. Mode cho mã phân loại, trung vị cho số, Z-score học riêng ở phần học của mỗi fold.
2. Phân tầng 80/20 với seed 42. Phân bổ phần dư theo phần thập phân lớn nhất để đúng 277 mẫu test. CV 5 fold chỉ trên 1.108 dòng train.
3. Nhóm A gồm Age, Gender, BMI, WBC, RBC, HGB, Plat, AST 1, ALT 1 và RNA Base. Nhóm B có thêm bảy triệu chứng. Loại các biến sau tuần 1 và grading mô học. Mã số 1/2 giữ nguyên khi nguồn không xác minh ánh xạ chữ.
4. Thử ba thuật toán NumPy trên dữ liệu gốc. Trong từng nhóm, chọn cấu hình mỗi họ theo trung bình Macro F1. Chọn bộ biến chung bằng trung bình ba điểm thắng và ưu tiên nhóm đơn giản trong biên 0,01. Không dùng test để điều chỉnh lưới hay thêm ROS.
5. Artifact phải mang phiên bản uci503-week1-v1, checksum CSV, thứ tự cột, bộ tiền xử lý và đủ ba mô hình. API dự đoán trả nhãn công khai 1–4. Demo huấn luyện không thay đổi bundle.
6. Đánh giá có baseline, per-class P/R/F1, Macro/weighted F1, balanced accuracy, MAE giai đoạn, tỷ lệ nằm trong ±1, confusion matrix. Dùng kết quả thực nghiệm dù điểm thấp.
7. Bàn giao notebook, trang Flask, báo cáo và sổ tay, 17 slide có ghi chú cùng ảnh chụp từ giao diện chạy thực tế. Không dùng kết quả để chẩn đoán.
