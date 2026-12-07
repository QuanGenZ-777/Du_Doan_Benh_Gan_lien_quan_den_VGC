# Dự đoán bệnh gan và phân loại giai đoạn xơ hóa gan

Đồ án cài đặt Logistic Regression đa lớp, KNN (k=7) và Random Forest CART bằng Python thuần, sau đó đánh giá riêng trên ILPD (nhị phân) và HCV Egyptian (4 lớp). Script huấn luyện chỉ import bốn module chuẩn: `csv`, `math`, `random`, `json`. Không dùng NumPy, pandas, SciPy, scikit-learn hoặc thư viện xử lý dữ liệu/ML khác.

> Đây là mã nguồn phục vụ học tập, không phải công cụ chẩn đoán hay tư vấn điều trị.

## Thành phần

- [train_and_build.py](./train_and_build.py): huấn luyện đủ 6 mô hình, in metric và tự sinh dashboard độc lập.
- [dashboard.html](./dashboard.html): dashboard sinh ra, nhúng `const MODEL_DATA = ...` trực tiếp; mở được bằng `file://`.
- [report.md](./report.md): nội dung báo cáo, công thức, kết quả và thảo luận.
- [test_gan_ml.py](./test_gan_ml.py): kiểm thử đơn vị.

## Cách chạy

Mở terminal tại thư mục chứa ba CSV:

```powershell
python train_and_build.py
```

Lệnh cần ba CSV trong working directory và ghi `dashboard.html` vào cùng thư mục. Mở trực tiếp file này bằng trình duyệt; CDN Tailwind CSS và Chart.js cần có kết nối Internet. Dữ liệu mô hình/metrics đã nhúng nên dashboard không gọi `fetch()` và không cần server.

Kết quả luôn dùng seed 42, stratified 80/20. Script in Accuracy, Macro-Precision, Macro-Recall, Macro-F1 và confusion matrix cho cả sáu mô hình. Random Forest có 15 cây, độ sâu tối đa 5; feature importance là tỷ lệ tần suất đặc trưng dùng chia nút.

## Diễn giải sử dụng

Dashboard có đúng bốn tab: tổng quan, đánh giá, form ILPD và form HCV. Tên đặc trưng, giai đoạn bệnh và thuật toán hiển thị bằng tiếng Việt; tên cột gốc vẫn được giữ bên trong để bảo đảm thứ tự đầu vào không đổi. Mỗi form có nút điền một mẫu thực thuộc từng lớp; giao diện ghi rõ nhãn thật của mẫu và cho biết xác suất F1–F4 là các khả năng của cùng một mẫu, không phải các mẫu khác nhau. Khi sửa giá trị, kết quả cũ được xóa cho tới lần chạy dự đoán tiếp theo. Kết quả không được sử dụng cho quyết định y khoa.
