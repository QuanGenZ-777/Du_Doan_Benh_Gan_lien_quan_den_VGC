# Kết quả thực nghiệm HCV Egyptian Patients

## Dữ liệu và cách chọn cấu hình

UCI 503 gồm 1.385 dòng, không trùng nguyên dòng và không ô trống. Bốn lớp có 336/332/355/362 mẫu. Học 1.108 dòng và test 277 dòng. Không dùng ROS hay bootstrap cân bằng. Trong CV, nhóm 10 biến đạt 0,2510, nhóm 17 biến đạt 0,2552 theo trung bình điểm thắng của ba họ. Chọn nhóm 10 biến theo biên 0,01 đã đặt trong train_and_build.py.

## Kiểm định chéo

|Mô hình|Cấu hình|5 fold Macro F1|Trung bình ± SD|
|---|---|---|---|
|knn|{'k': 9, 'weighted': False}|0.2763, 0.2615, 0.2728, 0.1981, 0.3249|0.2667 ± 0.0406|
|logistic_regression|{'rate': 0.1, 'iterations': 600, 'l2': 0.01}|0.2310, 0.2600, 0.2725, 0.2185, 0.2580|0.2480 ± 0.0200|
|random_forest|{'n_estimators': 40, 'max_depth': 8, 'min_samples_leaf': 2, 'min_samples_split': 4, 'max_features': 4}|0.2429, 0.2682, 0.2213, 0.2298, 0.2286|0.2382 ± 0.0165|

## Kiểm thử

|Mô hình|Accuracy|Macro P|Macro R|Macro F1|Weighted F1|MAE|Trong ±1|
|---|---:|---:|---:|---:|---:|---:|---:|
|baseline|0.2599|0.0650|0.2500|0.1032|0.1072|1.4657|0.5162|
|knn|0.2022|0.2021|0.2035|0.2017|0.2008|1.3466|0.5740|
|logistic_regression|0.2816|0.2572|0.2783|0.2609|0.2631|1.2022|0.6390|
|random_forest|0.2383|0.2422|0.2368|0.2368|0.2377|1.3285|0.6029|

OvR đạt điểm test cao nhất nhưng chỉ đúng hơn baseline 6/277 dòng. Recall thấp nhất ở Giai đoạn 1 (4/67). Không có kiểm định khẳng định chênh lệch có ý nghĩa. Bảng dưới là precision / recall / F1, tính riêng từng lớp.

|Mô hình|Giai đoạn 1|Giai đoạn 2|Giai đoạn 3|Giai đoạn 4|
|---|---|---|---|---|
|baseline|0.000 / 0.000 / 0.000|0.000 / 0.000 / 0.000|0.000 / 0.000 / 0.000|0.260 / 1.000 / 0.413|
|knn|0.205 / 0.254 / 0.227|0.235 / 0.239 / 0.237|0.152 / 0.141 / 0.146|0.217 / 0.181 / 0.197|
|logistic_regression|0.129 / 0.060 / 0.082|0.313 / 0.313 / 0.313|0.278 / 0.282 / 0.280|0.308 / 0.458 / 0.369|
|random_forest|0.160 / 0.179 / 0.169|0.312 / 0.224 / 0.261|0.209 / 0.197 / 0.203|0.287 / 0.347 / 0.314|

![Ma trận nhầm lẫn](artifacts/egyptian/confusion.png)

Các nhãn gần cân bằng nhưng độ phân biệt ở mốc tuần 1 còn thấp. Thống kê và tương quan toàn bộ CSV chỉ dùng mô tả sau khi chốt. Chưa có kiểm định ngoài nguồn. Gói học, các thống kê và SHA-256 nhất quán với artifacts/egyptian/run_info.json.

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
