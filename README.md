# Dự đoán bệnh gan liên quan đến viêm gan C bằng Machine Learning

Ứng dụng nghiên cứu giai đoạn xơ hóa ban đầu trong HCV Egyptian Patients. Ba mô hình NumPy dùng 10 trường có đến tuần 1. Trên 277 mẫu kiểm thử, Logistic Regression (OvR) đúng 78, baseline luôn chọn Giai đoạn 4 đúng 72. Khả năng phân biệt bốn lớp còn thấp.

## Chạy trên Windows

Tại thư mục dự án, dùng môi trường đi kèm hoặc tạo môi trường Python và cài phụ thuộc. Các lệnh PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Nếu môi trường đã có đủ thư viện, chỉ cần lệnh cuối. Mở [ứng dụng](http://127.0.0.1:5000/). Trang Huấn luyện cho phép tiến/lùi qua từng bước với dữ liệu thật. Trang Dự đoán nhận nhập tay, bốc mẫu ngẫu nhiên hoặc lọc mẫu test theo giai đoạn. Thay đổi dữ liệu sẽ xóa nhãn đối chiếu. Mẫu được nhận diện bằng số dòng CSV tính cả tiêu đề.

## Tái lập

```powershell
.\.venv\Scripts\python.exe train_and_build.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=600 model.ipynb
```

Notebook cũng huấn luyện lại toàn bộ. Sau khi tạo lại bundle, khởi động lại Flask. Seed 42 áp dụng khi chia tập, tạo fold và bootstrap. Thời gian chạy thay đổi theo máy.

## Dữ liệu và mã nguồn

- Hai CSV nguyên bản nằm trong `data/`. Nguồn UCI ghi Sanaa Kamal, Mohamed ElEleimy, Doaa Hegazy và Mahmoud Nasr (2017), nộp năm 2019, CC BY 4.0. [HCV Egyptian Patients](https://doi.org/10.24432/C5989V).
- Bài nghiên cứu đi kèm của Nasr, El-Bahnasy, Hamdy và Kamal trình bày dự đoán xơ hóa bằng phương pháp không xâm lấn. [ICENCO 2017](https://doi.org/10.1109/ICENCO.2017.8289800).
- `hcv_ml/hcv_data.py` định nghĩa schema, nhãn, chia phân tầng và tiền xử lý. `hcv_ml/gan_ml.py` cài KNN, OvR và rừng cây. `train_and_build.py` chọn cấu hình và đánh giá.
- `artifacts/egyptian/` chứa bundle, phiên bản, SHA-256 CSV, phân hoạch, kết quả tất cả 44 cấu hình và hình thực nghiệm. `archive/pre_egyptian.zip` lưu phiên bản dự án trước chuyển đổi.
- [Báo cáo thực nghiệm](report.md) · [Hướng dẫn trình bày](STUDY_GUIDE.md) · [Báo cáo thay đổi](PROGRESS.md). [Bài nói theo từng phần của 17 slide](Tai_lieu_bao_cao/Bai_trinh_bay_theo_17_slide.docx). Slide chính, báo cáo và sổ tay nằm trong [thư mục báo cáo](Tai_lieu_bao_cao/).

## API

GET `/api/models` cung cấp feature_order và mã nhãn 1–4. GET `/api/dataset` trả thống kê và mẫu đầu vào; GET `/api/metrics` trả ma trận và chỉ số. POST `/api/training?model=knn` nhận tên mô hình và tái huấn luyện minh họa. POST `/api/predict` nhận JSON gồm `features` (đúng schema) và `model` (`knn`, `logistic_regression`, `random_forest` hoặc `all`). Mảng scores theo thứ tự Giai đoạn 1–4. Mã nội bộ NumPy 0–3 chỉ dùng làm chỉ số mảng. Giá trị số hữu hạn, không âm; Gender dùng mã CSV 1/2. Các điểm chưa được hiệu chỉnh thành xác suất lâm sàng.

## Mã hóa và thống nhất tên nhãn

Cột Baselinehistological staging ghi giai đoạn mô bệnh học ban đầu. CSV chỉ có các số 1–4. Tệp tiêu chí liệt kê năm mức F0:F4; phần tóm tắt của Nasr và cộng sự (2017) xác nhận mục tiêu đánh giá xơ hóa, nhưng chưa xác minh được từ toàn văn bảng ghép mã của CSV với METAVIR. Đồ án dùng tên theo số giai đoạn. [Bộ dữ liệu và tệp tiêu chí của UCI](https://doi.org/10.24432/C5989V) · [Tóm tắt bài nghiên cứu gốc](https://doi.org/10.1109/ICENCO.2017.8289800)

| Nhãn CSV | Mã mô hình | Tên tiếng Anh | Tên tiếng Việt | Tên rút gọn | Màu |
|---:|---:|---|---|---|---|
| 1 | 0 | Fibrosis Stage 1 | Giai đoạn xơ hóa gan 1 | Giai đoạn 1 | #2563EB |
| 2 | 1 | Fibrosis Stage 2 | Giai đoạn xơ hóa gan 2 | Giai đoạn 2 | #CA8A04 |
| 3 | 2 | Fibrosis Stage 3 | Giai đoạn xơ hóa gan 3 | Giai đoạn 3 | #EA580C |
| 4 | 3 | Fibrosis Stage 4 | Giai đoạn xơ hóa gan 4 | Giai đoạn 4 | #DC2626 |

Mã 0 đại diện cho giai đoạn đầu tiên trong CSV. Màu chỉ giúp phân biệt các lớp. Điểm thứ ba trong mảng thuộc giai đoạn 3.
