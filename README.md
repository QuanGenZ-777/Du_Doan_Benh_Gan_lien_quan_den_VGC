# Dự đoán bệnh gan liên quan đến viêm gan C bằng Machine Learning

Đồ án so sánh KNN, Logistic Regression One-vs-Rest và Random Forest tự viết bằng NumPy. Flask cung cấp giao diện tiếng Việt để khám phá dữ liệu, nhập một mẫu và so sánh điểm từng lớp. Không lưu thông tin người nhập.

## Chạy demo

Tại thư mục dự án trên Windows, nếu đã có môi trường của dự án:

```powershell
.\.venv\Scripts\python.exe app.py
```

Trên máy mới, tạo môi trường trước bằng `python -m venv .venv` rồi chạy `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. Phiên bản Python đã kiểm thử là 3.15.

Mở [demo local](http://127.0.0.1:5000/). Trong **Huấn luyện**, chọn một thuật toán để fit trên train và xem các điểm dữ liệu theo nhãn. Trong **Dự đoán**, chọn nhóm, bấm **Điền mẫu UCI** rồi **Chạy dự đoán** để đối chiếu từng thuật toán với nhãn gốc. Bấm Ctrl+C trong terminal để dừng.

## Học và trình bày theo thứ tự nào?

| Câu hỏi | Đọc hoặc chạy |
|---|---|
| Dự đoán cái gì? Dữ liệu được chia thế nào? | Phần đầu của `model.ipynb` và các hàm `prepare`, `split`, `folds` trong `hcv_ml/hcv_data.py`. |
| Ba thuật toán học gì? | `hcv_ml/gan_ml.py`: KNN lưu mẫu, Logistic OvR cập nhật trọng số, Random Forest xây cây qua các lần bootstrap. Dùng ví dụ nhỏ trong notebook để theo dõi từng thuật toán. |
| Làm sao chọn mô hình và tránh rò rỉ? | `hcv_ml/imbalance.py` và `train_and_build.py`: chỉ fit tiền xử lý và lấy mẫu lại trên phần train của từng fold, chọn cấu hình bằng macro F1 validation. |
| Kết quả có ý nghĩa gì? | Đọc ma trận nhầm lẫn trong [báo cáo](report.md), rồi luyện giải thích bằng [hướng dẫn bảo vệ](STUDY_GUIDE.md). |

## Tái lập và kiểm thử

Các lệnh dưới dùng Python của môi trường dự án. Có thể thay `python` bằng `.\.venv\Scripts\python.exe`.

```powershell
python -m notebook model.ipynb
python -m unittest discover -s tests -v
```

Trong notebook, chọn **Restart Kernel and Run All Cells** để chạy toàn bộ. Riêng ô cuối minh họa hội tụ Logistic có thể chạy độc lập. Để tái lập thí nghiệm bằng dòng lệnh:

```powershell
python -m hcv_ml.imbalance
python train_and_build.py
```

Lệnh đầu chấm lại 14 cấu hình trên năm fold đã lưu. Lệnh sau fit ba cấu hình được chọn và ghi lại artifact triển khai. Khởi động lại Flask để tải bundle vừa tạo. Khi chỉ muốn học hoặc thử dự đoán, có thể dùng ngay bundle đi kèm.

## Dữ liệu và kết quả

Lichtinghagen, Klawonn và Hoffmann (2020), [HCV Data, UCI 571](https://doi.org/10.24432/C5D612), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). File hcvdat0.csv từ ZIP được giữ nguyên nội dung trong data/hcv_data.csv. Có 615 dòng, loại 7 mẫu nghi ngờ, giữ 608 mẫu. Nhãn 0 = người hiến máu (533), 1 = viêm gan (24), 2 = xơ hóa gan (21), 3 = xơ gan (30). Age dùng năm, Sex dùng f/m. Thang đo xét nghiệm theo CSV, đơn vị xét nghiệm chưa được xác minh từ bảng biến UCI.

| Mô hình | CV macro F1 ± SD | Test macro F1 | Test accuracy |
|---|---:|---:|---:|
| KNN · ROS 35% | 0,6056 ± 0,1481 | 0,5373 | 0,9016 |
| Logistic OvR · ROS 15% | 0,6734 ± 0,0725 | 0,6649 | 0,9426 |
| Random Forest · Balanced Bootstrap | 0,6794 ± 0,0464 | 0,6856 | 0,9508 |
| Lớp đa số | — | 0,2336 | 0,8770 |

Có 486 mẫu train và 122 mẫu test. Nhãn 0 biểu thị tương đồng nhóm hiến máu và không loại trừ bệnh hoặc nhiễm HCV. Các lớp không thể hiện tiến triển bắt buộc. Kết quả được dự đoán bằng mô hình Machine Learning, chỉ phục vụ mục đích nghiên cứu và không thay thế chẩn đoán y khoa.

## File và API của demo

- `data/hcv_data.csv` là CSV gốc; `artifacts/initial/` giữ kết quả nghiên cứu ban đầu. `artifacts/imbalance.json` chứa các lượt so sánh, `run_info.json` ghi cấu hình và chỉ số, `hcv.pkl` chứa ba mô hình cùng bộ tiền xử lý.
- `app.py`, `templates/` và `static/` phục vụ giao diện. GET /api/models, /api/dataset và /api/metrics trả thông tin đã lưu. POST /api/training?model=knn (hoặc logistic_regression, random_forest) huấn luyện mô hình minh họa trong bộ nhớ.
- POST /api/predict nhận JSON gồm `features` với đủ 12 thuộc tính và `model` là knn, logistic_regression, random_forest hoặc all. Sex dùng f/m. Kết quả trả bốn điểm theo thứ tự lớp 0–3. API trả 400 khi đầu vào sai, 503 khi thiếu bundle.
- `tests/` chứa các bài kiểm thử. `PROJECT_SPEC.md`, `PLAN.md` và `PROGRESS.md` lưu phạm vi và nhật ký nghiệm thu.

Mã dùng chung nằm trong `hcv_ml/`: `hcv_data.py` xử lý dữ liệu, `gan_ml.py` cài thuật toán, `imbalance.py` chạy nghiên cứu mất cân bằng, và `bundle.py` đọc bundle cũ lẫn mới. Các điểm vào `app.py`, `train_and_build.py` và `model.ipynb` vẫn ở thư mục gốc.
