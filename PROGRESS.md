# Báo cáo thay đổi sang HCV Egyptian Patients

## Dữ liệu và nhãn

Cột Baselinehistological staging ghi giai đoạn mô bệnh học ban đầu. CSV chỉ có các số 1–4. Tệp tiêu chí liệt kê năm mức F0:F4; phần tóm tắt của Nasr và cộng sự (2017) xác nhận mục tiêu đánh giá xơ hóa, nhưng chưa xác minh được từ toàn văn bảng ghép mã của CSV với METAVIR. Đồ án dùng tên theo số giai đoạn.

| Nhãn CSV | Mã mô hình | Tên tiếng Anh | Tên tiếng Việt | Tên rút gọn | Màu |
|---:|---:|---|---|---|---|
| 1 | 0 | Fibrosis Stage 1 | Giai đoạn xơ hóa gan 1 | Giai đoạn 1 | #2563EB |
| 2 | 1 | Fibrosis Stage 2 | Giai đoạn xơ hóa gan 2 | Giai đoạn 2 | #CA8A04 |
| 3 | 2 | Fibrosis Stage 3 | Giai đoạn xơ hóa gan 3 | Giai đoạn 3 | #EA580C |
| 4 | 3 | Fibrosis Stage 4 | Giai đoạn xơ hóa gan 4 | Giai đoạn 4 | #DC2626 |

## Phạm vi thay đổi so với bản lưu trước chuyển đổi

- Đã sửa phần dữ liệu, mô hình và thí nghiệm trong `hcv_ml/hcv_data.py`, `hcv_ml/gan_ml.py`, `hcv_ml/imbalance.py`, `imbalance.py`, `train_and_build.py` và `model.ipynb`.
- Đã cập nhật Flask, biểu mẫu, nhãn, mô phỏng từng bước và hiển thị kết quả trong `app.py`, `templates/index.html`, `static/script.js`, `static/training.js`, `static/training_plots.js` và `static/train_points.js`.
- Đã sửa `tests/test_hcv.py`, `tests/test_imbalance.py`, `README.md`, `PROJECT_SPEC.md`, `PLAN.md`, `STUDY_GUIDE.md`, `report.md` và `PROGRESS.md`.
- Giữ nguyên `static/style.css`, `requirements.txt`, `hcv_ml/bundle.py`, `hcv_ml/__init__.py`, `.gitignore`. Bản sao trước chuyển đổi nằm ở `archive/pre_egyptian.zip`.
- Thêm `data/HCV-Egy-Data.csv` và `data/Discretization-Criteria.csv`. Kết quả riêng trong `artifacts/egyptian/` gồm bundle, metadata, bảng điểm, thống kê mô tả, tương quan, biểu đồ phân phối, loss và ma trận nhầm lẫn. Flask chỉ đọc bundle từ thư mục phiên bản mới.
- Ba bản nộp mới trong `Tai_lieu_bao_cao/` có tên kết thúc bằng `HCV_Egyptian` (PowerPoint, Word báo cáo và Word sổ tay). Đã dọn các bản Office cũ, CSV cũ và các artifact cũ khỏi thư mục làm việc. Bản lưu trước chuyển đổi vẫn chứa các tệp lịch sử.

## Quyết định thực nghiệm

Mốc thông tin là tuần 1. Nhóm A dùng Age, Gender, BMI, WBC, RBC, HGB, Plat, AST 1, ALT 1 và RNA Base. Nhóm B thêm Fever, Nausea/Vomiting, Headache, Diarrhea, Fatigue & generalized bone ache, Jaundice và Epigastric pain. Loại Baseline histological Grading vì cần thông tin mô học, cùng ALT4, ALT 12, ALT 24, ALT 36, ALT 48, ALT after 24 w, RNA 4, RNA 12, RNA EOT và RNA EF vì đến sau thời điểm dự đoán. Baselinehistological staging là nhãn đích.

Tỷ lệ lớp đông nhất so với ít nhất là 362/332 ≈ 1,09. Trong bản cũ, ROS 35% hoặc 15% đặt số mẫu tối thiểu của mỗi lớp bằng tỷ lệ tương ứng của lớp đông nhất, bằng cách lấy lặp mẫu huấn luyện nếu thiếu. Trong tập mới, ngay cả lớp ít nhất cũng đã vượt cả hai mốc. Ba thuật toán học trên phân bố gốc. Random Forest lấy bootstrap riêng cho mỗi cây.

Với seed 42, giữ riêng 277 mẫu kiểm thử và dùng 1.108 mẫu cho CV phân tầng 5 fold. Trong mỗi fold, học tham số tiền xử lý từ phần học của fold. Thử 44 cặp nhóm biến và cấu hình (220 lượt fit). Trung bình Macro F1 của cấu hình tốt nhất từng họ đạt 0,2510 ở A và 0,2552 ở B. Theo ngưỡng chênh lệch 0,01, chọn A cho cả ba thuật toán.

| Mô hình | Cấu hình chốt | Đúng / 277 | Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| Luôn chọn Giai đoạn 4 | Lớp đông nhất trên train | 72 | 25,99% | 0,1032 |
| KNN | 9 láng giềng, phiếu đều | 56 | 20,22% | 0,2017 |
| Logistic Regression (OvR) | Tốc độ học 0,1, 600 vòng, L2 bằng 0,01 | 78 | 28,16% | 0,2609 |
| Random Forest | 40 cây, độ sâu 8, thử 4 biến/nút, tối thiểu 4 mẫu để chia và 2 mẫu/lá | 66 | 23,83% | 0,2368 |

## Kiểm tra và giới hạn

- Đã chạy huấn luyện bằng script, thực thi notebook và chạy 17 kiểm thử. Flask phục vụ năm trang với phiên bản `uci503-week1-v1`. Demo đúng dùng dòng CSV 864, demo sai dùng dòng 1318. Cả ba dự đoán Giai đoạn 4 cho hai dòng, nhãn thực lần lượt là 4 và 3.
- Đã xuất và kiểm tra bố cục 17 slide, 11 trang báo cáo và 12 trang sổ tay bằng Office. Mỗi slide có ghi chú thuyết trình. Sổ tay có 50 câu hỏi phản biện.
- Logistic Regression (OvR) đúng hơn mốc so sánh 6 mẫu và chỉ nhận đúng 4/67 mẫu Giai đoạn 1. Một lần chia test chưa đủ kết luận chênh lệch có ý nghĩa. Chưa có tập bệnh nhân độc lập để kiểm định.
- Nguồn chưa xác nhận đầy đủ các đơn vị, chiều ánh xạ mã 1/2 cho giới tính và triệu chứng, hay ý nghĩa lâm sàng của các giá trị RNA bằng 5 lặp lại. Giữ mã gốc và ghi nhận giới hạn. Các điểm do ứng dụng trả về chưa được hiệu chỉnh thành xác suất lâm sàng.

## Mã hóa và thống nhất tên nhãn

Cấu hình dùng chung trong `hcv_ml/labels.py` định nghĩa nhãn CSV, mã NumPy, tên Việt, tên Anh, tên rút gọn và màu. Dữ liệu nguồn giữ nguyên. API dự đoán trả riêng `model_code`, `label` (nhãn CSV), `label_text` và `scores` theo thứ tự giai đoạn 1–4.

- Mã nguồn đã sửa: `hcv_ml/hcv_data.py`, `app.py`, `train_and_build.py`, `templates/index.html`, `static/script.js`, `static/training.js`, `static/train_points.js`, `static/style.css`, `tests/test_hcv.py`. Thêm `hcv_ml/labels.py`. Phần vẽ trong `static/training_plots.js` nhận bảng màu và tên qua dữ liệu chung.
- Tài liệu đã sửa: `model.ipynb`, `README.md`, `report.md`, `STUDY_GUIDE.md`, `PROJECT_SPEC.md`, `PROGRESS.md`. Hai tài liệu Word cập nhật nhãn và bản PowerPoint dùng bố cục nhóm đã chỉnh hiện nằm trong [thư mục báo cáo](Tai_lieu_bao_cao/).
- Notebook đã chạy lại và xuất bộ kết quả trong `artifacts/egyptian/`: `hcv.pkl`, `run_info.json`, `metrics.csv`, `descriptive.csv`, `correlation.csv`, `confusion.png`, `boxplots.png`, `histograms.png`, `correlation.png`, `comparison.png`, `loss.png`.
- 19 kiểm thử đạt. Kiểm tra riêng thứ tự điểm và tính lại ma trận nhầm lẫn từ 277 mẫu test cho cả ba mô hình. Chrome đã chạy cả bốn bộ lọc, đối chiếu nhãn thật với dự đoán, kiểm tra thứ tự thanh điểm và xác nhận mã 2 hiển thị thành Giai đoạn xơ hóa gan 3. Office đã mở và xuất 17 slide, 12 trang báo cáo và 13 trang sổ tay.
