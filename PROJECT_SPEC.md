# PROJECT_SPEC.md — Đặc tả và lộ trình triển khai đồ án

## 1. Mục tiêu và phạm vi cố định
- Tên đề tài: **Dự đoán bệnh gan liên quan đến viêm gan C bằng Machine Learning**.
- Đồ án ML cơ bản, ưu tiên code dễ đọc, dễ giải thích khi bảo vệ; chú thích tiếng Việt cho công thức và bước quan trọng.
- Một dataset HCV Data, phân loại đa lớp, 4 nhãn; ba mô hình: Logistic Regression (One-vs-Rest), KNN, Random Forest.
- Tự lập trình 100% thuật toán, tiền xử lý, chia tập, đánh giá và kiểm định bằng NumPy/Pandas và thư viện chuẩn Python. Không dùng sklearn, scipy, TensorFlow, PyTorch, imbalanced-learn hoặc mô hình có sẵn.
- Matplotlib cho biểu đồ; Jupyter Notebook (.ipynb) cho nghiên cứu và huấn luyện; Flask + HTML/CSS/JavaScript thuần cho demo web. Không database, tài khoản, chatbot, deep learning hoặc dataset bổ sung.

## 2. Quy tắc triển khai dự án
1. Kiểm tra cây thư mục, git status, README, dữ liệu và code hiện có trước khi sửa. Tái sử dụng cấu trúc phù hợp, không ghi đè công việc người dùng. Sao lưu có thể khôi phục trước thay đổi lớn; không tự push hoặc commit nếu chưa được yêu cầu. Được xóa dataset không sử dụng sau khi xác minh nội dung; bảo toàn HCV Data chính thức.
2. Tìm HCV Data trong folder, kể cả ZIP; kiểm tra tên cột, kiểu, nhãn, số mẫu, thiếu, trùng và nguồn/đơn vị nếu có tài liệu. Không tải dataset khác hoặc bịa dữ liệu nếu thiếu; báo blocker và tiếp tục phần độc lập có thể làm.
3. Tạo PLAN.md với checklist theo các giai đoạn bên dưới, cập nhật sau mỗi giai đoạn. Thực hiện tuần tự đến khi đạt tiêu chí hoàn thành; không chỉ đưa kế hoạch rồi dừng. Ghi các quyết định, lỗi, kết quả thực tế và phần chưa hoàn thành vào PROGRESS.md.
4. Chạy kiểm thử sau mỗi phần; sửa lỗi trước khi chuyển tiếp. Không giả lập kết quả huấn luyện. Nếu môi trường thiếu dependency hoặc quyền, ghi lệnh cần chạy và giới hạn xác minh.
5. Không tự ý thay đổi phạm vi, nhãn, thuật toán, thư viện. Các mặc định kỹ thuật dưới đây có thể điều chỉnh dựa trên validation, phải ghi lý do.

## 3. Dataset và hợp đồng dữ liệu
Dataset dự kiến 615 dòng gốc, 608 dòng sau loại nhóm nghi ngờ (trước xử lý khác). Đây là số tham chiếu cần xác minh trên file thực tế, không hard-code số lượng.

| Cột | Ý nghĩa | Đơn vị dự kiến (xác minh tài liệu gốc) |
|---|---|---|
| Age | Tuổi | năm |
| Sex | Giới tính | f/m |
| ALB | Albumin | g/L |
| ALP | Phosphatase kiềm | U/L |
| ALT | Alanine aminotransferase | U/L |
| AST | Aspartate aminotransferase | U/L |
| BIL | Bilirubin | µmol/L |
| CHE | Cholinesterase | kU/L |
| CHOL | Cholesterol | mmol/L |
| CREA | Creatinine | µmol/L |
| GGT | Gamma-glutamyl transferase | U/L |
| PROT | Protein toàn phần | g/L |

Cột đích Category; bỏ cột chỉ số dòng như Unnamed: 0 nếu có. Không đưa nhãn vào X. Thứ tự feature cố định như bảng. Mã hóa Sex f=0, m=1 (ghi rõ mapping); không suy diễn giá trị lạ.

| Nhãn gốc | Mã | Nội dung hiển thị | Số mẫu tham chiếu |
|---|---|---|---|
| 0=Blood Donor | 0 | Không phát hiện dấu hiệu bệnh gan liên quan đến HCV theo mô hình | 533 |
| 0s=suspect Blood Donor | loại bỏ | Nhóm nghi ngờ | 7 |
| 1=Hepatitis | 1 | Dự đoán viêm gan | 24 |
| 2=Fibrosis | 2 | Dự đoán xơ hóa gan | 21 |
| 3=Cirrhosis | 3 | Dự đoán xơ gan | 30 |

Nhãn 0 chỉ có nghĩa tương đồng nhóm người hiến máu, không loại trừ bệnh hay nhiễm HCV. Các lớp không phải một thang tiến triển bắt buộc. Hiển thị lưu ý này cạnh kết quả, cùng cảnh báo demo nghiên cứu không thay thế chẩn đoán. Không đưa khuyến nghị điều trị.

## 4. Cấu trúc đề xuất (điều chỉnh theo repo hiện có)
```text
project/
  PROJECT_SPEC.md
  README.md
  PLAN.md
  PROGRESS.md
  requirements.txt
  data/hcv_data.csv
  model.ipynb
  algorithms/
    __init__.py
    logistic_regression.py
    knn.py
    decision_tree.py
    random_forest.py
  utils/
    __init__.py
    preprocessing.py
    data_split.py
    metrics.py
  report.md
  artifacts/
  tests/
  templates/
    index.html
    prediction.html
    evaluation.html
  static/
    style.css
    script.js
  train_and_build.py
  app.py
```
Notebook phải chứa giải thích công thức, ví dụ và thực nghiệm thật; import module .py dùng chung với Flask để tránh hai phiên bản thuật toán. train_and_build.py là entrypoint tái lập cùng pipeline, không thay thế notebook. Dùng pathlib, đường dẫn tương đối từ project root; không phụ thuộc đường dẫn máy cá nhân.

## 5. Lộ trình thực hiện

### Giai đoạn 1 — EDA
- Đọc CSV, kiểm tra schema, thống kê mô tả, phân bố nhãn, thiếu, trùng, giá trị bất thường, tương quan; lưu biểu đồ Matplotlib và bảng thống kê.
- Xác minh nhóm nghi ngờ và mapping nhãn; kiểm tra trùng feature và nhãn mâu thuẫn. Không xóa outlier chỉ vì chỉ số cao; ghi chính sách xử lý. Giữ dữ liệu gốc bất biến.
- Hoàn thành khi phần EDA trong model.ipynb chạy được và có báo cáo số liệu thực.

### Giai đoạn 2 — Tiền xử lý
- Bỏ nhóm nghi ngờ, cột ID; kiểm tra nhãn hợp lệ, mã hóa Sex. Xử lý bản ghi trùng có căn cứ; ngăn mẫu trùng lọt qua train/test (loại trùng chính xác hoặc chia theo nhóm).
- Tự viết stratified split 80/20, seed 42; bảo đảm đủ bốn lớp ở hai tập, lưu index để cả ba mô hình dùng chung. Không dùng test để chọn feature, tham số hay ngưỡng.
- Điền thiếu numeric bằng median học trên train; Sex thiếu xử lý bằng mode train hoặc chính sách rõ ràng. Standardization z=(x-mean)/std, std=0 thay bằng 1. Fit chỉ trên train, áp dụng lại cho validation/test. KNN và LR dùng chuẩn hóa; RF có thể dùng dữ liệu đã điền thiếu không chuẩn hóa.
- Mất cân bằng: baseline không cân bằng trước; thử trọng số lớp cho LR/RF hoặc oversampling ngẫu nhiên bằng NumPy trên train của từng fold; KNN có thể thử distance-weighted vote. Không oversample trước khi chia. Chọn theo macro F1, không theo test.
- Lưu feature order, mapping, median, mean/std và split metadata. Kiểm thử dữ liệu thiếu, cột hằng, shape và tính tái lập.

### Giai đoạn 3 — KNN
- API fit(X,y), predict(X), predict_proba(X); validate k, shape, labels.
- Euclidean d=sqrt(sum((x-xi)^2)); tùy chọn Manhattan; argsort hoặc argpartition chọn k; bincount bỏ phiếu 4 lớp. Tie-break xác định (ví dụ lớp nhỏ nhất); xử lý khoảng cách 0 khi weighted voting.
- Tỷ lệ phiếu theo lớp là điểm dự đoán, không phải xác suất lâm sàng. Thử k=3,5,7,9 trên validation.
- Phần KNN trong model.ipynb giải thích và chạy ví dụ nhỏ, huấn luyện, kiểm thử bằng mẫu tự tạo có đáp án biết trước.

### Giai đoạn 4 — Logistic Regression OvR
- Bốn bộ phân loại nhị phân, y_c=(y==c). z=Xw+b; sigmoid ổn định số học; binary cross entropy với clipping; gradient dw=X.T@(p-y)/n, db=mean(p-y); cập nhật w,b bằng gradient descent. Nếu dùng trọng số, chuẩn hóa gradient/loss theo tổng trọng số; có thể thêm L2 không phạt bias.
- predict chọn argmax bốn điểm sigmoid. Các điểm OvR không nhất thiết cộng thành 1; nếu chuẩn hóa để hiển thị, gọi là điểm tương đối, không tuyên bố calibrated probability.
- Thử learning rate 0.01,0.05,0.1; iterations 500–2000, L2 nhỏ tùy validation; theo dõi loss và kiểm tra NaN/Inf. Phần Logistic Regression trong model.ipynb có công thức, biểu đồ loss, kiểm thử gradient hoặc bài toán nhỏ.

### Giai đoạn 5 — Decision Tree và Random Forest
- Decision Tree là thành phần nội bộ, không tính mô hình nghiên cứu thứ tư. Gini=1-sum(p_c^2); weighted impurity của hai nhánh; tìm ngưỡng giữa các giá trị khác nhau, chọn split có gain tốt nhất. Xử lý lá thuần, max_depth, min_samples_split, min_samples_leaf, không còn gain; lưu phân bố lớp tại lá; tránh đệ quy vô hạn.
- Random Forest: bootstrap n mẫu có hoàn lại cho mỗi cây, chọn ngẫu nhiên tập feature tại MỖI nút (mặc định sqrt(d)); dùng RNG seed tái lập. Tổng hợp majority vote, tie-break nhất quán; predict_proba là tỷ lệ phiếu cây (ghi rõ). Không dùng thư viện cây có sẵn.
- Thử n_estimators=20,50,100; max_depth=3,5,8; min_samples_leaf=1,3,5 bằng tập ứng viên nhỏ để tránh thời gian quá lớn. Tối ưu tìm split nếu cần nhưng ưu tiên dễ hiểu. Phần Random Forest trong model.ipynb minh họa Gini, một cây, bootstrap, bỏ phiếu; kiểm thử trường hợp lá thuần và nhiều lớp.

### Giai đoạn 6 — Đánh giá và lựa chọn mô hình
- Tự viết stratified 5-fold CV trên TRAIN (giảm số fold nếu lớp ít không đủ), fit preprocessing riêng từng fold. Cùng fold cho ba thuật toán. Chọn cấu hình theo macro F1 trung bình, báo mean/std. Sau chọn tham số, fit lại trên toàn bộ train rồi đánh giá test một lần.
- Tự tính confusion matrix 4x4 (hàng thật, cột dự đoán), accuracy, precision/recall/F1 từng lớp, macro F1, balanced accuracy, support; xử lý chia 0. Có baseline luôn chọn lớp đa số. Không chỉ báo accuracy; không cam kết đạt 90/95%.
- Lưu metrics JSON/CSV, confusion matrix, biểu đồ so sánh, tham số và seed; phần đánh giá trong model.ipynb trình bày hạn chế số mẫu bệnh ít, lệch lớp, không có kiểm định ngoài, không suy diễn hiệu quả lâm sàng. Không bịa số liệu.

### Giai đoạn 7 — Lưu và triển khai mô hình
- Lưu ba mô hình, preprocessor, mapping, metadata schema và metrics. Ưu tiên JSON/NPZ hoặc pickle nội bộ từ class định nghĩa trong module import được; không pickle class chỉ tồn tại trong notebook __main__. Chỉ tải pickle tin cậy do dự án tạo; không nhận file mô hình từ web.
- Flask tải artifact khi khởi động hoặc lazy-load; không huấn luyện lại mỗi request. Nếu thiếu artifact, trả lỗi rõ ràng và hướng dẫn chạy train_and_build.py.
- Kiểm thử kết quả trước/sau lưu giống nhau, pipeline web giống pipeline test.

### Giai đoạn 8 — Demo Web
- Flask routes GET /, GET /prediction, GET /evaluation, POST /api/predict. Trang tổng quan giới thiệu dataset và thuật toán; trang dự đoán nhập 12 trường có đơn vị đã xác minh; trang đánh giá đọc kết quả thực từ artifact.
- API nhận JSON {features: {Age:..., Sex:..., ...}, model: 'knn'|'logistic_regression'|'random_forest'|'all'}. Kiểm tra đủ trường, số hữu hạn, Sex hợp lệ, model hợp lệ; không chấp nhận NaN/Inf; không âm đối với chỉ số xét nghiệm, tuổi hợp lý. Không tự bịa ngưỡng y khoa; cảnh báo ngoài miền train thay vì khẳng định bệnh. Trả HTTP 400 cho input lỗi, 503 nếu thiếu model; không lộ stack trace.
- Trả JSON gồm model, label (int 0–3), label_text, scores theo thứ tự 0–3, score_type, disclaimer; nếu all trả kết quả riêng từng model, không tự gộp thành chẩn đoán. Điểm KNN/RF là tỷ lệ phiếu, OvR là điểm sigmoid/điểm tương đối, không gọi chung là xác suất mắc bệnh.
- UI tiếng Việt, responsive, tối giản; form rõ ràng, trạng thái loading/error, hiển thị kết quả, biểu đồ điểm theo lớp và so sánh thuật toán. Không lưu thông tin sức khỏe, không gửi sang dịch vụ ngoài, không database. Không dùng dữ liệu giả làm kết quả thật.

### Giai đoạn 9 — Kiểm thử và bàn giao
- Dùng unittest (stdlib) và Flask test_client: split không giao nhau, đủ lớp, không leakage, scaler fit train, metrics với đáp án biết trước, fit/predict từng thuật toán, save/load, API hợp lệ/sai/thiếu model, smoke test trang web.
- Chạy model.ipynb từ đầu đến cuối bằng kernel sạch nếu môi trường hỗ trợ; chạy train_and_build.py và test suite; kiểm tra web thực tế nếu có browser. Không tuyên bố đã chạy nếu chưa chạy.
- README tiếng Việt: mục tiêu, nguồn dataset đã xác minh, setup venv, pip install -r requirements.txt, chạy notebook, python train_and_build.py, python -m unittest discover -s tests, python app.py, URL local, mapping nhãn, hạn chế, cấu trúc, kết quả thật. requirements chỉ gồm numpy, pandas, matplotlib, flask, jupyter và dependency notebook cần thiết; ghi phiên bản đã kiểm thử nếu có.

## 6. Definition of Done
- Dataset thật được kiểm tra; pipeline tái lập; không leakage; ba thuật toán tự viết hoạt động cho bốn lớp.
- Một notebook model.ipynb có đầy đủ nội dung thực nghiệm, code dùng chung với backend; artifact lưu/tải được; metrics thật và biểu đồ so sánh.
- Web chạy local, dự đoán từng mô hình hoặc cả ba, kiểm tra input, hiển thị đúng nhãn và lưu ý y khoa.
- Tests chạy thành công hoặc ghi rõ lỗi/blocker còn lại; README đủ lệnh để người dùng tự chạy.
- PLAN.md và PROGRESS.md cập nhật; báo cáo cuối nêu file đã tạo/sửa, lệnh đã chạy, kết quả kiểm thử, metrics, hạn chế và quyết định phát sinh. Không đánh dấu hoàn thành phần chưa xác minh.


## 7. Chuyển đổi từ dự án hiện tại
- Kiểm tra gan_ml.py, train_and_build.py, test_gan_ml.py, dashboard.html, README.md, report.md và artifacts hiện có. Tận dụng mã đúng; có thể giữ gan_ml.py thay vì chia nhiều module. Không bắt buộc tạo mọi thư mục đề xuất.
- Xác minh HCV Data chính thức trước khi dọn dẹp. Được xóa ILPD, HCV Egyptian, NHANES và dataset khác không dùng, artifact cũ, mã dư thừa đã xác minh không cần thiết. Không xóa .git, file ngoài phạm vi, dữ liệu HCV chính thức hoặc thay đổi không liên quan của người dùng. Ghi danh sách file tạo/sửa/xóa vào PROGRESS.md. Nếu thiếu HCV Data, báo trở ngại, không thay thế bằng dữ liệu khác.
- PROJECT_SPEC.md là nguồn yêu cầu chính thức. Nếu AGENTS.md cũ còn trong repo, kiểm tra nội dung, giữ các quy tắc không mâu thuẫn và cập nhật nó thành chỉ dẫn tham chiếu PROJECT_SPEC.md nếu cần; không duy trì hai đặc tả mâu thuẫn.

## 8. Notebook và sản phẩm bàn giao
- Chỉ một model.ipynb chính: giới thiệu, mục tiêu, import, đọc CSV, EDA, trực quan hóa, làm sạch, chia tập, tiền xử lý, công thức và triển khai KNN, LR OvR, Decision Tree/RF, CV và chọn tham số trên train, fit cuối, đánh giá test, dự đoán mẫu, lưu mô hình, nhận xét. Có Markdown tiếng Việt và code chạy thật. Không dùng đường dẫn tuyệt đối. Module dùng chung với Flask, không huấn luyện lại mỗi request.
- Bổ sung histogram, boxplot, phân bố thuộc tính theo nhóm, ma trận tương quan; ghi nhận xét thực tế. Xác minh nguồn UCI và đơn vị đo; nếu chưa xác minh được ghi rõ, không đoán. Không dùng test để ra quyết định EDA ảnh hưởng mô hình.
- Báo cáo macro precision, macro recall, weighted F1 ngoài các chỉ số đã nêu. Lưu metrics.csv, run_info.json, mô hình và preprocessor (JSON/NPZ hoặc pickle tin cậy), confusion matrix và figures trong artifacts. Ghi kết quả CV mean/std, tham số, seed, số mẫu thực tế và baseline đa số.
- Demo Web gồm tổng quan, phân tích dữ liệu, dự đoán, đánh giá. Có nút làm mới, mẫu minh họa từ dataset ghi rõ nguồn, lựa chọn từng mô hình hoặc cả ba. API bổ sung GET /api/models, /api/metrics, /api/dataset. UI tiếng Việt, responsive, HTML/CSS/JS thuần, không hardcode kết quả. Hiển thị nguyên văn cảnh báo: “Kết quả được dự đoán bằng mô hình Machine Learning, chỉ phục vụ mục đích nghiên cứu và không thay thế chẩn đoán y khoa.” Với nhãn 0, giải thích ngay cạnh kết quả rằng mẫu tương đồng nhóm đối chứng, không loại trừ bệnh hoặc nhiễm HCV.
- report.md gồm giới thiệu, lý do, mục tiêu, phạm vi, lý thuyết, dataset, tiền xử lý, thuật toán, thực nghiệm, đánh giá, demo web, kết quả, hạn chế, hướng phát triển, kết luận, tài liệu tham khảo có thật. README có hướng dẫn cài đặt, chạy notebook, train, test, Flask và URL local thực tế.
- Code đơn giản phù hợp sinh viên ML cơ bản, chú thích tiếng Việt ở công thức và bước quan trọng; không placeholder ở chức năng chính, không lạm dụng OOP, không thêm framework hay database. Không dùng sklearn, scipy, TensorFlow, PyTorch, Keras, XGBoost, LightGBM, CatBoost, imbalanced-learn hoặc mô hình có sẵn.

## 9. Checklist nghiệm thu và quy trình tự chủ
- [x] Kiểm tra repo, git status, sao lưu, tạo PLAN.md và PROGRESS.md; dọn dataset và artifact cũ đúng phạm vi.
- [x] Xác minh HCV Data, 12 feature, 4 nhãn; EDA và tiền xử lý tái lập, chống leakage, cùng split/fold.
- [x] KNN, LR OvR, RF tự viết, có kiểm thử đơn vị; Decision Tree chỉ là thành phần RF.
- [x] CV, chọn tham số trên train, đánh giá test cuối, baseline, metrics từng lớp và macro F1, confusion matrix 4x4, biểu đồ thật.
- [x] model.ipynb chạy sạch từ đầu đến cuối, kết quả thực tế; lưu/tải mô hình và preprocessor nhất quán.
- [x] Flask API, validation, xử lý lỗi, demo web dự đoán thật, đúng nhãn và cảnh báo; kiểm thử API và giao diện trong khả năng môi trường.
- [x] README, report, requirements, PLAN, PROGRESS hoàn chỉnh; không dependency ML bị cấm, không số liệu giả.
- [x] Bàn giao cấu trúc cuối, file tạo/sửa/xóa, dataset sau xử lý, bảng metrics ba mô hình, mô hình tốt nhất theo macro F1 (phân biệt CV và test), lệnh chạy, URL local, kết quả test và hạn chế.

Thực hiện tuần tự: kiểm tra và sao lưu → lập kế hoạch → dọn dẹp → EDA → tiền xử lý → thuật toán → CV/huấn luyện/đánh giá → notebook và lưu mô hình → Flask → web → kiểm thử → tài liệu → bàn giao. Sau mỗi giai đoạn chạy kiểm tra, sửa lỗi, cập nhật PLAN.md và PROGRESS.md rồi tiếp tục. Không chỉ lập kế hoạch rồi dừng. Chủ động quyết định kỹ thuật nhỏ trong phạm vi, ghi lý do. Chỉ hỏi khi thiếu dữ liệu, quyền hoặc trở ngại thực sự; nếu hết phiên, lưu trạng thái và bước tiếp theo. Không đánh dấu PASS hoặc hoàn thành nếu chưa kiểm chứng. Không tuyên bố hiệu quả lâm sàng; dữ liệu ít, lệch lớp và thiếu kiểm định ngoài.
## Chốt phạm vi nghiệm thu
Kết quả ban đầu nằm ở artifacts/initial. Giữ toàn bộ 14 cấu hình nghiên cứu mất cân bằng, chọn theo macro F1 CV từng họ: KNN ROS 35%, Logistic OvR ROS 15%, RF Balanced Bootstrap. Test đã xem chỉ dùng mô tả. Không tiếp tục tối ưu. Notebook tái lập trong thư mục tạm. STUDY_GUIDE.md là tài liệu bảo vệ.
