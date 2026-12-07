# BÁO CÁO ĐỒ ÁN MACHINE LEARNING

## Dự đoán bệnh gan và phân loại giai đoạn xơ hóa gan bằng Machine Learning (cài đặt thuật toán từ đầu)

**Sinh viên:** ………………………………  
**Môn học:** Machine Learning  
**Ngày:** ………………………………

## Tóm tắt

Đồ án xây dựng hai bài toán phân loại độc lập từ hai bộ dữ liệu lâm sàng: (1) phân loại có/không có bệnh gan trên ILPD, và (2) phân loại bốn mức giai đoạn xơ hóa trên HCV Egyptian. Logistic Regression đa lớp, K-Nearest Neighbors và Random Forest CART được cài đặt từ đầu bằng Python standard library. Dữ liệu được đọc bằng `csv`, chia train/test phân tầng theo tỷ lệ 80/20 với seed 42; StandardScaler được fit trên tập huấn luyện cho Logistic Regression và KNN. Hệ thống tính Accuracy, Macro-Precision, Macro-Recall, Macro-F1 và confusion matrix. Dashboard HTML/JavaScript cung cấp biểu mẫu dự đoán độc lập cho hai bài toán.

Kết quả thực nghiệm được tạo bởi `python train_and_build.py`; script in metrics và confusion matrix ra terminal, đồng thời nhúng toàn bộ model và kết quả vào `dashboard.html`.

## 1. Mục tiêu và phạm vi

1. Cài đặt thuật toán phân loại bằng công thức, không dùng thư viện Machine Learning hoặc thư viện xử lý dữ liệu bên thứ ba.
2. So sánh ba mô hình trên hai tập dữ liệu và tạo tổng cộng sáu cấu hình thực nghiệm.
3. Triển khai inference trên trình duyệt bằng JavaScript thuần.
4. Minh bạch giới hạn: hai bộ dữ liệu, cách mã hóa biến, kích thước mẫu nhỏ và kết quả không phải công cụ y khoa.

## 2. Mô tả dữ liệu

### 2.1 ILPD

Tệp `Dataset1_ILPD.csv` không có header, gồm 583 dòng, 10 đặc trưng và nhãn ở cột cuối. Nhãn `1` có 416 mẫu (71,36%), nhãn `2` có 167 mẫu (28,64%). Dữ liệu mất cân bằng; bộ phân loại luôn đoán lớp đa số có thể đạt khoảng 71,36% accuracy mà không học được khả năng nhận diện lớp thiểu số. Vì vậy cần xem Macro-F1, Recall từng lớp và confusion matrix bên cạnh Accuracy.

Cột `Albumin_and_Globulin_Ratio` có 4 giá trị thiếu. Chúng được điền bằng trung vị của các giá trị quan sát. `Gender` được mã hóa Male=1, Female=0. Nhãn gốc được giữ: 1 = mắc bệnh gan, 2 = không mắc bệnh gan.

### 2.2 HCV Egyptian

Tệp `Dataset2_HCV_Egyptian.csv` có 1.385 mẫu dữ liệu (ngoài header), 28 đặc trưng và cột đích `Baselinehistological staging`. Nhãn 1–4 lần lượt biểu thị F1 (Portal Fibrosis), F2 (Few Septa), F3 (Many Septa), F4 (Cirrhosis). Phân bố kiểm tra từ tệp hiện có: 336, 332, 355 và 362 mẫu; do đó baseline ngẫu nhiên đồng xác suất là 25%, còn baseline luôn chọn lớp phổ biến nhất xấp xỉ 26,14%.

Tệp `Discretization-Criteria.csv` mô tả các khoảng/ngưỡng lâm sàng của biến. Thí nghiệm chính không biến đổi các đầu vào theo bảng này: giữ nguyên các số liệu và mã số trong CSV, đồng thời dùng nhãn staging sẵn có. Do đó mô hình không được hưởng lợi từ việc quy đổi biến liên tục thành các khoảng được thiết kế theo tiêu chuẩn lâm sàng.

## 3. Cơ sở lý thuyết

Ký hiệu tập train \(D=\{(x_i,y_i)\}_{i=1}^{n}\), \(x_i \in \mathbb{R}^{d}\), \(K\) lớp.

### 3.1 Logistic Regression đa lớp

Với mỗi lớp \(k\), mô hình tính điểm tuyến tính:

\[
z_{ik}=w_k^\top x_i+b_k.
\]

Softmax biến các điểm thành xác suất:

\[
p_{ik}=\frac{\exp(z_{ik})}{\sum_{j=1}^{K}\exp(z_{ij})}.
\]

Để ổn định số học, phần mềm trừ điểm lớn nhất trước khi tính hàm mũ; phép biến đổi không làm thay đổi kết quả softmax.

Hàm mất mát Cross-Entropy có điều chuẩn L2:

\[
J(W,b)=-\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{K}
\mathbf{1}[y_i=k]\log p_{ik}+\frac{\lambda}{2}\sum_{k=1}^{K}\|w_k\|_2^2.
\]

Gradient:

\[
\frac{\partial J}{\partial w_k}=
\frac{1}{n}\sum_{i=1}^{n}(p_{ik}-\mathbf{1}[y_i=k])x_i+\lambda w_k,
\qquad
\frac{\partial J}{\partial b_k}=
\frac{1}{n}\sum_{i=1}^{n}(p_{ik}-\mathbf{1}[y_i=k]).
\]

Cập nhật Gradient Descent: \(w_k \leftarrow w_k-\eta \partial J/\partial w_k\), \(b_k \leftarrow b_k-\eta \partial J/\partial b_k\). Bias không bị điều chuẩn. Mặc định `learning_rate=0.08`, `epochs=300`, `L2=0.001`; đầu vào đã chuẩn hóa bằng thống kê train.

### 3.2 K-Nearest Neighbors

Với mẫu cần dự đoán \(x\) và mẫu huấn luyện \(x_i\), khoảng cách Euclid bình phương:

\[
d^2(x,x_i)=\sum_{j=1}^{d}(x_j-x_{ij})^2.
\]

Chọn \(k=7\) mẫu có khoảng cách nhỏ nhất. Nhãn dự đoán là nhãn có nhiều phiếu nhất trong lân cận:

\[
\hat{y}=\arg\max_c \sum_{i\in N_7(x)}\mathbf{1}[y_i=c].
\]

Khi hòa phiếu, lớp có thứ tự nhãn số nhỏ hơn được chọn để đảm bảo kết quả tất định. Do khoảng cách nhạy với thang đo, KNN dùng StandardScaler đã fit trên tập train.

### 3.3 Random Forest (CART)

Bootstrap tạo mỗi tập con bằng lấy ngẫu nhiên \(n\) chỉ số có hoàn lại từ \(n\) mẫu train. Tại từng nút, chỉ xem xét ngẫu nhiên \(\max(1,\lfloor\sqrt{d}\rfloor)\) đặc trưng. Mỗi ngưỡng chia tạo hai nút con trái/phải.

Độ hỗn tạp Gini:

\[
Gini(S)=1-\sum_{k=1}^{K}p_k^2.
\]

Tiêu chí chọn phép chia:

\[
Gini_{split}=\frac{|S_L|}{|S|}Gini(S_L)+
\frac{|S_R|}{|S|}Gini(S_R).
\]

Thuật toán chọn ngưỡng có Gini có trọng số thấp nhất (tương đương giảm Gini lớn nhất). Dự đoán cây là lớp đa số tại lá; dự đoán rừng là bỏ phiếu đa số 15 cây. Mỗi cây sâu tối đa 5, tối thiểu 2 mẫu mỗi lá. Random Forest dùng giá trị đầu vào gốc, không cần StandardScaler. Feature importance là số lần mỗi đặc trưng được dùng làm node split, chuẩn hóa để tổng bằng 1; đây là tần suất chia, không phải quan hệ nhân quả.

## 4. Quy trình thực nghiệm

1. Đọc ILPD bằng `csv.reader`, không giả định header; xác nhận 11 cột. Tính trung vị trên các A/G Ratio hiện có và thay đúng các ô rỗng. Mã hóa giới tính.
2. Đọc HCV bằng `csv.DictReader`; tìm cột đích theo tên sau khi loại khoảng trắng đầu/cuối ở header. Kiểm tra đủ giá trị số, không thấy ô thiếu trong bản dữ liệu hiện có.
3. Tách riêng từng bộ dữ liệu theo từng lớp: xáo trộn với `random.Random(42)`, lấy 20% mỗi lớp làm test. Tập test của lớp có dưới 5 mẫu vẫn được đảm bảo ít nhất một phần tử (nếu dữ liệu cho phép).
4. Fit scaler trên train; độ lệch chuẩn tổng thể bằng căn trung bình bình phương sai lệch. Đặc trưng có độ lệch chuẩn bằng 0 được chia cho 1 để tránh chia 0.
5. Huấn luyện ba mô hình trên cùng split, dự đoán test và tính cùng bộ metric.
6. Ghi toàn bộ scaler, tham số mô hình, metric, confusion matrix, feature importance và mẫu đại diện trực tiếp vào biến `const MODEL_DATA` trong `dashboard.html`.

### 4.1 Chỉ số đánh giá

\[
Accuracy=\frac{\sum_k CM_{kk}}{N}.
\]

Với từng lớp \(k\), \(Precision_k=TP_k/(TP_k+FP_k)\), \(Recall_k=TP_k/(TP_k+FN_k)\), \(F1_k=2P_kR_k/(P_k+R_k)\). Precision, Recall và F1 báo cáo trong dashboard là trung bình macro không trọng số qua các lớp. Confusion matrix dùng hàng là nhãn thật, cột là nhãn dự đoán.

### 4.2 Thiết lập và giới hạn

Một lần chia train/test phân tầng với seed cố định giúp tái lập so sánh, nhưng không phản ánh đầy đủ độ bất định. Các siêu tham số được cố định trước; không có tối ưu siêu tham số trên tập test. Do kích thước dữ liệu và đặc tính bệnh nhân, kết quả chỉ áp dụng cho split và dữ liệu này, không khẳng định khả năng tổng quát tới bệnh viện/dân số khác.

## 5. Kết quả thực nghiệm

Chạy lệnh `python train_and_build.py`. Bảng sau là output quan sát được từ đúng hai CSV trong workspace, seed 42 và cấu hình mặc định (300 epoch LR, 15 cây RF).

| Bộ dữ liệu | Mô hình | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
|---|---|---:|---:|---:|---:|
| ILPD | Logistic Regression | 73,28% | 66,67% | 57,59% | 57,27% |
| ILPD | KNN (k=7) | 62,93% | 49,28% | 49,45% | 48,76% |
| ILPD | Random Forest | 68,97% | 50,07% | 50,02% | 45,63% |
| HCV Egyptian | Logistic Regression | 22,10% | 22,27% | 22,10% | 22,07% |
| HCV Egyptian | KNN (k=7) | 21,74% | 21,70% | 21,87% | 21,67% |
| HCV Egyptian | Random Forest | 22,10% | 22,23% | 21,87% | 21,53% |

Confusion matrix (hàng là nhãn thật, cột là dự đoán; thứ tự lớp ILPD `[1, 2]`, HCV `[1, 2, 3, 4]`):

| Bộ dữ liệu / mô hình | Confusion matrix |
|---|---|
| ILPD / Logistic Regression | `[[78, 5], [26, 7]]` |
| ILPD / KNN | `[[67, 16], [27, 6]]` |
| ILPD / Random Forest | `[[78, 5], [31, 2]]` |
| HCV / Logistic Regression | `[[17, 17, 12, 21], [20, 13, 16, 17], [15, 9, 13, 34], [14, 21, 19, 18]]` |
| HCV / KNN | `[[17, 15, 12, 23], [24, 17, 12, 13], [25, 19, 12, 15], [15, 20, 23, 14]]` |
| HCV / Random Forest | `[[13, 11, 17, 26], [15, 8, 17, 26], [18, 6, 20, 27], [22, 11, 19, 20]]` |

Các kết quả trên là lần chạy bằng cấu hình mặc định (`epochs=300`, `n_trees=15`, `max_depth=5`, seed 42). Kích thước test tương ứng là 116 mẫu ILPD và 276 mẫu HCV. Confusion matrix và metrics được nhúng cùng các tham số mô hình vào HTML.

## 6. Nhận xét và thảo luận

### 6.1 Mất cân bằng ILPD

Phân bố 416/167 khiến Accuracy có thể bị chi phối bởi lớp bệnh gan. Trên split test, baseline luôn chọn lớp 1 là 83/116 = 71,55%. Logistic Regression đạt 73,28% Accuracy nhưng chỉ nhận đúng 7/33 mẫu lớp 2; Recall lớp 2 khoảng 21,21%. Random Forest có 68,97% Accuracy, và chỉ 2/33 mẫu lớp 2 được nhận diện đúng. Do đó Accuracy không đồng nghĩa mô hình nhận diện cân bằng hai lớp. Cần xem Recall/F1 từng lớp và confusion matrix. Với mục tiêu sàng lọc, bỏ sót người bệnh và báo động giả có chi phí khác nhau; cần xác định mục tiêu lâm sàng trước khi chọn ngưỡng hoặc mô hình.

### 6.2 Vì sao HCV thô có thể gần mức ngẫu nhiên

Với bốn nhãn gần cân bằng, mốc đoán ngẫu nhiên là 25%; đoán luôn lớp đa số chỉ khoảng 26,14%. Nếu Accuracy thực nghiệm nằm khoảng 22–27%, điều đó biểu thị khả năng phân biệt hạn chế trên thiết lập này, không phải bằng chứng rằng dữ liệu/nhãn vô nghĩa. Các lý do có thể gồm:

- Đặc trưng HCV gồm các phép đo có thang đo rất khác nhau; LR/KNN giảm vấn đề này nhờ scaler, còn cây chia theo một ngưỡng mỗi lần.
- Các cột RNA/ALT theo thời điểm có phân phối lệch mạnh và giá trị đo ở mức thấp/giới hạn; mô hình đơn giản và tập mẫu nhỏ có thể khó khai thác quan hệ phi tuyến.
- Nhãn staging là kết quả mô học, trong khi nhiều đầu vào là xét nghiệm hoặc triệu chứng; quan hệ có thể yếu, nhiễu hoặc chồng lấn.
- `Discretization-Criteria.csv` nêu các ngưỡng/ngữ nghĩa lâm sàng. Thí nghiệm hiện tại giữ số liệu đầu vào thô thay vì ánh xạ chúng vào các khoảng đó, nên không mã hóa trực tiếp quy tắc miền vào biểu diễn.
- Cách mã hóa số cho biến phân loại trong tệp không thể hiện khoảng cách định lượng thực sự. KNN và Logistic Regression có thể diễn giải mã số thành thứ tự/khoảng cách giả.

Ở cấu hình (`n_trees=15`, `max_depth=5`), split hiện tại cho Logistic Regression 22,10%, KNN 21,74%, Random Forest 22,10%; các kết quả gần mức ngẫu nhiên 25%. Mức này phù hợp với dự đoán ban đầu rằng các thuật toán cơ bản khó phân biệt staging từ đầu vào thô. Có thể làm thí nghiệm tiếp theo: ánh xạ các biến đúng theo bảng tiêu chí (chỉ khi quy tắc và cột khớp chính xác), so sánh với biểu diễn one-hot cho biến danh mục, và đánh giá bằng repeated stratified cross-validation. Bất kỳ rời rạc hóa nào phải được định nghĩa trước, tránh dùng thông tin test để thiết kế quy tắc.

## 7. Dashboard

`dashboard.html` chứa `const MODEL_DATA = ...` nội tuyến nên có thể mở trực tiếp bằng `file://`; không fetch model JSON ngoài. Giao diện dùng Tailwind CSS và Chart.js CDN. Bốn tab gồm tổng quan/dữ liệu, đánh giá sáu mô hình, dự đoán ILPD và phân loại HCV. LR chuẩn hóa đầu vào rồi tính softmax; KNN chuẩn hóa query, tính khoảng cách bình phương và tỷ lệ phiếu của 7 láng giềng; Random Forest duyệt cây và trả tỷ lệ phiếu của 15 cây. Mỗi form có nút điền một mẫu thật từ lớp tương ứng; tất cả dự đoán trong trình duyệt dùng JavaScript thuần.

## 8. Hướng cải tiến

1. Dùng stratified k-fold hoặc repeated cross-validation, báo cáo trung bình và độ lệch chuẩn thay vì phụ thuộc một split.
2. Điều chỉnh siêu tham số trên validation/CV, không chọn theo tập test; đánh giá đường cong học tập.
3. So sánh class weighting, điều chỉnh ngưỡng và macro/weighted metrics; nêu rõ hệ quả lâm sàng.
4. Mã hóa one-hot biến danh mục và đánh giá rời rạc hóa theo tiêu chí lâm sàng trong một thí nghiệm riêng.
5. Bổ sung kiểm tra dữ liệu, phân tích calibration, feature importance/permutation và giải thích dự đoán.
6. Đánh giá ngoài mẫu trên cohort độc lập; kiểm tra sai lệch theo nhóm tuổi/giới và quy trình quản trị dữ liệu.
7. Không triển khai kết quả như công cụ chẩn đoán nếu chưa được xác nhận lâm sàng, đánh giá an toàn và tuân thủ quy định liên quan.

## 9. Kết luận

Đồ án hoàn thiện pipeline giáo dục đầu-cuối với hai bộ dữ liệu, ba mô hình cài đặt từ đầu, chia mẫu phân tầng, tiền xử lý có kiểm soát rò rỉ, metric đa lớp/mất cân bằng và dashboard inference không dùng thư viện ML. Mức độ hữu ích của mỗi mô hình cần được kết luận từ bảng và confusion matrix thực nghiệm; mọi suy rộng lâm sàng đều nằm ngoài phạm vi kết quả này.
