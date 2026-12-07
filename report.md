# Dự đoán bệnh gan liên quan đến viêm gan C bằng Machine Learning

## Câu hỏi nghiên cứu

Với 12 biến nhân khẩu và xét nghiệm, thuật toán nào phân biệt tốt nhất bốn nhóm của HCV Data khi mỗi nhóm có cùng trọng số đánh giá? Có 533 người hiến máu trong 608 mẫu đủ điều kiện. Một bộ phân loại luôn chọn nhóm này có thể đạt accuracy cao dù bỏ sót toàn bộ mẫu bệnh. Vì vậy tiêu chí lựa chọn được cố định là macro F1 trung bình trên validation.

## Nguồn và phân tích dữ liệu

CSV gốc có 615 bản ghi, một chỉ số dòng, Category và 12 đầu vào. Loại 7 mẫu nghi ngờ theo thiết kế. Không có dòng trùng bộ đặc trưng hoặc nhãn mâu thuẫn. Tuổi từ 19–77, trung vị 47 năm. Trên toàn CSV, 26 dòng có ít nhất một ô thiếu. ALP thiếu 18, CHOL thiếu 10, ALB, ALT và PROT mỗi biến thiếu 1. Cặp ALB–PROT có tương quan Pearson khoảng 0,557. Giá trị ALB từ 14,9 đến 82,2, có 27 điểm ngoài hàng rào 1,5 IQR. Giữ các giá trị này do độ lớn riêng lẻ chưa chứng minh lỗi ghi nhận. Histogram, boxplot theo nhóm, bảng mô tả và ma trận tương quan lưu trong artifacts.

| Mã | Nhóm | Train | Test |
|---|---|---:|---:|
| 0 | Người hiến máu | 426 | 107 |
| 1 | Viêm gan | 19 | 5 |
| 2 | Xơ hóa gan | 17 | 4 |
| 3 | Xơ gan | 24 | 6 |

## Phương pháp

Giữ thứ tự Age, Sex, ALB, ALP, ALT, AST, BIL, CHE, CHOL, CREA, GGT, PROT. Bỏ ID, mã hóa f=0, m=1. Dùng seed 42 để chia phân tầng theo lớp rồi chia 5 fold trên 486 mẫu train. Mỗi fold học median, mode cho Sex, mean và độ lệch chuẩn trên phần fit. Dùng z-score cho cả ba thuật toán để chia sẻ pipeline, phép biến đổi đơn điệu này bảo toàn thứ tự giá trị khi CART duyệt ngưỡng. Thiết kế giữ sẵn cả 12 đặc trưng, không lọc biến hay outlier theo biểu đồ toàn bộ dataset.

- **KNN** xếp hạng theo khoảng cách Euclid, thử k=3,5,7,9 và hai kiểu bỏ phiếu. Nếu có láng giềng trùng khớp, chúng quyết định phiếu có trọng số. Điểm là phần phiếu của từng lớp.
- **Logistic OvR** fit bốn bài toán nhị phân bằng gradient descent, dùng tổng BCE, thêm L2=0,001 vào trọng số. Thử các cặp (learning rate, số vòng) là (0,01; 500), (0,05; 1000), (0,1; 2000), với và không cân bằng trọng số. Mỗi điểm sigmoid được tính độc lập.
- **Random Forest** dùng CART tối ưu giảm Gini, lấy ba đặc trưng ngẫu nhiên ở từng nút. Thử các bộ (số cây, độ sâu, kích thước lá tối thiểu) là (20,3,5), (50,5,3), (100,8,1), với bootstrap đều hoặc bootstrap theo tần suất lớp nghịch đảo. Mỗi cây bỏ một phiếu; lớp nhỏ nhất thắng nếu hòa.
- Đánh giá 20 cấu hình qua 100 lượt fit trên fold. Thử tập ứng viên ghép sẵn để giới hạn thời gian, vì vậy chưa tách riêng được tác động của từng siêu tham số. Chốt cấu hình bằng CV rồi fit lại trên toàn bộ train. Test được dùng ở bước đánh giá cuối.

## Kết quả thực nghiệm ban đầu

| Mô hình | CV macro F1 ± SD | Accuracy test | Macro precision | Macro recall / balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| Lớp đa số | — | 0,8770 | 0,2193 | 0,2500 | 0,2336 | 0,8196 |
| KNN | 0,5488 ± 0,1256 | 0,9262 | 0,8096 | 0,5292 | 0,5953 | 0,9099 |
| Logistic OvR | 0,6242 ± 0,0534 | 0,9426 | 0,6198 | 0,6000 | 0,6001 | 0,9229 |
| Random Forest | 0,6794 ± 0,0464 | 0,9508 | 0,8325 | 0,6750 | 0,6856 | 0,9404 |

CV chọn KNN k=3 theo khoảng cách, Logistic rate=0,1 với 2000 vòng và trọng số đều, Random Forest 100 cây sâu tối đa 8 với lá tối thiểu 1 và bootstrap cân bằng. Random Forest đứng đầu theo CV và cũng có macro F1 test cao nhất. Logistic nhận đúng 2/5 mẫu viêm gan nhưng bỏ sót cả 4 mẫu xơ hóa. KNN có độ lệch chuẩn CV lớn nhất (0,1256).

![Ma trận nhầm lẫn, hàng thật và cột dự đoán](artifacts/initial/confusion.png)

Random Forest nhận đúng 107/107 người hiến máu, 1/5 viêm gan, 2/4 xơ hóa và 6/6 xơ gan. Trong bốn mẫu viêm gan bị nhầm, hai mẫu được xếp vào xơ hóa, một vào nhóm hiến máu và một vào xơ gan. Chênh lệch giữa macro F1 và weighted F1 phản ánh ảnh hưởng lớn của lớp 0. Chi tiết precision, recall, F1 và support từng lớp của mọi mô hình nằm trong notebook và run_info.json.

## Demo, hạn chế và kết luận

Flask đọc bundle nội bộ, dùng chính preprocessor và mô hình đã đánh giá. Demo có tổng quan, phân tích dữ liệu, form dự đoán và trang đánh giá. Nút điền mẫu chọn theo nhóm, dùng dòng test đủ thuộc tính có ID nhỏ nhất trong nhóm. Trang hiển thị nguồn, ID, nhãn gốc và đối chiếu từng dự đoán tới khi người dùng sửa đầu vào. API cảnh báo đầu vào ngoài khoảng quan sát. KNN/RF hiển thị tỷ lệ phiếu, Logistic hiển thị điểm sigmoid. Các điểm chưa được hiệu chuẩn thành xác suất bệnh.

Kết quả ủng hộ lựa chọn Random Forest cho thực nghiệm này. Test chỉ có 15 mẫu bệnh và một phân hoạch duy nhất; riêng nhóm xơ hóa, một mẫu thay đổi làm recall thay đổi 25 điểm phần trăm. Chưa có kiểm định ngoài. Bước nghiên cứu tiếp theo có thể đánh giá độ ổn định qua nhiều lần chia phân tầng và kiểm định độc lập trước khi suy rộng. Nhãn 0 không loại trừ bệnh hoặc nhiễm HCV. Các lớp không biểu thị một chuỗi tiến triển bắt buộc.

## Tài liệu tham khảo

- Lichtinghagen R., Klawonn F., Hoffmann G. (2020). HCV Data, UCI Machine Learning Repository. [Dataset và bảng biến](https://archive.ics.uci.edu/dataset/571/hcv+data).
- Hoffmann G., Bietenbeck A., Lichtinghagen R., Klawonn F. (2018). Using machine learning techniques to generate laboratory diagnostic pathways—a case study. [Journal of Laboratory and Precision Medicine](https://jlpm.amegroups.org/article/view/4401/html).


## Thực nghiệm khám phá về mất cân bằng
Giữ nguyên 486 mẫu train, 122 mẫu test và năm fold theo chỉ số CSV lưu trước đó. Cố định siêu tham số của ba mô hình đang dùng. Fit bộ điền thiếu và chuẩn hóa trên dữ liệu train gốc của từng fold, sau đó mới lấy thêm mẫu có hoàn lại bằng NumPy. Tỷ lệ 0,15/0,35/1,0 là số mẫu đích tối thiểu của từng lớp so với lớp đông nhất. Seed lấy mẫu bằng 42 cộng số thứ tự fold (từ 0).
### Kết quả validation
| Mô hình | Phương pháp | Macro F1 ± SD | Recall viêm gan TB | Recall xơ hóa TB |
|---|---|---:|---:|---:|
| knn | original | 0.5488 ± 0.1256 | 0.050 | 0.417 |
| knn | ros_0.15 | 0.6054 ± 0.1486 | 0.317 | 0.350 |
| knn | ros_0.35 | 0.6056 ± 0.1481 | 0.317 | 0.350 |
| knn | ros_1.0 | 0.6056 ± 0.1481 | 0.317 | 0.350 |
| logistic_regression | original | 0.6242 ± 0.0534 | 0.317 | 0.300 |
| logistic_regression | ros_0.15 | 0.6734 ± 0.0725 | 0.467 | 0.533 |
| logistic_regression | ros_0.35 | 0.6564 ± 0.0756 | 0.483 | 0.533 |
| logistic_regression | ros_1.0 | 0.5885 ± 0.0757 | 0.583 | 0.467 |
| logistic_regression | class_weight | 0.5897 ± 0.0773 | 0.583 | 0.467 |
| random_forest | original | 0.5771 ± 0.0621 | 0.217 | 0.283 |
| random_forest | ros_0.15 | 0.6293 ± 0.0735 | 0.267 | 0.467 |
| random_forest | ros_0.35 | 0.6557 ± 0.1087 | 0.267 | 0.550 |
| random_forest | ros_1.0 | 0.6174 ± 0.0604 | 0.217 | 0.417 |
| random_forest | balanced_bootstrap | 0.6794 ± 0.0464 | 0.483 | 0.417 |

### So sánh trên test đã xem
| Mô hình | Phương pháp | Accuracy | Macro P | Macro R | Macro F1 | Recall lớp 0 / 1 / 2 / 3 |
|---|---|---:|---:|---:|---:|---|
| knn | original | 0.9262 | 0.8096 | 0.5292 | 0.5953 | 1.000 / 0.200 / 0.250 / 0.667 |
| knn | ros_0.35 | 0.9016 | 0.5741 | 0.5222 | 0.5373 | 0.972 / 0.200 / 0.250 / 0.667 |
| logistic_regression | original | 0.9426 | 0.6198 | 0.6000 | 0.6001 | 1.000 / 0.400 / 0.000 / 1.000 |
| logistic_regression | ros_0.15 | 0.9426 | 0.8243 | 0.6208 | 0.6649 | 1.000 / 0.400 / 0.250 / 0.833 |
| random_forest | original | 0.9344 | 0.8201 | 0.5708 | 0.6182 | 1.000 / 0.200 / 0.250 / 0.833 |
| random_forest | balanced_bootstrap | 0.9508 | 0.8325 | 0.6750 | 0.6856 | 1.000 / 0.200 / 0.500 / 1.000 |

Ma trận nhầm lẫn dưới đây ghi từng hàng theo lớp thật 0–3 và từng cột theo lớp dự đoán 0–3.

- knn (original): [[107, 0, 0, 0], [3, 1, 0, 1], [3, 0, 1, 0], [1, 1, 0, 4]]
- knn (ros_0.35): [[104, 3, 0, 0], [3, 1, 0, 1], [1, 1, 1, 1], [0, 1, 1, 4]]
- logistic_regression (original): [[107, 0, 0, 0], [2, 2, 0, 1], [3, 1, 0, 0], [0, 0, 0, 6]]
- logistic_regression (ros_0.15): [[107, 0, 0, 0], [2, 2, 0, 1], [2, 1, 1, 0], [0, 1, 0, 5]]
- random_forest (original): [[107, 0, 0, 0], [2, 1, 1, 1], [3, 0, 1, 0], [1, 0, 0, 5]]
- random_forest (balanced_bootstrap): [[107, 0, 0, 0], [1, 1, 2, 1], [2, 0, 2, 0], [0, 0, 0, 6]]

### Diễn giải và quyết định triển khai
Train có 426 mẫu hiến máu nhưng chỉ 19 viêm gan và 17 xơ hóa. Khi tách năm fold, mỗi validation chỉ có 3–4 mẫu của mỗi nhóm hiếm. Một mẫu đổi nhãn dự đoán đủ làm recall của nhóm đổi 25–33 điểm phần trăm. ROS lặp lại bệnh nhân sẵn có: trong KNN các bản sao có thể chiếm nhiều vị trí trong k láng giềng; với OvR chúng tăng đóng góp của một số mẫu vào gradient. RF đang triển khai vốn đã dùng bootstrap cân bằng. Bỏ cân bằng làm macro F1 CV giảm từ 0,6794 xuống 0,5771. Trên test, bootstrap cân bằng vẫn nhầm 2/5 ca viêm gan sang xơ hóa, nên mất cân bằng chỉ giải thích một phần sai số.
Ứng viên đứng đầu CV của KNN là ROS 35%, của Logistic là ROS 15%. RF với bootstrap cân bằng tiếp tục đứng đầu cả ba họ mô hình. Ở giai đoạn nghiên cứu, bundle ban đầu được giữ làm mốc so sánh. Khi nghiệm thu, mỗi họ dùng cấu hình có macro F1 CV cao nhất. KNN đồng hạng ở 35% và 100%, chọn 35% để lưu ít bản sao hơn. Quyết định này vẫn áp dụng dù macro F1 test của KNN giảm. Logistic dùng ROS 15%, RF dùng Balanced Bootstrap. Tham số khác giữ như lần đầu. Không thực hiện kiểm định chênh lệch giữa các mô hình. Kết quả trên cùng 122 mẫu test đã được xem ở lần trước chỉ mang tính khám phá. SD mô tả biến thiên giữa fold; các fold dùng chung nhiều mẫu train nên SD không chứng minh ý nghĩa thống kê.
### Rà soát thuật toán và đơn vị
KNN dùng Euclid, bỏ phiếu theo 1/d và xử lý riêng khoảng cách 0. Logistic dùng bốn cột BCE, gradient trọng số chuẩn hóa theo tổng trọng số và L2 chỉ trên w. CART chọn gain Gini có trọng số kích thước nhánh, lưu số đếm lớp ở lá; RF lấy lại mẫu, chọn căn bậc hai số biến tại từng nút và bỏ phiếu đa số. Cả bốn phần đều dùng mã Python/NumPy trong hcv_ml/gan_ml.py. Metrics dùng hàng thật, cột dự đoán và cho điểm 0 khi mẫu số bằng 0.
UCI ghi Age theo năm, Sex mã f/m. Bài Hoffmann và cộng sự mô tả phép đo và thiết bị cho sáu xét nghiệm trên một quần thể nghiên cứu; chưa xác lập được bảng đơn vị tương ứng cho toàn bộ mười cột xét nghiệm trong CSV bàn giao. Giữ cảnh báo nhập theo thang CSV. [UCI HCV Data](https://archive.ics.uci.edu/dataset/571/hcv+data) · [Bài báo gốc](https://jlpm.amegroups.org/article/view/4401/html).
Đối chiếu danh mục nghiệm thu: artifact có 14 cấu hình mất cân bằng thực tế (4 KNN + 5 OvR + 5 RF), tương ứng 70 lượt fit theo fold. Con số 15 ghi ở giai đoạn trước là lỗi đếm. Đã bảo toàn tất cả kết quả hiện có; không tạo thêm cấu hình sau khi chốt.
