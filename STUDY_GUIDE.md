# Hướng dẫn bảo vệ đồ án HCV Data

## Câu hỏi và quy trình

Với tuổi, giới tính và mười chỉ số xét nghiệm, một mô hình có thể phân biệt bốn nhóm trong bộ HCV Data tốt đến đâu? Đơn vị phân tích là một bản ghi. Mục tiêu là học cách xây dựng và đánh giá bộ phân loại trong điều kiện ít mẫu bệnh.

```text
615 bản ghi → bỏ 7 mẫu nghi ngờ → kiểm tra trùng và nhãn → 608 mẫu
  ├─ 486 train → 5 fold phân tầng
  │                ├─ phần fit → học median, mode, mean, std → cân bằng → fit
  │                └─ validation → dùng lại phép biến đổi → chấm macro F1
  │             → chọn cấu hình → fit lại trên 486 mẫu → lưu bundle Flask
  └─ 122 test → dùng phép biến đổi của train → đánh giá mô tả cuối
```

## Đọc mã theo luồng dữ liệu

| File | Chỗ cần giải thích khi bảo vệ |
|---|---|
| hcv_ml/hcv_data.py | prepare tách nhãn khỏi 12 biến, split và folds trả chỉ số, Preprocessor học thống kê, metrics đếm kết quả |
| hcv_ml/gan_ml.py | KNN tính khoảng cách, LogisticOvR cập nhật trọng số, RandomForest.grow xây cây CART |
| hcv_ml/imbalance.py | oversample sao chép chỉ số dòng, fit_variant áp dụng phương pháp, study so sánh trên cùng fold |
| train_and_build.py | tune tái hiện nghiên cứu ban đầu, run đọc 14 cấu hình đã chấm, evaluate fit lại, save_run đóng gói |
| model.ipynb | Theo dõi ví dụ nhỏ, biểu đồ và kết quả thật trước khi đối chiếu với bundle |
| app.py | Kiểm tra JSON, nạp bundle, biến đổi theo đúng thứ tự rồi trả nhãn và bốn điểm |
| templates/index.html, static/style.css, static/script.js | Bốn trang tiếng Việt, bố cục thích ứng, gọi API và hiển thị điểm |
| tests/test_hcv.py, tests/test_imbalance.py | Đáp án biết trước cho thuật toán, split, lấy mẫu, lưu/tải và giao tiếp Flask |

## Chia dữ liệu và chống rò rỉ

Stratified split giữ gần đúng tỷ lệ của từng lớp khi chia 80/20. Ví dụ 24 mẫu viêm gan cho 19 train và 5 test. Trong 5-fold CV, mỗi mẫu train xuất hiện đúng một lần ở validation. Trung bình năm macro F1 quyết định cấu hình; độ lệch chuẩn mô tả điểm giữa các fold. Các fold có phần train giao nhau.

Điền thiếu xét nghiệm bằng median, Sex bằng mode. Với z = (x − mean)/std, nếu mean = 10, std = 2, giá trị 14 trở thành 2. Cột hằng dùng std = 1. Nếu tính mean cả trên validation, dữ liệu cần đánh giá đã tác động đến phép biến đổi. Nếu ROS trước khi chia, bản sao của cùng bệnh nhân có thể xuất hiện ở cả hai phía. Đây là hai dạng data leakage.

## Từ công thức đến dự đoán

**KNN.** Lưu các mẫu train đã chuẩn hóa. Tính d(x,u) = √Σ(xⱼ − uⱼ)², lấy k khoảng cách nhỏ nhất. Ví dụ ba láng giềng có nhãn 1, 0, 0 ở khoảng cách 1, 3, 4. Phiếu lớp 1 bằng 1; phiếu lớp 0 bằng 1/3 + 1/4. Lớp 1 thắng khi dùng trọng số nghịch đảo khoảng cách. Khi d bằng 0, chỉ những láng giềng trùng trong k mẫu đã chọn bỏ phiếu. Cấu hình cuối k = 3, ROS 35%.

**Logistic OvR.** Tạo bốn cột đích nhị phân t cho bốn lớp. Mỗi cột tính z = Xw + b và p = 1/(1 + exp(−z)). Nếu z = 0 thì p = 0,5. Với t = 1, binary cross entropy bằng −ln(0,5) ≈ 0,693. Sai số đạo hàm theo z là p − t. Nhân sai số với trọng số mẫu đã chuẩn hóa, dùng X chuyển vị để cộng gradient cho từng biến. Thêm λw vào gradient trọng số, rồi trừ learning rate nhân gradient. Bias được cập nhật riêng. Learning rate 0,1 điều khiển độ dài bước; 2000 bước, L2 = 0,001 và ROS 15%. Bốn điểm sigmoid độc lập, chọn lớp có điểm cao nhất.

**CART và Random Forest.** Tại mỗi nút, Gini = 1 − Σp². Hai mẫu lớp 0 và hai mẫu lớp 1 cho Gini = 0,5. Một ngưỡng chia đúng hai nhóm thuần có Gini con bằng 0, nên gain bằng 0,5. Code sắp xếp từng biến ứng viên, đếm tích lũy để tìm ngưỡng giữa các giá trị khác nhau. Dừng khi lá thuần, chạm độ sâu, thiếu mẫu hoặc hết gain. RF dùng 100 cây, sâu tối đa 8, ít nhất 2 mẫu để thử tách và 1 mẫu mỗi lá. Mỗi nút xét ngẫu nhiên 3 trong 12 biến. Mỗi cây lấy bootstrap riêng, rồi bỏ một phiếu. Nếu 60/100 cây chọn lớp 3, điểm lớp 3 là 0,60.

## Ba cách xử lý mất cân bằng

- **Random Oversampling (ROS)** giữ dòng gốc và lấy thêm dòng có hoàn lại trong từng lớp hiếm. Với 426 mẫu lớp đông nhất trong train cuối, ROS 15% đặt đích round(426 × 0,15) = 64 cho mỗi lớp ít mẫu. ROS 35% đặt đích 149. Validation và test giữ nguyên.
- **Class Weight** của OvR gán mỗi dòng trọng số tỷ lệ nghịch số mẫu lớp thật, sau đó chuẩn hóa tổng trọng số bằng 1. Lớp ít mẫu ảnh hưởng nhiều hơn đến gradient mà không cần sao chép dòng.
- **Balanced Bootstrap** của RF cho mỗi lớp tổng xác suất lấy mẫu ngang nhau. Mỗi cây rút có hoàn lại đúng số dòng của tập fit. Số mẫu mỗi lớp trong từng cây dao động ngẫu nhiên.

## Đọc kết quả

Confusion matrix có hàng là nhãn thật, cột là dự đoán. Accuracy bằng tổng đường chéo chia tổng mẫu. Với một lớp, precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Macro F1 là trung bình của bốn F1; mẫu số bằng 0 cho điểm 0. Với RF trên test, lớp viêm gan có TP=1, FP=0, FN=4, nên precision=1, recall=0,2 và F1=1/3. Accuracy toàn mô hình là (107+1+2+6)/122 ≈ 95,08%.

| Cấu hình cuối | CV macro F1 ± SD | Test macro F1 | Test recall viêm gan / xơ hóa |
|---|---:|---:|---:|
| KNN ROS 35% | 0,6056 ± 0,1481 | 0,5373 | 0,20 / 0,25 |
| OvR ROS 15% | 0,6734 ± 0,0725 | 0,6649 | 0,40 / 0,25 |
| RF Balanced Bootstrap | 0,6794 ± 0,0464 | 0,6856 | 0,20 / 0,50 |

RF có trung bình CV cao nhất. Chênh với OvR khoảng 0,006; đồ án chưa kiểm định ý nghĩa thống kê. Test đã được xem trước khi nghiên cứu bổ sung, nên bảng test mang tính khám phá. Với bốn ca xơ hóa, sai khác một ca đổi recall 25 điểm phần trăm. Oversampling không bổ sung bệnh nhân độc lập. Chưa có kiểm định ngoài, đơn vị các xét nghiệm chưa được xác minh đầy đủ. Demo chỉ phục vụ nghiên cứu.

## 30 câu hỏi thường gặp

1. **Dự đoán cái gì?** Nhãn nhóm của bản ghi trong HCV Data từ 12 biến đầu vào.
2. **Vì sao còn 608 mẫu?** Loại 7 người hiến máu thuộc nhóm nghi ngờ trong 615 bản ghi.
3. **Bốn nhãn nghĩa là gì?** Mã 0 là nhóm hiến máu, 1 viêm gan, 2 xơ hóa, 3 xơ gan.
4. **Có dùng ID không?** ID chỉ định danh; danh sách FEATURES loại cả ID và Category.
5. **Giới tính được xử lý thế nào?** f=0, m=1; giá trị lạ bị từ chối.
6. **Vì sao giữ outlier?** Giá trị hiếm có thể chứa thông tin; hàng rào IQR chỉ dùng mô tả.
7. **Median học ở đâu?** Trên phần fit gốc của mỗi fold; fit cuối dùng toàn bộ train.
8. **Vì sao chuẩn hóa trước KNN?** Tránh biến có thang số lớn chi phối khoảng cách.
9. **Vì sao chia phân tầng?** Để nhóm bệnh ít mẫu vẫn có đại diện ở cả hai phần.
10. **Seed 42 có tác dụng gì?** Tái tạo cùng split và lựa chọn ngẫu nhiên khi đầu vào giống nhau.
11. **Validation khác test thế nào?** Validation phục vụ chọn cấu hình trong train; test phục vụ mô tả kết quả sau khi chốt.
12. **Tại sao tránh ROS trước split?** Bản sao của một dòng có thể rơi vào cả train và test.
13. **KNN học gì ở bước fit?** Lưu đặc trưng và nhãn dùng để tìm láng giềng.
14. **KNN xử lý hòa điểm thế nào?** argmax chọn mã lớp nhỏ nhất trong các lớp đồng điểm.
15. **Vì sao dùng bốn bộ OvR?** Mỗi bộ học phân biệt một lớp với ba lớp còn lại.
16. **Vì sao điểm OvR có thể không cộng thành 1?** Bốn sigmoid ứng với bốn bài toán nhị phân riêng.
17. **L2 làm gì?** Phạt trọng số w lớn, với gradient bổ sung λw.
18. **Cây chọn ngưỡng ra sao?** Chọn ngưỡng hợp lệ giảm Gini nhiều nhất trên tập biến ứng viên.
19. **Vì sao ngẫu nhiên hóa biến tại mỗi nút?** Để cây có cơ hội xét những tổ hợp biến khác nhau.
20. **Balanced Bootstrap có ép mỗi lớp bằng nhau từng cây?** Tổng xác suất bằng nhau; số lần lấy thực tế dao động.
21. **Class Weight khác ROS ở đâu?** Một cách đổi trọng số loss; cách kia đổi số lần dòng xuất hiện.
22. **Có bao nhiêu cấu hình mất cân bằng?** 4 của KNN, 5 của OvR và 5 của RF, mỗi cấu hình chấm qua 5 fold.
23. **Vì sao chọn KNN ROS 35%?** Đồng hạng 100% theo CV và cần lưu ít bản sao hơn.
24. **Vì sao giữ quyết định khi KNN có test F1 thấp hơn trước?** Đổi cấu hình vì kết quả test sẽ dùng test để chọn mô hình.
25. **Vì sao chọn RF?** Macro F1 CV trung bình cao nhất trong 14 cấu hình đã chấm.
26. **Accuracy cao có đủ không?** Đoán toàn lớp hiến máu đã đạt 107/122; macro F1 baseline chỉ 0,2336.
27. **RF nhận diện viêm gan tốt không?** Chỉ đúng 1/5 ca test; hai ca bị xếp vào xơ hóa.
28. **Tỷ lệ phiếu có phải xác suất mắc bệnh?** Đó là mức đồng thuận của mô hình; chưa hiệu chuẩn thành nguy cơ lâm sàng.
29. **Demo xử lý một yêu cầu ra sao?** Kiểm tra 12 trường, dùng preprocessor trong bundle, tính nhãn và điểm, cảnh báo giá trị ngoài miền train.
30. **Có thể dùng kết quả để chẩn đoán?** Chưa có kiểm định ngoài, nhóm bệnh nhỏ và đơn vị xét nghiệm chưa xác minh đầy đủ. Nhãn 0 chỉ biểu thị tương đồng nhóm hiến máu và không loại trừ bệnh.
