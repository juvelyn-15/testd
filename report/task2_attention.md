# Task 2 — Dự báo nhiệt độ bằng GRU, LSTM và LSTM + attention

Ba mô hình dự báo đồng thời năm giá trị tiếp theo của `T (degC)` từ một cửa sổ gồm 36 mốc và 21 đặc trưng. Thí nghiệm dùng các split theo thời gian của bộ `ts-arena/weather` và tạo cửa sổ riêng trong từng split với stride 1. Sau khi tạo cửa sổ, train có 36.847 mẫu, validation có 5.229 mẫu và test có 10.500 mẫu. [Dữ liệu Weather, phiên bản `65fe2e6`](https://huggingface.co/datasets/ts-arena/weather/tree/65fe2e6b3cb225fc1ef9aa7120f2a70c08e6c572)

## Mô hình và cách so sánh

- **GRU và LSTM.** Encoder nén chuỗi đầu vào thành vector 64 chiều. Decoder nhận vector này lặp lại năm lần, sinh năm vector ẩn rồi dùng một lớp Dense chung để dự báo nhiệt độ ở mỗi bước.
- **LSTM + attention.** Giữ cách tạo đầu vào cho decoder như LSTM. Ở mỗi bước dự báo, dot-product attention dùng vector ẩn của decoder để tính trọng số cho 36 đầu ra của encoder. Vector ngữ cảnh được ghép với đầu ra decoder trước lớp Dense.

GRU là mô hình đối chiếu. LSTM và LSTM + attention dùng cùng split, cửa sổ, kích thước tầng ẩn, seed và giao thức huấn luyện. Cả ba có một tầng hồi quy ở encoder và một tầng ở decoder, với dropout bằng 0. Decoder nhận vector encoder lặp lại 5 lần. LSTM + attention dùng dot-product attention không có trọng số học được, rồi ghép vector ngữ cảnh 64 chiều vào đầu vào của Dense.

## Cấu hình huấn luyện thực tế

| Thiết lập | Giá trị |
| --- | --- |
| Input mỗi mẫu | 36 mốc × 21 đặc trưng |
| Output mỗi mẫu | 5 giá trị của `T (degC)`, từ `t+1` đến `t+5` |
| Stride | 1 |
| Hidden size | 64 ở encoder và decoder |
| Seed | 42, đặt lại trước mỗi mô hình |
| Loss | MSE trên nhiệt độ đã chuẩn hóa |
| Optimizer | Adam, learning rate 0,001, global clip norm 1,0 |
| Batch size | 64, `shuffle=False` |
| Tối đa | 100 epoch cho mỗi mô hình |
| Early stopping | Theo dõi `val_loss`, patience 10 epoch |
| Môi trường | Kaggle T4, TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.1.3 |

Tập train cung cấp các batch để cập nhật trọng số. Validation nằm sau train theo thời gian. Sau mỗi epoch, mô hình dự báo trên 5.229 cửa sổ validation để tính MSE chuẩn hóa mà không cập nhật trọng số. Khi MSE validation giảm, script giữ checkpoint ở epoch đó. Sau 10 epoch liên tiếp mà MSE validation không giảm, script dừng train và nạp lại checkpoint tốt nhất. Ví dụ GRU đạt MSE validation thấp nhất ở epoch 14, dừng ở epoch 24 và dùng checkpoint epoch 14 để dự báo test.

Validation cũng dùng để so sánh các cấu hình train trong thí nghiệm tiếp theo. Test là đoạn thời gian sau cùng, dùng để báo cáo kết quả của cấu hình đã chọn. Nhãn và dự báo được đổi về °C bằng scaler của bộ dữ liệu trước khi tính R², NSE, MAE và RMSE.

Với từng bước, metric lấy một cặp nhãn và dự báo từ mỗi cửa sổ test. Kết quả gộp dùng 52.500 cặp từ cả 5 bước. MAE lấy trung bình sai số tuyệt đối. RMSE lấy căn bậc hai của trung bình bình phương sai số. Với một biến đích, code tính cả R² và NSE bằng $1 - \sum_i (y_i - \hat y_i)^2 / \sum_i (y_i - \bar y)^2$, với $\bar y$ là trung bình nhãn trong phạm vi đang tính.

| Mô hình | Tham số học được | Epoch đã chạy | Epoch checkpoint | MSE validation thấp nhất |
| --- | ---: | ---: | ---: | ---: |
| GRU | 41.729 | 24 | 14 | 0,00288323 |
| LSTM | 55.105 | 29 | 19 | 0,00306495 |
| LSTM + attention | 55.169 | 26 | 16 | 0,00334049 |

Lệnh chạy từ gốc repo đọc lần lượt cấu hình [GRU](../configs/task2/gru.yaml), [LSTM](../configs/task2/lstm.yaml) và [LSTM + attention](../configs/task2/lstm_attention.yaml).

```bash
python -m src.task2.train --download-data --device /GPU:0
```

## Kết quả trên Kaggle

Phiên bản 5 chạy trên GPU T4 với cửa sổ 36, seed 42 và commit `e4c25da`. Ba mô hình được đánh giá trên cùng 10.500 cửa sổ test. [Kaggle Notebook, phiên bản 5](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374422100)

| Bước | GRU MAE | GRU RMSE | GRU R² / NSE | LSTM MAE | LSTM RMSE | LSTM R² / NSE | Attention MAE | Attention RMSE | Attention R² / NSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gộp | 0.3629 | 0.4979 | 0.9901 | 0.4395 | 0.5629 | 0.9873 | 0.4523 | 0.5894 | 0.9861 |
| 1 | 0.2356 | 0.3549 | 0.9950 | 0.2381 | 0.3200 | 0.9959 | 0.1757 | 0.2407 | 0.9977 |
| 2 | 0.2753 | 0.3721 | 0.9945 | 0.3839 | 0.4711 | 0.9911 | 0.3727 | 0.4625 | 0.9914 |
| 3 | 0.3709 | 0.4876 | 0.9905 | 0.4468 | 0.5473 | 0.9880 | 0.4882 | 0.5951 | 0.9858 |
| 4 | 0.4391 | 0.5710 | 0.9869 | 0.5279 | 0.6459 | 0.9833 | 0.5735 | 0.6971 | 0.9805 |
| 5 | 0.4935 | 0.6415 | 0.9835 | 0.6008 | 0.7371 | 0.9782 | 0.6512 | 0.7906 | 0.9750 |

MAE và RMSE tính theo °C. R² và NSE có cùng giá trị theo cách tính hiện tại cho một biến đích.

Trong ba mô hình học sâu, GRU có RMSE gộp thấp nhất. So với LSTM, attention giảm MAE và RMSE ở bước 1–2, rồi tăng cả hai ở bước 3–5. RMSE gộp tăng 4,7% khi thêm attention trong lượt này.

Baseline persistence dùng giá trị nhiệt độ cuối cùng trong input cho cả 5 bước. Trên cùng 10.500 cửa sổ test, baseline đạt MAE 0,2958°C, RMSE 0,4678°C và R²/NSE 0,9912. RMSE ở các bước 1 đến 5 lần lượt là 0,1848, 0,3265, 0,4465, 0,5582 và 0,6650°C. GRU có RMSE thấp hơn persistence ở bước 5. Trên validation, RMSE gộp của persistence là 0,6367°C và của GRU tại checkpoint đã chọn là 0,4144°C.

## Bước tiếp theo

Thống nhất với phần Task 1 về dataset, cột đích và quy ước mốc dự báo. Code hiện lấy `t` là mốc cuối đã quan sát và dự báo `t+1` đến `t+5`.

Thử GRU dự báo độ thay đổi $\Delta_k = y_{t+k} - y_t$, rồi cộng lại $y_t$ để ra nhiệt độ. Giữ cửa sổ 36, seed 42 và các thông số train hiện tại để đo ảnh hưởng của cách đặt target. So sánh RMSE trên validation với GRU hiện tại và persistence trước khi chọn cấu hình. Nếu có cải thiện, kiểm tra lại ở seed 123 và 2026. Với phần ablation attention, chạy LSTM và LSTM + attention theo từng cặp seed.

## Benchmark dự báo trực tiếp và dự báo độ thay đổi

Benchmark thử GRU, LSTM và LSTM + attention với hai cách dự báo và ba cửa sổ 36, 72, 144. Biến thể dự báo độ thay đổi cộng nhiệt độ cuối input vào đầu ra encoder–decoder. Cả hai cách dùng cùng số tham số. Các cửa sổ được căn để nhãn tương ứng cùng mốc thời gian trong từng split.

```bash
python -m src.task2.benchmark --runs-dir /kaggle/working/task2-benchmarks/member-b
```

`validation.csv` ghi bốn metric gộp và từng bước cho mọi cấu hình. `winners.csv` ghi cấu hình có RMSE validation thấp nhất của mỗi mô hình. `test_and_persistence.csv` đối chiếu các cấu hình đó, ba đối chứng dự báo trực tiếp với cửa sổ 36 và persistence.

Để kiểm tra độ ổn định theo seed, truyền `--confirm đường_dẫn/winners.csv` và `--seed` mới. Lượt này chạy lại các cấu hình đã chọn và các đối chứng L36. Các lựa chọn từ lượt sàng lọc giữ nguyên khi đánh giá seed bổ sung.
