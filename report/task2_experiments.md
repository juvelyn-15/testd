# Nhật ký thí nghiệm Task 2

Các bảng trong phụ lục được giữ theo thứ tự thí nghiệm. [Báo cáo chính](task2_attention.md) dùng cấu hình và tập cửa sổ của benchmark cuối.

[Bảng kết quả chốt và gói bàn giao Task 2](task2_handoff.md) tổng hợp các mô hình cuối, baseline và checkpoint.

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

| Mô hình | Tham số học được | Epoch đã chạy | Epoch checkpoint | MSE validation thấp nhất |
| --- | ---: | ---: | ---: | ---: |
| GRU | 41.729 | 24 | 14 | 0,00288323 |
| LSTM | 55.105 | 29 | 19 | 0,00306495 |
| LSTM + attention | 55.169 | 26 | 16 | 0,00334049 |

Lệnh chạy từ gốc repo đọc lần lượt cấu hình [GRU](../configs/task2/gru.yaml), [LSTM](../configs/task2/lstm.yaml) và [LSTM + attention](../configs/task2/lstm_attention.yaml).

```bash
python -m src.task2.train --download-data --device /GPU:0
```

## Metric theo từng bước và RMSE gộp

Gọi $e_{i,h}$ là sai số nhiệt độ tính bằng °C ở cửa sổ test $i$ và bước dự báo $h$. Mỗi bước từ 1 đến 5 có $N$ cặp dự báo và giá trị quan sát. Bảng theo từng bước cho biết độ chính xác ở từng khoảng dự báo từ 10 đến 50 phút. [Hyndman và Athanasopoulos, đánh giá theo bước dự báo](https://otexts.com/fpp3/toolbox.html#example-forecast-horizon-accuracy-with-cross-validation)

**RMSE gộp** bình phương sai số của mọi cặp cửa sổ–bước, lấy trung bình rồi lấy căn. Với năm bước có cùng số mẫu, nó bằng căn của trung bình các RMSE từng bước đã bình phương.

$$
\mathrm{RMSE}_{\mathrm{gộp}}
=\sqrt{\frac{1}{5N}\sum_{h=1}^{5}\sum_{i=1}^{N}e_{i,h}^{2}}
=\sqrt{\frac{1}{5}\sum_{h=1}^{5}\mathrm{RMSE}_{h}^{2}}.
$$

**Trung bình RMSE của năm bước** tính RMSE riêng cho từng bước rồi lấy trung bình cộng. Phép lấy căn diễn ra trước phép lấy trung bình qua các bước.

$$
\mathrm{RMSE}_{h}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}e_{i,h}^{2}},
\qquad
\overline{\mathrm{RMSE}}_{\mathrm{bước}}=\frac{1}{5}\sum_{h=1}^{5}\mathrm{RMSE}_{h}.
$$

RMSE gộp luôn lớn hơn hoặc bằng trung bình RMSE theo bước khi số mẫu bằng nhau. Hai giá trị bằng nhau nếu cả năm bước có cùng RMSE. Do bình phương sai số, bước có sai số lớn đóng góp nhiều hơn vào RMSE gộp. Với LSTM + attention đã hiệu chỉnh, bước 4–5 chiếm 66,7% tổng sai số bình phương test qua ba seed. [Bảng so sánh hai cách tính](task2_handoff.md)

Cột RMSE gộp dùng 52.500 cặp ở thí nghiệm ban đầu ($10.500\times5$) và 51.960 cặp ở bảng chốt ($10.392\times5$). Với nhiều seed, tính metric cho từng seed trước khi lấy trung bình và độ lệch chuẩn mẫu. MAE gộp bằng trung bình MAE của năm bước vì mỗi bước có cùng số mẫu. Với một biến đích, repo tính cả R² và NSE bằng $1-\sum_j(y_j-\hat y_j)^2/\sum_j(y_j-\bar y)^2$, với $\bar y$ là trung bình nhãn trong phạm vi đang tính. [Mã đánh giá theo bước và gộp](../src/task2/evaluate.py#L26)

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

## Quy ước mốc dự báo

Thống nhất với phần Task 1 về dataset, cột đích và quy ước mốc dự báo. Code hiện lấy `t` là mốc cuối đã quan sát và dự báo `t+1` đến `t+5`.

## Benchmark dự báo trực tiếp và dự báo độ thay đổi

Benchmark thử GRU, LSTM và LSTM + attention với hai cách dự báo và ba cửa sổ 36, 72, 144. Biến thể dự báo độ thay đổi học $\Delta_k = y_{t+k} - y_t$ bằng cách cộng nhiệt độ cuối input vào đầu ra encoder–decoder trước khi tính MSE. Cả hai cách dùng cùng số tham số cho mỗi mô hình. Các cửa sổ được căn để nhãn tương ứng cùng mốc thời gian trong từng split.

```bash
python -m src.task2.benchmark --runs-dir /kaggle/working/task2-benchmarks/member-b
```

`validation.csv` ghi bốn metric gộp và từng bước cho mọi cấu hình. `winners.csv` ghi cấu hình có RMSE validation thấp nhất của mỗi mô hình. `test_and_persistence.csv` đối chiếu các cấu hình đó, ba đối chứng dự báo trực tiếp với cửa sổ 36 và persistence.

Để kiểm tra độ ổn định theo seed, truyền `--confirm đường_dẫn/winners.csv` và `--seed` mới. Lượt này chạy lại các cấu hình đã chọn và các đối chứng L36. Các lựa chọn từ lượt sàng lọc giữ nguyên khi đánh giá seed bổ sung.

### Kết quả sàng lọc ở seed 42

Lượt sàng lọc gồm 18 cấu hình trên hai GPU T4, commit `c3fb8f7`. Mọi cấu hình dùng 36.739 cửa sổ train, 5.121 cửa sổ validation và 10.392 cửa sổ test sau khi căn theo cửa sổ dài nhất. [Kaggle phiên bản 6](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374442216)

RMSE gộp trên validation, tính theo °C.

| Cửa sổ | Cách dự báo | GRU | LSTM | LSTM + attention |
| ---: | --- | ---: | ---: | ---: | ---: |
| 36 | Trực tiếp | 0.4200 | 0.4151 | 0.4622 |
| 36 | Độ thay đổi | 0.4036 | 0.3922 | 0.3950 |
| 72 | Trực tiếp | 0.4221 | 0.4197 | 0.4345 |
| 72 | Độ thay đổi | 0.3996 | 0.3888 | 0.3972 |
| 144 | Trực tiếp | 0.4208 | 0.4042 | 0.4355 |
| 144 | Độ thay đổi | 0.3979 | 0.3941 | 0.3914 |

Dự báo độ thay đổi giảm RMSE validation ở cả chín cặp so với dự báo trực tiếp tại cùng cửa sổ.

Các cấu hình dưới đây được chọn theo validation. Cột đối chứng dùng dự báo trực tiếp và cửa sổ 36. Các metric test được tính lại từ dự báo đã lưu.

| Mô hình | Cửa sổ đã chọn | Test RMSE đối chứng (°C) | Test RMSE đã chọn (°C) | Mức giảm | Test MAE đã chọn (°C) | Test R²/NSE đã chọn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GRU | 144 | 0.4765 | 0.4644 | 2.5% | 0.3335 | 0.9913 |
| LSTM | 72 | 0.4712 | 0.3966 | 15.8% | 0.2713 | 0.9937 |
| LSTM + attention | 144 | 0.6073 | 0.4032 | 33.6% | 0.2755 | 0.9935 |

Persistence đạt RMSE test 0,4646°C. Ở seed 42, LSTM cửa sổ 72 đứng đầu, sau đó là LSTM + attention cửa sổ 144. GRU cửa sổ 144 có RMSE gần bằng persistence.

### Kiểm tra với ba seed

Sau lượt sàng lọc seed 42, hai lượt seed 123 và 2026 chạy lại ba cấu hình đã chọn và ba đối chứng dự báo trực tiếp L36. Tổng cộng có 30 lần huấn luyện trên Kaggle GPU T4. Mỗi cấu hình trong bảng dưới có ba lần chạy trên cùng split, thay đổi seed khởi tạo. SD là độ lệch chuẩn mẫu theo seed. [Kaggle phiên bản 7, commit `b3ee416`](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374454130)

| Mô hình | Cửa sổ của biến thể dự báo độ thay đổi | RMSE đối chứng (°C) | RMSE biến thể đã chọn (°C) | Mức giảm RMSE trung bình | MAE biến thể đã chọn (°C) | R²/NSE của biến thể đã chọn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GRU | 144 | 0,4946 ± 0,0171 | 0,4500 ± 0,0241 | 9,0% | 0,3220 ± 0,0216 | 0,9919 ± 0,0009 |
| LSTM | 72 | 0,5804 ± 0,1003 | 0,4143 ± 0,0384 | 28,6% | 0,2845 ± 0,0302 | 0,9931 ± 0,0013 |
| LSTM + attention | 144 | 0,5807 ± 0,0247 | 0,4034 ± 0,0076 | 30,5% | 0,2733 ± 0,0045 | 0,9935 ± 0,0002 |

Các ô kết quả dùng mean ± SD. Mức giảm tính từ hai RMSE trung bình. Chênh lệch RMSE test giữa biến thể đã chọn và đối chứng âm ở cả ba seed cho từng mô hình. So sánh này đo tác động kết hợp của dự báo độ thay đổi và cửa sổ dài hơn. Bảng validation seed 42 ở trên cho thấy chênh lệch giữa hai cách dự báo khi giữ nguyên cửa sổ.

| Bước | Persistence | GRU L144 | LSTM L72 | LSTM + attention L144 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,1836 | 0,1858 | **0,1633** | 0,1711 |
| 2 | 0,3244 | 0,3092 | 0,2827 | **0,2800** |
| 3 | 0,4437 | 0,4313 | 0,3926 | **0,3802** |
| 4 | 0,5545 | 0,5406 | 0,4970 | **0,4795** |
| 5 | 0,6604 | 0,6357 | 0,5918 | **0,5758** |

Bảng trên ghi RMSE test trung bình theo seed, tính bằng °C. Persistence là đối chứng xác định với RMSE gộp 0,4646°C trên cùng 10.392 cửa sổ test. LSTM + attention L144 có RMSE gộp trung bình thấp nhất và SD nhỏ nhất trong ba cấu hình được chọn. LSTM L72 có RMSE thấp nhất ở bước 1.

## Benchmark kiến trúc theo từng họ

Mỗi họ giữ cửa sổ đã chọn ở benchmark trước. GRU và LSTM + attention dùng 144 mốc, LSTM dùng 72 mốc. Các biến thể giữ 64 units, cách huấn luyện, các mốc đích đã căn chỉnh và đường cộng nhiệt độ cuối của cấu hình đối chứng.

- `state_init` truyền trạng thái cuối của encoder sang trạng thái ban đầu của decoder. [Keras LSTM](https://keras.io/api/layers/recurrent_layers/lstm/)
- `causal_conv` thêm tích chập nhân 5 với 32 kênh trước encoder và ghép đặc trưng mới với input gốc. [Keras Conv1D](https://keras.io/api/layers/convolution_layers/convolution1d/)
- `step_delta` dự báo độ thay đổi giữa từng cặp mốc liên tiếp, rồi cộng dồn để ra 5 giá trị nhiệt độ.
- `multihead` thay attention một đầu bằng cross-attention 4 đầu cho họ LSTM + attention. [Keras MultiHeadAttention](https://keras.io/api/layers/attention_layers/multi_head_attention/)
- `recent_context` đưa sáu độ lệch nhiệt độ gần nhất so với mốc cuối vào tầng dự báo để thử một đường truyền trực tiếp cho tín hiệu ngắn hạn.

```bash
python -m src.task2.architecture_benchmark --runs-dir /kaggle/working/task2-architectures/member-b
```

Lượt sàng lọc dùng seed 42 để xếp hạng theo RMSE validation. Các checkpoint đối chứng dự báo độ thay đổi lấy từ benchmark trước trên cùng split và seed. Dùng `--confirm đường_dẫn/danh_sách.csv` và `--seed` mới để chạy lại đúng các ứng viên đã chọn. CSV cần cột `model` và `architecture`. Lượt lặp đánh giá test cho tất cả ứng viên trong danh sách.

### Sàng lọc 13 biến thể tại seed 42

Dùng 36.739 cửa sổ train và 5.121 cửa sổ validation cùng mốc đích với benchmark trên. Phiên bản 8 chạy 10 biến thể, phiên bản 9 chạy thêm ba biến thể ngữ cảnh gần. [Kaggle phiên bản 8](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374606330) · [Kaggle phiên bản 9](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374612437)

RMSE validation gộp, tính theo °C.

| Kiến trúc | GRU L144 | LSTM L72 | LSTM + attention L144 |
| --- | ---: | ---: | ---: |
| Đối chứng dự báo độ thay đổi | 0.3979 | 0.3888 | 0.3914 |
| `state_init` | 0.3965 | 0.3872 | 0.3986 |
| `causal_conv` | 0.4007 | 0.3963 | 0.4067 |
| `step_delta` | 0.3967 | 0.3902 | 0.3932 |
| `multihead` | — | — | 0.3891 |
| `recent_context` | 0.3887 | 0.3854 | 0.3872 |

Ngữ cảnh gần có RMSE validation thấp nhất ở cả ba họ. Hai biến thể đứng đầu mỗi họ được giữ nguyên khi chạy thêm seed 123 và 2026. Với cả sáu biến thể đó, checkpoint seed 42 đã được đánh giá trên cùng 10.392 cửa sổ test.

### Kiểm tra sáu kiến trúc qua ba seed

Phiên bản 10 bổ sung 12 lượt xác nhận, nâng tổng số lên 25 lượt train tập trung vào kiến trúc. Đối chứng của mỗi họ là mô hình dự báo độ thay đổi đã chọn ở benchmark trước tại cùng cửa sổ. Các giá trị dưới đây tính bằng °C và ghi mean ± SD mẫu trên ba seed 42, 123 và 2026. Mỗi seed dùng cùng các mốc đích. [Kaggle phiên bản 10, commit `ff5b071`](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374615238)

| Mô hình | Kiến trúc | Tham số | RMSE validation | RMSE test |
| --- | --- | ---: | ---: | ---: |
| GRU L144 | Đối chứng | 41.729 | 0,3984 ± 0,0020 | 0,4500 ± 0,0241 |
| GRU L144 | Truyền trạng thái decoder | 41.729 | 0,4000 ± 0,0051 | 0,4518 ± 0,0481 |
| GRU L144 | Ngữ cảnh gần | 41.735 | **0,3917 ± 0,0047** | **0,4313 ± 0,0277** |
| LSTM L72 | Đối chứng | 55.105 | 0,3876 ± 0,0023 | 0,4143 ± 0,0384 |
| LSTM L72 | Truyền trạng thái decoder | 55.105 | 0,3893 ± 0,0025 | **0,4121 ± 0,0053** |
| LSTM L72 | Ngữ cảnh gần | 55.111 | **0,3838 ± 0,0014** | 0,4228 ± 0,0034 |
| LSTM + attention L144 | Đối chứng một đầu | 55.169 | 0,3921 ± 0,0025 | 0,4034 ± 0,0076 |
| LSTM + attention L144 | Ngữ cảnh gần | 55.175 | 0,3937 ± 0,0065 | 0,4022 ± 0,0091 |
| LSTM + attention L144 | Attention 4 đầu | 71.809 | **0,3904 ± 0,0023** | **0,3895 ± 0,0118** |

GRU ngữ cảnh gần giảm RMSE test trung bình 4,2% với 6 tham số bổ sung. Mức giảm xuất hiện ở hai trong ba seed. Trong họ LSTM, ngữ cảnh gần tốt nhất trên validation và ở bước dự báo 1. Truyền trạng thái decoder có RMSE test gộp thấp nhất trong họ LSTM, giảm 0,5% so với đối chứng và chỉ thắng ở một seed.

Attention 4 đầu giảm RMSE validation và test so với attention một đầu ở cả ba seed. RMSE test gộp giảm 3,4%, với MAE trung bình 0,2666°C, R²/NSE trung bình 0,9939 và tăng 16.640 tham số.

| Bước | GRU L144 ngữ cảnh gần | LSTM L72 ngữ cảnh gần | LSTM + attention L144 4 đầu |
| ---: | ---: | ---: | ---: |
| 1 | 0,1589 | **0,1528** | 0,1712 |
| 2 | 0,2874 | 0,2792 | **0,2762** |
| 3 | 0,4064 | 0,3967 | **0,3703** |
| 4 | 0,5203 | 0,5098 | **0,4623** |
| 5 | 0,6213 | 0,6125 | **0,5498** |

Bảng từng bước so sánh ba kiến trúc được chọn theo RMSE validation trung bình của từng họ. LSTM + attention 4 đầu là cấu hình có RMSE test gộp thấp nhất trong benchmark này. Checkpoint seed 2026 của kiến trúc đó có RMSE validation thấp nhất trong ba seed và đạt RMSE test 0,3841°C. Các metric test được đối chiếu lại từ 18 file dự báo của sáu kiến trúc trên cùng 10.392 cửa sổ.

### Cải tiến attention 4 đầu cho dự báo năm bước

Chạy thêm 12 lượt trên Kaggle T4 với ba seed 42, 123 và 2026. Mỗi lượt giữ cửa sổ 144, dự báo độ thay đổi so với nhiệt độ quan sát cuối, dùng loss MSE và chọn checkpoint theo MSE validation. Các cấu hình dùng chung 5.121 cửa sổ validation và 10.392 cửa sổ test với đối chứng. [Kaggle phiên bản 11, commit `b528224`](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374679572) · [Kaggle phiên bản 12, commit `689ccc9`](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374689233)

| Biến thể | Tham số | RMSE validation (°C) | RMSE test (°C) |
| --- | ---: | ---: | ---: |
| Attention 4 đầu (`multihead`) | 71.809 | 0,39040 ± 0,00226 | 0,38955 ± 0,01178 |
| Thêm mã cho năm bước (`multihead_horizon`) | 73.897 | 0,38696 ± 0,00388 | 0,38689 ± 0,00249 |
| Thêm sáu độ lệch nhiệt độ gần nhất (`multihead_recent`) | 71.815 | 0,38493 ± 0,00226 | **0,38227 ± 0,00277** |
| Năm truy vấn attention song song (`multihead_parallel`) | 59.585 | 0,39511 ± 0,00572 | 0,39769 ± 0,01420 |
| Ghép mã bước và ngữ cảnh gần (`multihead_horizon_recent`) | 73.903 | **0,38406 ± 0,00086** | 0,38937 ± 0,01398 |

Cột RMSE ghi trung bình ± độ lệch chuẩn mẫu qua ba seed. Phương án thêm ngữ cảnh gần giảm RMSE test gộp 1,9% và giảm độ lệch chuẩn giữa các seed 76,5% so với đối chứng. RMSE test của ba seed lần lượt là 0,38511, 0,38213 và 0,37958 °C. Checkpoint seed 123 có RMSE validation thấp nhất trong kiến trúc này và đạt MAE test 0,2668 °C, RMSE test 0,3821 °C. Tính trung bình trên cả ba seed, MAE test là 0,2653 °C và R²/NSE là 0,9941.

| RMSE test theo bước (°C) | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention 4 đầu | 0,1712 | 0,2762 | 0,3703 | 0,4623 | 0,5498 |
| Attention 4 đầu + ngữ cảnh gần | 0,1811 | 0,2745 | 0,3632 | 0,4518 | 0,5351 |
| Attention 4 đầu + mã bước + ngữ cảnh gần | 0,1732 | 0,2740 | 0,3629 | 0,4573 | 0,5586 |

Ngữ cảnh gần cải thiện bước 2–5 và làm tăng RMSE bước 1. Khi nhiệt độ thực giảm hơn 0,25 °C so với mốc cuối, độ lệch trung bình dự báo trừ thực tế giảm từ +0,4095 xuống +0,3918 °C. Khi nhiệt độ tăng hơn 0,25 °C, độ lệch đổi từ −0,1588 sang −0,1946 °C. Mô hình kết hợp có RMSE validation thấp nhất nhưng RMSE bước 5 trên test cao hơn đối chứng. Tập test ở đây là tập đã được dùng ở các vòng benchmark trước.

Lấy trung bình đều dự báo của ba checkpoint `multihead_recent` cho RMSE 0,3730 °C trên validation và 0,3686 °C trên test, với chi phí ba lượt suy luận. Mỗi phiên bản Kaggle lưu checkpoint, dự báo và metric ở thư mục riêng theo thành viên, seed và mã lượt chạy.

## Tối ưu tiếp theo từng họ mô hình

Đối chứng của mỗi họ là cấu hình có RMSE test trung bình thấp nhất trong các vòng trước. Mốc thử nghiệm là giảm ít nhất 5% RMSE test trung bình qua ba seed. Mức RMSE tương ứng là 0,40971 °C cho GRU, 0,39152 °C cho LSTM và 0,36316 °C cho LSTM + attention. Các lượt sàng lọc chọn theo RMSE validation ở seed 42, trên cùng 5.121 cửa sổ và năm bước dự báo.

| Thay đổi | GRU | LSTM | LSTM + attention |
| --- | ---: | ---: | ---: |
| Đối chứng | 0,38868 | 0,38725 | 0,38744 |
| Xáo trộn cửa sổ train | 0,39277 | 0,40706 | 0,40723 |
| Nhánh MLP cục bộ + xáo trộn | 0,39230 | 0,40588 | 0,40289 |
| Gộp lịch sử xa + xáo trộn | 0,38901 | 0,40414 | 0,40050 |
| Nhánh MLP cục bộ + giữ thứ tự | 0,38309 | 0,39094 | 0,39018 |
| Thêm sai phân cảm biến chuẩn hóa | 0,39892 | 0,39972 | 0,39808 |
| Giảm learning rate khi validation chững | **0,37874** | **0,38122** | **0,38226** |
| Trung bình trượt lũy thừa của trọng số | 0,37995 | 0,38178 | 0,38670 |
| Nhánh tuyến tính dự báo năm bước | 0,43932 | 0,44587 | 0,43250 |
| Lịch giảm learning rate + chu kỳ ngày–đêm | 0,38501 | 0,39559 | 0,39227 |

RMSE validation tính theo °C. Nhánh MLP cục bộ dùng mức đo cuối và độ lệch của các cảm biến trong 12 mốc gần nhất. Lượt nhiều thang thời gian tiếp tục dùng nhánh MLP và gộp lịch sử xa theo cụm sáu mốc. Sai phân chuẩn hóa dùng độ lệch chuẩn tính từ train. Lượt `scheduled` giữ kiến trúc đối chứng, bắt đầu với learning rate 0,001 và giảm một nửa sau ba epoch validation chững, tới mức sàn 0,00001. Checkpoint được chọn theo MSE validation. [Kaggle phiên bản 13](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374735097) · [Kaggle phiên bản 14](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374738246) · [Kaggle phiên bản 15](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374744005)

Biến thể chu kỳ ngày–đêm dùng sin và cos của chu kỳ 144 mốc, tương ứng 24 giờ ở tần suất 10 phút. Encoder nhận pha trong cửa sổ quan sát. Decoder nhận pha tại năm mốc dự báo tính từ mốc cuối. Chỉ số được nối theo thứ tự train, validation và test vì mỗi split bắt đầu lại từ 0. Cả ba biến thể có RMSE validation cao hơn `scheduled` ở seed 42. [Dữ liệu Weather](https://huggingface.co/datasets/ts-arena/weather/tree/65fe2e6b3cb225fc1ef9aa7120f2a70c08e6c572) · [Kaggle phiên bản 20](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374756769)

### Xác nhận lịch giảm learning rate trên ba seed

Các lượt xác nhận dùng seed 42, 123, 2026 và cùng 10.392 cửa sổ test của đối chứng. Early stopping dùng patience 14 epoch cho `scheduled`. Mỗi ô RMSE test ghi trung bình ± độ lệch chuẩn mẫu qua ba seed. Cả ba họ đều cải thiện RMSE gộp ở từng seed và RMSE trung bình ở cả năm bước. [Kaggle phiên bản 16, commit `a2d482b`](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374748976)

| Họ mô hình | RMSE test đối chứng (°C) | RMSE test `scheduled` (°C) | Mức giảm |
| --- | ---: | ---: | ---: |
| GRU | 0,43127 ± 0,02773 | **0,36289 ± 0,00540** | **15,86%** |
| LSTM | 0,41213 ± 0,00532 | **0,38995 ± 0,00901** | **5,38%** |
| LSTM + attention | 0,38227 ± 0,00277 | **0,36344 ± 0,00049** | 4,93% |

| Họ mô hình | Bước 1 | Bước 2 | Bước 3 | Bước 4 | Bước 5 | MAE gộp | R² / NSE gộp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GRU | 0,14562 | 0,25763 | 0,34854 | 0,43290 | 0,51181 | 0,24339 | 0,99471 |
| LSTM | 0,16107 | 0,27773 | 0,37394 | 0,46401 | 0,54963 | 0,26372 | 0,99389 |
| LSTM + attention | 0,16613 | 0,26203 | 0,34595 | 0,42869 | 0,51057 | 0,24746 | 0,99470 |

Bảng thứ hai ghi trung bình metric test qua ba seed. Năm cột đầu là RMSE tính bằng °C. So với đối chứng cùng họ, RMSE bước 5 của GRU giảm từ 0,62127 xuống 0,51181 °C, LSTM từ 0,58361 xuống 0,54963 °C, và LSTM + attention từ 0,53509 xuống 0,51057 °C. Ensemble trung bình đều ba seed `scheduled` đạt RMSE test 0,35656 °C cho GRU, 0,38202 °C cho LSTM và 0,35873 °C cho LSTM + attention với ba lượt suy luận.

### Hiệu chỉnh sai lệch theo bước cho LSTM + attention

Với mỗi seed của `scheduled`, tính trung bình sai số có dấu trên validation riêng cho bước 1 đến 5. Khi dự báo, trừ giá trị tương ứng ở mỗi bước. Kiểm tra theo thời gian bằng cách tính độ lệch từ nửa đầu validation và áp dụng lên nửa sau cho thấy RMSE giảm ở cả ba seed. Checkpoint cuối dùng cả tập validation để tính năm độ lệch. Dùng `--calibrated-checkpoint PATH` của `src.task2.evaluate` để gộp phép hiệu chỉnh vào một checkpoint Keras riêng, chạy một lượt suy luận.

| Seed | RMSE test `scheduled` (°C) | RMSE test sau hiệu chỉnh (°C) |
| --- | ---: | ---: |
| 42 | 0,36304 | 0,35938 |
| 123 | 0,36398 | 0,36111 |
| 2026 | 0,36329 | 0,35908 |
| Trung bình ± độ lệch chuẩn mẫu | 0,36344 ± 0,00049 | **0,35985 ± 0,00109** |

Kết quả sau hiệu chỉnh giảm **5,86%** so với đối chứng `multihead_recent` và đạt MAE test trung bình 0,24508 °C, R²/NSE 0,99480. RMSE từng bước lần lượt là 0,16383, 0,26315, 0,34523, 0,42429 và 0,50208 °C. Checkpoint seed 2026 có RMSE validation sau hiệu chỉnh thấp nhất trong kiến trúc này, 0,38110 °C. Các kết quả test dùng tập benchmark thời gian đã được đánh giá ở những vòng trước.

Ở lượt sàng lọc cuối, LSTM + attention với đầu ra riêng cho từng bước đạt RMSE validation 0,37943 °C ở seed 42. Encoder hai chiều đạt 0,38595 °C ở cùng seed. Hai biến thể được đánh giá đến vòng sàng lọc validation. [Kaggle phiên bản 21](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374763256)
