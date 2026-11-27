# Task 2 — Dự báo nhiệt độ tại năm mốc liên tiếp

## Bài toán và dữ liệu

Mô hình Encoder–Decoder nhận lịch sử của 21 đặc trưng thời tiết và dự báo một biến đích `T (degC)`. Nếu mốc cuối đã quan sát là $t$, đầu ra gồm $t+1$ đến $t+5$, tương ứng 10 đến 50 phút. Mỗi batch có đầu ra `(batch_size, 5, 1)`. Đánh giá dùng bốn metric theo đề gồm R², NSE, MAE và RMSE. [Bộ dữ liệu Weather đã ghim phiên bản](https://huggingface.co/datasets/ts-arena/weather/tree/65fe2e6b3cb225fc1ef9aa7120f2a70c08e6c572)

Dữ liệu chia theo thời gian thành train, validation và test. Cửa sổ trượt stride 1 được tạo riêng trong từng tập. Các cửa sổ có độ dài đầu vào khác nhau được căn theo cửa sổ 144 để mọi mô hình dự báo đúng cùng mốc đích.

| Train | Validation | Test |
| ---: | ---: | ---: |
| 36.739 cửa sổ | 5.121 cửa sổ | 10.392 cửa sổ |

## Mô hình và huấn luyện

| Mô hình | Mốc đầu vào | Cấu hình cuối |
| --- | ---: | --- |
| Persistence | 1 | Lặp nhiệt độ quan sát cuối cho năm bước |
| Linear Ridge | 144 | Trải phẳng 21 đặc trưng theo thời gian và dự báo trực tiếp năm giá trị. Validation chọn hệ số phạt 0,0001. |
| GRU | 144 | GRU encoder–decoder, ghép sáu độ lệch nhiệt độ gần nhất vào đầu ra decoder |
| LSTM | 72 | LSTM encoder–decoder, truyền trạng thái cuối của encoder sang decoder |
| LSTM + attention | 144 | LSTM encoder–decoder, cross-attention bốn đầu và sáu độ lệch nhiệt độ gần nhất. Sau huấn luyện, mỗi bước được hiệu chỉnh bằng sai số có dấu trung bình trên validation. |

Ba mô hình học sâu dự báo độ thay đổi so với nhiệt độ quan sát cuối. Mỗi mô hình có encoder và decoder 64 units, tối ưu bằng Adam với MSE trên nhiệt độ chuẩn hóa. Batch size là 64, thứ tự cửa sổ train theo thời gian, số epoch tối đa là 100. Learning rate bắt đầu ở 0,001 và giảm một nửa sau ba epoch validation chững, với mức sàn 0,00001. Early stopping dùng patience 14. [Lượt train ba seed trên Kaggle](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374748976)

Train cập nhật trọng số. Validation chọn checkpoint theo MSE và cung cấp năm hệ số hiệu chỉnh cho attention. Test dùng để chấm điểm. Dự báo và nhãn được đổi về °C trước khi tính metric. Mỗi mô hình học sâu chạy ba seed 42, 123 và 2026. Persistence và Linear là baseline xác định. [Lượt chạy Linear trên Kaggle](https://www.kaggle.com/code/ltl1603/dl-group5-task2-member-b?scriptVersionId=374837998)

## Cách tính metric

Gọi $e_{i,h}$ là sai số tại cửa sổ test $i$ và bước $h$. Mỗi bước có $N=10\,392$ cặp dự báo–quan sát. RMSE phạt sai số lớn bằng bình phương, còn MAE đo độ lớn sai số tuyệt đối trung bình.

$$
\mathrm{RMSE}_h=\sqrt{\frac{1}{N}\sum_{i=1}^N e_{i,h}^{2}},
\qquad
\mathrm{MAE}_h=\frac{1}{N}\sum_{i=1}^N |e_{i,h}|.
$$

**RMSE gộp** lấy trung bình bình phương sai số trên cả $5N=51\,960$ cặp cửa sổ–bước, rồi lấy căn một lần. **Trung bình RMSE của năm bước** tính RMSE ở từng bước trước, rồi lấy trung bình cộng của năm kết quả.

$$
\mathrm{RMSE}_{\text{gộp}}=
\sqrt{\frac{1}{5N}\sum_{h=1}^5\sum_{i=1}^N e_{i,h}^{2}}
=\sqrt{\frac{1}{5}\sum_{h=1}^5 \mathrm{RMSE}_h^2},
\qquad
\overline{\mathrm{RMSE}}_{\text{bước}}=
\frac{1}{5}\sum_{h=1}^5 \mathrm{RMSE}_h.
$$

Khi năm bước có cùng số mẫu, RMSE gộp lớn hơn hoặc bằng trung bình RMSE của năm bước. Hai giá trị bằng nhau khi RMSE của các bước bằng nhau. MAE gộp bằng trung bình MAE của năm bước. Với một biến đích, code dùng cùng công thức $1-\sum_j(y_j-\hat y_j)^2/\sum_j(y_j-\bar y)^2$ cho R² và NSE, với $\bar y$ là trung bình quan sát trong phạm vi đang tính. [Mã tính metric](../src/common/metrics.py#L4) · [Hyndman và Athanasopoulos, đánh giá theo bước dự báo](https://otexts.com/fpp3/toolbox.html#example-forecast-horizon-accuracy-with-cross-validation)

## Kết quả test

Trong các bảng dưới, LSTM + attention là bản đã hiệu chỉnh. Với ba mô hình học sâu, mỗi metric được tính riêng cho từng seed rồi lấy trung bình. Số in đậm có giá trị tốt nhất trong hàng, ngoại trừ bảng gộp, nơi số in đậm có giá trị tốt nhất trong cột. [CSV đầy đủ](task2_test_metrics.csv)

### Theo từng bước

**RMSE (°C)**

| Bước | Persistence | Linear Ridge | GRU | LSTM | LSTM + attention |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (10 phút) | 0,18365 | 0,14863 | **0,14562** | 0,16107 | 0,16383 |
| 2 (20 phút) | 0,32440 | 0,26607 | **0,25763** | 0,27773 | 0,26315 |
| 3 (30 phút) | 0,44366 | 0,35507 | 0,34854 | 0,37394 | **0,34523** |
| 4 (40 phút) | 0,55454 | 0,43285 | 0,43290 | 0,46401 | **0,42429** |
| 5 (50 phút) | 0,66040 | 0,50396 | 0,51181 | 0,54963 | **0,50208** |

**MAE (°C)**

| Bước | Persistence | Linear Ridge | GRU | LSTM | LSTM + attention |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (10 phút) | 0,12241 | 0,10146 | **0,10055** | 0,11354 | 0,12101 |
| 2 (20 phút) | 0,21828 | 0,18574 | **0,17985** | 0,19773 | 0,18736 |
| 3 (30 phút) | 0,30008 | 0,25116 | 0,24819 | 0,26892 | **0,24643** |
| 4 (40 phút) | 0,37694 | 0,30912 | 0,31328 | 0,33636 | **0,30510** |
| 5 (50 phút) | 0,45008 | **0,36288** | 0,37508 | 0,40207 | 0,36549 |

**R² và NSE**

| Bước | Persistence | Linear Ridge | GRU | LSTM | LSTM + attention |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (10 phút) | 0,99865 | 0,99911 | **0,99915** | 0,99896 | 0,99892 |
| 2 (20 phút) | 0,99578 | 0,99716 | **0,99734** | 0,99690 | 0,99722 |
| 3 (30 phút) | 0,99210 | 0,99494 | 0,99512 | 0,99438 | **0,99522** |
| 4 (40 phút) | 0,98766 | 0,99248 | 0,99248 | 0,99135 | **0,99277** |
| 5 (50 phút) | 0,98249 | 0,98980 | 0,98948 | 0,98787 | **0,98988** |

GRU có RMSE và MAE thấp nhất ở 10–20 phút. Attention có RMSE thấp nhất ở 30–50 phút. Ở 50 phút, Linear có MAE thấp nhất.

### Tổng hợp năm bước

| Mô hình | RMSE gộp (°C) | Trung bình RMSE 5 bước (°C) | MAE gộp (°C) | R² / NSE gộp |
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
