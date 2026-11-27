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
| Persistence | 0,46464 | 0,43333 | 0,29356 | 0,99133 |
| Linear Ridge | 0,36340 | 0,34132 | **0,24207** | 0,99470 |
| GRU | 0,36289 ± 0,00540 | **0,33930** | 0,24339 | 0,99471 |
| LSTM | 0,38995 ± 0,00901 | 0,36528 | 0,26372 | 0,99389 |
| LSTM + attention đã hiệu chỉnh | **0,35985** ± 0,00109 | 0,33971 | 0,24508 | **0,99480** |

Dấu ± là độ lệch chuẩn mẫu của RMSE gộp qua ba seed trên cùng tập test. LSTM + attention có RMSE gộp thấp nhất, giảm 0,98% so với Linear. GRU dẫn đầu theo trung bình RMSE của năm bước. Linear dẫn đầu theo MAE gộp.

Với attention, bước 4–5 chiếm 66,7% tổng sai số bình phương test. Các cửa sổ trượt dùng chung nhiều mốc thời gian, nên khi kiểm định chênh lệch giữa mô hình cần tính đến sự phụ thuộc giữa các sai số dự báo. [Diebold và Mariano, *Comparing Predictive Accuracy*](https://users.ssc.wisc.edu/~behansen/718/DieboldMariano1995.pdf)

## So sánh có và không có attention

Thí nghiệm đối chiếu ở cửa sổ 36 dùng cùng seed 42, cấu hình train và 10.500 cửa sổ test. LSTM thường đạt RMSE gộp **0,5629 °C**, LSTM với dot-product attention đạt **0,5894 °C**. Attention giảm RMSE ở bước 1–2 và tăng RMSE gộp 4,7% trong phép đối chiếu này. Bảng kết quả cuối ở trên đo hiệu quả của các cấu hình đã tối ưu, trong đó cửa sổ quan sát, ngữ cảnh gần và hiệu chỉnh đầu ra cũng khác nhau. [Thí nghiệm đối chiếu](task2_experiments.md#kết-quả-trên-kaggle)

[Bàn giao và lệnh đánh giá lại](task2_handoff.md) · [Nhật ký thí nghiệm và các phiên bản Kaggle](task2_experiments.md)
