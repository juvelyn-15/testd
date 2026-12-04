# Task 3 — Nhận dạng chuỗi chữ số SVHN bằng CNN encoder và sequence decoder

## Tóm tắt trạng thái

Notebook Kaggle đã được cấu hình để chạy benchmark **5 họ mô hình × 6 lựa chọn biến thể = 30 trials**, với seed 42:

- Họ mô hình: `cnn_lstm`, `cnn_gru`, `cnn_bilstm`, `cnn_lstm_attention`, `cnn_transformer`.
- Biến thể truyền qua CLI: `base`, `deep_cnn`, `bilstm_encoder`, `wide_features`, `additive_attention`, `multihead_attention`.
- `SELECT=False`, vì vậy mỗi trial được đánh giá trên train, validation và test.

Output local hiện vẫn là run Kaggle trước đó, chỉ gồm hai trial `cnn_lstm_base_seed42` và `cnn_lstm_attention_base_seed42`. Do đó các số liệu trong báo cáo dưới đây là kết quả đã có; 28 trial mở rộng chưa được ghi nhận là đã chạy cho đến khi output benchmark mới được tải về.

## 1. Dữ liệu và tiền xử lý

Thí nghiệm dùng SVHN Full Numbers, gồm 33.402 ảnh train và 13.068 ảnh test. Không dùng tập `extra` hoặc ảnh single-digit `*_32x32.mat`. Tập train được chia trong bộ nhớ bằng `split_seed=42` thành 30.061 ảnh train và 3.341 ảnh validation; test giữ nguyên 13.068 ảnh.

Mỗi ảnh được crop vùng bao toàn bộ chuỗi số với lề 5%, giữ tỉ lệ và pad về RGB `64 × 128`. Nhãn SVHN được đổi số 10 thành chữ số 0 và sắp theo thứ tự trái sang phải. Decoder dùng các token SOS/EOS/PAD; khi train dùng teacher forcing, còn khi đánh giá sinh chuỗi tự hồi quy.

## 2. Kiến trúc

Kiến trúc chung gồm ba block Conv2D/MaxPooling, average pooling theo chiều cao để tạo 16 vector đặc trưng theo chiều ngang, sau đó tạo trạng thái khởi tạo cho decoder từ phép pooling toàn cục.

| Họ / biến thể | Cách xây dựng |
| --- | --- |
| `cnn_lstm` | CNN encoder + LSTM decoder |
| `cnn_gru` | CNN encoder + GRU decoder |
| `cnn_bilstm` | CNN encoder + BiLSTM encoder + LSTM decoder |
| `cnn_lstm_attention` | CNN encoder + LSTM decoder + dot-product attention |
| `cnn_transformer` | CNN encoder + Transformer encoder-decoder causal |
| `deep_cnn` | Thêm một Conv2D sau block CNN thứ ba |
| `wide_features` | Với Transformer, giữ 32 vector đặc trưng ngang thay vì 16 |
| `bilstm_encoder` | Thêm BiLSTM encoder theo logic của `build_model` |
| `additive_attention` | Dùng `AdditiveAttention` |
| `multihead_attention` | Dùng `MultiHeadAttention` 4 head |

Trong cấu hình notebook hiện tại, `VARIANTS` gồm cả `bilstm_encoder` và `wide_features`, nên lệnh Kaggle truyền 30 tổ hợp model–variant. Hàm `applies()` trong source mô tả các variant nào thực sự có ý nghĩa cho từng họ; vì vậy khi phân tích kết quả cần kiểm tra cả tên trial và số tham số, không chỉ đếm số dòng.

## 3. Cấu hình huấn luyện

| Thiết lập | Giá trị |
| --- | --- |
| Input | ảnh RGB `64 × 128` |
| Output | tối đa `max_digits + 1` token, gồm EOS |
| Hidden size | 64 |
| Embedding size | 32 cho decoder RNN; Transformer dùng hidden size 64 |
| Loss | sparse categorical cross-entropy từ logits |
| Optimizer | Adam, learning rate 0,001 |
| Gradient clipping | global clip norm 1,0 |
| Batch size | 64 |
| Epoch tối đa | 30 |
| Early stopping | theo `val_loss`, patience 5, nạp checkpoint tốt nhất |
| Augmentation | thay đổi nhẹ brightness/contrast trên train |
| Seed train / split | 42 / 42 |
| Thiết bị | Kaggle GPU (`/GPU:0`) |

Metric được tính sau train bằng inference tự hồi quy trên cả ba split. Padding không đóng góp vào loss và inference không cho sinh PAD/SOS.

## 4. Metric

- **Exact sequence accuracy:** tỉ lệ ảnh có toàn bộ chuỗi dự đoán đúng.
- **CER:** tổng khoảng cách Levenshtein chia tổng số chữ số thật; càng thấp càng tốt.
- **Digit accuracy:** độ chính xác ở mức chữ số.
- **Length accuracy:** độ chính xác của độ dài chuỗi.
- **MAE, RMSE, R²/NSE:** tính sau khi chuyển chuỗi thành số nguyên; chỉ dùng các dự báo hợp lệ.

Metric số nhạy với vị trí chữ số: sai ở hàng cao làm MAE/RMSE tăng mạnh. Vì vậy exact sequence, CER và digit accuracy là các chỉ số chính để đánh giá nhận dạng.

## 5. Kết quả run Kaggle hiện có

Run hiện có dùng commit `e5553bb931a8a62b15d899967da9c49d2c24c8a0`, seed 42, chỉ train hai mô hình `base`. Cả hai chạy đủ 30 epoch và có checkpoint, history, metrics, predictions, error analysis, loss plot và confusion matrix.

### Test

| Mô hình | Exact sequence | CER | Digit accuracy | Length accuracy | MAE | RMSE | R²/NSE | Invalid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cnn_lstm` | 0,2551 | 0,5990 | 0,4156 | 0,8919 | 53,15 | **222,66** | **0,3016** | 0 |
| `cnn_lstm_attention` | **0,4160** | **0,4303** | **0,5857** | **0,8991** | **50,39** | 236,84 | 0,2098 | 0 |

Attention tăng exact sequence accuracy từ 25,51% lên 41,60% và tăng digit accuracy từ 41,56% lên 58,57%. CER giảm từ 0,5990 xuống 0,4303 và MAE giảm khoảng 5,2%. Ngược lại, RMSE và R²/NSE của attention kém hơn do một số lỗi số học lớn nhạy với outlier.

### Validation

| Mô hình | Exact sequence | CER | Digit accuracy | Length accuracy | MAE | RMSE | R²/NSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cnn_lstm` | 0,2436 | 0,5931 | 0,4055 | 0,8752 | 107,22 | 395,42 | 0,4438 |
| `cnn_lstm_attention` | **0,4325** | **0,4044** | **0,5939** | **0,8970** | **94,42** | 426,57 | 0,3527 |

### So sánh baseline trên test

| Mô hình | Exact sequence | CER | Digit accuracy | Length accuracy | MAE | RMSE | R²/NSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_heads` | 0,0000 | 1,6755 | 0,1670 | 0,0112 | 2.212,25 | 2.681,54 | -100,2921 |
| `most_common` | 0,0308 | 0,8527 | 0,1021 | 0,1900 | 85,21 | 279,72 | -0,1022 |
| `cnn_lstm` | 0,2551 | 0,5990 | 0,4156 | 0,8919 | 53,15 | **222,66** | **0,3016** |
| `cnn_lstm_attention` | **0,4160** | **0,4303** | **0,5857** | **0,8991** | **50,39** | 236,84 | 0,2098 |

Cả hai mô hình học sâu vượt `most_common` trên các metric nhận dạng chuỗi. Attention là mô hình tốt nhất theo exact sequence, CER, digit accuracy và length accuracy trong run hiện có; `cnn_lstm` tốt hơn theo RMSE và R²/NSE.

## 6. Phân tích lỗi

Với `cnn_lstm_attention` trên test, exact sequence accuracy giảm theo độ dài chuỗi: khoảng 67,50% cho chuỗi một chữ số, 41,34% cho hai chữ số, 14,46% cho ba chữ số và 3,42% cho bốn chữ số. Theo vị trí, độ chính xác giảm từ 69,61% ở chữ số đầu xuống 51,88%, 28,58% và 13,51% ở các vị trí tiếp theo.

Vì exact sequence chỉ tính đúng khi toàn bộ chuỗi đúng, mô hình có thể đạt length accuracy gần 90% nhưng exact sequence chỉ 41,60%. Cả hai mô hình đều có `invalid_predictions=0` trên test.

## 7. Trạng thái benchmark đầy đủ

Notebook mới đã sẵn sàng chạy 30 trials. Sau khi Kaggle chạy xong, cần cập nhật report bằng `results.csv` và `summary.csv` của run mới, bổ sung:

1. Bảng validation/test của toàn bộ trial.
2. Bảng xếp hạng theo exact sequence accuracy và CER.
3. So sánh số tham số, thời gian train và loss.
4. Confusion matrix, accuracy theo độ dài/vị trí và các ví dụ lỗi của model tốt nhất.

Các trial mở rộng chưa được coi là có kết quả chỉ từ việc notebook đã được sửa; cần có artefact tương ứng trong `results/task3-runs`.

## 8. Artefacts

- [Notebook Kaggle](../notebooks/task3_kaggle.ipynb)
- [Run metadata hiện có](../results/task3-runs/member-d/task3_20261127T105913Z_5s_2ok0s/run.json)
- [Kết quả hiện có](../results/task3-runs/member-d/task3_20261127T105913Z_5s_2ok0s/results.csv)
- [Bảng tổng hợp hiện có](../results/task3-runs/member-d/task3_20261127T105913Z_5s_2ok0s/summary.csv)
- [Baseline](../results/task3-runs/member-d/baselines/baselines_with_numeric.csv)
- [Source kiến trúc](../src/task3/architectures.py)

## 9. Giới hạn

- Kết quả hiện có chỉ dùng một seed 42.
- Output hiện tại chưa bao phủ 28 trial mở rộng của cấu hình benchmark mới.
- Metric số không phản ánh đầy đủ lỗi ký tự và leading zero.
- Cần chạy thêm nhiều seed nếu muốn báo cáo độ ổn định bằng mean ± sample standard deviation.
