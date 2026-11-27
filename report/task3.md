# Task 3 — Nhận dạng chuỗi chữ số SVHN bằng CNN–LSTM

## Kết luận về mức độ hoàn thành

Notebook Kaggle đã được cập nhật để chạy benchmark đầy đủ gồm **4 họ mô hình × 5 biến thể = 20 trials**, cùng seed 42:

- Họ mô hình: `cnn_lstm`, `cnn_gru`, `cnn_bilstm`, `cnn_lstm_attention`.
- Biến thể: `base`, `deep_cnn`, `bilstm_encoder`, `additive_attention`, `multihead_attention`.
- Notebook chạy `SELECT=False`, nên mỗi trial sẽ được đánh giá trên train, validation và test.

Tuy nhiên, tại thời điểm viết report này, thư mục output hiện có mới là run cũ của **2 mô hình**, cùng biến thể `base`:

1. `cnn_lstm`: CNN encoder + LSTM decoder tự hồi quy.
2. `cnn_lstm_attention`: CNN encoder + LSTM decoder + attention.

Hai mô hình này **đã được train đầy đủ** trên Kaggle GPU với 30 epoch/mô hình. Mỗi trial đều có checkpoint `model.keras`, `config.json`, `history.json`, `metrics.json`, dự báo trên cả ba split, `error_analysis.csv`, loss plot và confusion matrix. Số dòng dự báo cũng khớp với số mẫu:

| Split | Số mẫu | Dự báo mỗi mô hình |
| --- | ---: | ---: |
| Train | 30.061 | 30.061 |
| Validation | 3.341 | 3.341 |
| Test | 13.068 | 13.068 |

Run cũ đã hoàn tất và đủ artefact cho 2 trial nói trên. Hai họ `cnn_gru`, `cnn_bilstm` và các biến thể mở rộng sẽ có kết quả sau khi notebook mới được chạy lại trên Kaggle; report này không gán kết quả cho các trial chưa có output.

## 1. Dữ liệu và tiền xử lý

Thí nghiệm dùng bộ SVHN Full Numbers, gồm 33.402 ảnh train ban đầu và 13.068 ảnh test. Tập train được chia trong bộ nhớ theo seed 42 thành 30.061 mẫu train và 3.341 mẫu validation; test giữ nguyên 13.068 ảnh. Ảnh được crop vùng chứa toàn bộ chuỗi số, giữ tỉ lệ, pad về kích thước RGB `64 × 128`. Nhãn số 10 của SVHN được đổi thành chữ số 0 và các chữ số được sắp từ trái sang phải.

Decoder dùng token SOS/EOS/PAD, train bằng teacher forcing và inference tự hồi quy. Padding không đóng góp vào loss. Các phép tăng cường chỉ thay đổi nhẹ độ sáng và tương phản.

## 2. Cấu hình huấn luyện thực tế

| Thiết lập | Giá trị |
| --- | --- |
| Seed train / split | 42 / 42 |
| Batch size | 64 |
| Hidden size | 64 |
| Embedding size | 32 |
| Learning rate | 0,001 |
| Optimizer | Adam, global clip norm 1,0 |
| Epoch tối đa | 30 |
| Early stopping patience | 5 |
| Thiết bị | Kaggle GPU (`/GPU:0`) |
| Max digits | 6 |
| Commit dùng trên Kaggle | `e5553bb931a8a62b15d899967da9c49d2c24c8a0` |

Cả hai mô hình đều chạy đủ 30 epoch. Checkpoint tốt nhất được chọn theo `val_loss`: epoch 28 cho `cnn_lstm` và epoch 29 cho `cnn_lstm_attention`. Do validation loss chưa xấu đi liên tiếp đủ 5 epoch, early stopping không dừng sớm.

| Mô hình | Tham số | Thời gian train | Best epoch |
| --- | ---: | ---: | ---: |
| `cnn_lstm` | 90.733 | 1.054,6 giây | 28 |
| `cnn_lstm_attention` | 91.565 | 1.057,8 giây | 29 |

Attention chỉ thêm 832 tham số, tương đương khoảng 0,9% so với mô hình cơ sở.

## 3. Kết quả trên validation và test

`Exact sequence accuracy` là tỉ lệ cả chuỗi được dự đoán chính xác; `CER` là character error rate, càng thấp càng tốt. `Digit accuracy` và `length accuracy` lần lượt đo độ đúng ở mức chữ số và độ dài chuỗi. Các metric số (`MAE`, `RMSE`, `R²/NSE`) được tính trên những dự báo chuyển được thành số; ở đây tất cả dự báo đều hợp lệ.

### Validation

| Mô hình | Exact sequence | CER | Digit accuracy | Length accuracy | MAE | RMSE | R²/NSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cnn_lstm` | 0,2436 | 0,5931 | 0,4055 | 0,8752 | 107,22 | 395,42 | 0,4438 |
| `cnn_lstm_attention` | **0,4325** | **0,4044** | **0,5939** | **0,8970** | **94,42** | 426,57 | 0,3527 |

### Test

| Mô hình | Exact sequence | CER | Digit accuracy | Length accuracy | MAE | RMSE | R²/NSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cnn_lstm` | 0,2551 | 0,5990 | 0,4156 | 0,8919 | 53,15 | **222,66** | **0,3016** |
| `cnn_lstm_attention` | **0,4160** | **0,4303** | **0,5857** | **0,8991** | **50,39** | 236,84 | 0,2098 |

Trên test, attention tăng exact sequence accuracy từ 25,51% lên 41,60%, tức tăng 16,09 điểm phần trăm (khoảng 63,0% tương đối). CER giảm từ 0,5990 xuống 0,4303 và digit accuracy tăng từ 41,56% lên 58,57%. MAE số giảm khoảng 5,2%. Ngược lại, RMSE tăng khoảng 6,4% và R²/NSE giảm; điều này cho thấy attention có nhiều chuỗi/chữ số đúng hơn nhưng vẫn còn một số lỗi số học lớn, làm RMSE nhạy với outlier.

Attention cũng có khoảng cách train–test nhỏ hơn ở các metric chuỗi:

- Exact sequence: train 46,01% → test 41,60%, giảm 4,41 điểm phần trăm.
- CER: train 0,3846 → test 0,4303.
- Digit accuracy: train 61,29% → test 58,57%.

Với `cnn_lstm`, exact sequence trên train là 25,81% và trên test là 25,51%, nhưng mức độ chính xác từng chữ số vẫn thấp hơn rõ rệt. Kết quả này cho thấy attention giúp decoder khai thác tốt hơn các vector đặc trưng theo chiều ngang của ảnh.

## 4. So sánh với baseline

Hai baseline được chạy trên cùng các split và cùng quy ước metric:

| Mô hình | Exact sequence | CER | Digit accuracy | Length accuracy | MAE | RMSE | R²/NSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_heads` | 0,0000 | 1,6755 | 0,1670 | 0,0112 | 2.212,25 | 2.681,54 | -100,2921 |
| `most_common` | 0,0308 | 0,8527 | 0,1021 | 0,1900 | 85,21 | 279,72 | -0,1022 |
| `cnn_lstm` | 0,2551 | 0,5990 | 0,4156 | 0,8919 | 53,15 | **222,66** | **0,3016** |
| `cnn_lstm_attention` | **0,4160** | **0,4303** | **0,5857** | **0,8991** | **50,39** | 236,84 | 0,2098 |

Cả hai mô hình học sâu đều vượt baseline `most_common` trên exact sequence, CER, digit accuracy và length accuracy. Attention đạt exact sequence cao hơn baseline 38,52 điểm phần trăm và RMSE thấp hơn 42,88 đơn vị. `cnn_lstm` có RMSE và R²/NSE tốt nhất trên test, trong khi `cnn_lstm_attention` là mô hình tốt nhất theo các metric nhận dạng chuỗi chính.

## 5. Phân tích lỗi

Lỗi tăng mạnh khi chuỗi dài hơn. Trên test, `cnn_lstm_attention` đạt exact sequence accuracy khoảng 67,50% với chuỗi một chữ số, 41,34% với hai chữ số, 14,46% với ba chữ số và 3,42% với bốn chữ số. Theo vị trí, độ chính xác giảm từ 69,61% ở chữ số đầu xuống 51,88% ở chữ số thứ hai, 28,58% ở chữ số thứ ba và 13,51% ở chữ số thứ tư.

Điều này giải thích vì sao length accuracy gần 90% nhưng exact sequence accuracy chỉ 41,60%: mô hình thường dự đoán được độ dài hoặc một phần chuỗi, nhưng chỉ cần sai một chữ số thì toàn bộ chuỗi bị tính là sai. Các nhầm lẫn phổ biến trong confusion matrix test của attention gồm các cặp `3 ↔ 5`, `0 ↔ 6`, `8 ↔ 6/9` và `9 ↔ 5/6`; đây là các lỗi ở mức chữ số, không phải lỗi sinh token không hợp lệ.

Không có dự báo không hợp lệ ở test cho cả hai mô hình (`invalid_predictions = 0`, `numeric_count = 13.068`).

## 6. Kết luận của run hiện có và trạng thái benchmark mới

Đối với run hiện có, pipeline đã chạy hoàn chỉnh cho hai mô hình. `cnn_lstm_attention` là lựa chọn tốt nhất nếu tiêu chí chính là nhận dạng chuỗi SVHN: exact sequence accuracy 41,60%, CER 0,4303 và digit accuracy 58,57%. `cnn_lstm` vẫn có ưu thế ở RMSE/R² số học trên test, nên có thể giữ làm mô hình đối chứng.

Notebook mới đã sẵn sàng cho benchmark 20 trials. Sau khi chạy Kaggle, cần thay các bảng kết quả trong report bằng `results.csv`/`summary.csv` của run mới và cập nhật phần phân tích winner. Kết quả hiện chỉ dựa trên một seed (42); nếu cần kết luận về độ ổn định, nên chạy thêm seed và báo cáo mean ± sample standard deviation.

## 7. Artefacts và khả năng tái lập

- [Run metadata](../results/task3-runs/member-d/task3_20261127T105913Z_5s_2ok0s/run.json)
- [Bảng kết quả đầy đủ](../results/task3-runs/member-d/task3_20261127T105913Z_5s_2ok0s/results.csv)
- [Bảng tổng hợp](../results/task3-runs/member-d/task3_20261127T105913Z_5s_2ok0s/summary.csv)
- [Metrics và checkpoint `cnn_lstm`](../results/task3-runs/member-d/task3_20261127T105913Z_5s_2ok0s/cnn_lstm_base_seed42/)
- [Metrics và checkpoint `cnn_lstm_attention`](../results/task3-runs/member-d/task3_20261127T105913Z_5s_2ok0s/cnn_lstm_attention_base_seed42/)
- [Kết quả baseline](../results/task3-runs/member-d/baselines/baselines_with_numeric.csv)
- [Notebook Kaggle dùng để train](../notebooks/task3_kaggle.ipynb)

Các link kết quả ở trên trỏ tới run cũ `task3_20261127T105913Z_5s_2ok0s`; chúng sẽ được bổ sung/cập nhật sau khi Kaggle hoàn tất benchmark 20 trials.
