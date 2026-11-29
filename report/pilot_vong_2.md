# Pilot vòng 2 cho Weather và SVHN

Đã hoàn thành **4 lượt train và 2 lượt chấm test từ checkpoint đã chọn**.
**Weather** giữ LSTM + attention `scheduled` vì `step_heads` giảm RMSE trên validation và tăng RMSE trên test.
**SVHN** đưa `deep_cnn` vào benchmark nhiều seed vì tỷ lệ đọc đúng toàn chuỗi trên test tăng từ 69,69% lên 78,43% và CER giảm từ 0,1897 xuống 0,1333.

Mỗi cấu hình chạy một lượt với seed 42 trên CPU Apple M3 Pro và dùng đối chứng đã lưu từ pilot trước.
Chọn tối đa một ứng viên mỗi task trên validation trước khi chạy test.
Các ngưỡng áp dụng trên số chưa làm tròn.

## Cấu hình

- Weather giữ 144 mốc × 21 biến, horizon 5, batch 64, tối đa 20 epoch và lịch learning rate của pilot.
- `step_heads` dùng năm head Dense riêng trên đầu ra decoder của LSTM + multi-head attention.
- `patch_history` chiếu 108 mốc cũ qua Conv1D stride 6, giữ 36 mốc gần và giảm còn 54 bước encoder.
- SVHN giữ ảnh 64 × 128, decoder causal 7 vị trí, batch 64, tối đa 15 epoch và split seed 42.
- `deep_cnn` thêm một lớp Conv2D trước pooling cuối, giữ 16 vị trí ngang.
- `wide_features` đổi pooling cuối sang (2, 1) để có 32 vị trí ngang và giữ số lớp CNN.

Cả hai task dùng Adam 0,001, global clip norm 1,0 và patience 5.
Các số liệu công bố hỗ trợ chọn cấu hình.
Mức cải thiện trong báo cáo được đo trên giao thức của repo.
[Đối chứng pilot](transformer_pilot.md) · [Sàng lọc Weather](task2_experiments.md) · [SegRNN](https://arxiv.org/abs/2308.11200) · [PatchTST](https://arxiv.org/abs/2211.14730) · [Goodfellow và cộng sự](https://arxiv.org/abs/1312.6082) · [ST-CNN trên SVHN](https://arxiv.org/abs/1506.02025)

## Task 2 - Weather

| Cấu hình | RMSE validation (°C) | RMSE giảm (°C) | Tham số | Epoch / tốt nhất | CPU (giây) |
| --- | --- | --- | --- | --- | --- |
| LSTM + attention scheduled | 0,38227 | 0,00000 | 71815 | 20 / 17 | 469,3 |
| step_heads | 0,37942 | 0,00285 | 72355 | 18 / 13 | 430,5 |
| patch_history | 0,38138 | 0,00089 | 74482 | 20 / 16 | 218,2 |

### Validation theo bước

| Cấu hình | Bước | RMSE (°C) | MAE (°C) | R² | NSE |
| --- | --- | --- | --- | --- | --- |
| LSTM + attention scheduled | Gộp | 0,38227 | 0,26178 | 0,99496 | 0,99496 |
| LSTM + attention scheduled | 10 phút | 0,17080 | 0,12198 | 0,99899 | 0,99899 |
| LSTM + attention scheduled | 20 phút | 0,28447 | 0,20296 | 0,99721 | 0,99721 |
| LSTM + attention scheduled | 30 phút | 0,37260 | 0,26835 | 0,99521 | 0,99521 |
| LSTM + attention scheduled | 40 phút | 0,45103 | 0,32791 | 0,99299 | 0,99299 |
| LSTM + attention scheduled | 50 phút | 0,52754 | 0,38768 | 0,99041 | 0,99041 |
| step_heads | Gộp | 0,37942 | 0,25898 | 0,99504 | 0,99504 |
| step_heads | 10 phút | 0,16234 | 0,11452 | 0,99909 | 0,99909 |
| step_heads | 20 phút | 0,28364 | 0,20226 | 0,99723 | 0,99723 |
| step_heads | 30 phút | 0,37372 | 0,27032 | 0,99519 | 0,99519 |
| step_heads | 40 phút | 0,44975 | 0,32714 | 0,99303 | 0,99303 |
| step_heads | 50 phút | 0,52065 | 0,38063 | 0,99066 | 0,99066 |
| patch_history | Gộp | 0,38138 | 0,26159 | 0,99499 | 0,99499 |
| patch_history | 10 phút | 0,17412 | 0,12531 | 0,99895 | 0,99895 |
| patch_history | 20 phút | 0,28738 | 0,20595 | 0,99715 | 0,99715 |
| patch_history | 30 phút | 0,37376 | 0,26950 | 0,99518 | 0,99518 |
| patch_history | 40 phút | 0,44960 | 0,32560 | 0,99303 | 0,99303 |
| patch_history | 50 phút | 0,52202 | 0,38156 | 0,99061 | 0,99061 |

### Test của ứng viên được chọn

| Cấu hình | Bước | RMSE (°C) | MAE (°C) | R² | NSE |
| --- | --- | --- | --- | --- | --- |
| LSTM + attention scheduled / Test trước hiệu chỉnh | Gộp | 0,36304 | 0,24925 | 0,99471 | 0,99471 |
| LSTM + attention scheduled / Test trước hiệu chỉnh | 10 phút | 0,16578 | 0,12426 | 0,99890 | 0,99890 |
| LSTM + attention scheduled / Test trước hiệu chỉnh | 20 phút | 0,26126 | 0,18617 | 0,99726 | 0,99726 |
| LSTM + attention scheduled / Test trước hiệu chỉnh | 30 phút | 0,34538 | 0,24783 | 0,99521 | 0,99521 |
| LSTM + attention scheduled / Test trước hiệu chỉnh | 40 phút | 0,42864 | 0,31163 | 0,99262 | 0,99262 |
| LSTM + attention scheduled / Test trước hiệu chỉnh | 50 phút | 0,51013 | 0,37636 | 0,98955 | 0,98955 |
| step_heads / Test trước hiệu chỉnh | Gộp | 0,36266 | 0,24602 | 0,99472 | 0,99472 |
| step_heads / Test trước hiệu chỉnh | 10 phút | 0,14720 | 0,10445 | 0,99913 | 0,99913 |
| step_heads / Test trước hiệu chỉnh | 20 phút | 0,26044 | 0,18460 | 0,99728 | 0,99728 |
| step_heads / Test trước hiệu chỉnh | 30 phút | 0,35294 | 0,25545 | 0,99500 | 0,99500 |
| step_heads / Test trước hiệu chỉnh | 40 phút | 0,43084 | 0,31341 | 0,99255 | 0,99255 |
| step_heads / Test trước hiệu chỉnh | 50 phút | 0,50786 | 0,37219 | 0,98965 | 0,98965 |
| LSTM + attention scheduled / Test sau hiệu chỉnh | Gộp | 0,35939 | 0,24545 | 0,99482 | 0,99482 |
| LSTM + attention scheduled / Test sau hiệu chỉnh | 10 phút | 0,15817 | 0,11513 | 0,99900 | 0,99900 |
| LSTM + attention scheduled / Test sau hiệu chỉnh | 20 phút | 0,26074 | 0,18527 | 0,99727 | 0,99727 |
| LSTM + attention scheduled / Test sau hiệu chỉnh | 30 phút | 0,34479 | 0,24769 | 0,99523 | 0,99523 |
| LSTM + attention scheduled / Test sau hiệu chỉnh | 40 phút | 0,42515 | 0,30891 | 0,99274 | 0,99274 |
| LSTM + attention scheduled / Test sau hiệu chỉnh | 50 phút | 0,50317 | 0,37023 | 0,98984 | 0,98984 |
| step_heads / Test sau hiệu chỉnh | Gộp | 0,36371 | 0,24612 | 0,99469 | 0,99469 |
| step_heads / Test sau hiệu chỉnh | 10 phút | 0,14527 | 0,10184 | 0,99915 | 0,99915 |
| step_heads / Test sau hiệu chỉnh | 20 phút | 0,26008 | 0,18390 | 0,99728 | 0,99728 |
| step_heads / Test sau hiệu chỉnh | 30 phút | 0,35356 | 0,25559 | 0,99498 | 0,99498 |
| step_heads / Test sau hiệu chỉnh | 40 phút | 0,43349 | 0,31558 | 0,99246 | 0,99246 |
| step_heads / Test sau hiệu chỉnh | 50 phút | 0,50967 | 0,37372 | 0,98957 | 0,98957 |

`step_heads` vượt ngưỡng giảm 0,002 °C trên validation và được chọn chấm test.
Sau hiệu chỉnh, RMSE test của `step_heads` tăng **0,00432 °C** khi gộp 5 bước và tăng **0,00650 °C** ở bước 5 so với đối chứng.
`patch_history` giảm khoảng **54%** thời gian train quan sát được, với RMSE validation cải thiện **0,00089 °C**, dưới ngưỡng chọn chấm test.
**Khuyến nghị Task 2.** Chưa đủ bằng chứng để chọn `step_heads`. Giữ LSTM + attention `scheduled`.

## Task 3 - SVHN Full Numbers

| Cấu hình | Tham số | Epoch / tốt nhất | CPU (giây) |
| --- | --- | --- | --- |
| CNN + Transformer | 143181 | 15 / 14 | 726,2 |
| deep_cnn | 180109 | 15 / 13 | 851,6 |
| wide_features | 144205 | 15 / 15 | 739,2 |

### Validation

| Cấu hình | Đúng toàn chuỗi | CER | Đúng chữ số | Đúng độ dài | MAE | RMSE | R² | NSE | Không hợp lệ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN + Transformer | 69,23% | 0,1914 | 80,75% | 92,82% | 61,0198 | 386,6204 | 0,4682 | 0,4682 | 0 |
| deep_cnn | 77,55% | 0,1350 | 86,32% | 94,73% | 45,2682 | 331,1822 | 0,6098 | 0,6098 | 0 |
| wide_features | 71,12% | 0,1746 | 82,93% | 94,19% | 45,7174 | 330,0486 | 0,6125 | 0,6125 | 0 |

### Test của ứng viên được chọn

| Cấu hình | Đúng toàn chuỗi | CER | Đúng chữ số | Đúng độ dài | MAE | RMSE | R² | NSE | Không hợp lệ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN + Transformer | 69,69% | 0,1897 | 81,54% | 94,70% | 26,6182 | 201,9614 | 0,4254 | 0,4254 | 0 |
| deep_cnn | 78,43% | 0,1333 | 87,14% | 95,50% | 22,5860 | 230,4409 | 0,2520 | 0,2520 | 0 |

`deep_cnn` vượt ngưỡng tăng 2 điểm phần trăm trên validation và có CER thấp hơn đối chứng.
`wide_features` tăng **1,89 điểm phần trăm** trên validation và dừng ở vòng sàng lọc.
Trên test, exact tăng **8,74 điểm phần trăm** và CER giảm **0,0564**.
RMSE khi quy chuỗi thành số nguyên tăng từ **201,96 lên 230,44** dù MAE số giảm.
Khuyến nghị dựa trên exact và CER, hai chỉ số chính của bài toán nhận dạng chuỗi.
**Khuyến nghị Task 3.** Đưa `deep_cnn` vào benchmark nhiều seed.

### Chuỗi 3 và 4 chữ số

| Cấu hình | Tập | Độ dài | Số mẫu | Đúng toàn chuỗi | CER |
| --- | --- | --- | --- | --- | --- |
| CNN + Transformer | validation | 3 | 837 | 59,98% | 0,1967 |
| CNN + Transformer | validation | 4 | 144 | 36,81% | 0,2778 |
| deep_cnn | validation | 3 | 837 | 70,25% | 0,1422 |
| deep_cnn | validation | 4 | 144 | 51,39% | 0,1788 |
| wide_features | validation | 3 | 837 | 63,08% | 0,1708 |
| wide_features | validation | 4 | 144 | 54,86% | 0,1858 |
| CNN + Transformer | test | 3 | 2081 | 58,91% | 0,1916 |
| CNN + Transformer | test | 4 | 146 | 33,56% | 0,2414 |
| deep_cnn | test | 3 | 2081 | 68,43% | 0,1446 |
| deep_cnn | test | 4 | 146 | 45,89% | 0,1969 |

## Lệnh chạy và artefact

```bash
python -m src.task2.transformer_pilot step_heads
python -m src.task2.transformer_pilot patch_history
python -m src.task3.transformer_pilot deep_cnn
python -m src.task3.transformer_pilot wide_features
```

Thêm `--test` vào lệnh của cấu hình đã chọn để chấm checkpoint có sẵn.
Checkpoint, dự báo, metric, log và biên bản chọn ứng viên nằm trong `results/pilot_vong_2/`.
Một seed dùng để quyết định cấu hình nào đáng xác nhận ở vòng tiếp theo.
