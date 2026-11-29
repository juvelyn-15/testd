# Pilot Transformer encoder-decoder trên CPU

Đã hoàn thành **4/4 lượt train và đánh giá**.
**Task 2 giữ LSTM + attention.** Transformer tăng RMSE test sau hiệu chỉnh từ 0,35939 lên 0,40896 °C và mất khoảng 1,61 lần thời gian train.
**Task 3 đưa Transformer vào benchmark nhiều seed.** Exact sequence accuracy test tăng từ 23,03% lên 69,69% và CER giảm từ 0,5985 xuống 0,1897, với thời gian train tăng khoảng 7%.

Mỗi cấu hình dùng seed 42 và chạy một lần.
Hai mô hình trong từng task dùng cùng dữ liệu, ngân sách train và tiêu chí chọn checkpoint.
Máy chạy là Apple M3 Pro với 18 GiB RAM, Python 3.12.2 và TensorFlow 2.18.0 trên CPU.

Mỗi Transformer có một encoder block và một decoder block, độ rộng 64, attention 4 đầu, FFN 128 và dropout 0.
Kiểm tra trước train xác nhận shape, loss hữu hạn và dự báo sau khi nạp lại checkpoint.
Với SVHN, phép kiểm tra causal mask đổi token tương lai và xác nhận logits các vị trí trước đó giữ nguyên.
Thời gian trong các bảng đo từ lúc gọi `fit()` đến khi hàm kết thúc, gồm validation trong lúc train.

## Task 2 - Weather

Input gồm 144 mốc × 21 biến và output gồm 5 bước nhiệt độ.
Transformer dùng Dense chiếu input và mã vị trí, một encoder self-attention, rồi lấy vector mốc cuối, lặp 5 lần và thêm mã bước để đưa vào decoder self-attention, cross-attention và FFN.
Đầu ra cộng lại nhiệt độ quan sát cuối.
Đối chứng dùng LSTM + attention cấu hình `scheduled` và cùng cách dự báo độ thay đổi.
Cả hai dùng MSE, Adam 0,001, clip norm 1,0, batch 64, tối đa 20 epoch, patience 5 và giảm learning rate sau 3 epoch validation chững.
Đánh giá trên 5.121 cửa sổ validation và 10.392 cửa sổ test cùng mốc đích.

| Mô hình | Tham số | Epoch đã chạy | Epoch tốt nhất | Train CPU (giây) |
| --- | --- | --- | --- | --- |
| LSTM + attention đối chứng | 71815 | 20 | 17 | 469,3 |
| Transformer | 94721 | 20 | 15 | 754,0 |

| Mô hình | Tập | RMSE (°C) | MAE (°C) | R² | NSE |
| --- | --- | --- | --- | --- | --- |
| LSTM + attention đối chứng | Validation | 0,38227 | 0,26178 | 0,99496 | 0,99496 |
| LSTM + attention đối chứng | Test | 0,36304 | 0,24925 | 0,99471 | 0,99471 |
| LSTM + attention đối chứng | Test sau hiệu chỉnh | 0,35939 | 0,24545 | 0,99482 | 0,99482 |
| Transformer | Validation | 0,40040 | 0,27560 | 0,99447 | 0,99447 |
| Transformer | Test | 0,41343 | 0,28368 | 0,99314 | 0,99314 |
| Transformer | Test sau hiệu chỉnh | 0,40896 | 0,28374 | 0,99329 | 0,99329 |

Chênh lệch RMSE khi lấy đối chứng trừ Transformer là `-0,01813 °C` trên validation, `-0,04957 °C` trên test sau hiệu chỉnh và `-0,05158 °C` ở bước 5 sau hiệu chỉnh.
Ngưỡng là giảm tối thiểu 0,002 °C trên validation, giảm RMSE test sau hiệu chỉnh và giữ RMSE bước 5 không tăng.
**Kết luận.** Chưa đạt ngưỡng pilot. Giữ cấu hình đối chứng cho vòng tiếp theo.

### Validation theo bước

| Mô hình | Bước | RMSE (°C) | MAE (°C) | R² | NSE |
| --- | --- | --- | --- | --- | --- |
| LSTM + attention đối chứng | 10 phút | 0,17080 | 0,12198 | 0,99899 | 0,99899 |
| Transformer | 10 phút | 0,19756 | 0,14521 | 0,99865 | 0,99865 |
| LSTM + attention đối chứng | 20 phút | 0,28447 | 0,20296 | 0,99721 | 0,99721 |
| Transformer | 20 phút | 0,30489 | 0,21823 | 0,99680 | 0,99680 |
| LSTM + attention đối chứng | 30 phút | 0,37260 | 0,26835 | 0,99521 | 0,99521 |
| Transformer | 30 phút | 0,39260 | 0,28212 | 0,99469 | 0,99469 |
| LSTM + attention đối chứng | 40 phút | 0,45103 | 0,32791 | 0,99299 | 0,99299 |
| Transformer | 40 phút | 0,46906 | 0,33824 | 0,99242 | 0,99242 |
| LSTM + attention đối chứng | 50 phút | 0,52754 | 0,38768 | 0,99041 | 0,99041 |
| Transformer | 50 phút | 0,54356 | 0,39421 | 0,98982 | 0,98982 |

### Test theo bước

| Mô hình | Bước | RMSE (°C) | MAE (°C) | R² | NSE |
| --- | --- | --- | --- | --- | --- |
| LSTM + attention đối chứng | 10 phút | 0,16578 | 0,12426 | 0,99890 | 0,99890 |
| Transformer | 10 phút | 0,18180 | 0,13128 | 0,99867 | 0,99867 |
| LSTM + attention đối chứng | 20 phút | 0,26126 | 0,18617 | 0,99726 | 0,99726 |
| Transformer | 20 phút | 0,29865 | 0,21221 | 0,99642 | 0,99642 |
| LSTM + attention đối chứng | 30 phút | 0,34538 | 0,24783 | 0,99521 | 0,99521 |
| Transformer | 30 phút | 0,40372 | 0,29274 | 0,99346 | 0,99346 |
| LSTM + attention đối chứng | 40 phút | 0,42864 | 0,31163 | 0,99262 | 0,99262 |
| Transformer | 40 phút | 0,48986 | 0,35881 | 0,99037 | 0,99037 |
| LSTM + attention đối chứng | 50 phút | 0,51013 | 0,37636 | 0,98955 | 0,98955 |
| Transformer | 50 phút | 0,57395 | 0,42337 | 0,98678 | 0,98678 |

### Test sau hiệu chỉnh theo bước

| Mô hình | Bước | RMSE (°C) | MAE (°C) | R² | NSE |
| --- | --- | --- | --- | --- | --- |
| LSTM + attention đối chứng | 10 phút | 0,15817 | 0,11513 | 0,99900 | 0,99900 |
| Transformer | 10 phút | 0,19802 | 0,14751 | 0,99843 | 0,99843 |
| LSTM + attention đối chứng | 20 phút | 0,26074 | 0,18527 | 0,99727 | 0,99727 |
| Transformer | 20 phút | 0,30704 | 0,22002 | 0,99622 | 0,99622 |
| LSTM + attention đối chứng | 30 phút | 0,34479 | 0,24769 | 0,99523 | 0,99523 |
| Transformer | 30 phút | 0,40416 | 0,29312 | 0,99344 | 0,99344 |
| LSTM + attention đối chứng | 40 phút | 0,42515 | 0,30891 | 0,99274 | 0,99274 |
| Transformer | 40 phút | 0,48131 | 0,35144 | 0,99070 | 0,99070 |
| LSTM + attention đối chứng | 50 phút | 0,50317 | 0,37023 | 0,98984 | 0,98984 |
| Transformer | 50 phút | 0,55475 | 0,40663 | 0,98765 | 0,98765 |

## Task 3 - SVHN Full Numbers

Cả hai mô hình dùng chung CNN ba block trên ảnh RGB 64 × 128, crop và augmentation hiện tại.
Transformer thêm vị trí vào 16 vector ngang của CNN, tự chú ý trên ảnh rồi đọc bằng decoder causal và cross-attention.
Cả hai dùng teacher forcing, bỏ loss của PAD và giải mã greedy với tối đa 7 token gồm EOS.
Cả hai dùng sparse cross-entropy từ logits, Adam 0,001, clip norm 1,0, batch 64, tối đa 15 epoch và patience 5.
Tập validation có 3.341 ảnh và tập test có 13.068 ảnh.

| Mô hình | Tham số | Epoch đã chạy | Epoch tốt nhất | Train CPU (giây) |
| --- | --- | --- | --- | --- |
| LSTM + attention đối chứng | 91565 | 15 | 15 | 679,4 |
| Transformer | 143181 | 15 | 14 | 726,2 |

| Mô hình | Tập | Đúng toàn chuỗi | CER | Đúng chữ số | Đúng độ dài | MAE | RMSE | R² | NSE | Không hợp lệ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LSTM + attention đối chứng | Validation | 21,31% | 0,5919 | 41,05% | 84,56% | 124,9644 | 436,5286 | 0,3221 | 0,3221 | 0 |
| LSTM + attention đối chứng | Test | 23,03% | 0,5985 | 42,38% | 86,64% | 54,5149 | 229,0777 | 0,2608 | 0,2608 | 0 |
| Transformer | Validation | 69,23% | 0,1914 | 80,75% | 92,82% | 61,0198 | 386,6204 | 0,4682 | 0,4682 | 0 |
| Transformer | Test | 69,69% | 0,1897 | 81,54% | 94,70% | 26,6182 | 201,9614 | 0,4254 | 0,4254 | 0 |

Độ chính xác toàn chuỗi thay đổi `+47,92` điểm phần trăm trên validation và `+46,66` điểm trên test.
CER thay đổi `-0,4004` trên validation và `-0,4088` trên test.
Ngưỡng là tăng ít nhất 2 điểm phần trăm trên validation, tăng trên test và CER không tăng ở cả hai tập.
**Kết luận.** Đạt ngưỡng pilot. Đưa Transformer vào benchmark xác nhận nhiều seed.
Pilot so sánh hai cấu hình hoàn chỉnh, gồm cả khác biệt về số tham số và kích thước embedding, nên mức tăng chưa được tách riêng theo từng thành phần.

### Chuỗi 3 và 4 chữ số

| Mô hình | Tập | Độ dài | Số ảnh | Đúng toàn chuỗi | CER |
| --- | --- | --- | --- | --- | --- |
| LSTM + attention đối chứng | Validation | 3 | 837 | 5,02% | 0,6101 |
| LSTM + attention đối chứng | Validation | 4 | 144 | 0,69% | 0,6319 |
| LSTM + attention đối chứng | Test | 3 | 2081 | 5,29% | 0,6036 |
| LSTM + attention đối chứng | Test | 4 | 146 | 1,37% | 0,6233 |
| Transformer | Validation | 3 | 837 | 59,98% | 0,1967 |
| Transformer | Validation | 4 | 144 | 36,81% | 0,2778 |
| Transformer | Test | 3 | 2081 | 58,91% | 0,1916 |
| Transformer | Test | 4 | 146 | 33,56% | 0,2414 |

## Lệnh chạy và artefact

Chạy từng lệnh từ gốc repo theo thứ tự dưới đây, với Python 3.12 có TensorFlow 2.18.

```bash
python -m src.task2.transformer_pilot control
python -m src.task2.transformer_pilot transformer
python -m src.task3.transformer_pilot control
python -m src.task3.transformer_pilot transformer
```

[Script Weather](../src/task2/transformer_pilot.py) · [Script SVHN](../src/task3/transformer_pilot.py) · [Các lớp dùng chung](../src/common/transformer_pilot.py)

Các lệnh tạo artefact local trong `results/transformer_pilot/`, thư mục được Git bỏ qua.

- Weather đối chứng dùng `task2/control/`.
- Weather Transformer dùng `task2/transformer/`.
- SVHN đối chứng dùng `task3/control/`.
- SVHN Transformer dùng `task3/transformer/`.

Kết quả pilot dùng một seed và ngân sách epoch cố định.
Kết quả công bố trên Weather dài hạn hoặc benchmark OCR khác cung cấp bối cảnh kiến trúc.
[Transformer gốc](https://arxiv.org/abs/1706.03762) · [PatchTST](https://arxiv.org/abs/2211.14730) · [PARSeq](https://arxiv.org/abs/2207.06966) · [Thí nghiệm Weather](task2_experiments.md) · [Báo cáo SVHN](task3.md)
