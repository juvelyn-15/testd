# Task 2 — Dự báo nhiệt độ bằng GRU, LSTM và LSTM + attention

Ba mô hình dự báo đồng thời năm giá trị tiếp theo của `T (degC)` từ một cửa sổ gồm 36 mốc và 21 đặc trưng. Thí nghiệm dùng các split theo thời gian của bộ `ts-arena/weather` và tạo cửa sổ riêng trong từng split với stride 1. Sau khi tạo cửa sổ, train có 36.847 mẫu, validation có 5.229 mẫu và test có 10.500 mẫu. [Dữ liệu Weather, phiên bản `65fe2e6`](https://huggingface.co/datasets/ts-arena/weather/tree/65fe2e6b3cb225fc1ef9aa7120f2a70c08e6c572)

## Mô hình và cách so sánh

- **GRU và LSTM.** Encoder nén chuỗi đầu vào thành vector 64 chiều. Decoder nhận vector này lặp lại năm lần, sinh năm vector ẩn rồi dùng một lớp Dense chung để dự báo nhiệt độ ở mỗi bước.
- **LSTM + attention.** Giữ cách tạo đầu vào cho decoder như LSTM. Ở mỗi bước dự báo, dot-product attention dùng vector ẩn của decoder để tính trọng số cho 36 đầu ra của encoder. Vector ngữ cảnh được ghép với đầu ra decoder trước lớp Dense.

LSTM và LSTM + attention dùng cùng split, cửa sổ, seed 42 và trọng số khởi tạo của encoder và decoder. GRU là mô hình đối chiếu. Ba mô hình dùng MSE, Adam với learning rate 0,001, batch size 64 và global clip norm 1,0. Mỗi mô hình chạy tối đa 100 epoch, dừng sớm sau 10 epoch liên tiếp mà MSE validation chưa giảm. Checkpoint được chọn theo MSE thấp nhất trên validation rồi đánh giá trên test. Cả dự báo và nhãn đều được đổi về °C bằng tham số scaler của bộ dữ liệu trước khi tính metric.

Chạy lại cả ba mô hình từ gốc repo bằng cấu hình [task2_attention.yaml](../configs/task2_attention.yaml).

```bash
python -m src.task2.train
```

## Tình trạng kết quả

Lượt chạy cục bộ đã hoàn tất GRU và dừng khi đang train LSTM. Phép so sánh LSTM có và không có attention sẽ lấy số liệu từ cùng lượt chạy Kaggle. Trong thư mục lượt chạy, bảng `results/attention_L36_seed42.csv` sẽ có cả kết quả gộp và kết quả từng bước từ 1 đến 5.
