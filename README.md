# Deep Learning - Group 5

TensorFlow/Keras scaffold cho Task 2 (dự báo nhiệt độ) và Task 3 (SVHN Full Numbers).
Model viết bằng `Sequential` hoặc Functional API, theo `../Code_template/`.
Mỗi model trong một file `.py`, dùng `compile()`, `fit()` và `predict()`.

## Cài đặt

Chạy các lệnh từ `DL-group5/`, khuyến nghị Python 3.10 hoặc 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Dữ liệu gốc

```text
data/
├── task2/
│   ├── train.parquet          # 36.887 dòng
│   ├── val.parquet            # 5.269 dòng
│   ├── test.parquet           # 10.540 dòng
│   └── scaler_params.json
└── task3/
    ├── train/                 # 33.402 PNG và digitStruct.mat
    └── test/                  # 13.068 PNG và digitStruct.mat
```

Weather từ [ts-arena/weather](https://huggingface.co/datasets/ts-arena/weather).
SVHN là Full Numbers tương ứng [Kaggle](https://www.kaggle.com/datasets/stanfordu/street-view-house-numbers), tải từ [Stanford gốc](https://ufldl.stanford.edu/housenumbers/) vì endpoint tải Kaggle trả HTTP 404. Tải `train.tar.gz` và `test.tar.gz`, giải nén chúng rồi đặt hai thư mục `train/` và `test/` vào `data/task3/`; mỗi thư mục phải có ảnh PNG và `digitStruct.mat`.
Không dùng extra hoặc ảnh single-digit `*_32x32.mat`.
Dữ liệu gốc không bị sửa; mọi xử lý chỉ thực hiện trong bộ nhớ khi chạy model.
`data/` chỉ chứa dữ liệu và annotation, không có download script hoặc archive đã giải nén.

## Task 2

```bash
python src/task2/models/rnn.py
python src/task2/models/gru.py
python src/task2/models/lstm.py
python src/task2/models/bilstm.py
python src/task2/models/lstm_attention.py
```

Mỗi file chạy một model, một độ dài input và một seed; sửa `config` ở đầu file trước khi chạy.
Ví dụ `src/task2/models/rnn.py` mặc định `input_length=36`, `horizon=5`, `seed=42`, `epochs=100`.
Không cần tham số CLI hoặc file cấu hình JSON.
Sau train, file tự nạp best checkpoint, đánh giá test và lưu kết quả.

Năm model dùng luồng Encoder → RepeatVector(5) → Decoder → TimeDistributed(Dense(1)) như template.
RNN dùng ReLU, GRU/LSTM dùng activation mặc định; hidden size 64, một tầng, dropout 0.
BiLSTM chỉ hai chiều ở encoder, chiếu context ghép về 64 chiều; M5 dùng Luong dot attention giữa decoder và encoder outputs.
Decoder không nhận nhãn hoặc dự báo bước trước; không dùng teacher forcing.

Input dài 36/72/144, output `(batch, 5, 1)`, stride 1; mỗi split tạo cửa sổ riêng.
Dữ liệu tĩnh đã được kiểm tra một lần: 21 features đều là float32, không có NaN/Inf và timestamp tăng liên tục trong từng split.
Code chỉ đọc các cột feature thành mảng NumPy rồi tạo cửa sổ bằng vòng lặp như template; không thêm kiểm tra hoặc bước làm sạch khi chạy.
Tên biến theo template: `data`, `all_attributes`, `n_steps`, `n_pred`, `pred_col`, `X_train/y_train`, `X_val/y_val` và `X_test/y_test`.
Không fit lại scaler; mean/std nhiệt độ và thứ tự features lấy từ `scaler_params.json`.
Cả dự báo và target đổi về °C trước khi tính metrics riêng từng bước và gộp toàn bộ.

Train bằng MSE, Adam 0.001, global clip norm 1.0, batch 64, tối đa 100 epochs, early stopping patience 10 theo validation loss.
Dùng `model.fit(validation_data=..., shuffle=False)`.
Mỗi run lưu config, seed, history, best `.keras`, metadata `.json`, metrics CSV/JSON, dự báo và biểu đồ.
`runs.csv` và `summary.csv` tự cập nhật từ các run đã hoàn tất trong `results/task2/`, mean/std theo seed với std mẫu (`ddof=1`).
Để đủ 45 runs, chạy từng model với `input_length` 36/72/144 và `seed` 42/123/2026 bằng cách sửa `config` ở đầu file.
Chạy lại cùng model, input length và seed sẽ ghi đè kết quả của run đó.

## Task 3

```bash
python src/task3/model.py
```

Sửa các hằng số ở đầu `src/task3/model.py` để đổi seed, batch size, epoch và các siêu tham số.
Script lần lượt huấn luyện hai model: CNN encoder + LSTM decoder và CNN encoder + LSTM decoder với attention.
Best checkpoint của từng model được lưu trong `checkpoints/task3/`.

CNN có ba block Conv2D/MaxPooling. Decoder là LSTM tự hồi quy: khi train dùng teacher forcing, khi dự đoán thì token dự đoán ở bước trước là input cho bước sau.
Model attention dùng output LSTM làm query để tập trung vào 16 vector đặc trưng theo chiều ngang ảnh.

Parser đọc HDF5 `digitStruct.mat`, đổi nhãn 10 thành 0 và sắp chữ số từ trái qua phải.
Crop vùng toàn chuỗi với lề 5%, giữ tỉ lệ, pad về RGB 64 x 128; Keras nhận `(batch, 64, 128, 3)`.
Train chỉ tăng/giảm sáng và tương phản nhẹ.
Chia train thành 30.061 train / 3.341 validation trong bộ nhớ với seed 42, giữ nguyên test gốc.
Đọc ảnh theo batch bằng `PyDataset`; không nạp toàn bộ ảnh vào RAM.
`max_digits` lấy từ train; target gồm chữ số + EOS + PAD. Decoder input bắt đầu bằng SOS rồi dịch target sang phải một bước.
Sparse cross-entropy từ logits, sample weights bỏ đóng góp của padding.
Khi inference, mô hình sinh token từng bước, không cho dự đoán PAD/SOS và dừng chuỗi tại EOS.

Metrics chính là Exact Sequence Accuracy và CER (tổng edit distance / tổng ký tự thật). Sau mỗi lần train, cả train, validation và test đều được dự đoán tự hồi quy để so sánh công bằng.
Metrics số tính trên dự báo chuyển được thành số, báo riêng số dự báo không hợp lệ và số mẫu được tính; không tự thay chuỗi rỗng bằng 0.
Metrics số không phản ánh đầy đủ lỗi ký tự hoặc leading zero.
R²/NSE dùng cùng công thức cho target đơn và trả null nếu phương sai target bằng 0.

Mỗi model lưu `metrics.json`, `predictions_train.csv`, `predictions_validation.csv`, `predictions_test.csv`, `history.json` và `loss.png`.
Thư mục `results/task3/` có thêm `metrics_comparison.csv` và `metrics_by_split.png` để so sánh hai model trên ba tập.

## Cấu trúc và checkpoint

```text
src/task2/models/           src/task3/
├── rnn.py                 ├── data.py
├── gru.py                 └── model.py
├── lstm.py
├── bilstm.py
└── lstm_attention.py
```

Các file `src/task2/models/*.py` và `src/task3/model.py` là file chạy trực tiếp.
Có thể chạy từ thư mục `DL-group5/` bằng đường dẫn file, hoặc vào thư mục model của Task 2 rồi chạy `python rnn.py`.
Mỗi file model chứa kiến trúc, `config` và luồng đọc dữ liệu → `compile()` → `fit()` → checkpoint → đánh giá test.
Phần chạy đặt trong `if __name__ == "__main__"` để import model không tự bắt đầu train.
`src/common/` chứa metrics và callbacks/history helpers dùng chung.
`notebooks/` dành cho EDA; `results/` chứa kết quả sinh khi chạy; `tests/` kiểm tra data, metrics, train và lưu/nạp cả 8 model.
`device` mặc định `/CPU:0`; dùng `/GPU:0` khi TensorFlow có GPU khả dụng.
Dữ liệu và checkpoint được bỏ qua bởi Git.
Checkpoint `.pt` cũ không tương thích với Keras, cần train lại thành `.keras`.
Kiểm tra nhanh không thay thế việc huấn luyện đủ thí nghiệm để lấy số liệu báo cáo.
