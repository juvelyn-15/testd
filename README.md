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

Lệnh Task 2 với `--download-data` tải bốn tệp Weather vào `data/task2/`. [ts-arena/weather](https://huggingface.co/datasets/ts-arena/weather)

SVHN là Full Numbers tương ứng [Kaggle](https://www.kaggle.com/datasets/stanfordu/street-view-house-numbers), tải từ [Stanford gốc](https://ufldl.stanford.edu/housenumbers/) vì endpoint tải Kaggle trả HTTP 404. Tải `train.tar.gz` và `test.tar.gz`, giải nén chúng rồi đặt hai thư mục `train/` và `test/` vào `data/task3/`; mỗi thư mục phải có ảnh PNG và `digitStruct.mat`.
Không dùng extra hoặc ảnh single-digit `*_32x32.mat`.
Dữ liệu gốc không bị sửa; mọi xử lý chỉ thực hiện trong bộ nhớ khi chạy model.
`data/` chỉ chứa dữ liệu và annotation, không có download script hoặc archive đã giải nén.

## Task 2

[Kết quả chốt và hướng dẫn bàn giao Task 2](report/task2_handoff.md) có bảng metric, thông tin gói checkpoint đủ ba seed và lệnh đánh giá lại trên GPU.

Mỗi mô hình có file cấu hình riêng trong `configs/task2/`: [GRU](configs/task2/gru.yaml), [LSTM](configs/task2/lstm.yaml) và [LSTM + attention](configs/task2/lstm_attention.yaml). Lệnh sau đọc cả ba file và chạy lần lượt từng mô hình.

```bash
python -m src.task2.train --download-data
```

Dùng `--runs-dir` để đổi thư mục gốc chứa các lượt chạy. Khi cả ba mô hình cùng `input_length`, `horizon` và `seed`, script xuất bảng so sánh theo từng bước, mặc định là `results/attention_L36_seed42.csv` trong thư mục lượt chạy. Mỗi cột `delta_*` bằng metric của LSTM + attention trừ metric của LSTM. Giữ các siêu tham số train giống nhau giữa hai LSTM khi đo riêng tác động của attention. Với cấu hình khác cửa sổ hoặc seed, xem số liệu từng mô hình trong `results/runs.csv`.

Khi train, log in cấu hình và tổng số tham số của từng model. `run.json` lưu cấu hình theo tên mô hình. `config.json` của từng model lưu thêm số tham số.

Thiết kế thí nghiệm và kết quả nằm trong [báo cáo Task 2](report/task2_attention.md).

Cũng có thể chạy riêng từng mô hình:

```bash
python src/task2/models/rnn.py
python src/task2/models/gru.py
python src/task2/models/lstm.py
python src/task2/models/bilstm.py
python src/task2/models/lstm_attention.py
```

Mỗi file chạy một model, một độ dài input và một seed. GRU, LSTM và LSTM + attention đọc file YAML tương ứng. RNN và BiLSTM đọc `config` ở đầu file Python.
Ví dụ `src/task2/models/rnn.py` mặc định `input_length=36`, `horizon=5`, `seed=42`, `epochs=100`.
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
Các tập được xếp theo thời gian train → validation → test. Trong `model.fit`, dữ liệu train cập nhật trọng số. Sau mỗi epoch, Keras tính `val_loss` trên validation để chọn checkpoint và quyết định lúc dừng sớm. Script dùng checkpoint tốt nhất để tính bốn metric trên test.
Mỗi run lưu config, seed, history, best `.keras`, metadata `.json`, metrics CSV/JSON, dự báo và biểu đồ.
`runs.csv` và `summary.csv` tổng hợp các model đã hoàn tất trong cùng thư mục `results`. Khi có nhiều seed cho cùng model và cửa sổ, bảng summary dùng độ lệch chuẩn mẫu (`ddof=1`).
Ma trận 45 runs dùng `input_length` 36/72/144 và `seed` 42/123/2026 cho cả năm model. Dùng lệnh so sánh cho GRU, LSTM và LSTM + attention, rồi chạy riêng RNN và BiLSTM.
Các lệnh chạy riêng từng model dùng lại thư mục cũ khi trùng input length và seed. Lệnh so sánh tạo một thư mục mới cho mỗi lần chạy.

### Chạy phần B trên Kaggle

1. Import [task2_kaggle.ipynb](notebooks/task2_kaggle.ipynb), bật **Internet** và chọn **Accelerator → GPU**. [Hướng dẫn Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)
2. Tạo Kaggle Secret `GITHUB_TOKEN` và cấp quyền cho notebook. Token cần đọc được repo riêng tư `trantuan1701/DL-group5`. Dùng quyền **Contents: read** nếu GitHub cho chọn repo này khi tạo fine-grained token. Tài khoản được mời làm cộng tác viên có thể cần token classic với scope `repo`. [Kaggle Secrets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md), [GitHub personal access tokens](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens)
3. Chạy cell với `BRANCH = "main"`. Notebook clone nhánh đó vào thư mục tạm, cài `requirements.txt` và gọi `python -m src.task2.train`. Script tải bộ Weather theo revision cố định và train trên GPU.

Mỗi lượt ghi vào `/kaggle/working/task2-runs/member-b/<lượt-chạy>/`. Tên lượt dùng giờ UTC và hậu tố ngẫu nhiên, kèm độ dài cửa sổ và seed khi cả ba cấu hình dùng cùng giá trị. Đổi `member-b` trong notebook nếu dùng cho người khác và giữ nguyên cây thư mục khi gom kết quả.

```text
<lượt-chạy>/
├── run.json        # commit Git, cấu hình, revision tải dữ liệu
├── checkpoints/    # best .keras theo validation loss và metadata .json
└── results/        # metrics, history, biểu đồ, dự báo và bảng so sánh
```

Script in đường dẫn lượt chạy và lưu checkpoint tốt nhất ngay trong lúc huấn luyện. Dùng **Save Version → Save & Run All** để lưu output của lượt chạy Kaggle. Khi đánh giá lại checkpoint từ output, truyền `--data-dir` vào `python -m src.task2.evaluate` với thư mục Weather của phiên hiện tại. [Lưu output trên Kaggle](https://www.kaggle.com/docs/notebooks)

## Task 3

```bash
python -m src.task3.train --data-dir data/task3 --device /GPU:0 \
  --models cnn_lstm cnn_gru cnn_bilstm cnn_lstm_attention cnn_transformer \
  --variants base deep_cnn bilstm_encoder wide_features additive_attention multihead_attention
```

Default config nằm ở `configs/task3/task3.yaml`; có thể dùng `--models`,
`--variants`, `--epochs`, `--seeds` hoặc `--config` để ghi đè khi chạy. Nếu dữ liệu local được giải nén
theo layout `data/train/train` và `data/test/test`, có thể bỏ `--data-dir` vì
loader tự nhận diện layout này.
Source hiện có năm họ model: `cnn_lstm`, `cnn_gru`, `cnn_bilstm`,
`cnn_lstm_attention` và `cnn_transformer`. Các biến thể gồm `base`, `deep_cnn`,
`bilstm_encoder`, `wide_features`, `additive_attention` và
`multihead_attention`. Notebook [task3_kaggle.ipynb](notebooks/task3_kaggle.ipynb)
được cấu hình để chạy toàn bộ 5 × 6 = 30 trials với seed 42; đặt `SELECT=True`
trong notebook nếu muốn chọn winner theo validation trước khi chấm test.
Checkpoint của từng trial được lưu trong thư mục run dưới dạng `.keras`.

CNN có ba block Conv2D/MaxPooling. Decoder là LSTM tự hồi quy: khi train dùng teacher forcing, khi dự đoán thì token dự đoán ở bước trước là input cho bước sau.
Model attention dùng output LSTM làm query để tập trung vào 16 vector đặc trưng theo chiều ngang ảnh.
`cnn_transformer` dùng cùng CNN encoder, thêm positional embedding, một Transformer
encoder self-attention và Transformer decoder causal/cross-attention. Biến thể
`deep_cnn` thêm Conv2D trước pooling cuối; `wide_features` giữ 32 vector đặc trưng
theo chiều ngang thay vì 16.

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

Mỗi trial lưu `metrics.json`, `predictions_train.csv`, `predictions_validation.csv`, `predictions_test.csv`, `error_analysis.csv`, `history.json`, `loss.png` và `model.keras`.
Thư mục run có `results.csv`, `summary.csv` và thêm `winners.csv` khi dùng `--select`.
Report kết quả nằm ở [report/task3.md](report/task3.md).

## Cấu trúc và checkpoint

```text
src/task2/models/           src/task3/
├── rnn.py                 ├── data.py
├── gru.py                 ├── architectures.py
                          └── train.py
├── lstm.py
├── bilstm.py
└── lstm_attention.py
```

Các file `src/task2/models/*.py` và `src/task3/train.py` là file chạy trực tiếp.
Có thể chạy từ thư mục `DL-group5/` bằng đường dẫn file, hoặc vào thư mục model của Task 2 rồi chạy `python rnn.py`.
Mỗi file model Task 2 chứa kiến trúc và `config`. GRU, LSTM và LSTM + attention dùng chung luồng huấn luyện trong `src/task2/train.py`.
Phần chạy đặt trong `if __name__ == "__main__"` để import model không tự bắt đầu train.
`src/common/` chứa metrics và callbacks/history helpers dùng chung.
`notebooks/` dành cho EDA; `results/` chứa kết quả sinh khi chạy; `tests/` kiểm tra data, metrics, train và lưu/nạp cả 8 model.
`device` mặc định `/CPU:0`; dùng `/GPU:0` khi TensorFlow có GPU khả dụng.
Dữ liệu và checkpoint được bỏ qua bởi Git.
Checkpoint `.pt` cũ không tương thích với Keras, cần train lại thành `.keras`.
Kiểm tra nhanh không thay thế việc huấn luyện đủ thí nghiệm để lấy số liệu báo cáo.
