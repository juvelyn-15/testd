import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    LSTM,
    Attention,
    Concatenate,
    Dense,
    Input,
    RepeatVector,
    TimeDistributed,
)

from src.task2.train import DEFAULT_CONFIG, train_model

config = {**DEFAULT_CONFIG, "model_name": "lstm_attention"}


def build_model(n_steps=36, n_features=21, hidden_size=64, n_pred=5):
    inputs = Input(shape=(n_steps, n_features))
    encoded, hidden, _ = LSTM(hidden_size, return_sequences=True, return_state=True)(
        inputs
    )
    repeated = RepeatVector(n_pred)(hidden)
    decoded = LSTM(hidden_size, return_sequences=True)(repeated)
    # Mỗi bước dự báo dùng output decoder để chú ý lên cả cửa sổ đầu vào.
    context = Attention()([decoded, encoded])
    combined = Concatenate()([decoded, context])
    outputs = TimeDistributed(Dense(1))(combined)
    return Model(inputs, outputs, name="seq2seq_lstm_attention")


if __name__ == "__main__":
    print(train_model(build_model, config))
