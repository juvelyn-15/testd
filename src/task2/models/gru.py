import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tensorflow.keras import Sequential
from tensorflow.keras.layers import GRU, Dense, Input, RepeatVector, TimeDistributed

from src.task2.train import DEFAULT_CONFIG, train_model

config = {**DEFAULT_CONFIG, "model_name": "gru"}


def build_model(n_steps=36, n_features=21, hidden_size=64, n_pred=5):
    model = Sequential(name="seq2seq_gru")
    model.add(Input(shape=(n_steps, n_features)))
    model.add(GRU(hidden_size))
    model.add(RepeatVector(n_pred))
    model.add(GRU(hidden_size, return_sequences=True))
    model.add(TimeDistributed(Dense(1)))
    return model


if __name__ == "__main__":
    print(train_model(build_model, config))
