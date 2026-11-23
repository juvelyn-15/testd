import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    LSTM,
    Attention,
    Concatenate,
    Dense,
    GlobalAveragePooling1D,
    Input,
    RepeatVector,
    TimeDistributed,
)
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

from src.common.training import (
    history_rows,
    plot_loss,
    save_json,
    set_seed,
    training_callbacks,
)
from src.task3.data import VOCAB_SIZE, SVHNDataset, load_svhn
from src.task3.encoder import build_encoder
from src.task3.evaluate import evaluate

config = {
    "model_name": "cnn_lstm_attention",
    "split_seed": 42,
    "hidden_size": 64,
    "seed": 42,
    "epochs": 100,
    "batch_size": 64,
    "learning_rate": 0.001,
    "patience": 10,
    "gradient_clip": 1.0,
    "device": "/CPU:0",
}


def build_model(max_digits, hidden_size=64):
    inputs = Input(shape=(64, 128, 3))
    encoded = build_encoder(hidden_size)(inputs)
    features = GlobalAveragePooling1D()(encoded)
    repeated = RepeatVector(max_digits + 1)(features)
    decoded = LSTM(hidden_size, return_sequences=True)(repeated)
    context = Attention()([decoded, encoded])
    combined = Concatenate()([decoded, context])
    outputs = TimeDistributed(Dense(VOCAB_SIZE))(combined)
    return Model(inputs, outputs, name="cnn_lstm_attention")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    config = {**config, "data_dir": str(root / "data/task3")}
    name = config["model_name"]
    tf.keras.backend.clear_session()
    set_seed(config["seed"])
    records, max_digits = load_svhn(config["data_dir"], config["split_seed"])
    datasets = {
        split: SVHNDataset(
            items, max_digits, name, config["batch_size"], augment=split == "train"
        )
        for split, items in records.items()
    }
    run_id = f"{name}_seed{config['seed']}"
    output_dir = root / "results/task3" / run_id
    checkpoint = root / "checkpoints/task3" / f"{run_id}.keras"
    metadata = {**config, "max_digits": max_digits}
    save_json(output_dir / "config.json", metadata)
    save_json(checkpoint.with_suffix(".json"), metadata)
    print(run_id)
    with tf.device(config["device"]):
        model = build_model(max_digits, config["hidden_size"])
        model.compile(
            optimizer=Adam(
                learning_rate=config["learning_rate"],
                global_clipnorm=config["gradient_clip"],
            ),
            loss=SparseCategoricalCrossentropy(from_logits=True),
        )
        model.summary()
        history = model.fit(
            datasets["train"],
            validation_data=datasets["validation"],
            epochs=config["epochs"],
            callbacks=training_callbacks(config, checkpoint),
        )
        rows = history_rows(history)
        save_json(output_dir / "history.json", rows)
        plot_loss(rows, output_dir / "loss.png")
        model = load_model(checkpoint, compile=False)
        print(evaluate(model, datasets["test"], output_dir))
