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
    Input,
    RepeatVector,
    TimeDistributed,
)
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

from src.common.training import (
    history_rows,
    plot_loss,
    save_json,
    set_seed,
    training_callbacks,
)
from src.task2.data import load_weather
from src.task2.evaluate import evaluate, summarize_results

config = {
    "model_name": "lstm_attention",
    "input_length": 36,
    "horizon": 5,
    "hidden_size": 64,
    "seed": 42,
    "epochs": 100,
    "batch_size": 64,
    "learning_rate": 0.001,
    "patience": 10,
    "gradient_clip": 1.0,
    "device": "/CPU:0",
}


def build_model(n_steps=36, n_features=21, hidden_size=64, n_pred=5):
    inputs = Input(shape=(n_steps, n_features))
    encoded, hidden, _ = LSTM(hidden_size, return_sequences=True, return_state=True)(
        inputs
    )
    repeated = RepeatVector(n_pred)(hidden)
    decoded = LSTM(hidden_size, return_sequences=True)(repeated)
    context = Attention()([decoded, encoded])
    combined = Concatenate()([decoded, context])
    outputs = TimeDistributed(Dense(1))(combined)
    return Model(inputs, outputs, name="seq2seq_lstm_attention")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    config = {**config, "data_dir": str(root / "data/task2")}
    name = config["model_name"]
    n_steps = config["input_length"]
    n_pred = config["horizon"]
    seed = config["seed"]
    tf.keras.backend.clear_session()
    set_seed(seed)
    datasets, stats = load_weather(config["data_dir"], n_steps, n_pred)
    X_train, y_train = datasets["train"]
    X_val, y_val = datasets["validation"]
    X_test, y_test = datasets["test"]
    run_id = f"{name}_L{n_steps}_seed{seed}"
    output_dir = root / "results/task2" / run_id
    checkpoint = root / "checkpoints/task2" / f"{run_id}.keras"
    metadata = {**config, "target_stats": stats}
    save_json(output_dir / "config.json", metadata)
    save_json(checkpoint.with_suffix(".json"), metadata)
    print(run_id)
    with tf.device(config["device"]):
        model = build_model(
            n_steps=n_steps, hidden_size=config["hidden_size"], n_pred=n_pred
        )
        model.compile(
            optimizer=Adam(
                learning_rate=config["learning_rate"],
                global_clipnorm=config["gradient_clip"],
            ),
            loss="mse",
            metrics=["mae"],
        )
        model.summary()
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            callbacks=training_callbacks(config, checkpoint),
            shuffle=False,
        )
        rows = history_rows(history)
        save_json(output_dir / "history.json", rows)
        plot_loss(rows, output_dir / "loss.png")
        model = load_model(checkpoint, compile=False)
        print(
            evaluate(model, (X_test, y_test), stats, output_dir, config["batch_size"])
        )
    summarize_results(root / "results/task2")
