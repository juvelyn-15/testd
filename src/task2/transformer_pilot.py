"""Train one fixed Weather pilot configuration on the local CPU."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import tensorflow as tf
from tensorflow.keras import Model, layers
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

from src.common.training import (
    history_rows,
    plot_loss,
    save_json,
    set_seed,
    training_callbacks,
)
from src.common.transformer_pilot import add_positions, check_model, decoder_block, encoder_block
from src.task2.architectures import architecture_builder
from src.task2.data import load_weather
from src.task2.evaluate import correct_horizon_bias, evaluate
from src.task2.models.lstm_attention import build_model as build_lstm

ROOT = Path(__file__).resolve().parents[2]
ROUND_TWO = ("step_heads", "patch_history")
CONFIG = {
    "input_length": 144,
    "horizon": 5,
    "seed": 42,
    "epochs": 20,
    "batch_size": 64,
    "hidden_size": 64,
    "learning_rate": 0.001,
    "gradient_clip": 1.0,
    "patience": 5,
    "lr_patience": 3,
    "device": "/CPU:0",
}


def build_transformer(input_length, features, hidden_size, horizon, target_column):
    inputs = layers.Input(shape=(input_length, features))
    encoded = encoder_block(add_positions(layers.Dense(hidden_size)(inputs), input_length))
    queries = layers.RepeatVector(horizon)(encoded[:, -1, :])
    decoded = decoder_block(add_positions(queries, horizon), encoded, causal=False)
    change = layers.TimeDistributed(layers.Dense(1))(decoded)
    forecast = layers.Add()([inputs[:, -1:, target_column : target_column + 1], change])
    return Model(inputs, forecast, name="weather_transformer")


def evaluate_test(model, datasets, stats, output, batch_size):
    evaluate(model, datasets["test"], stats, output / "test", batch_size)
    x_val, y_val = datasets["validation"]
    bias = (model.predict(x_val, batch_size=batch_size, verbose=0) - y_val).mean(axis=0)
    calibrated = correct_horizon_bias(model, bias)
    save_json(output / "calibration.json", {"bias_celsius": (bias.ravel() * stats["std"]).tolist()})
    evaluate(calibrated, datasets["test"], stats, output / "test_calibrated", batch_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("control", "transformer", *ROUND_TWO))
    parser.add_argument("--test", action="store_true", help="Evaluate a saved round-two checkpoint.")
    args = parser.parse_args()
    choice = args.model
    round_two = choice in ROUND_TWO
    config = {**CONFIG, "model": choice}
    data_dir = ROOT / "data/task2"
    folder = "pilot_vong_2" if round_two else "transformer_pilot"
    output = ROOT / "results" / folder / "task2" / choice
    checkpoint = output / "model.keras"
    if args.test:
        if not round_two or not (output / "validation/metrics.json").is_file():
            parser.error("--test requires a completed round-two validation run.")
    elif output.exists():
        raise FileExistsError(f"Pilot output already exists: {output}")

    datasets, stats = load_weather(data_dir, config["input_length"], config["horizon"])
    batch_size = config["batch_size"]
    if args.test:
        with tf.device(config["device"]):
            model = load_model(checkpoint, compile=False)
            evaluate_test(model, datasets, stats, output, batch_size)
        return

    x_train, y_train = datasets["train"]
    x_val, y_val = datasets["validation"]
    feature_names = json.loads((data_dir / "scaler_params.json").read_text())["feature_names"]
    target_column = feature_names.index("T (degC)")
    shape = (config["input_length"], x_train.shape[-1], config["hidden_size"], config["horizon"])
    set_seed(config["seed"])

    with tf.device(config["device"]):
        if choice != "transformer":
            variant = "scheduled" if choice == "control" else choice
            build_control = architecture_builder(
                "lstm_attention", build_lstm, variant, target_column
            )
            model = build_control(*shape)
        else:
            model = build_transformer(*shape, target_column)

        model.compile(
            optimizer=Adam(
                learning_rate=config["learning_rate"], global_clipnorm=config["gradient_clip"]
            ),
            loss="mse",
        )
        check_model(
            model, x_train[:batch_size], y_train[:batch_size], (batch_size, config["horizon"], 1)
        )
        encoder_steps = (
            model.get_layer("patched_history").output.shape[1]
            if choice == "patch_history" else config["input_length"]
        )
        if choice == "patch_history" and encoder_steps != 54:
            raise ValueError(f"Expected 54 encoder steps, got {encoder_steps}")
        print(f"Preflight passed for {choice}. Parameters: {model.count_params():,}.", flush=True)
        output.mkdir(parents=True, exist_ok=False)
        metadata = {
            **config,
            "encoder_steps": encoder_steps,
            "parameters": model.count_params(),
            "samples": {split: len(data[0]) for split, data in datasets.items()},
            "tensorflow": tf.__version__,
        }
        save_json(output / "config.json", metadata)
        callbacks = training_callbacks(config, checkpoint)
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=config["lr_patience"], min_lr=1e-5
        ))
        started = perf_counter()
        history = model.fit(
            x_train, y_train, validation_data=(x_val, y_val),
            epochs=config["epochs"], batch_size=batch_size, shuffle=False,
            callbacks=callbacks, verbose=2,
        )
        rows = history_rows(history)
        save_json(output / "history.json", rows)
        save_json(output / "config.json", {
            **metadata,
            "epochs_run": len(rows),
            "best_epoch": min(rows, key=lambda row: row["validation"])["epoch"],
            "training_seconds": perf_counter() - started,
        })
        plot_loss(rows, output / "loss.png")
        model = load_model(checkpoint, compile=False)
        evaluate(model, datasets["validation"], stats, output / "validation", batch_size, "validation")
        if not round_two:
            evaluate_test(model, datasets, stats, output, batch_size)


if __name__ == "__main__":
    main()
