"""Train one fixed SVHN pilot configuration on the local CPU."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

from src.common.training import history_rows, plot_loss, save_json, set_seed, training_callbacks
from src.common.transformer_pilot import add_positions, check_model, decoder_block, encoder_block
from src.task3.architectures import build_model as build_lstm, image_features
from src.task3.data import SOS, VOCAB_SIZE, load_svhn
from src.task3.evaluate import plot_confusion
from src.task3.train import _evaluate_splits, make_dataset

ROOT = Path(__file__).resolve().parents[2]
ROUND_TWO = ("deep_cnn", "wide_features")
CONFIG = {
    "max_digits": 6,
    "seed": 42,
    "split_seed": 42,
    "epochs": 15,
    "batch_size": 64,
    "hidden_size": 64,
    "embedding_size": 32,
    "learning_rate": 0.001,
    "gradient_clip": 1.0,
    "patience": 5,
    "workers": 2,
    "device": "/CPU:0",
}


def build_transformer(max_len, hidden_size, deep=False, horizontal_stride=2):
    image = layers.Input(shape=(64, 128, 3), name="image")
    tokens = layers.Input(shape=(max_len,), dtype="int32", name="decoder_input")
    features = image_features(image, hidden_size, deep=deep, horizontal_stride=horizontal_stride)
    encoded = encoder_block(add_positions(features, features.shape[1]))
    embedded = layers.Embedding(VOCAB_SIZE, hidden_size)(tokens)
    decoded = decoder_block(add_positions(embedded, max_len), encoded, causal=True)
    logits = layers.Dense(VOCAB_SIZE, name="token_logits")(decoded)
    return Model([image, tokens], logits, name="svhn_transformer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("control", "transformer", *ROUND_TWO))
    parser.add_argument("--test", action="store_true", help="Evaluate a saved round-two checkpoint.")
    args = parser.parse_args()
    choice = args.model
    round_two = choice in ROUND_TWO
    config = {**CONFIG, "model": choice}
    if choice != "control":
        config["embedding_size"] = config["hidden_size"]
    folder = "pilot_vong_2" if round_two else "transformer_pilot"
    output = ROOT / "results" / folder / "task3" / choice
    checkpoint = output / "model.keras"
    if args.test:
        if not round_two or not (output / "metrics.json").is_file():
            parser.error("--test requires a completed round-two validation run.")
    elif output.exists():
        raise FileExistsError(f"Pilot output already exists: {output}")

    records, max_digits = load_svhn(ROOT / "data/task3", config["split_seed"])
    if max_digits != config["max_digits"]:
        raise ValueError(f"Expected {config['max_digits']} digits, got {max_digits}")
    max_len = max_digits + 1
    seed = config["seed"]
    if args.test:
        with tf.device(config["device"]):
            model = load_model(checkpoint, compile=False)
            scores, errors = _evaluate_splits(
                model, output, records, max_digits, config, seed, ("test",)
            )
        errors.to_csv(output / "error_analysis_test.csv", index=False)
        plot_confusion(scores["test"]["confusion_matrix"], output / "confusion_matrix.png")
        save_json(output / "metrics_test.json", scores["test"])
        return

    set_seed(seed)
    train = make_dataset(records["train"], max_digits, config, seed, augment=True)
    validation = make_dataset(records["validation"], max_digits, config, seed)

    with tf.device(config["device"]):
        if choice == "control":
            model = build_lstm(
                "cnn_lstm_attention", max_len,
                hidden_size=config["hidden_size"], embedding_size=config["embedding_size"],
            )
        else:
            model = build_transformer(
                max_len, config["hidden_size"], deep=choice == "deep_cnn",
                horizontal_stride=1 if choice == "wide_features" else 2,
            )
        model.compile(
            optimizer=Adam(
                learning_rate=config["learning_rate"], global_clipnorm=config["gradient_clip"]
            ),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )
        (images, tokens), targets, weights = train[0]
        logits = check_model(
            model, [images, tokens], targets,
            (config["batch_size"], max_len, VOCAB_SIZE), weights,
        )
        changed = tokens.copy()
        changed[:, 4:] = 0
        changed[:, 4] = SOS
        np.testing.assert_allclose(
            model([images, changed], training=False).numpy()[:, :4],
            logits[:, :4], rtol=1e-5, atol=1e-6,
        )
        encoder_positions = model.get_layer("horizontal_features").output.shape[1]
        expected_positions = 32 if choice == "wide_features" else 16
        if encoder_positions != expected_positions:
            raise ValueError(f"Expected {expected_positions} encoder positions, got {encoder_positions}")
        print(f"Preflight passed for {choice}. Parameters: {model.count_params():,}.", flush=True)
        output.mkdir(parents=True, exist_ok=False)
        metadata = {
            **config,
            "encoder_positions": encoder_positions,
            "parameters": model.count_params(),
            "samples": {split: len(items) for split, items in records.items()},
            "tensorflow": tf.__version__,
        }
        save_json(output / "config.json", metadata)
        set_seed(seed)
        started = perf_counter()
        history = model.fit(
            train, validation_data=validation, epochs=config["epochs"],
            callbacks=training_callbacks(config, checkpoint), verbose=2,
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
        splits = ("validation",) if round_two else ("validation", "test")
        scores, errors = _evaluate_splits(
            model, output, records, max_digits, config, seed, splits
        )
        errors.to_csv(output / "error_analysis.csv", index=False)
        if "test" in scores:
            plot_confusion(scores["test"]["confusion_matrix"], output / "confusion_matrix.png")
        save_json(output / "metrics.json", scores)


if __name__ == "__main__":
    main()
