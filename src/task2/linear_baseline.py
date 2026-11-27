"""Fit a deterministic multivariate ridge baseline for the five Task 2 horizons."""

import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

import tensorflow as tf

from src.common.training import save_json
from src.task2.benchmark import DATA_DIR, HORIZON, WINDOWS, aligned_weather
from src.task2.evaluate import evaluate
from src.task2.train import ROOT, WEATHER_REVISION, download_weather


PENALTIES = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


def fit_ridge(train, validation, temperature_std):
    x_train, y_train = train
    x_val, y_val = validation
    x = tf.constant(x_train.reshape(len(x_train), -1), dtype=tf.float64)
    y = tf.constant(y_train.reshape(len(y_train), HORIZON), dtype=tf.float64)
    val_x = tf.constant(x_val.reshape(len(x_val), -1), dtype=tf.float64)
    val_y = tf.constant(y_val.reshape(len(y_val), HORIZON), dtype=tf.float64)
    x_mean, y_mean = tf.reduce_mean(x, axis=0), tf.reduce_mean(y, axis=0)
    x, y = x - x_mean, y - y_mean
    gram = tf.matmul(x, x, transpose_a=True) / len(x_train)
    cross = tf.matmul(x, y, transpose_a=True) / len(x_train)
    identity = tf.eye(gram.shape[0], dtype=gram.dtype)
    validation_scores = []
    for penalty in PENALTIES:
        weights = tf.linalg.cholesky_solve(tf.linalg.cholesky(gram + penalty * identity), cross)
        bias = y_mean - tf.squeeze(tf.matmul(x_mean[None, :], weights), axis=0)
        error = tf.matmul(val_x, weights) + bias - val_y
        rmse = float(tf.sqrt(tf.reduce_mean(tf.square(error)))) * temperature_std
        validation_scores.append((rmse, penalty, weights, bias))
        print(f"Ridge {penalty:g} validation RMSE {rmse:.6f} °C", flush=True)
    _, best_penalty, weights, bias = min(validation_scores, key=lambda result: result[0])
    scores = [{"penalty": penalty, "rmse_celsius": rmse}
              for rmse, penalty, _, _ in validation_scores]
    return best_penalty, weights.numpy(), bias.numpy(), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "results/task2/linear")
    args = parser.parse_args()
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        parser.error("This benchmark requires a GPU.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    download_weather(DATA_DIR)
    window = max(WINDOWS)
    datasets, stats = aligned_weather(window)
    pattern = datetime.now(timezone.utc).strftime("linear_%Y%m%dT%H%M%SZ_")
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=pattern, dir=args.runs_dir))
    print(f"Linear baseline directory: {run_dir}", flush=True)

    # Require GPU kernels for fitting. Keras prediction also needs host-side data loading.
    tf.config.set_soft_device_placement(False)
    with tf.device("/GPU:0"):
        penalty, weights, bias, scores = fit_ridge(datasets["train"], datasets["validation"], stats["std"])
    tf.config.set_soft_device_placement(True)

    with tf.device("/GPU:0"):
        layer = tf.keras.layers.Dense(HORIZON, dtype="float64")
        model = tf.keras.Sequential([
            tf.keras.Input(shape=datasets["train"][0].shape[1:], dtype="float64"),
            tf.keras.layers.Flatten(dtype="float64"),
            layer,
            tf.keras.layers.Reshape((HORIZON, 1), dtype="float64"),
        ], name="linear_ridge")
        layer.set_weights([weights, bias])
        checkpoint = run_dir / "linear_L144.keras"
        model.save(checkpoint)
        save_json(checkpoint.with_suffix(".json"), {
            "model_name": "linear_ridge",
            "input_length": window,
            "horizon": HORIZON,
            "batch_size": 256,
            "data_dir": str(DATA_DIR),
            "data_revision": WEATHER_REVISION,
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "target_stats": stats,
            "parameters": model.count_params(),
            "penalty": penalty,
            "validation_candidates": scores,
        })
        for split in ("validation", "test"):
            metrics = evaluate(model, datasets[split], stats, run_dir / split, 256, split)
            print(f"Linear {split} RMSE {metrics['overall']['rmse']:.6f} °C", flush=True)


if __name__ == "__main__":
    main()
