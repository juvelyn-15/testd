import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model

from src.common.metrics import regression_metrics
from src.common.training import save_json
from src.task2.data import load_weather


def evaluate(model, dataset, stats, output_dir, batch_size=64, split="test"):
    X_test, y_test = dataset
    y_test = y_test * stats["std"] + stats["mean"]
    y_pred = (
        model.predict(X_test, batch_size=batch_size, verbose=0) * stats["std"]
        + stats["mean"]
    )
    metrics = {"overall": regression_metrics(y_test, y_pred)}
    for step in range(y_test.shape[1]):
        metrics[f"step_{step + 1}"] = regression_metrics(
            y_test[:, step], y_pred[:, step]
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "metrics.json", metrics)
    rows = []
    for scope, scores in metrics.items():
        rows.append({"scope": scope, **scores})
    pd.DataFrame(rows).to_csv(output_dir / "metrics.csv", index=False)
    np.savez_compressed(output_dir / "predictions.npz", y_true=y_test, y_pred=y_pred)
    fig, axes = plt.subplots(
        y_test.shape[1], 1, figsize=(10, 12), sharex=True, squeeze=False
    )
    axes = axes[:, 0]
    for step, ax in enumerate(axes):
        ax.plot(y_test[:200, step, 0], label="Actual")
        ax.plot(y_pred[:200, step, 0], label="Forecast")
        ax.set(ylabel=f"Step {step + 1} (°C)")
    axes[0].legend()
    axes[-1].set_xlabel(f"{split.capitalize()} window")
    fig.tight_layout()
    fig.savefig(output_dir / "forecast.png")
    plt.close(fig)
    return metrics


def summarize_results(results_dir):
    rows = []
    for metrics_path in Path(results_dir).glob("*_L*_seed*/metrics.json"):
        config_path = metrics_path.parent / "config.json"
        config = json.loads(config_path.read_text())
        scores = json.loads(metrics_path.read_text())
        for scope, metrics in scores.items():
            rows.append(
                {
                    "model": config["model_name"],
                    "input_length": config["input_length"],
                    "seed": config["seed"],
                    "scope": scope,
                    **metrics,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(Path(results_dir) / "runs.csv", index=False)
    summary = df.groupby(["model", "input_length", "scope"])[
        ["r2", "nse", "mae", "rmse"]
    ].agg(["mean", "std"])
    summary.to_csv(Path(results_dir) / "summary.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--output-dir", default="results/task2/evaluation")
    parser.add_argument("--device", default="/CPU:0")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    config = json.loads(checkpoint.with_suffix(".json").read_text())
    datasets, stats = load_weather(
        args.data_dir or config["data_dir"], config["input_length"], config["horizon"]
    )
    with tf.device(args.device):
        model = load_model(checkpoint, compile=False)
        print(
            evaluate(
                model, datasets["test"], stats, args.output_dir, config["batch_size"]
            )
        )


if __name__ == "__main__":
    main()
