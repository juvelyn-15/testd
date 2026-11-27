import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.metrics import edit_distance, sequence_metrics
from src.task3.baselines import recognition_metrics

SPLITS = ("train", "validation", "test")
SCALARS = (
    "exact_sequence_accuracy",
    "cer",
    "digit_accuracy",
    "length_accuracy",
    "mae",
    "rmse",
    "r2",
    "nse",
    "numeric_count",
    "invalid_predictions",
)


def score_predictions(references, predictions):
    numeric = sequence_metrics(references, predictions)
    return {
        **recognition_metrics(references, predictions),
        "numeric": numeric["numeric"],
        "numeric_count": numeric["numeric_count"],
        "invalid_predictions": numeric["invalid_predictions"],
    }


def error_analysis(references, predictions):
    """Return row-level errors for inspection and later aggregation."""
    if not references or len(references) != len(predictions):
        raise ValueError("Error analysis requires equally sized, nonempty lists")
    return pd.DataFrame(
        {
            "reference": references,
            "prediction": predictions,
            "exact": [a == b for a, b in zip(references, predictions)],
            "edit_distance": [
                edit_distance(a, b) for a, b in zip(references, predictions)
            ],
            "reference_length": [len(value) for value in references],
            "prediction_length": [len(value) for value in predictions],
            "invalid_prediction": [not value.isdigit() for value in predictions],
        }
    )


def flatten_scores(scores):
    numeric = scores["numeric"] or {}
    return {
        **{key: scores[key] for key in SCALARS[:4] + SCALARS[-2:]},
        **{key: numeric.get(key) for key in ("mae", "rmse", "r2", "nse")},
    }


def plot_confusion(matrix, path):
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, int(count), ha="center", va="center", fontsize=7)
    ax.set(xlabel="Predicted", ylabel="True", xticks=range(10), yticks=range(10))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def summarize(run_dir):
    run_dir = Path(run_dir)
    rows = []
    for path in sorted(run_dir.glob("*/metrics.json")):
        info = json.loads((path.parent / "config.json").read_text())
        for split, scores in json.loads(path.read_text()).items():
            rows.append(
                {
                    "model": info["model"],
                    "variant": info["variant"],
                    "seed": info["seed"],
                    "split": split,
                    "parameters": info["parameters"],
                    "epochs": info["epochs_run"],
                    "best_epoch": info["best_epoch"],
                    "seconds": info["seconds"],
                    **flatten_scores(scores),
                }
            )
    results = pd.DataFrame(rows)
    results[list(SCALARS)] = results[list(SCALARS)].astype(float)
    results.to_csv(run_dir / "results.csv", index=False)
    summary = results.groupby(["model", "variant", "split"])[list(SCALARS)].agg(["mean", "std"])
    summary.to_csv(run_dir / "summary.csv")
    return results


def score_baselines(directory):
    directory = Path(directory)
    rows = []
    for folder in sorted(path for path in directory.iterdir() if path.is_dir()):
        for split in SPLITS:
            file = folder / f"predictions_{split}.csv"
            if file.exists():
                table = pd.read_csv(file, dtype=str, keep_default_na=False)
                scores = score_predictions(
                    table["reference"].tolist(), table["prediction"].tolist()
                )
                rows.append({"model": folder.name, "split": split, **flatten_scores(scores)})
    table = pd.DataFrame(rows)
    table.to_csv(directory / "baselines_with_numeric.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser(
        description="Add R2, NSE, MAE and RMSE to baseline predictions."
    )
    parser.add_argument("baselines_dir", type=Path)
    score_baselines(parser.parse_args().baselines_dir)


if __name__ == "__main__":
    main()
