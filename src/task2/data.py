import json
from pathlib import Path

import numpy as np
import pandas as pd


STEPS_PER_DAY = 144


def split_sequences(data, n_steps, n_pred, pred_col):
    X, y = [], []
    for i in range(len(data) - n_steps - n_pred + 1):
        end_ix = i + n_steps
        X.append(data[i:end_ix])
        y.append(data[end_ix : end_ix + n_pred, pred_col : pred_col + 1])
    return np.asarray(X), np.asarray(y)


def load_weather(root, n_steps, n_pred=5, include_clock=False):
    root = Path(root)
    scaler = json.loads((root / "scaler_params.json").read_text())
    all_attributes = scaler["feature_names"]
    pred_col = all_attributes.index("T (degC)")
    datasets = {}
    split_offset = 0
    for split, filename in {
        "train": "train.parquet",
        "validation": "val.parquet",
        "test": "test.parquet",
    }.items():
        df = pd.read_parquet(root / filename)
        data = df[all_attributes].to_numpy()
        if include_clock:
            # The dataset resets its row index at each consecutive split.
            timeline = split_offset + np.arange(len(df))
            angle = (timeline % STEPS_PER_DAY) * (2 * np.pi / STEPS_PER_DAY)
            data = np.column_stack((data, np.sin(angle), np.cos(angle)))
        split_offset += len(df)
        datasets[split] = split_sequences(data, n_steps, n_pred, pred_col)
    stats = {"mean": scaler["mean"][pred_col], "std": scaler["std"][pred_col]}
    return datasets, stats
