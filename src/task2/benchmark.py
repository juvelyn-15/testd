"""Compare direct and residual forecasts for each Task 2 model on Kaggle GPU."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

import numpy as np
import pandas as pd
import tensorflow as tf

from src.common.metrics import regression_metrics
from src.common.training import save_json
from src.task2.data import load_weather
from src.task2.evaluate import evaluate
from src.task2.models import gru, lstm, lstm_attention
from src.task2.train import ROOT, WEATHER_REVISION, download_weather, train_model

DATA_DIR = ROOT / "data/task2"
MODELS = (gru, lstm, lstm_attention)
WINDOWS = (36, 72, 144)
HORIZON = 5
MODES = ("direct", "residual")
CONFIG_COLUMNS = ["model", "mode", "input_length"]


def aligned_weather(window, include_clock=False):
    datasets, stats = load_weather(DATA_DIR, window, HORIZON, include_clock=include_clock)
    # Score the same target timestamps for every lookback, within each split.
    start = max(WINDOWS) - window
    return {split: (x[start:], y[start:]) for split, (x, y) in datasets.items()}, stats


def residual_builder(build_model, target_column):
    def build(n_steps, n_features, hidden_size, n_pred):
        delta_model = build_model(n_steps, n_features, hidden_size, n_pred)
        inputs = tf.keras.Input(shape=(n_steps, n_features))
        latest = inputs[:, -1:, target_column:target_column + 1]
        forecast = tf.keras.layers.Add()([latest, delta_model(inputs)])
        return tf.keras.Model(inputs, forecast, name=f"{delta_model.name}_residual")

    return build


def fit_candidate(build_model, config, weather, trial_dir):
    start = monotonic()
    metrics = train_model(
        build_model, config, weather, trial_dir, evaluation_split="validation"
    )
    seconds = round(monotonic() - start, 1)
    name, window, seed = config["model_name"], config["input_length"], config["seed"]
    run_id = f"{name}_L{window}_seed{seed}"
    folder = trial_dir / "results" / run_id
    history = json.loads((folder / "history.json").read_text())
    info = json.loads((folder / "config.json").read_text())
    return metrics, {
        "parameters": info["parameters"],
        "epochs": len(history),
        "best_epoch": min(history, key=lambda row: row["validation"])["epoch"],
        "seconds": seconds,
        "checkpoint": trial_dir / "checkpoints" / f"{run_id}.keras",
    }


def run_on_gpus(commands, gpu_count):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(index) for index in range(gpu_count)]
    with ThreadPoolExecutor(max_workers=min(gpu_count, len(commands))) as executor:
        workers = [
            executor.submit(
                subprocess.run,
                command,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": devices[index % gpu_count]},
                check=True,
            )
            for index, command in enumerate(commands)
        ]
        for worker in workers:
            worker.result()


def train_candidates(run_dir, mode, seed, target_column, selection=None):
    mode_dir = run_dir / mode
    mode_dir.mkdir()
    rows = []
    matching = set()
    if selection is not None:
        matching = set(selection.itertuples(index=False, name=None))
        matching.update((model.config["model_name"], "direct", min(WINDOWS)) for model in MODELS)
    for window in WINDOWS:
        models = [
            model for model in MODELS
            if selection is None or (model.config["model_name"], mode, window) in matching
        ]
        if not models:
            continue
        weather = aligned_weather(window)
        for model in models:
            config = {
                **model.config,
                "input_length": window,
                "horizon": HORIZON,
                "seed": seed,
                "device": "/GPU:0",
                "forecast_mode": mode,
                "evaluation_split": "validation",
            }
            name = config["model_name"]
            print(f"Training {name} {mode} with window {window}, seed {seed}", flush=True)
            build_model = model.build_model
            if mode == "residual":
                build_model = residual_builder(build_model, target_column)
            metrics, trial = fit_candidate(build_model, config, weather, mode_dir)
            trial["checkpoint"] = str(trial["checkpoint"].relative_to(run_dir))
            for scope, scores in metrics.items():
                rows.append({
                    "model": name,
                    "mode": mode,
                    "input_length": window,
                    "seed": seed,
                    **trial,
                    "scope": scope,
                    **scores,
                })
            pd.DataFrame(rows).to_csv(mode_dir / "validation.csv", index=False)
            print(f"Validation RMSE: {metrics['overall']['rmse']:.5f} °C", flush=True)


def persistence_metrics(dataset, stats, target_column):
    x, y = dataset
    actual = y * stats["std"] + stats["mean"]
    latest = x[:, -1:, target_column:target_column + 1] * stats["std"] + stats["mean"]
    predicted = np.broadcast_to(latest, actual.shape)
    metrics = {"overall": regression_metrics(actual, predicted)}
    for step in range(HORIZON):
        metrics[f"step_{step + 1}"] = regression_metrics(actual[:, step], predicted[:, step])
    return metrics


def evaluate_finalists(run_dir, seed, target_column, selection=None):
    validation = pd.concat(
        [pd.read_csv(path) for path in run_dir.glob("*/validation.csv")], ignore_index=True
    )
    validation.to_csv(run_dir / "validation.csv", index=False)
    overall = validation[validation.scope == "overall"]
    if selection is None:
        winners = overall.sort_values(["rmse", "input_length", "mode"]).drop_duplicates("model")
    else:
        # Keep the choices made in the screening run fixed for the new seed.
        winners = overall.merge(selection, on=CONFIG_COLUMNS)
    winners.to_csv(run_dir / "winners.csv", index=False)
    controls = overall[(overall["mode"] == "direct") & (overall.input_length == min(WINDOWS))]
    finalists = pd.concat([controls, winners]).drop_duplicates("checkpoint")
    winning_checkpoints = set(winners.checkpoint)
    rows = []

    datasets, stats = aligned_weather(min(WINDOWS))
    for split in ("validation", "test"):
        for scope, scores in persistence_metrics(datasets[split], stats, target_column).items():
            rows.append({"model": "persistence", "split": split, "scope": scope, **scores})

    for window, candidates in finalists.groupby("input_length"):
        datasets, stats = aligned_weather(window)
        for row in candidates.itertuples():
            checkpoint = run_dir / row.checkpoint
            config = json.loads(checkpoint.with_suffix(".json").read_text())
            with tf.device("/GPU:0"):
                model = tf.keras.models.load_model(checkpoint, compile=False)
                path = run_dir / "test" / row.mode / f"{row.model}_L{window}_seed{seed}"
                scores = evaluate(model, datasets["test"], stats, path, config["batch_size"])
            for scope, metrics in scores.items():
                rows.append({
                    "model": row.model,
                    "mode": row.mode,
                    "input_length": window,
                    "seed": seed,
                    "selected": row.checkpoint in winning_checkpoints,
                    "split": "test",
                    "scope": scope,
                    **metrics,
                })
    pd.DataFrame(rows).to_csv(run_dir / "test_and_persistence.csv", index=False)
    print(winners[["model", "mode", "input_length", "rmse"]].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "results/task2/benchmarks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirm", type=Path, help="Repeat the choices in a previous winners.csv.")
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        parser.error("This benchmark requires a GPU.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    if not args.worker:
        download_weather(DATA_DIR)
    scaler = json.loads((DATA_DIR / "scaler_params.json").read_text())
    target_column = scaler["feature_names"].index("T (degC)")
    selection = pd.read_csv(args.confirm)[CONFIG_COLUMNS] if args.confirm else None
    if args.worker:
        train_candidates(args.runs_dir, args.worker, args.seed, target_column, selection)
        return

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(mkdtemp(prefix=f"benchmark_seed{args.seed}_{timestamp}_", dir=args.runs_dir))
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    save_json(run_dir / "run.json", {
        "git_commit": git_commit,
        "seed": args.seed,
        "windows": WINDOWS,
        "horizon": HORIZON,
        "modes": MODES,
        "data_revision": WEATHER_REVISION,
        "gpu_count": len(gpus),
        "confirmed_configs": selection.to_dict("records") if selection is not None else None,
    })
    print(f"Benchmark directory: {run_dir}", flush=True)

    commands = []
    for mode in MODES:
        command = [sys.executable, "-u", "-m", "src.task2.benchmark", "--worker", mode,
                   "--runs-dir", str(run_dir), "--seed", str(args.seed)]
        if args.confirm:
            command += ["--confirm", str(args.confirm.resolve())]
        commands.append(command)
    run_on_gpus(commands, len(gpus))
    evaluate_finalists(run_dir, args.seed, target_column, selection)


if __name__ == "__main__":
    main()
