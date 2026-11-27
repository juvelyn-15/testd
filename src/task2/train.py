"""Train and compare the Task 2 GRU, LSTM and LSTM with attention."""

import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from urllib.request import urlretrieve

import pandas as pd
import tensorflow as tf
import yaml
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

ROOT = Path(__file__).resolve().parents[2]
WEATHER_REVISION = "65fe2e6b3cb225fc1ef9aa7120f2a70c08e6c572"


def load_model_config(model_name):
    path = ROOT / "configs/task2" / f"{model_name}.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {"model_name": model_name, **config}


def download_weather(data_dir):
    url = f"https://huggingface.co/datasets/ts-arena/weather/resolve/{WEATHER_REVISION}"
    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_dir) as temp_dir:
        for filename in ("train.parquet", "val.parquet", "test.parquet", "scaler_params.json"):
            target = data_dir / filename
            if not target.exists():
                downloaded = Path(temp_dir) / filename
                urlretrieve(f"{url}/{filename}", downloaded)
                downloaded.replace(target)


def train_model(build_model, config, weather=None, run_dir=None, evaluation_split="test"):
    config = {**load_model_config(config["model_name"]), **config}
    data_dir = ROOT / "data/task2"
    n_steps = config["input_length"]
    n_pred = config["horizon"]
    seed = config["seed"]
    batch_size = config["batch_size"]
    run_id = f"{config['model_name']}_L{n_steps}_seed{seed}"
    results_dir = run_dir / "results" if run_dir else ROOT / "results/task2"
    checkpoints_dir = run_dir / "checkpoints" if run_dir else ROOT / "checkpoints/task2"
    output_dir = results_dir / run_id
    checkpoint = checkpoints_dir / f"{run_id}.keras"

    tf.keras.backend.clear_session()
    set_seed(seed)
    if weather is None:
        weather = load_weather(data_dir, n_steps, n_pred)
    datasets, stats = weather
    X_train, y_train = datasets["train"]
    X_val, y_val = datasets["validation"]
    print(run_id, flush=True)
    print(yaml.safe_dump(config, sort_keys=False), end="", flush=True)
    with tf.device(config["device"]):
        model = build_model(
            n_steps=n_steps,
            n_features=X_train.shape[-1],
            hidden_size=config["hidden_size"],
            n_pred=n_pred,
        )
        parameter_count = model.count_params()
        print(f"Parameters: {parameter_count:,}", flush=True)
        metadata = {
            **config,
            "data_dir": str(data_dir),
            "target_stats": stats,
            "parameters": parameter_count,
        }
        save_json(checkpoint.with_suffix(".json"), metadata)
        save_json(output_dir / "config.json", metadata)
        optimizer = Adam(
            learning_rate=config["learning_rate"],
            global_clipnorm=config["gradient_clip"],
            use_ema="ema_momentum" in config,
            ema_momentum=config.get("ema_momentum", 0.99),
        )
        model.compile(optimizer=optimizer, loss=config["loss"], metrics=["mae"])
        if evaluation_split == "test":
            model.summary()
        callbacks = training_callbacks(config, checkpoint)
        if optimizer.use_ema:
            callbacks[0].restore_best_weights = False
            callbacks.insert(0, tf.keras.callbacks.SwapEMAWeights(swap_on_epoch=True))
        if "lr_patience" in config:
            callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=config["lr_patience"], min_lr=1e-5
            ))
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=config["epochs"],
            batch_size=batch_size,
            callbacks=callbacks,
            shuffle=config["shuffle"],
            verbose=2,
        )
        model = load_model(checkpoint, compile=False)
        rows = history_rows(history)
        save_json(output_dir / "history.json", rows)
        plot_loss(rows, output_dir / "loss.png")
        metrics = evaluate(
            model, datasets[evaluation_split], stats, output_dir, batch_size,
            split=evaluation_split,
        )
    summarize_results(results_dir)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional overrides for all three models.")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "results/task2/runs")
    parser.add_argument("--device", choices=("/CPU:0", "/GPU:0"))
    parser.add_argument("--download-data", action="store_true")
    args = parser.parse_args()
    overrides = {}
    if args.config:
        overrides = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.device:
        overrides["device"] = args.device

    from src.task2.models import gru, lstm, lstm_attention

    models = {"gru": gru, "lstm": lstm, "lstm_attention": lstm_attention}
    configs = {
        name: {**model.config, **overrides, "model_name": name}
        for name, model in models.items()
    }
    if any(config["device"] == "/GPU:0" for config in configs.values()):
        if not tf.config.list_physical_devices("GPU"):
            parser.error("GPU unavailable. Enable a Kaggle GPU accelerator or choose /CPU:0.")

    windows = {(config["input_length"], config["horizon"]) for config in configs.values()}
    seeds = {config["seed"] for config in configs.values()}
    same_window = len(windows) == 1
    same_seed = len(seeds) == 1
    n_steps, n_pred = next(iter(windows)) if same_window else (None, None)
    seed = next(iter(seeds)) if same_seed else None
    data_dir = ROOT / "data/task2"
    if args.download_data:
        download_weather(data_dir)
    weather = load_weather(data_dir, n_steps, n_pred) if same_window else None

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = f"L{n_steps}_seed{seed}" if same_window and same_seed else "task2"
    run_dir = Path(mkdtemp(prefix=f"{label}_{timestamp}_", dir=args.runs_dir))
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    save_json(run_dir / "run.json", {
        "git_commit": revision or None,
        "configs": configs,
        "weather_download_revision": WEATHER_REVISION if args.download_data else None,
    })
    print(f"Run directory: {run_dir.resolve()}", flush=True)

    scores = {}
    for name, model in models.items():
        scores[name] = train_model(model.build_model, configs[name], weather, run_dir)

    if not (same_window and same_seed):
        print("See runs.csv for results from the different windows or seeds.", flush=True)
        return

    rows = []
    for scope, lstm_scores in scores["lstm"].items():
        row = {"input_length": n_steps, "seed": seed, "scope": scope}
        for metric, lstm_score in lstm_scores.items():
            attention_score = scores["lstm_attention"][scope][metric]
            row[f"gru_{metric}"] = scores["gru"][scope][metric]
            row[f"lstm_{metric}"] = lstm_score
            row[f"lstm_attention_{metric}"] = attention_score
            row[f"delta_{metric}"] = (
                attention_score - lstm_score
                if attention_score is not None and lstm_score is not None
                else None
            )
        rows.append(row)

    path = run_dir / "results" / f"attention_L{n_steps}_seed{seed}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Comparison saved to {path}", flush=True)


if __name__ == "__main__":
    main()
