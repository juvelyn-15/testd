"""Screen encoder-decoder architectures at the established Task 2 lookbacks."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd
import tensorflow as tf

from src.common.training import save_json
from src.task2.architectures import (
    BOOST_VARIANTS,
    LOCAL_VARIANTS,
    MULTIHEAD_VARIANTS,
    SCHEDULED_VARIANTS,
    architecture_builder,
)
from src.task2.benchmark import DATA_DIR, HORIZON, aligned_weather, fit_candidate, run_on_gpus
from src.task2.evaluate import evaluate
from src.task2.models import gru, lstm, lstm_attention
from src.task2.train import ROOT, WEATHER_REVISION, download_weather

MODELS = {
    "gru": (gru, 144),
    "lstm": (lstm, 72),
    "lstm_attention": (lstm_attention, 144),
}
TRIALS = [
    (family, variant)
    for variant in ("state_init", "causal_conv", "step_delta", "recent_context")
    for family in MODELS
] + [("lstm_attention", "multihead")]


def run_trials(run_dir, trials, seed, target_column, worker):
    rows = []
    for family, variant in trials:
        model, window = MODELS[family]
        config = {
            **model.config,
            "input_length": window,
            "horizon": HORIZON,
            "seed": seed,
            "device": "/GPU:0",
            "forecast_mode": "residual",
            "architecture": variant,
            "evaluation_split": "validation",
        }
        if variant in ("shuffled", "local_mlp", "multiscale"):
            config["shuffle"] = True
        if variant in LOCAL_VARIANTS:
            config.update(batch_size=128, epochs=65, patience=8)
        if variant in SCHEDULED_VARIANTS:
            config.update(lr_patience=3, patience=14)
        if variant == "diurnal":
            config["include_clock"] = True
        if variant in ("ema", "scheduled_ema"):
            config["ema_momentum"] = 0.999
        print(f"Training {family} {variant} L{window} seed {seed}", flush=True)
        trial_dir = run_dir / f"{family}_{variant}"
        weather = aligned_weather(window, include_clock=config.get("include_clock", False))
        delta_scale = None
        if variant == "normalized_delta":
            X_train = weather[0]["train"][0]
            changes = X_train[:, -1] - X_train[:, -2]
            delta_scale = changes.std(axis=0).clip(min=0.01).tolist()
        build = architecture_builder(family, model.build_model, variant, target_column, delta_scale)
        metrics, trial = fit_candidate(build, config, weather, trial_dir)
        trial["checkpoint"] = str(trial["checkpoint"].relative_to(run_dir))
        for scope, scores in metrics.items():
            rows.append({
                "model": family,
                "architecture": variant,
                "input_length": window,
                "seed": seed,
                **trial,
                "scope": scope,
                **scores,
            })
        pd.DataFrame(rows).to_csv(run_dir / f"worker_{worker}.csv", index=False)
        print(
            f"Validation RMSE {family} {variant}: {metrics['overall']['rmse']:.5f} °C",
            flush=True,
        )


def summarize(run_dir, evaluate_all=False, validation_only=False):
    validation = pd.concat(
        [pd.read_csv(path) for path in sorted(run_dir.glob("worker_*.csv"))], ignore_index=True
    )
    validation.to_csv(run_dir / "validation.csv", index=False)
    overall = validation[validation.scope == "overall"]
    winners = (
        overall.sort_values(["rmse", "architecture"])
        .drop_duplicates("model")
    )
    winners.to_csv(run_dir / "winners.csv", index=False)
    print(winners[["model", "architecture", "input_length", "rmse"]].to_string(index=False))
    if validation_only:
        return
    rows = []
    finalists = overall if evaluate_all else winners
    for row in finalists.itertuples():
        checkpoint = run_dir / row.checkpoint
        config = json.loads(checkpoint.with_suffix(".json").read_text())
        dataset, stats = aligned_weather(row.input_length, include_clock=config.get("include_clock", False))
        with tf.device("/GPU:0"):
            model = tf.keras.models.load_model(checkpoint, compile=False)
            output = run_dir / "test" / f"{row.model}_{row.architecture}"
            metrics = evaluate(model, dataset["test"], stats, output, config["batch_size"])
        for scope, scores in metrics.items():
            rows.append({
                "model": row.model,
                "architecture": row.architecture,
                "input_length": row.input_length,
                "seed": row.seed,
                "scope": scope,
                **scores,
            })
    pd.DataFrame(rows).to_csv(run_dir / "test.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "results/task2/architectures")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirm", type=Path, help="Repeat the variants in a prior winners.csv.")
    parser.add_argument("--validation-only", action="store_true", help="Skip test inference during screening.")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        parser.error("This benchmark requires a GPU.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    trials = TRIALS
    if args.confirm:
        selected = pd.read_csv(args.confirm)
        trials = list(zip(selected.model, selected.architecture))
        if not trials or len(set(trials)) != len(trials):
            parser.error("Confirmation requires at least one distinct candidate.")
        supported_trials = set(TRIALS) | {("lstm_attention", variant) for variant in MULTIHEAD_VARIANTS}
        supported_trials.update((family, variant) for family in MODELS for variant in BOOST_VARIANTS)
        if any(trial not in supported_trials for trial in trials):
            parser.error("The confirmation file contains an unknown architecture.")

    if args.worker is not None:
        scaler = json.loads((DATA_DIR / "scaler_params.json").read_text())
        target_column = scaler["feature_names"].index("T (degC)")
        run_trials(args.runs_dir, trials[args.worker::args.workers], args.seed, target_column, args.worker)
        return

    download_weather(DATA_DIR)
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(mkdtemp(prefix=f"architectures_seed{args.seed}_{timestamp}_", dir=args.runs_dir))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    workers = min(len(trials), len(gpus))
    save_json(run_dir / "run.json", {
        "git_commit": revision,
        "seed": args.seed,
        "data_revision": WEATHER_REVISION,
        "horizon": HORIZON,
        "gpu_count": workers,
        "lookbacks": {family: window for family, (_, window) in MODELS.items()},
        "trials": trials,
    })
    print(f"Architecture benchmark directory: {run_dir}", flush=True)
    commands = []
    for index in range(workers):
        command = [sys.executable, "-u", "-m", "src.task2.architecture_benchmark",
                   "--runs-dir", str(run_dir), "--seed", str(args.seed),
                   "--worker", str(index), "--workers", str(workers)]
        if args.confirm:
            command += ["--confirm", str(args.confirm.resolve())]
        commands.append(command)
    run_on_gpus(commands, workers)
    summarize(run_dir, evaluate_all=args.confirm is not None, validation_only=args.validation_only)


if __name__ == "__main__":
    main()
