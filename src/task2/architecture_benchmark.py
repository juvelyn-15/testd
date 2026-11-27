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
from src.task2.architectures import architecture_builder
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
        print(f"Training {family} {variant} L{window} seed {seed}", flush=True)
        trial_dir = run_dir / f"{family}_{variant}"
        build = architecture_builder(family, model.build_model, variant, target_column)
        metrics, trial = fit_candidate(build, config, aligned_weather(window), trial_dir)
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


def summarize(run_dir, evaluate_all=False):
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
    rows = []
    finalists = overall if evaluate_all else winners
    for row in finalists.itertuples():
        dataset, stats = aligned_weather(row.input_length)
        checkpoint = run_dir / row.checkpoint
        config = json.loads(checkpoint.with_suffix(".json").read_text())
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
    print(winners[["model", "architecture", "input_length", "rmse"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "results/task2/architectures")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirm", type=Path, help="Repeat the variants in a prior winners.csv.")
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
        if {family for family, _ in trials} != set(MODELS) or len(set(trials)) != len(trials):
            parser.error("Confirmation requires distinct candidates covering all three model families.")
        if any(trial not in TRIALS for trial in trials):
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
    summarize(run_dir, evaluate_all=args.confirm is not None)


if __name__ == "__main__":
    main()
