"""Train and evaluate Task 3 CNN encoder/sequence decoder trials."""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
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
from src.task3.architectures import MODELS, VARIANTS, build_model
from src.task3.data import PAD, SOS, SVHNDataset, decode_tokens, load_svhn
from src.task3.evaluate import (
    SPLITS,
    error_analysis,
    plot_confusion,
    score_predictions,
    summarize,
)


ROOT = Path(__file__).resolve().parents[2]
CLI_VARIANTS = (*VARIANTS, "bilstm_encoder")


def default_data_dir():
    task3_dir = ROOT / "data/task3"
    return task3_dir if task3_dir.exists() else ROOT / "data"


def load_config(path=None, **overrides):
    path = Path(path or ROOT / "configs/task3/task3.yaml")
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config.update({key: value for key, value in overrides.items() if value is not None})
    return config


def make_dataset(records, max_digits, config, seed, augment=False):
    dataset = SVHNDataset(
        records, max_digits, config["batch_size"], augment=augment, seed=seed
    )
    dataset.workers = config.get("workers", 1)
    return dataset


def predict_tokens(model, images, max_len):
    batch = len(images)
    decoder_tokens = np.full((batch, max_len), PAD, dtype=np.int32)
    decoder_tokens[:, 0] = SOS
    tokens = np.full((batch, max_len), PAD, dtype=np.int32)
    for step in range(max_len):
        logits = model([images, decoder_tokens], training=False).numpy()[:, step, :]
        logits[:, PAD] = -np.inf
        logits[:, SOS] = -np.inf
        tokens[:, step] = logits.argmax(axis=1)
        if step + 1 < max_len:
            decoder_tokens[:, step + 1] = tokens[:, step]
    return tokens


def predict_split(model, records, max_digits, config, seed):
    dataset = make_dataset(records, max_digits, config, seed)
    references, predictions = [], []
    for index in range(len(dataset)):
        (images, _), targets, _ = dataset[index]
        tokens = predict_tokens(model, images, max_digits + 1)
        references.extend(decode_tokens(row) for row in targets)
        predictions.extend(decode_tokens(row) for row in tokens)
    return references, predictions


def _evaluate_splits(model, output_dir, records, max_digits, config, seed, splits):
    scores = {}
    error_rows = []
    for split in splits:
        references, predictions = predict_split(
            model, records[split], max_digits, config, seed
        )
        pd.DataFrame({"reference": references, "prediction": predictions}).to_csv(
            output_dir / f"predictions_{split}.csv", index=False
        )
        rows = error_analysis(references, predictions)
        rows.insert(0, "split", split)
        error_rows.append(rows)
        scores[split] = score_predictions(references, predictions)
    return scores, pd.concat(error_rows, ignore_index=True)


def train_trial(
    model_name,
    variant,
    seed,
    config,
    records,
    max_digits,
    output_dir,
    eval_splits=SPLITS,
):
    output_dir = Path(output_dir) / f"{model_name}_{variant}_seed{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "model.keras"
    started = time.perf_counter()
    effective_embedding_size = (
        config["hidden_size"] if model_name == "cnn_transformer" else config["embedding_size"]
    )

    tf.keras.backend.clear_session()
    set_seed(seed)
    with tf.device(config["device"]):
        model = build_model(
            model_name,
            max_digits + 1,
            variant=variant,
            hidden_size=config["hidden_size"],
            embedding_size=effective_embedding_size,
        )
        model.compile(
            optimizer=Adam(
                learning_rate=config["learning_rate"],
                global_clipnorm=config["gradient_clip"],
            ),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )
        history = model.fit(
            make_dataset(records["train"], max_digits, config, seed, augment=True),
            validation_data=make_dataset(records["validation"], max_digits, config, seed),
            epochs=config["epochs"],
            callbacks=training_callbacks(config, checkpoint),
            verbose=2,
        )
        model = load_model(checkpoint, compile=False)
        scores, errors = _evaluate_splits(
            model, output_dir, records, max_digits, config, seed, eval_splits
        )

    rows = history_rows(history)
    save_json(output_dir / "history.json", rows)
    plot_loss(rows, output_dir / "loss.png")
    errors.to_csv(output_dir / "error_analysis.csv", index=False)
    save_json(output_dir / "metrics.json", scores)
    if "test" in scores:
        plot_confusion(scores["test"]["confusion_matrix"], output_dir / "confusion_matrix.png")

    metadata = {
        **config,
        "model": model_name,
        "variant": variant,
        "seed": seed,
        "embedding_size_effective": effective_embedding_size,
        "parameters": model.count_params(),
        "epochs_run": len(history.history["loss"]),
        "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "seconds": time.perf_counter() - started,
        "samples": {split: len(items) for split, items in records.items()},
        "max_digits": max_digits,
    }
    save_json(output_dir / "config.json", metadata)
    return output_dir


def evaluate_trial(output_dir, records, max_digits, config, seed):
    """Evaluate an already-selected checkpoint on the held-out test split."""
    output_dir = Path(output_dir)
    model = load_model(output_dir / "model.keras", compile=False)
    scores, errors = _evaluate_splits(
        model, output_dir, records, max_digits, config, seed, ("test",)
    )
    metrics_path = output_dir / "metrics.json"
    all_scores = json.loads(metrics_path.read_text(encoding="utf-8"))
    all_scores.update(scores)
    save_json(metrics_path, all_scores)
    old_errors = pd.read_csv(output_dir / "error_analysis.csv")
    pd.concat([old_errors, errors], ignore_index=True).to_csv(
        output_dir / "error_analysis.csv", index=False
    )
    plot_confusion(scores["test"]["confusion_matrix"], output_dir / "confusion_matrix.png")


def _select_winners(results):
    validation = results[results["split"] == "validation"]
    return (
        validation.sort_values(
            ["model", "seed", "exact_sequence_accuracy", "cer", "variant"],
            ascending=[True, True, False, True, True],
        )
        .drop_duplicates(["model", "seed"])
        .copy()
    )


def run(models, variants, seeds, config, records, max_digits, output_dir, select=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = variants or ["base"]
    for model_name in models:
        for variant in variants:
            for seed in seeds:
                train_trial(
                    model_name,
                    variant,
                    seed,
                    config,
                    records,
                    max_digits,
                    output_dir,
                    eval_splits=("train", "validation") if select else SPLITS,
                )

    results = summarize(output_dir)
    if not select:
        return results

    winners = _select_winners(results)
    winners.to_csv(output_dir / "winners.csv", index=False)
    winner_keys = set(zip(winners["model"], winners["variant"], winners["seed"]))
    for model_name, variant, seed in winner_keys:
        evaluate_trial(
            output_dir / f"{model_name}_{variant}_seed{seed}",
            records,
            max_digits,
            config,
            seed,
        )
    results = summarize(output_dir)
    validation = results[results["split"] == "validation"]
    test = results[
        results.apply(
            lambda row: row["split"] == "test"
            and (row["model"], row["variant"], row["seed"]) in winner_keys,
            axis=1,
        )
    ]
    return pd.concat([validation, test], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "results/task3/runs")
    parser.add_argument("--device", choices=("/CPU:0", "/GPU:0"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--variants", nargs="+", choices=CLI_VARIANTS)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()

    overrides = {}
    if args.device:
        overrides["device"] = args.device
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    config = load_config(args.config, **overrides)
    if config["device"] == "/GPU:0" and not tf.config.list_physical_devices("GPU"):
        parser.error("GPU unavailable. Enable a Kaggle GPU accelerator or choose /CPU:0.")

    records, max_digits = load_svhn(args.data_dir, config["split_seed"])
    seeds = args.seeds or [config["seed"]]
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(mkdtemp(prefix=f"task3_{timestamp}_", dir=args.runs_dir))
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    save_json(
        run_dir / "run.json",
        {
            "git_commit": revision or None,
            "data_dir": str(args.data_dir),
            "config": config,
            "models": args.models,
            "variants": args.variants or ["base"],
            "seeds": seeds,
        },
    )
    run(
        args.models,
        args.variants or ["base"],
        seeds,
        config,
        records,
        max_digits,
        run_dir,
        select=args.select,
    )
    print(f"Run directory: {run_dir.resolve()}", flush=True)
    return run_dir


if __name__ == "__main__":
    main()
