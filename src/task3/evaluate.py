import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model

from src.common.metrics import sequence_metrics
from src.common.training import save_json
from src.task3.data import PAD, SVHNDataset, decode_tokens, load_svhn


def decode_predictions(outputs, model_name, max_digits):
    if model_name == "fixed_heads":
        lengths = outputs["length"].argmax(axis=-1) + 1
        digits = np.stack(
            [outputs[f"digit_{i}"].argmax(axis=-1) for i in range(max_digits)], axis=1
        )
        return [
            "".join(str(digit) for digit in row[:length])
            for row, length in zip(digits, lengths)
        ]
    logits = outputs.copy()
    logits[:, :, PAD] = -np.inf
    return [decode_tokens(row) for row in logits.argmax(axis=-1)]


def evaluate(model, dataset, output_dir):
    outputs = model.predict(dataset, verbose=0)
    predictions = decode_predictions(outputs, dataset.model_name, dataset.max_digits)
    references = [record["label"] for record in dataset.records]
    scores = sequence_metrics(references, predictions)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "metrics.json", scores)
    pd.DataFrame({"reference": references, "prediction": predictions}).to_csv(
        output_dir / "predictions.csv", index=False
    )
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--output-dir", default="results/task3/evaluation")
    parser.add_argument("--device", default="/CPU:0")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    config = json.loads(checkpoint.with_suffix(".json").read_text())
    records, _ = load_svhn(args.data_dir or config["data_dir"], config["split_seed"])
    dataset = SVHNDataset(
        records["test"],
        config["max_digits"],
        config["model_name"],
        config["batch_size"],
    )
    with tf.device(args.device):
        model = load_model(checkpoint, compile=False)
        print(evaluate(model, dataset, args.output_dir))


if __name__ == "__main__":
    main()
