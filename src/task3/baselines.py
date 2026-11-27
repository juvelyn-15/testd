import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Conv2D, Dense, GlobalAveragePooling2D, Input, MaxPooling2D
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import PyDataset

from src.task3.data import SVHNDataset, load_svhn


SEED = 42
EPOCHS = 10
BATCH_SIZE = 64
HIDDEN_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 5

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "task3"
if not DATA_DIR.exists():
    DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results" / "task3" / "baselines"
CHECKPOINT = ROOT / "checkpoints" / "task3" / "baselines" / "fixed_heads.keras"


class FixedHeadsDataset(PyDataset):
    """Adapt the existing autoregressive dataset for the fixed-head model."""

    def __init__(self, records, max_digits, batch_size=64, augment=False, seed=42):
        super().__init__()
        self.records = records
        self.max_digits = max_digits
        self.source = SVHNDataset(records, max_digits, batch_size, augment, seed)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        (images, _), _, _ = self.source[index]
        start = index * self.source.batch_size
        batch = self.records[start : start + len(images)]
        lengths = np.asarray([len(record["label"]) for record in batch], dtype=np.int32)
        digits = np.zeros((len(batch), self.max_digits), dtype=np.int32)
        weights = np.zeros((len(batch), self.max_digits), dtype=np.float32)

        for row, record in enumerate(batch):
            for position, digit in enumerate(record["label"]):
                digits[row, position] = int(digit)
                weights[row, position] = 1.0

        targets = {"length": lengths - 1}
        sample_weights = {"length": np.ones(len(batch), dtype=np.float32)}
        for position in range(self.max_digits):
            name = f"digit_{position}"
            targets[name] = digits[:, position]
            sample_weights[name] = weights[:, position]
        return images, targets, sample_weights


def build_fixed_heads(max_digits, hidden_size=HIDDEN_SIZE):
    """Build a CNN that predicts length and every digit position directly."""
    inputs = Input(shape=(64, 128, 3), name="image")
    x = Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = MaxPooling2D(2)(x)
    x = Conv2D(hidden_size, 3, padding="same", activation="relu")(x)
    x = MaxPooling2D(2)(x)
    x = GlobalAveragePooling2D()(x)
    x = Dense(hidden_size, activation="relu")(x)

    outputs = {"length": Dense(max_digits, name="length")(x)}
    for position in range(max_digits):
        outputs[f"digit_{position}"] = Dense(10, name=f"digit_{position}")(x)
    return Model(inputs, outputs, name="fixed_heads")


def decode_fixed_heads(outputs):
    """Decode direct head predictions into digit strings."""
    lengths = outputs["length"].argmax(axis=-1) + 1
    digits = np.stack(
        [outputs[f"digit_{i}"].argmax(axis=-1) for i in range(len(outputs) - 1)],
        axis=1,
    )
    return ["".join(str(digit) for digit in row[:length]) for row, length in zip(digits, lengths)]


def most_common_label(records):
    """Return the most frequent training label with deterministic tie-breaking."""
    counts = Counter(record["label"] for record in records)
    return min(counts, key=lambda label: (-counts[label], label))


def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, char in enumerate(reference, start=1):
        current = [i]
        for j, other in enumerate(prediction, start=1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char != other))
            )
        previous = current
    return previous[-1]


def recognition_metrics(references, predictions):
    """Calculate metrics for digit-string recognition without numeric conversion."""
    if not references or len(references) != len(predictions):
        raise ValueError("Metrics require equally sized, nonempty lists")
    total_digits = sum(len(reference) for reference in references)
    exact = [reference == prediction for reference, prediction in zip(references, predictions)]
    position_hits = sum(
        position < len(prediction) and prediction[position] == reference[position]
        for reference, prediction in zip(references, predictions)
        for position in range(len(reference))
    )
    by_length = {}
    for length in sorted({len(reference) for reference in references}):
        selected = [
            reference == prediction
            for reference, prediction in zip(references, predictions)
            if len(reference) == length
        ]
        by_length[str(length)] = float(np.mean(selected))

    by_position = {}
    for position in range(max(map(len, references))):
        selected = [
            position < len(prediction) and prediction[position] == reference[position]
            for reference, prediction in zip(references, predictions)
            if position < len(reference)
        ]
        by_position[str(position + 1)] = float(np.mean(selected))

    confusion = np.zeros((10, 10), dtype=int)
    for reference, prediction in zip(references, predictions):
        for true_digit, predicted_digit in zip(reference, prediction):
            confusion[int(true_digit), int(predicted_digit)] += 1

    return {
        "exact_sequence_accuracy": float(np.mean(exact)),
        "cer": sum(edit_distance(r, p) for r, p in zip(references, predictions)) / total_digits,
        "digit_accuracy": position_hits / total_digits,
        "length_accuracy": float(
            np.mean([len(reference) == len(prediction) for reference, prediction in zip(references, predictions)])
        ),
        "accuracy_by_length": by_length,
        "accuracy_by_position": by_position,
        "confusion_matrix": confusion.tolist(),
    }


def save_predictions(records, predictions, output_dir, split):
    references = [record["label"] for record in records]
    scores = recognition_metrics(references, predictions)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"reference": references, "prediction": predictions}).to_csv(
        output_dir / f"predictions_{split}.csv", index=False
    )
    return scores


def save_scores(scores, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(scores, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def evaluate_fixed_heads(model, dataset):
    predictions = []
    for index in range(len(dataset)):
        images, _, _ = dataset[index]
        outputs = {name: value.numpy() for name, value in model(images, training=False).items()}
        predictions.extend(decode_fixed_heads(outputs))
    return predictions


def run_fixed_heads(records, max_digits):
    train_data = FixedHeadsDataset(records["train"], max_digits, BATCH_SIZE, augment=True, seed=SEED)
    validation_data = FixedHeadsDataset(records["validation"], max_digits, BATCH_SIZE, seed=SEED)
    model = build_fixed_heads(max_digits)
    losses = {"length": "sparse_categorical_crossentropy"}
    losses.update({f"digit_{i}": "sparse_categorical_crossentropy" for i in range(max_digits)})
    model.compile(optimizer=Adam(LEARNING_RATE), loss=losses)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    model.fit(
        train_data,
        validation_data=validation_data,
        epochs=EPOCHS,
        verbose=2,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True),
            ModelCheckpoint(CHECKPOINT, monitor="val_loss", save_best_only=True),
        ],
    )
    model = load_model(CHECKPOINT, compile=False)
    scores = {}
    for split, items in records.items():
        dataset = FixedHeadsDataset(items, max_digits, BATCH_SIZE, seed=SEED)
        predictions = evaluate_fixed_heads(model, dataset)
        scores[split] = save_predictions(items, predictions, RESULTS_DIR / "fixed_heads", split)
    save_scores(scores, RESULTS_DIR / "fixed_heads")
    return scores


def run_most_common(records):
    label = most_common_label(records["train"])
    scores = {}
    for split, items in records.items():
        predictions = [label] * len(items)
        scores[split] = save_predictions(items, predictions, RESULTS_DIR / "most_common", split)
    save_scores(scores, RESULTS_DIR / "most_common")
    return scores


def main():
    tf.keras.utils.set_random_seed(SEED)
    records, max_digits = load_svhn(DATA_DIR, split_seed=SEED)
    fixed_scores = run_fixed_heads(records, max_digits)
    common_scores = run_most_common(records)

    rows = []
    for model_name, scores in (("fixed_heads", fixed_scores), ("most_common", common_scores)):
        for split, values in scores.items():
            rows.append({
                "model": model_name,
                "split": split,
                "exact_sequence_accuracy": values["exact_sequence_accuracy"],
                "cer": values["cer"],
                "digit_accuracy": values["digit_accuracy"],
                "length_accuracy": values["length_accuracy"],
            })
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "metrics_comparison.csv", index=False)


if __name__ == "__main__":
    main()
