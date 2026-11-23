import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TerminateOnNaN
from tensorflow.keras.utils import set_random_seed


def set_seed(seed):
    set_random_seed(seed)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def training_callbacks(config, checkpoint):
    Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
    return [
        EarlyStopping(
            monitor="val_loss", patience=config["patience"], restore_best_weights=True
        ),
        ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True),
        TerminateOnNaN(),
    ]


def history_rows(history):
    return [
        {"epoch": i + 1, "train": train, "validation": validation}
        for i, (train, validation) in enumerate(
            zip(history.history["loss"], history.history["val_loss"])
        )
    ]


def plot_loss(history, path):
    fig, ax = plt.subplots()
    for split in ("train", "validation"):
        ax.plot(
            [row["epoch"] for row in history],
            [row[split] for row in history],
            label=split,
        )
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
