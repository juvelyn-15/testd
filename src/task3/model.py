import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Attention, AveragePooling2D, Concatenate, Conv2D, Dense, Embedding, GlobalAveragePooling1D, Input, LSTM, MaxPooling2D, Reshape
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam

from src.task3.data import PAD, SOS, VOCAB_SIZE, SVHNDataset, decode_tokens, load_svhn

# Cấu hình
SEED = 42
SPLIT_SEED = 42
EPOCHS = 30
BATCH_SIZE = 64
HIDDEN_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 5
MODELS = [("cnn_lstm", False), ("cnn_lstm_attention", True)]

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "task3"
RESULTS_DIR = ROOT / "results" / "task3"
CHECKPOINTS_DIR = ROOT / "checkpoints" / "task3"

# Đọc dữ liệu: records gồm train / validation / test
records, max_digits = load_svhn(DATA_DIR, SPLIT_SEED)
max_len = max_digits + 1   # số chữ số tối đa + EOS
print("Train:", len(records["train"]))
print("Validation:", len(records["validation"]))
print("Test:", len(records["test"]))
print("Max digits:", max_digits)

all_rows = []
for model_name, use_attention in MODELS:
    output_dir = RESULTS_DIR / model_name
    checkpoint = CHECKPOINTS_DIR / f"{model_name}.keras"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    # Encoder (CNN): ảnh 64x128 -> 16 vector đặc trưng
    image_input = Input(shape=(64, 128, 3), name="image")
    decoder_input = Input(shape=(max_len,), dtype="int32", name="decoder_input")
    x = Conv2D(32, 3, padding="same", activation="relu")(image_input)
    x = MaxPooling2D(2)(x)
    x = Conv2D(64, 3, padding="same", activation="relu")(x)
    x = MaxPooling2D(2)(x)
    x = Conv2D(HIDDEN_SIZE, 3, padding="same", activation="relu")(x)
    x = MaxPooling2D(2)(x)
    x = AveragePooling2D(pool_size=(8, 1))(x)
    encoded = Reshape((16, HIDDEN_SIZE))(x)

    # Decoder (LSTM): trạng thái đầu lấy từ ảnh, đầu vào là các token (SOS, chữ số...)
    summary = GlobalAveragePooling1D()(encoded)
    state_h = Dense(HIDDEN_SIZE, activation="tanh")(summary)
    state_c = Dense(HIDDEN_SIZE, activation="tanh")(summary)
    embedded = Embedding(VOCAB_SIZE, 32)(decoder_input)
    decoded = LSTM(HIDDEN_SIZE, return_sequences=True)(embedded, initial_state=[state_h, state_c])

    # Attention: mỗi bước decoder nhìn vào 16 vector của ảnh
    if use_attention:
        context = Attention()([decoded, encoded])
        decoded = Concatenate()([decoded, context])
    outputs = Dense(VOCAB_SIZE, name="token_logits")(decoded)
    model = Model([image_input, decoder_input], outputs, name=model_name)
    model.summary()

    # compile and fit the model (teacher forcing)
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE, global_clipnorm=1.0),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    train_data = SVHNDataset(records["train"], max_digits, BATCH_SIZE, augment=True, seed=SEED)
    val_data = SVHNDataset(records["validation"], max_digits, BATCH_SIZE, seed=SEED)
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True),
            ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
        ],
    )
    (output_dir / "history.json").write_text(json.dumps(history.history, indent=2))

    # vẽ loss
    plt.figure()
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(output_dir / "loss.png")
    plt.close()

    # Đánh giá trên train, validation, test (dự đoán từng chữ số, không dùng teacher forcing)
    model = load_model(checkpoint, compile=False)
    scores_by_split = {}
    for split, items in records.items():
        dataset = SVHNDataset(items, max_digits, BATCH_SIZE, seed=SEED)
        references = []
        predictions = []
        for index in range(len(dataset)):
            (images, _), targets, _ = dataset[index]
            decoder_tokens = np.full((len(images), max_len), PAD, dtype=np.int32)
            decoder_tokens[:, 0] = SOS
            tokens = np.full((len(images), max_len), PAD, dtype=np.int32)
            for step in range(max_len):
                logits = model.predict([images, decoder_tokens], verbose=0)[:, step, :]
                logits[:, PAD] = -np.inf
                logits[:, SOS] = -np.inf
                tokens[:, step] = logits.argmax(axis=1)
                if step + 1 < max_len:
                    decoder_tokens[:, step + 1] = tokens[:, step]
            references.extend(decode_tokens(row) for row in targets)
            predictions.extend(decode_tokens(row) for row in tokens)
        pd.DataFrame({"reference": references, "prediction": predictions}).to_csv(
            output_dir / f"predictions_{split}.csv", index=False
        )

        # Metrics cho bài toán nhận dạng chuỗi chữ số
        pairs = list(zip(references, predictions))
        digits = sum(len(r) for r in references)
        exact_accuracy = np.mean([r == p for r, p in pairs])
        length_accuracy = np.mean([len(r) == len(p) for r, p in pairs])
        digit_accuracy = sum(a == b for r, p in pairs for a, b in zip(r, p)) / digits

        # CER = tổng khoảng cách Levenshtein / tổng số chữ số thật
        edits = 0
        for r, p in pairs:
            previous = list(range(len(p) + 1))
            for i, a in enumerate(r, start=1):
                current = [i]
                for j, b in enumerate(p, start=1):
                    current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
                previous = current
            edits += previous[-1]

        # Exact accuracy theo độ dài chuỗi thật, digit accuracy theo vị trí
        by_length = {
            n: float(np.mean([r == p for r, p in pairs if len(r) == n]))
            for n in sorted(set(len(r) for r in references))
        }
        by_position = {
            k + 1: float(np.mean([len(p) > k and p[k] == r[k] for r, p in pairs if len(r) > k]))
            for k in range(max(len(r) for r in references))
        }

        # Confusion matrix các chữ số (chỉ xét ảnh đoán đúng độ dài)
        confusion = np.zeros((10, 10), dtype=int)
        for r, p in pairs:
            if len(r) == len(p):
                for a, b in zip(r, p):
                    confusion[int(a), int(b)] += 1

        scores_by_split[split] = {
            "exact_accuracy": float(exact_accuracy),
            "cer": edits / digits,
            "digit_accuracy": digit_accuracy,
            "length_accuracy": float(length_accuracy),
            "accuracy_by_length": by_length,
            "accuracy_by_position": by_position,
            "confusion_matrix": confusion.tolist(),
        }
        all_rows.append({
            "model": model_name,
            "split": split,
            "exact_accuracy": exact_accuracy,
            "cer": edits / digits,
            "digit_accuracy": digit_accuracy,
            "length_accuracy": length_accuracy,
        })

    (output_dir / "metrics.json").write_text(
        json.dumps(scores_by_split, indent=2, ensure_ascii=False) + "\n"
    )
    print(model_name, "- test exact accuracy by length:", scores_by_split["test"]["accuracy_by_length"])
    print(model_name, "- test digit accuracy by position:", scores_by_split["test"]["accuracy_by_position"])

    # vẽ confusion matrix của tập test
    plt.figure(figsize=(6, 5))
    plt.imshow(np.array(scores_by_split["test"]["confusion_matrix"]), cmap="Blues")
    for i in range(10):
        for j in range(10):
            plt.text(j, i, scores_by_split["test"]["confusion_matrix"][i][j], ha="center", va="center", fontsize=7)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(10))
    plt.yticks(range(10))
    plt.savefig(output_dir / "confusion_matrix.png")
    plt.close()

# Bảng so sánh các mô hình
table = pd.DataFrame(all_rows)
print("\n", table.to_string(index=False))
table.to_csv(RESULTS_DIR / "metrics_comparison.csv", index=False)

# vẽ exact accuracy và CER theo từng mô hình, từng tập
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric, title in zip(axes, ("exact_accuracy", "cer"), ("Exact Accuracy", "CER")):
    ax.bar([f"{row.model}\n{row.split}" for row in table.itertuples()], table[metric])
    ax.set(title=title, ylim=(0, 1))
    ax.tick_params(axis="x", labelrotation=45)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "metrics_by_split.png")
plt.close(fig)
