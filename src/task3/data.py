import math
import random
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageEnhance
from tensorflow.keras.utils import PyDataset


PAD, EOS = 10, 11
VOCAB_SIZE = 12


def read_annotations(root):
    root = Path(root)
    records = []
    with h5py.File(root / "digitStruct.mat", "r") as file:
        names = file["digitStruct/name"]
        boxes = file["digitStruct/bbox"]
        for index in range(len(names)):
            name = "".join(chr(int(char)) for char in file[names[index, 0]][()].ravel())
            box = file[boxes[index, 0]]
            fields = {}
            for key in ("label", "left", "top", "width", "height"):
                values = box[key]
                if h5py.check_dtype(ref=values.dtype) is not None:
                    fields[key] = [float(file[ref][0, 0]) for ref in values[()].ravel()]
                else:
                    fields[key] = values[()].ravel().tolist()
            order = np.argsort(fields["left"], kind="stable")
            label = "".join(str(int(fields["label"][i]) % 10) for i in order)
            left = min(fields["left"])
            top = min(fields["top"])
            right = max(a + b for a, b in zip(fields["left"], fields["width"]))
            bottom = max(a + b for a, b in zip(fields["top"], fields["height"]))
            records.append(
                {
                    "path": root / name,
                    "label": label,
                    "bbox": (left, top, right, bottom),
                }
            )
    return records


def prepare_image(image, bbox, augment=False):
    left, top, right, bottom = bbox
    margin_x, margin_y = (right - left) * 0.05, (bottom - top) * 0.05
    crop = (
        max(0, math.floor(left - margin_x)),
        max(0, math.floor(top - margin_y)),
        min(image.width, math.ceil(right + margin_x)),
        min(image.height, math.ceil(bottom + margin_y)),
    )
    image = image.crop(crop)
    scale = min(128 / image.width, 64 / image.height)
    image = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.BILINEAR,
    )
    if augment:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.9, 1.1))
    canvas = Image.new("RGB", (128, 64))
    canvas.paste(image, ((128 - image.width) // 2, (64 - image.height) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255


def decode_tokens(tokens):
    text = ""
    for token in tokens:
        if token == EOS:
            break
        if token < 10:
            text += str(token)
    return text


class SVHNDataset(PyDataset):
    def __init__(
        self, records, max_digits, model_name="cnn_lstm", batch_size=64, augment=False
    ):
        super().__init__()
        self.records = records
        self.max_digits = max_digits
        self.model_name = model_name
        self.batch_size = batch_size
        self.augment = augment
        if any(len(record["label"]) > max_digits for record in records):
            raise ValueError("A label exceeds the model's maximum sequence length")

    def __len__(self):
        return math.ceil(len(self.records) / self.batch_size)

    def __getitem__(self, index):
        records = self.records[index * self.batch_size : (index + 1) * self.batch_size]
        images, labels = [], []
        for record in records:
            with Image.open(record["path"]) as image:
                images.append(
                    prepare_image(image.convert("RGB"), record["bbox"], self.augment)
                )
            tokens = [int(char) for char in record["label"]] + [EOS]
            labels.append(tokens + [PAD] * (self.max_digits + 1 - len(tokens)))
        x = np.asarray(images, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int32)
        if self.model_name == "fixed_heads":
            lengths = np.asarray([len(record["label"]) for record in records])
            targets = {"length": lengths - 1}
            weights = {"length": np.ones(len(records), dtype=np.float32)}
            for position in range(self.max_digits):
                name = f"digit_{position}"
                targets[name] = np.where(position < lengths, y[:, position], 0)
                weights[name] = (position < lengths).astype(np.float32)
            return x, targets, weights
        return x, y, (y != PAD).astype(np.float32)


def load_svhn(root, split_seed=42):
    root = Path(root)
    original_train = read_annotations(root / "train")
    test = read_annotations(root / "test")
    indices = np.random.default_rng(split_seed).permutation(len(original_train))
    train_count = int(0.9 * len(indices))
    train = [original_train[i] for i in indices[:train_count]]
    validation = [original_train[i] for i in indices[train_count:]]
    max_digits = max(len(record["label"]) for record in original_train)
    return {"train": train, "validation": validation, "test": test}, max_digits
