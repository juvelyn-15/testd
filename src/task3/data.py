import math
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageEnhance
from tensorflow.keras.utils import PyDataset


TOKENS = tuple("0123456789") + ("<PAD>", "<EOS>", "<SOS>")
TOKEN_TO_ID = {token: index for index, token in enumerate(TOKENS)}
ID_TO_TOKEN = {index: token for token, index in TOKEN_TO_ID.items()}

PAD = TOKEN_TO_ID["<PAD>"]
EOS = TOKEN_TO_ID["<EOS>"]
SOS = TOKEN_TO_ID["<SOS>"]
VOCAB_SIZE = len(TOKENS)


def encode_label(label):
    """Convert a digit string to token IDs, including EOS."""
    return [TOKEN_TO_ID[digit] for digit in label] + [EOS]


def decode_tokens(tokens):
    """Convert token IDs back to a digit string, stopping at EOS."""
    text = ""
    for token_id in tokens:
        token = ID_TO_TOKEN[int(token_id)]
        if token == "<EOS>":
            break
        if token not in {"<PAD>", "<SOS>"}:
            text += token
    return text


def read_annotations(folder, annotation_file=None):
    """Read SVHN labels and bounding boxes from one train/test folder."""
    folder = Path(folder)
    records = []
    annotation_file = Path(annotation_file or folder / "digitStruct.mat")
    with h5py.File(annotation_file, "r") as file:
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
            right = max(x + width for x, width in zip(fields["left"], fields["width"]))
            bottom = max(y + height for y, height in zip(fields["top"], fields["height"]))
            records.append(
                {"path": folder / name, "label": label, "bbox": (left, top, right, bottom)}
            )
    return records


def _resolve_split(data_dir, split):
    """Find image and annotation paths for standard and locally extracted SVHN."""
    data_dir = Path(data_dir)
    image_dirs = (data_dir / split, data_dir / split / split)
    annotation_files = (
        data_dir / split / "digitStruct.mat",
        data_dir / split / split / "digitStruct.mat",
        data_dir / f"{split}_digitStruct.mat",
    )
    for image_dir in image_dirs:
        if not image_dir.is_dir():
            continue
        for annotation_file in annotation_files:
            if annotation_file.is_file() and any(image_dir.glob("*.png")):
                return image_dir, annotation_file
    expected = ", ".join(str(path) for path in annotation_files)
    raise FileNotFoundError(
        f"Could not find SVHN {split} images and digitStruct.mat under {data_dir}. "
        f"Checked annotations: {expected}"
    )


def prepare_image(image, bbox, augment=False, rng=None):
    """Crop one house number, resize it, and pad it to RGB 64x128."""
    left, top, right, bottom = bbox
    margin_x = (right - left) * 0.05
    margin_y = (bottom - top) * 0.05
    image = image.crop((
        max(0, math.floor(left - margin_x)),
        max(0, math.floor(top - margin_y)),
        min(image.width, math.ceil(right + margin_x)),
        min(image.height, math.ceil(bottom + margin_y)),
    ))
    scale = min(128 / image.width, 64 / image.height)
    image = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.BILINEAR,
    )
    if augment:
        rng = rng or np.random.default_rng()
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.9, 1.1))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.9, 1.1))

    canvas = Image.new("RGB", (128, 64))
    canvas.paste(image, ((128 - image.width) // 2, (64 - image.height) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def make_targets(records, max_digits):
    """Make target tokens and teacher-forcing inputs for one batch."""
    targets = []
    for record in records:
        tokens = encode_label(record["label"])
        targets.append(tokens + [PAD] * (max_digits + 1 - len(tokens)))
    targets = np.asarray(targets, dtype=np.int32)
    decoder_input = np.concatenate(
        [np.full((len(targets), 1), SOS, dtype=np.int32), targets[:, :-1]], axis=1
    )
    weights = (targets != PAD).astype(np.float32)
    return decoder_input, targets, weights


class SVHNDataset(PyDataset):
    """Small Keras dataset that reads one batch of SVHN images at a time."""

    def __init__(self, records, max_digits, batch_size=64, augment=False, seed=42):
        super().__init__()
        self.records = records
        self.max_digits = max_digits
        self.batch_size = batch_size
        self.augment = augment
        self.seed = seed

    def __len__(self):
        return math.ceil(len(self.records) / self.batch_size)

    def __getitem__(self, index):
        start = index * self.batch_size
        batch_records = self.records[start : start + self.batch_size]
        rng = np.random.default_rng(self.seed + index)
        images = []
        for record in batch_records:
            with Image.open(record["path"]) as image:
                images.append(
                    prepare_image(image.convert("RGB"), record["bbox"], self.augment, rng)
                )
        decoder_input, targets, weights = make_targets(batch_records, self.max_digits)
        return (np.asarray(images, dtype=np.float32), decoder_input), targets, weights


def load_svhn(data_dir, split_seed=42):
    """Read annotations and split SVHN train data into train and validation."""
    data_dir = Path(data_dir)
    train_dir, train_annotations = _resolve_split(data_dir, "train")
    test_dir, test_annotations = _resolve_split(data_dir, "test")
    all_train = read_annotations(train_dir, train_annotations)
    test = read_annotations(test_dir, test_annotations)
    indices = np.random.default_rng(split_seed).permutation(len(all_train))
    train_count = int(0.9 * len(indices))
    records = {
        "train": [all_train[i] for i in indices[:train_count]],
        "validation": [all_train[i] for i in indices[train_count:]],
        "test": test,
    }
    max_digits = max(len(record["label"]) for record in all_train)
    return records, max_digits
