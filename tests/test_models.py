import numpy as np
import pytest
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.models import load_model

from src.task3.data import EOS, PAD, SOS, VOCAB_SIZE
from src.task3.baselines import (
    FixedHeadsDataset,
    build_fixed_heads,
    decode_fixed_heads,
    most_common_label,
    recognition_metrics,
)
from src.task3.architectures import build_model as build_architecture
from src.task3.train import predict_tokens


def build_model(max_len=4, use_attention=False, hidden_size=8):
    name = "cnn_lstm_attention" if use_attention else "cnn_lstm"
    return build_architecture(name, max_len=max_len, hidden_size=hidden_size)


def sample_inputs_for_transformer():
    images = np.random.default_rng(42).random((2, 64, 128, 3), dtype=np.float32)
    decoder_input = np.array([[SOS, 0, 1, EOS], [SOS, 2, 4, 5]], dtype=np.int32)
    return images, decoder_input


@pytest.mark.parametrize("use_attention", [False, True])
def test_recognizer_trains_and_reloads(use_attention, tmp_path):
    model = build_model(max_len=4, use_attention=use_attention, hidden_size=8)
    model.compile(optimizer="adam", loss=SparseCategoricalCrossentropy(from_logits=True))
    images = np.random.default_rng(42).random((2, 64, 128, 3), dtype=np.float32)
    decoder_input = np.array([[SOS, 0, 1, EOS], [SOS, 2, 4, 5]], dtype=np.int32)
    targets = np.array([[0, 1, EOS, PAD], [2, 4, 5, EOS]], dtype=np.int32)
    weights = (targets != PAD).astype(np.float32)
    loss = model.train_on_batch([images, decoder_input], targets, sample_weight=weights)
    assert np.isfinite(loss).all()
    expected = model([images, decoder_input], training=False).numpy()
    assert expected.shape == (2, 4, VOCAB_SIZE)

    path = tmp_path / f"attention_{use_attention}.keras"
    model.save(path)
    restored = load_model(path, compile=False)
    np.testing.assert_allclose(
        restored([images, decoder_input], training=False), expected, atol=1e-6
    )


@pytest.mark.parametrize("variant", ["base", "deep_cnn", "wide_features"])
def test_transformer_builds_and_reloads(variant, tmp_path):
    model = build_architecture(
        "cnn_transformer", max_len=4, variant=variant, hidden_size=8
    )
    model.compile(optimizer="adam", loss=SparseCategoricalCrossentropy(from_logits=True))
    images, decoder_input = sample_inputs_for_transformer()
    expected = model([images, decoder_input], training=False).numpy()
    assert expected.shape == (2, 4, VOCAB_SIZE)

    path = tmp_path / f"transformer_{variant}.keras"
    model.save(path)
    restored = load_model(path, compile=False)
    np.testing.assert_allclose(
        restored([images, decoder_input], training=False), expected, atol=1e-5
    )


def test_autoregressive_prediction_never_returns_control_tokens():
    model = build_model(max_len=4, hidden_size=8)
    images = np.zeros((2, 64, 128, 3), dtype=np.float32)
    tokens = predict_tokens(model, images, max_len=4)
    assert tokens.shape == (2, 4)
    assert not np.any(tokens == PAD)
    assert not np.any(tokens == SOS)


def test_fixed_heads_trains_without_decoder_input():
    model = build_fixed_heads(max_digits=3, hidden_size=8)
    model.compile(
        optimizer="adam",
        loss={
            "length": "sparse_categorical_crossentropy",
            "digit_0": "sparse_categorical_crossentropy",
            "digit_1": "sparse_categorical_crossentropy",
            "digit_2": "sparse_categorical_crossentropy",
        },
    )
    images = np.random.default_rng(42).random((2, 64, 128, 3), dtype=np.float32)
    targets = {
        "length": np.array([1, 2]),
        "digit_0": np.array([0, 1]),
        "digit_1": np.array([0, 2]),
        "digit_2": np.array([0, 0]),
    }
    weights = {
        "length": np.ones(2),
        "digit_0": np.ones(2),
        "digit_1": np.ones(2),
        "digit_2": np.array([0, 1]),
    }
    loss = model.train_on_batch(images, targets, sample_weight=weights)
    assert np.isfinite(loss).all()


def test_fixed_heads_decode_preserves_leading_zero():
    outputs = {
        "length": np.array([[0.0, 4.0, 0.0]]),
        "digit_0": np.array([[8.0, 0.0] + [0.0] * 8]),
        "digit_1": np.array([[0.0, 7.0] + [0.0] * 8]),
        "digit_2": np.array([[9.0, 1.0] + [0.0] * 8]),
    }
    assert decode_fixed_heads(outputs) == ["01"]


def test_fixed_heads_dataset_returns_direct_targets(tmp_path):
    from PIL import Image

    path = tmp_path / "1.png"
    Image.new("RGB", (20, 40)).save(path)
    records = [{"path": path, "bbox": (0, 0, 20, 40), "label": "01"}]
    dataset = FixedHeadsDataset(records, max_digits=3, batch_size=1)
    images, targets, weights = dataset[0]
    assert images.shape == (1, 64, 128, 3)
    assert targets["length"].tolist() == [1]
    assert targets["digit_0"].tolist() == [0]
    assert targets["digit_1"].tolist() == [1]
    assert weights["digit_2"].tolist() == [0]


def test_baseline_metrics_and_most_common_are_deterministic():
    scores = recognition_metrics(["01", "123"], ["01", "143"])
    assert scores["exact_sequence_accuracy"] == pytest.approx(0.5)
    assert scores["length_accuracy"] == 1
    assert "r2" not in scores
    assert "mae" not in scores
    assert "rmse" not in scores

    records = [{"label": "12"}, {"label": "03"}, {"label": "12"}, {"label": "03"}]
    assert most_common_label(records) == "03"
