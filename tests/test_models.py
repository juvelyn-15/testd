import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.models import load_model

from src.task2.models.bilstm import build_model as build_bilstm
from src.task2.models.gru import build_model as build_gru
from src.task2.models.lstm import build_model as build_lstm
from src.task2.models.lstm_attention import build_model as build_lstm_attention
from src.task2.models.rnn import build_model as build_rnn
from src.task3.data import EOS, PAD, VOCAB_SIZE
from src.task3.evaluate import decode_predictions
from src.task3.models.cnn_lstm import build_model as build_cnn_lstm
from src.task3.models.cnn_lstm_attention import build_model as build_cnn_lstm_attention
from src.task3.models.fixed_heads import build_model as build_fixed_heads


@pytest.mark.parametrize(
    "name,build_model",
    [
        ("rnn", build_rnn),
        ("gru", build_gru),
        ("lstm", build_lstm),
        ("bilstm", build_bilstm),
        ("lstm_attention", build_lstm_attention),
    ],
)
def test_forecaster_trains_and_reloads(name, build_model, tmp_path):
    model = build_model()
    x = np.random.default_rng(42).normal(size=(2, 36, 21)).astype("float32")
    y = np.zeros((2, 5, 1), dtype="float32")
    model.compile(optimizer="adam", loss="mse")
    assert np.isfinite(model.train_on_batch(x, y))
    expected = model(x, training=False).numpy()
    assert expected.shape == (2, 5, 1)
    path = tmp_path / f"{name}.keras"
    model.save(path)
    restored = load_model(path, compile=False)
    np.testing.assert_allclose(restored(x, training=False), expected, atol=1e-6)


@pytest.mark.parametrize(
    "name,build_model",
    [
        ("fixed_heads", build_fixed_heads),
        ("cnn_lstm", build_cnn_lstm),
        ("cnn_lstm_attention", build_cnn_lstm_attention),
    ],
)
def test_recognizer_trains_and_reloads(name, build_model, tmp_path):
    model = build_model(max_digits=3)
    if name == "fixed_heads":
        loss = {
            key: SparseCategoricalCrossentropy(from_logits=True)
            for key in model.output_names
        }
    else:
        loss = SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer="adam", loss=loss)
    x = np.random.default_rng(42).random((2, 64, 128, 3), dtype=np.float32)
    if name == "fixed_heads":
        y = {
            "length": np.array([1, 2]),
            "digit_0": np.array([0, 2]),
            "digit_1": np.array([1, 4]),
            "digit_2": np.array([0, 5]),
        }
        weights = {key: np.ones(2, dtype=np.float32) for key in y}
        weights["digit_2"][0] = 0
    else:
        y = np.array([[0, 1, EOS, PAD], [2, 4, 5, EOS]])
        weights = (y != PAD).astype(np.float32)
    loss = model.train_on_batch(x, y, sample_weight=weights, return_dict=True)
    assert all(np.isfinite(value) for value in loss.values())
    expected = model(x, training=False)
    if name != "fixed_heads":
        assert expected.shape == (2, 4, VOCAB_SIZE)
    path = tmp_path / f"{name}.keras"
    model.save(path)
    restored = load_model(path, compile=False)
    actual = restored(x, training=False)
    for first, second in zip(tf.nest.flatten(actual), tf.nest.flatten(expected)):
        np.testing.assert_allclose(first, second, atol=1e-6)
    outputs = (
        {key: value.numpy() for key, value in actual.items()}
        if isinstance(actual, dict)
        else actual.numpy()
    )
    predictions = decode_predictions(outputs, name, 3)
    assert len(predictions) == 2
    assert all(not text or text.isdigit() for text in predictions)
