import numpy as np
import pandas as pd
import pytest
from PIL import Image
from tensorflow.keras.models import load_model

from src.task3.architectures import MODELS, VARIANTS, applies, build_model, trials
from src.task3.data import EOS, SOS, VOCAB_SIZE
from src.task3.evaluate import score_baselines, score_predictions
from src.task3.train import load_config, run

ALL_TRIALS = trials(MODELS, VARIANTS)


@pytest.fixture
def tiny_data(tmp_path):
    rng = np.random.default_rng(0)
    labels = {
        "train": ["1", "23", "045", "7", "89", "100", "52", "6"],
        "validation": ["12", "3", "408", "9"],
        "test": ["77", "5", "321", "40"],
    }
    records, count = {}, 0
    for split, split_labels in labels.items():
        records[split] = []
        for label in split_labels:
            path = tmp_path / f"{count}.png"
            Image.fromarray(rng.integers(0, 255, (30, 60, 3), dtype=np.uint8)).save(path)
            records[split].append({"path": path, "bbox": (0, 0, 60, 30), "label": label})
            count += 1
    return records, 3


def tiny_config(**overrides):
    return load_config(hidden_size=8, epochs=1, batch_size=4, patience=1, workers=1, **overrides)


def sample_inputs():
    images = np.random.default_rng(42).random((2, 64, 128, 3), dtype=np.float32)
    return images, np.array([[SOS, 0, 1, EOS], [SOS, 2, 4, 5]], dtype=np.int32)


def test_variants_apply_only_when_they_change_the_model():
    assert not applies("cnn_lstm", "additive_attention")
    assert not applies("cnn_gru", "multihead_attention")
    assert not applies("cnn_bilstm", "bilstm_encoder")
    assert applies("cnn_lstm_attention", "additive_attention")
    assert applies("cnn_transformer", "wide_features")
    assert not applies("cnn_lstm", "wide_features")
    assert all(applies(name, "base") for name in MODELS)
    assert len(ALL_TRIALS) == 25


def test_unknown_names_are_rejected():
    with pytest.raises(ValueError):
        build_model("nope", max_len=4)
    with pytest.raises(ValueError):
        build_model("cnn_lstm", max_len=4, variant="nope")


@pytest.mark.parametrize("name,variant", ALL_TRIALS)
def test_every_trial_builds_with_logit_shape(name, variant):
    model = build_model(name, max_len=4, variant=variant, hidden_size=8)
    logits = model(list(sample_inputs()), training=False).numpy()
    assert logits.shape == (2, 4, VOCAB_SIZE)
    assert np.isfinite(logits).all()


@pytest.mark.parametrize(
    "name,variant",
    [
        ("cnn_lstm", "deep_cnn"),
        ("cnn_gru", "bilstm_encoder"),
        ("cnn_lstm_attention", "additive_attention"),
        ("cnn_lstm_attention", "multihead_attention"),
        ("cnn_transformer", "base"),
        ("cnn_transformer", "deep_cnn"),
        ("cnn_transformer", "wide_features"),
    ],
)
def test_variants_reload_with_identical_outputs(name, variant, tmp_path):
    model = build_model(name, max_len=4, variant=variant, hidden_size=8)
    inputs = list(sample_inputs())
    expected = model(inputs, training=False).numpy()
    model.save(tmp_path / "model.keras")
    restored = load_model(tmp_path / "model.keras", compile=False)
    np.testing.assert_allclose(restored(inputs, training=False), expected, atol=1e-5)


def test_score_predictions_reports_required_metrics():
    scores = score_predictions(["01", "123", "5"], ["01", "143", ""])
    assert scores["exact_sequence_accuracy"] == pytest.approx(1 / 3)
    assert scores["invalid_predictions"] == 1 and scores["numeric_count"] == 2
    assert set(scores["numeric"]) == {"r2", "nse", "mae", "rmse"}
    assert scores["numeric"]["mae"] == pytest.approx(10)


def test_score_baselines_keeps_leading_zeros(tmp_path):
    (tmp_path / "most_common").mkdir()
    pd.DataFrame({"reference": ["01", "34"], "prediction": ["01", ""]}).to_csv(
        tmp_path / "most_common" / "predictions_test.csv", index=False
    )
    table = score_baselines(tmp_path)
    assert table.loc[0, "exact_sequence_accuracy"] == pytest.approx(0.5)
    assert table.loc[0, "invalid_predictions"] == 1


def test_run_trains_every_trial_and_writes_outputs(tiny_data, tmp_path):
    records, max_digits = tiny_data
    results = run(
        ["cnn_lstm", "cnn_gru"], ["base"], [7], tiny_config(), records, max_digits, tmp_path
    )
    trial = tmp_path / "cnn_lstm_base_seed7"
    for name in (
        "model.keras",
        "config.json",
        "history.json",
        "loss.png",
        "metrics.json",
        "confusion_matrix.png",
        "predictions_train.csv",
        "predictions_validation.csv",
        "predictions_test.csv",
    ):
        assert (trial / name).exists()
    assert set(results["split"]) == {"train", "validation", "test"}
    assert set(results["model"]) == {"cnn_lstm", "cnn_gru"}
    assert (tmp_path / "summary.csv").exists()


def test_select_scores_test_only_for_winners(tiny_data, tmp_path):
    records, max_digits = tiny_data
    results = run(
        ["cnn_lstm"], ["base", "deep_cnn"], [3], tiny_config(), records, max_digits, tmp_path,
        select=True,
    )
    winners = pd.read_csv(tmp_path / "winners.csv")
    assert len(winners) == 1
    validation = results[results["split"] == "validation"].sort_values(
        ["exact_sequence_accuracy", "cer", "variant"], ascending=[False, True, True]
    )
    assert winners.loc[0, "variant"] == validation["variant"].iloc[0]
    tested = results[results["split"] == "test"]
    assert list(tested["variant"]) == [winners.loc[0, "variant"]]
