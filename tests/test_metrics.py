import numpy as np
import pytest

from src.common.metrics import edit_distance, regression_metrics, sequence_metrics


def test_regression_known_values():
    scores = regression_metrics([1, 2, 3], [2, 2, 2])
    assert scores == pytest.approx(
        {"r2": 0, "nse": 0, "mae": 2 / 3, "rmse": np.sqrt(2 / 3)}
    )


def test_constant_target_has_undefined_scores():
    scores = regression_metrics([1, 1], [1, 1])
    assert scores["r2"] is None and scores["nse"] is None
    assert scores["rmse"] == 0


@pytest.mark.parametrize("true,pred", [([], []), ([1], [1, 2]), ([np.inf], [0])])
def test_regression_rejects_invalid_inputs(true, pred):
    with pytest.raises(ValueError):
        regression_metrics(true, pred)


def test_character_metrics_preserve_leading_zero_and_empty_decoding():
    scores = sequence_metrics(["01", "123", "5"], ["1", "143", ""])
    assert scores["exact_sequence_accuracy"] == 0
    assert scores["cer"] == 3 / 6
    assert scores["invalid_predictions"] == 1 and scores["numeric_count"] == 2
    assert scores["numeric"]["mae"] == 10
    assert edit_distance("123", "1234") == 1
