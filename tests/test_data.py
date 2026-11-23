import numpy as np
from PIL import Image

from src.task2.data import split_sequences
from src.task3.data import EOS, PAD, SVHNDataset, decode_tokens, prepare_image


def test_window_has_no_target_leakage_and_keeps_final_window():
    data = np.arange(24, dtype=np.float32).reshape(12, 2)
    X, y = split_sequences(data, n_steps=3, n_pred=5, pred_col=1)
    assert X.shape == (5, 3, 2)
    assert y.shape == (5, 5, 1)
    np.testing.assert_equal(X[0], data[:3])
    np.testing.assert_equal(y[0], data[3:8, 1:2])
    np.testing.assert_equal(y[-1], data[-5:, 1:2])


def test_image_preserves_aspect_ratio_and_pads():
    image = Image.new("RGB", (20, 40), color="white")
    x = prepare_image(image, (0, 0, 20, 40))
    assert x.shape == (64, 128, 3)
    assert x[:, 0, :].sum() == 0
    assert x[:, 64, :].min() == 1


def test_sequence_encoding_preserves_zero(tmp_path):
    path = tmp_path / "1.png"
    Image.new("RGB", (20, 40)).save(path)
    dataset = SVHNDataset([{"path": path, "bbox": (0, 0, 20, 40), "label": "01"}], 3)
    x, y, weights = dataset[0]
    assert x.shape == (1, 64, 128, 3)
    assert y.tolist() == [[0, 1, EOS, PAD]]
    assert weights.tolist() == [[1, 1, 1, 0]]
    assert decode_tokens(y[0].tolist()) == "01"


def test_fixed_heads_mask_absent_positions(tmp_path):
    path = tmp_path / "1.png"
    Image.new("RGB", (20, 40)).save(path)
    records = [{"path": path, "bbox": (0, 0, 20, 40), "label": "01"}]
    dataset = SVHNDataset(records, 3, model_name="fixed_heads")
    _, targets, weights = dataset[0]
    assert targets["length"].tolist() == [1]
    assert targets["digit_0"].tolist() == [0]
    assert targets["digit_1"].tolist() == [1]
    assert weights["digit_2"].tolist() == [0]
