import numpy as np


def regression_metrics(y_true, y_pred):
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true.shape != pred.shape or len(true) == 0:
        raise ValueError("Metrics require equally sized, nonempty arrays")
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("Metrics require finite values")
    error = pred - true
    sse = np.sum(error**2)
    variance = np.sum((true - true.mean()) ** 2)
    # R2 and NSE have the same formula for a single flattened target.
    score = float(1 - sse / variance) if variance > 0 else None
    return {
        "r2": score,
        "nse": score,
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
    }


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


def sequence_metrics(references, predictions):
    if not references or len(references) != len(predictions):
        raise ValueError("Sequence metrics require equally sized, nonempty lists")
    characters = sum(len(text) for text in references)
    if characters == 0 or any(not text.isdigit() for text in references):
        raise ValueError("References must be nonempty digit strings")
    # An empty decoding is an invalid number, rather than a fabricated zero.
    valid = [i for i, text in enumerate(predictions) if text.isdigit()]
    numeric = (
        regression_metrics(
            [int(references[i]) for i in valid], [int(predictions[i]) for i in valid]
        )
        if valid
        else None
    )
    return {
        "exact_sequence_accuracy": sum(a == b for a, b in zip(references, predictions))
        / len(references),
        "cer": sum(edit_distance(a, b) for a, b in zip(references, predictions))
        / characters,
        "numeric": numeric,
        "numeric_count": len(valid),
        "invalid_predictions": len(predictions) - len(valid),
    }
