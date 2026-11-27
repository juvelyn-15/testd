"""Backward-compatible API for the Task 3 model tests.

The runnable training entrypoint is now ``python -m src.task3.train``.
"""

from src.task3.architectures import build_model as _build_model
from src.task3.train import predict_tokens


def build_model(max_len=7, use_attention=False, hidden_size=64, embedding_size=32):
    name = "cnn_lstm_attention" if use_attention else "cnn_lstm"
    return _build_model(
        name,
        max_len=max_len,
        variant="base",
        hidden_size=hidden_size,
        embedding_size=embedding_size,
    )


__all__ = ["build_model", "predict_tokens"]
