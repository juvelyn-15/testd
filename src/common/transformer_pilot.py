"""Keras layers and preflight checks shared by the two pilot scripts."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tensorflow.keras import layers, models, ops


def add_positions(sequence, length):
    width = sequence.shape[-1]
    positions = ops.cumsum(ops.ones_like(sequence[:, :, 0], dtype="int32"), axis=1) - 1
    return layers.Add()([sequence, layers.Embedding(length, width)(positions)])


def encoder_block(sequence, hidden_size=None):
    """Apply one Transformer encoder block at the sequence width."""
    hidden_size = hidden_size or int(sequence.shape[-1])
    attention = layers.MultiHeadAttention(
        num_heads=4, key_dim=max(hidden_size // 4, 1)
    )(sequence, sequence)
    sequence = layers.LayerNormalization()(layers.Add()([sequence, attention]))
    projection = layers.Dense(hidden_size * 2, activation="relu")(sequence)
    projection = layers.Dense(hidden_size)(projection)
    return layers.LayerNormalization()(layers.Add()([sequence, projection]))


def decoder_block(sequence, memory, causal, hidden_size=None):
    """Apply one causal self-attention/cross-attention decoder block."""
    hidden_size = hidden_size or int(sequence.shape[-1])
    attention = layers.MultiHeadAttention(
        num_heads=4, key_dim=max(hidden_size // 4, 1)
    )(
        sequence, sequence, use_causal_mask=causal
    )
    sequence = layers.LayerNormalization()(layers.Add()([sequence, attention]))
    context = layers.MultiHeadAttention(
        num_heads=4, key_dim=max(hidden_size // 4, 1)
    )(sequence, memory)
    sequence = layers.LayerNormalization()(layers.Add()([sequence, context]))
    projection = layers.Dense(hidden_size * 2, activation="relu")(sequence)
    projection = layers.Dense(hidden_size)(projection)
    return layers.LayerNormalization()(layers.Add()([sequence, projection]))


def check_model(model, inputs, targets, output_shape, sample_weight=None):
    prediction = model(inputs, training=False).numpy()
    if prediction.shape != output_shape:
        raise ValueError(f"Expected output shape {output_shape}, got {prediction.shape}")
    loss = model.test_on_batch(
        inputs, targets, sample_weight=sample_weight, return_dict=True
    )["loss"]
    if not np.isfinite(loss):
        raise ValueError(f"Nonfinite preflight loss: {loss}")

    with TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "preflight.keras"
        model.save(checkpoint)
        restored = models.load_model(checkpoint, compile=False)
        np.testing.assert_allclose(
            restored(inputs, training=False).numpy(), prediction, rtol=1e-5, atol=1e-6
        )
    model.reset_metrics()
    return prediction
