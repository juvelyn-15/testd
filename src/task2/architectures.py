"""Encoder-decoder variants for the Task 2 architecture benchmark."""

import math

import tensorflow as tf
from tensorflow.keras import Model, layers

from src.task2.data import STEPS_PER_DAY


MULTIHEAD_VARIANTS = (
    "multihead",
    "multihead_horizon",
    "multihead_recent",
    "multihead_parallel",
    "multihead_horizon_recent",
)

INCUMBENT_VARIANTS = {
    "gru": "recent_context",
    "lstm": "state_init",
    "lstm_attention": "multihead_recent",
}
LOCAL_VARIANTS = ("local_mlp", "multiscale", "local_ordered", "normalized_delta")
SCHEDULED_VARIANTS = (
    "scheduled", "scheduled_ema", "diurnal", "bidirectional", "step_heads", "patch_history",
)
BOOST_VARIANTS = ("shuffled", "ema", "skip_linear", *SCHEDULED_VARIANTS, *LOCAL_VARIANTS)


def local_forecast(inputs, horizon, innovations=None):
    """Project recent levels and changes directly into the five forecast steps."""
    recent = inputs[:, -12:]
    levels = layers.Flatten()(recent[:, -1:])
    if innovations is None:
        innovations = recent[:, :-1] - recent[:, -1:]
    changes = layers.Flatten()(innovations[:, -12:])
    context = layers.Concatenate()([levels, changes])
    context = layers.Dense(64, activation="gelu", name="local_weather_context")(context)
    forecast = layers.Dense(horizon, kernel_initializer="zeros")(context)
    return layers.Reshape((horizon, 1))(forecast)


def future_clock(inputs, horizon):
    """Rotate the last observed daily phase to each forecast time."""
    angles = [2 * math.pi * step / STEPS_PER_DAY for step in range(1, horizon + 1)]
    ops = tf.keras.ops
    sine = ops.convert_to_tensor([[[math.sin(angle)] for angle in angles]], dtype="float32")
    cosine = ops.convert_to_tensor([[[math.cos(angle)] for angle in angles]], dtype="float32")
    last_sine, last_cosine = inputs[:, -1:, -2:-1], inputs[:, -1:, -1:]
    return [last_sine * cosine + last_cosine * sine, last_cosine * cosine - last_sine * sine]


def architecture_builder(family, build_baseline, variant, target_column, delta_scale=None):
    uses_incumbent = variant not in LOCAL_VARIANTS and variant in BOOST_VARIANTS
    model_variant = INCUMBENT_VARIANTS[family] if uses_incumbent else variant

    def build(n_steps, n_features, hidden_size, n_pred):
        inputs = layers.Input(shape=(n_steps, n_features))
        latest = inputs[:, -1:, target_column:target_column + 1]
        innovations = None

        if model_variant == "step_delta":
            model = build_baseline(n_steps, n_features, hidden_size, n_pred)
            increments = model(inputs)
            changes = tf.keras.ops.cumsum(increments, axis=1)
        else:
            recurrent = layers.GRU if family == "gru" else layers.LSTM
            uses_attention = family == "lstm_attention"
            encoder_input = inputs
            if variant == "patch_history":
                older = layers.Conv1D(n_features, kernel_size=6, strides=6)(inputs[:, :-36])
                encoder_input = layers.Concatenate(axis=1, name="patched_history")(
                    [older, inputs[:, -36:]]
                )
            elif model_variant == "normalized_delta":
                levels = inputs[:, -36:]
                scale = tf.keras.ops.convert_to_tensor(delta_scale, dtype="float32")
                innovations = tf.keras.ops.clip((levels - inputs[:, -37:-1]) / scale, -8.0, 8.0)
                encoder_input = layers.Concatenate()([levels, innovations])
            elif model_variant in ("local_mlp", "local_ordered"):
                encoder_input = inputs[:, -36:]
            elif model_variant == "multiscale":
                older = layers.AveragePooling1D(pool_size=6)(inputs[:, :-36])
                encoder_input = layers.Concatenate(axis=1)([older, inputs[:, -36:]])
            elif model_variant == "causal_conv":
                local_features = layers.Conv1D(
                    32, kernel_size=5, padding="causal", activation="relu"
                )(inputs)
                encoder_input = layers.Concatenate()([inputs, local_features])

            encoder_size = (hidden_size + 1) // 2 if variant == "bidirectional" else hidden_size
            encoder = recurrent(encoder_size, return_sequences=uses_attention, return_state=True)
            if variant == "bidirectional":
                encoder = layers.Bidirectional(encoder)
                encoded, *states = encoder(encoder_input)
                state_count = len(states) // 2
                hidden, *other_states = [
                    layers.Concatenate()([forward, backward])[:, :hidden_size]
                    for forward, backward in zip(states[:state_count], states[state_count:])
                ]
            else:
                encoded, hidden, *other_states = encoder(encoder_input)
            if model_variant == "multihead_parallel":
                queries = layers.Dense(n_pred * hidden_size)(hidden)
                decoded = layers.Reshape((n_pred, hidden_size))(queries)
            else:
                decoder_input = layers.RepeatVector(n_pred)(hidden)
                if variant == "diurnal":
                    decoder_input = layers.Concatenate()([decoder_input, *future_clock(inputs, n_pred)])
                if model_variant in ("multihead_horizon", "multihead_horizon_recent"):
                    ops = tf.keras.ops
                    # ID 0–4 for every example, using the decoder input's batch dimension.
                    ones = ops.ones_like(decoder_input[:, :, 0], dtype="int32")
                    step_ids = ops.cumsum(ones, axis=1) - 1
                    step_embedding = layers.Embedding(n_pred, 8)(step_ids)
                    decoder_input = layers.Concatenate()([decoder_input, step_embedding])
                state = [hidden, *other_states] if model_variant == "state_init" else None
                decoded = recurrent(hidden_size, return_sequences=True)(
                    decoder_input, initial_state=state
                )
            if uses_attention:
                if model_variant in MULTIHEAD_VARIANTS + LOCAL_VARIANTS:
                    context = layers.MultiHeadAttention(num_heads=4, key_dim=16)(decoded, encoded)
                else:
                    context = layers.Attention()([decoded, encoded])
                decoded = layers.Concatenate()([decoded, context])
            if model_variant in ("recent_context", "multihead_recent", "multihead_horizon_recent"):
                recent = inputs[:, -7:-1, target_column:target_column + 1]
                offsets = layers.Flatten()(recent - latest)
                local_context = layers.RepeatVector(n_pred)(offsets)
                decoded = layers.Concatenate()([decoded, local_context])
            if variant == "step_heads":
                steps = [layers.Dense(1)(decoded[:, k:k + 1]) for k in range(n_pred)]
                changes = layers.Concatenate(axis=1)(steps)
            else:
                changes = layers.TimeDistributed(layers.Dense(1))(decoded)

        components = [latest, changes]
        if model_variant in LOCAL_VARIANTS:
            components.append(local_forecast(inputs, n_pred, innovations))
        if variant == "skip_linear":
            offsets = inputs[:, -7:-1] - inputs[:, -1:]
            local = layers.Flatten()(offsets)
            correction = layers.Dense(n_pred, use_bias=False, kernel_initializer="zeros")(local)
            components.append(layers.Reshape((n_pred, 1))(correction))
        outputs = layers.Add()(components)
        return Model(inputs, outputs, name=f"{family}_{variant}")

    return build
