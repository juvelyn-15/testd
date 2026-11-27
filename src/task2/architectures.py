"""Encoder-decoder variants for the Task 2 architecture benchmark."""

import tensorflow as tf
from tensorflow.keras import Model, layers


def architecture_builder(family, build_baseline, variant, target_column):
    def build(n_steps, n_features, hidden_size, n_pred):
        inputs = layers.Input(shape=(n_steps, n_features))
        latest = inputs[:, -1:, target_column:target_column + 1]

        if variant == "step_delta":
            model = build_baseline(n_steps, n_features, hidden_size, n_pred)
            increments = model(inputs)
            changes = tf.keras.ops.cumsum(increments, axis=1)
        else:
            recurrent = layers.GRU if family == "gru" else layers.LSTM
            uses_attention = family == "lstm_attention"
            encoder_input = inputs
            if variant == "causal_conv":
                local_features = layers.Conv1D(
                    32, kernel_size=5, padding="causal", activation="relu"
                )(inputs)
                encoder_input = layers.Concatenate()([inputs, local_features])

            encoded, hidden, *other_states = recurrent(
                hidden_size, return_sequences=uses_attention, return_state=True
            )(encoder_input)
            repeated = layers.RepeatVector(n_pred)(hidden)
            state = [hidden, *other_states] if variant == "state_init" else None
            decoded = recurrent(hidden_size, return_sequences=True)(
                repeated, initial_state=state
            )
            if uses_attention:
                if variant == "multihead":
                    context = layers.MultiHeadAttention(num_heads=4, key_dim=16)(decoded, encoded)
                else:
                    context = layers.Attention()([decoded, encoded])
                decoded = layers.Concatenate()([decoded, context])
            if variant == "recent_context":
                recent = inputs[:, -7:-1, target_column:target_column + 1]
                offsets = layers.Flatten()(recent - latest)
                local_context = layers.RepeatVector(n_pred)(offsets)
                decoded = layers.Concatenate()([decoded, local_context])
            changes = layers.TimeDistributed(layers.Dense(1))(decoded)

        outputs = layers.Add()([latest, changes])
        return Model(inputs, outputs, name=f"{family}_{variant}")

    return build
