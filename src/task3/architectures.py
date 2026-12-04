"""CNN encoder/sequence decoder architectures used by Task 3."""

from tensorflow.keras.layers import (
    AdditiveAttention,
    Attention,
    AveragePooling2D,
    Bidirectional,
    Concatenate,
    Conv2D,
    Dense,
    Embedding,
    GlobalAveragePooling1D,
    GRU,
    Input,
    LSTM,
    MaxPooling2D,
    MultiHeadAttention,
    Reshape,
)
from tensorflow.keras.models import Model

from src.common.transformer_pilot import add_positions, decoder_block, encoder_block
from src.task3.data import VOCAB_SIZE


MODELS = (
    "cnn_lstm",
    "cnn_gru",
    "cnn_bilstm",
    "cnn_lstm_attention",
    "cnn_transformer",
)
VARIANTS = (
    "base",
    "deep_cnn",
    "wide_features",
    "additive_attention",
    "multihead_attention",
)
_KNOWN_VARIANTS = set(VARIANTS) | {"bilstm_encoder"}


def applies(model_name, variant):
    """Return whether a variant changes the requested model family."""
    if model_name not in MODELS or variant not in _KNOWN_VARIANTS:
        return False
    if variant in {"base", "deep_cnn"}:
        return True
    if variant == "wide_features":
        return model_name == "cnn_transformer"
    if variant in {"additive_attention", "multihead_attention"}:
        return model_name == "cnn_lstm_attention"
    return variant == "bilstm_encoder" and model_name == "cnn_lstm"


def trials(models=MODELS, variants=VARIANTS):
    """Return the deterministic Cartesian product used by the benchmark."""
    return [(model, variant) for model in models for variant in variants]


def _check_names(model_name, variant):
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")
    if variant not in _KNOWN_VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")


def image_features(image_input, hidden_size, deep=False, horizontal_stride=2):
    x = Conv2D(32, 3, padding="same", activation="relu")(image_input)
    x = MaxPooling2D(2)(x)
    x = Conv2D(64, 3, padding="same", activation="relu")(x)
    x = MaxPooling2D(2)(x)
    x = Conv2D(hidden_size, 3, padding="same", activation="relu")(x)
    if deep:
        x = Conv2D(hidden_size, 3, padding="same", activation="relu")(x)
    x = MaxPooling2D((2, horizontal_stride))(x)
    x = AveragePooling2D(pool_size=(8, 1))(x)
    return Reshape((x.shape[2], hidden_size), name="horizontal_features")(x)


def build_model(
    model_name,
    max_len,
    variant="base",
    hidden_size=64,
    embedding_size=32,
):
    """Build a CNN encoder and autoregressive sequence decoder."""
    _check_names(model_name, variant)
    image_input = Input(shape=(64, 128, 3), name="image")
    decoder_input = Input(shape=(max_len,), dtype="int32", name="decoder_input")

    encoded = image_features(
        image_input,
        hidden_size,
        deep=variant == "deep_cnn",
        horizontal_stride=1 if model_name == "cnn_transformer" and variant == "wide_features" else 2,
    )

    if model_name == "cnn_transformer":
        encoded = encoder_block(
            add_positions(encoded, int(encoded.shape[1])), hidden_size=hidden_size
        )
        embedded = Embedding(VOCAB_SIZE, hidden_size, name="token_embedding")(decoder_input)
        decoded = decoder_block(
            add_positions(embedded, max_len),
            encoded,
            causal=True,
            hidden_size=hidden_size,
        )
        outputs = Dense(VOCAB_SIZE, name="token_logits")(decoded)
        return Model([image_input, decoder_input], outputs, name=f"{model_name}_{variant}")

    if model_name == "cnn_bilstm" or variant == "bilstm_encoder":
        encoded = Bidirectional(
            LSTM(max(hidden_size // 2, 1), return_sequences=True),
            name="bilstm_encoder",
        )(encoded)

    summary = GlobalAveragePooling1D()(encoded)
    state_h = Dense(hidden_size, activation="tanh", name="state_h")(summary)
    state_c = Dense(hidden_size, activation="tanh", name="state_c")(summary)
    embedded = Embedding(VOCAB_SIZE, embedding_size, name="token_embedding")(decoder_input)

    if model_name == "cnn_gru":
        decoded = GRU(hidden_size, return_sequences=True, name="gru_decoder")(
            embedded, initial_state=[state_h]
        )
    else:
        decoded = LSTM(hidden_size, return_sequences=True, name="lstm_decoder")(
            embedded, initial_state=[state_h, state_c]
        )

    use_attention = model_name == "cnn_lstm_attention" or variant in {
        "additive_attention",
        "multihead_attention",
    }
    if use_attention:
        if variant == "additive_attention":
            context = AdditiveAttention(name="additive_attention")([decoded, encoded])
        elif variant == "multihead_attention":
            context = MultiHeadAttention(
                num_heads=4,
                key_dim=max(hidden_size // 4, 1),
                name="multihead_attention",
            )(decoded, encoded)
        else:
            context = Attention(name="attention")([decoded, encoded])
        decoded = Concatenate(name="decoder_context")([decoded, context])

    outputs = Dense(VOCAB_SIZE, name="token_logits")(decoded)
    return Model([image_input, decoder_input], outputs, name=f"{model_name}_{variant}")
