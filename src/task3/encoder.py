from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    AveragePooling2D,
    Conv2D,
    Input,
    MaxPooling2D,
    Reshape,
)


def build_encoder(hidden_size=64):
    model = Sequential(name="cnn_encoder")
    model.add(Input(shape=(64, 128, 3)))
    model.add(Conv2D(32, 3, padding="same", activation="relu"))
    model.add(MaxPooling2D(2))
    model.add(Conv2D(64, 3, padding="same", activation="relu"))
    model.add(MaxPooling2D(2))
    model.add(Conv2D(hidden_size, 3, padding="same", activation="relu"))
    model.add(MaxPooling2D(2))
    model.add(AveragePooling2D(pool_size=(8, 1)))
    model.add(Reshape((16, hidden_size)))
    return model
