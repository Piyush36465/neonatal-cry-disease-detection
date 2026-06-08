"""TensorFlow Keras multimodal model: CNN on MFCC map + MLP on physio features."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras.layers import (
    BatchNormalization,
    Concatenate,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
)
from tensorflow.keras.models import Model


def build_audio_branch(input_shape: tuple[int, int, int]) -> tuple:
    audio_input = Input(shape=input_shape, name="audio_input")

    x = Conv2D(32, (3, 3), activation="relu", padding="same")(audio_input)
    x = MaxPooling2D((2, 2))(x)
    x = BatchNormalization()(x)

    x = Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = MaxPooling2D((2, 2))(x)
    x = BatchNormalization()(x)

    x = Flatten()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)

    return audio_input, x


def build_physio_branch(input_shape: tuple[int]) -> tuple:
    physio_input = Input(shape=input_shape, name="physio_input")

    x = Dense(64, activation="relu")(physio_input)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    x = Dense(64, activation="relu")(x)

    return physio_input, x


def build_multimodal_model(
    audio_shape: tuple[int, int, int],
    physio_shape: tuple[int],
    num_classes: int,
) -> Model:
    audio_input, audio_features = build_audio_branch(audio_shape)
    physio_input, physio_features = build_physio_branch(physio_shape)

    combined = Concatenate()([audio_features, physio_features])

    x = Dense(128, activation="relu")(combined)
    x = Dropout(0.4)(x)
    x = Dense(64, activation="relu")(x)

    output = Dense(num_classes, activation="softmax", name="predictions")(x)

    return Model(inputs=[audio_input, physio_input], outputs=output)
