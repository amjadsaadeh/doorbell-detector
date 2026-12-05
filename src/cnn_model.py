"""The CNN architecture, on its own.

Kept apart from train_cnn.py, which imports MLflow, the dataset loader and
the feature registry at module level, so the architecture can be built in an
environment that has nothing but keras -- the AGX training-speed benchmark
(ops/agx/bench_train.py) runs it under a Keras-on-JAX venv that way.
"""


def build_model(input_shape: tuple[int, int, int], dropout: float):
    import keras
    from keras import layers

    inputs = keras.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.SeparableConv2D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.SeparableConv2D(128, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    # float32 whatever the global dtype policy: under mixed precision
    # (model.cnn.precision) a bf16 sigmoid would only resolve ~3 significant
    # digits of the score the loss and the 0.5 threshold work on.
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32")(x)
    return keras.Model(inputs, outputs)
