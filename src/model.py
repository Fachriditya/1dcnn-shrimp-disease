import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def build_1d_cnn(
    input_steps: int,
    num_classes: int = 4,
    learning_rate: float = 1e-3,
    dropout_head: float = 0.3,
) -> tf.keras.Model:
    """Membangun arsitektur Dilated + Dual-Pooling 1D-CNN."""
    inputs = layers.Input(shape=(input_steps, 1), name="input_1d_features")

    # Blok 1: Conv1D-64 + BatchNorm + Swish + MaxPooling1D + SpatialDropout1D
    x = layers.Conv1D(filters=64, kernel_size=5, padding="same", name="conv1d_block1")(inputs)
    x = layers.BatchNormalization(name="bn_block1")(x)
    x = layers.Activation("swish", name="swish_block1")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_block1")(x)
    x = layers.SpatialDropout1D(rate=0.2, name="spatial_dropout_block1")(x)

    # Blok 2: Dilated Conv1D-128 + BatchNorm + Swish + MaxPooling1D + SpatialDropout1D
    x = layers.Conv1D(
        filters=128,
        kernel_size=3,
        dilation_rate=2,
        padding="same",
        name="dilated_conv1d_block2",
    )(x)
    x = layers.BatchNormalization(name="bn_block2")(x)
    x = layers.Activation("swish", name="swish_block2")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_block2")(x)
    x = layers.SpatialDropout1D(rate=0.25, name="spatial_dropout_block2")(x)

    # Dual Pooling: Menggabungkan rata-rata global & aktivasi fitur puncak
    gap = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    gmp = layers.GlobalMaxPooling1D(name="global_max_pool")(x)
    x = layers.Concatenate(name="dual_pooling_concat")([gap, gmp])

    # Classification Head
    x = layers.Dense(128, activation="swish", name="dense_128")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dropout(rate=dropout_head, name="dropout_head")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="VanaScan_Dilated_DualPool_1DCNN")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model