"""ResMLP model with non-crossing output parameterization for band prediction."""

from __future__ import annotations

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="BandML")
class NonCrossingBandHead(tf.keras.layers.Layer):
    """Parameterize (f_low, delta_f) -> (f_low, f_low + softplus(delta_f)).

    Guarantees f_low <= f_high across every wavevector point q.
    """

    def call(self, raw: tf.Tensor) -> tf.Tensor:
        f_low = raw[..., 0]
        delta_f = tf.nn.softplus(raw[..., 1])
        f_high = f_low + delta_f
        return tf.stack([f_low, f_high], axis=-1)


def res_block(x: tf.Tensor, hidden_dim: int, dropout: float, block_idx: int) -> tf.Tensor:
    """Pre-norm residual MLP block with SiLU activation."""
    h = tf.keras.layers.LayerNormalization(name=f"res{block_idx}_ln")(x)
    h = tf.keras.layers.Dense(hidden_dim, activation="silu", name=f"res{block_idx}_fc1")(h)
    if dropout > 0.0:
        h = tf.keras.layers.Dropout(dropout, name=f"res{block_idx}_drop")(h)
    h = tf.keras.layers.Dense(hidden_dim, name=f"res{block_idx}_fc2")(h)
    return tf.keras.layers.Add(name=f"res{block_idx}_add")([x, h])


def build_band_resmlp(
    in_dim: int = 4,
    hidden_dim: int = 256,
    num_blocks: int = 5,
    num_q: int = 61,
    dropout: float = 0.05,
) -> tf.keras.Model:
    """Build a ResMLP mapping 4D geometry parameters to (61, 2) band frequencies."""
    inputs = tf.keras.Input(shape=(in_dim,), name="geometry_norm")
    x = tf.keras.layers.Dense(hidden_dim, activation="silu", name="stem_fc")(inputs)

    for idx in range(1, num_blocks + 1):
        x = res_block(x, hidden_dim=hidden_dim, dropout=dropout, block_idx=idx)

    x = tf.keras.layers.LayerNormalization(name="head_ln")(x)
    raw = tf.keras.layers.Dense(num_q * 2, name="head_fc")(x)
    raw = tf.keras.layers.Reshape((num_q, 2), name="head_reshape")(raw)
    outputs = NonCrossingBandHead(name="non_crossing_bands")(raw)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="BandResMLP")
