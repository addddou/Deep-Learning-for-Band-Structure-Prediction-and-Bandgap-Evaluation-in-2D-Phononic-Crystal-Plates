"""Physics-guided loss combining frequency MSE and q-axis gradient MSE."""

from __future__ import annotations

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="BandML")
class BandPhysicsLoss(tf.keras.losses.Loss):
    """Frequency MSE + wavevector first-difference (group-velocity) MSE."""

    def __init__(self, grad_weight: float = 0.5, name: str = "band_physics_loss", **kwargs) -> None:
        super().__init__(name=name, **kwargs)
        self.grad_weight = float(grad_weight)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        freq_loss = tf.reduce_mean(tf.square(y_pred - y_true))
        if self.grad_weight <= 0.0:
            return freq_loss
        dy_true = y_true[:, 1:, :] - y_true[:, :-1, :]
        dy_pred = y_pred[:, 1:, :] - y_pred[:, :-1, :]
        grad_loss = tf.reduce_mean(tf.square(dy_pred - dy_true))
        return freq_loss + self.grad_weight * grad_loss

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"grad_weight": self.grad_weight})
        return config
