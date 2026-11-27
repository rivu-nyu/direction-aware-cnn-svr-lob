"""Direction-aware epsilon-insensitive loss used for the CNN-SVR head.

For a batch with true values y and predictions p:

    e_i      = |y_i - p_i|
    base_i   = max(0, e_i - eps)                         standard SVR term
    theta_i  = atan(y_i - mean(y)),  phi_i = atan(p_i - mean(p))
    dir_i    = mu * |theta_i - phi_i| / (pi/2) * e_i     direction penalty
    loss     = mean(base_i + dir_i)

The angle term is ~0 when the prediction sits on the same side of the batch mean as the
truth (and by a similar amount) and grows to ~2 when it is on the opposite side, so errors
that get the direction of the move wrong cost up to (1 + 2*mu) times more than errors of
the same size that get the direction right.

v2 makes eps scale with the batch: eps_eff = eps * std(y). With standardised targets a fixed
eps of 0.98 is almost one full standard deviation, which lets the base term ignore most
errors in calm batches; tying it to the batch std keeps the tube proportional to how much
the price is actually moving.
"""
import numpy as np
import tensorflow as tf


def direction_svr_loss(y_true, y_pred, epsilon: float = 0.98, mu: float = 0.98,
                       dynamic_epsilon: bool = True):
    y_true = tf.cast(y_true, y_pred.dtype)
    eps = epsilon * tf.math.reduce_std(y_true) if dynamic_epsilon else epsilon

    abs_err = tf.abs(y_true - y_pred)
    base = tf.maximum(0.0, abs_err - eps)

    theta_true = tf.atan(y_true - tf.reduce_mean(y_true))
    theta_pred = tf.atan(y_pred - tf.reduce_mean(y_pred))
    angular = tf.abs(theta_true - theta_pred) / (np.pi / 2)
    direction = mu * angular * abs_err

    return tf.reduce_mean(base + direction)


def make_loss(epsilon: float = 0.98, mu: float = 0.98, dynamic_epsilon: bool = True):
    def loss(y_true, y_pred):
        return direction_svr_loss(y_true, y_pred, epsilon, mu, dynamic_epsilon)
    loss.__name__ = "direction_svr_loss"
    return loss
