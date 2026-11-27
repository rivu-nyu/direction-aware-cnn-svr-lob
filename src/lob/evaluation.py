import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def to_usd(pred_normed, mid_mean, mid_std):
    return np.asarray(pred_normed).ravel() * mid_std + mid_mean


def report(y_true, y_pred, title=None, save_to=None):
    """MSE / R^2 on the mid-price in USD, plus the prediction-vs-truth plot."""
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    n = min(len(y_true), len(y_pred))
    y_true, y_pred = y_true[:n], y_pred[:n]
    mse, r2 = mean_squared_error(y_true, y_pred), r2_score(y_true, y_pred)
    print(f"{title or ''}  MSE={mse:.3f}  R2={r2:.5f}")
    if save_to:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(y_pred, label="Prediction")
        ax.plot(y_true, label="True price")
        ax.set_title(title or "")
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(save_to, dpi=140)
        plt.close(fig)
    return dict(mse=mse, r2=r2)
