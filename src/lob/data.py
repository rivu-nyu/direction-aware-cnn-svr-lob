"""Loading the ETH limit order book snapshots and turning them into model inputs.

This is the DataPreprocess class from the notebooks, cleaned up into functions.
Windowing is done in NumPy and gives the same alignment as the
keras.utils.timeseries_dataset_from_array calls used in the notebooks:

    window i  ->  features rows [i, i + window)   target  midpoint[i + window]

i.e. every model predicts the mid-price one step (one minute) after the window ends.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def lob_features(raw: pd.DataFrame, levels: int) -> pd.DataFrame:
    """Mid-price plus, for each of the first `levels` book levels:
    ask/bid limit-order notional and ask/bid price.

    The raw file stores each level as a relative distance from the mid-price,
    so price_i = midpoint * (1 + distance_i). Column order:
    midpoint | ask_volume0..L-1 | bid_volume0..L-1 | ask_price0..L-1 | bid_price0..L-1
    """
    out = pd.DataFrame({"time": pd.to_datetime(raw["system_time"]), "midpoint": raw["midpoint"]})
    mid = raw["midpoint"]
    for i in range(levels):
        out[f"ask_volume{i}"] = raw[f"asks_limit_notional_{i}"]
    for i in range(levels):
        out[f"bid_volume{i}"] = raw[f"bids_limit_notional_{i}"]
    for i in range(levels):
        out[f"ask_price{i}"] = mid + mid * raw[f"asks_distance_{i}"]
    for i in range(levels):
        out[f"bid_price{i}"] = mid + mid * raw[f"bids_distance_{i}"]
    return out


def add_ofi(df: pd.DataFrame, levels: int) -> pd.DataFrame:
    """Append one order-flow-imbalance column per level (ofi_level0..L-1).

    bid flow:  price up -> +V_bid,  unchanged -> dV_bid,  down -> -V_bid
    ask flow:  price up -> -V_ask,  unchanged -> dV_ask,  down -> +V_ask
    OFI = bid flow - ask flow
    """
    df = df.copy()
    for i in range(levels):
        bp, ap = df[f"bid_price{i}"], df[f"ask_price{i}"]
        bv, av = df[f"bid_volume{i}"], df[f"ask_volume{i}"]
        bid_of = np.where(bp > bp.shift(1), bv, np.where(bp == bp.shift(1), bv - bv.shift(1), -bv))
        ask_of = np.where(ap > ap.shift(1), -av, np.where(ap == ap.shift(1), av - av.shift(1), av))
        df[f"ofi_level{i}"] = bid_of - ask_of
    return df


def zscore(df: pd.DataFrame, train_length: int):
    """Standardise every column with train-split statistics only. Returns (normed, mean, std)."""
    df = df.drop(columns=["time"], errors="ignore")
    mean, std = df[:train_length].mean(), df[:train_length].std()
    return (df - mean) / std, mean, std


def make_windows(X: np.ndarray, y: np.ndarray, window: int, train_length: int):
    """Chronological 80/20 split into sliding windows (no shuffling across the split)."""
    n = len(X)

    def build(feats, targets):
        count = min(len(feats) - window + 1, len(targets))
        idx = np.arange(window)[None, :] + np.arange(count)[:, None]
        return feats[idx], targets[:count]

    X_tr, y_tr = build(X[:train_length], y[window:train_length + window])
    X_te, y_te = build(X[train_length:n - window], y[train_length + window:])
    return X_tr, y_tr, X_te, y_te


def prepare(path: str, levels: int, window: int, ofi: bool = False,
            normalize_target: bool = True, train_frac: float = 0.8):
    """Full pipeline used by the scripts.

    Returns a dict with windowed arrays plus the midpoint mean/std so predictions can
    be mapped back to USD.
    """
    df = lob_features(load_raw(path), levels)
    if ofi:
        df = add_ofi(df, levels)
    df = df.drop(columns=["time"])
    train_length = round(train_frac * len(df))
    normed, mean, std = zscore(df, train_length)
    arr = normed.to_numpy(dtype="float32")
    X = arr[:, 1:]
    y = arr[:, 0] if normalize_target else df["midpoint"].to_numpy(dtype="float32")
    X_tr, y_tr, X_te, y_te = make_windows(np.nan_to_num(X), y, window, train_length)
    return dict(X_train=X_tr, y_train=y_tr, X_test=X_te, y_test=y_te,
                mid_mean=float(mean["midpoint"]), mid_std=float(std["midpoint"]),
                n_features=X.shape[1], train_length=train_length)
