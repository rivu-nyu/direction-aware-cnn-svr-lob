"""Stacked LSTM and DeepLOB-style CNN-LSTM, trained with MSE on the standardised mid-price.

    python scripts/run_deep.py --model cnn_lstm --levels 3 5 10 --window 100 --epochs 15
    python scripts/run_deep.py --model lstm --levels 10 --window 100 --epochs 10
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lob import models  # noqa: E402
from lob.data import prepare  # noqa: E402
from lob.evaluation import report, to_usd  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["lstm", "cnn_lstm"], required=True)
    p.add_argument("--data", default=str(ROOT / "data" / "ETH_1min.csv"))
    p.add_argument("--levels", type=int, nargs="+", default=[3, 5, 10])
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--ofi", action="store_true")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--out", default=str(ROOT / "runs"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for lvl in a.levels:
        d = prepare(a.data, lvl, a.window, a.ofi)
        X_tr, X_te = d["X_train"], d["X_test"]
        if a.model == "cnn_lstm":
            net = models.cnn_lstm(d["n_features"], a.window)
            X_tr, X_te = X_tr[..., None], X_te[..., None]
        else:
            net = models.stacked_lstm(d["n_features"], a.window)
        net.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])
        net.fit(X_tr, d["y_train"], validation_data=(X_te, d["y_test"]),
                epochs=a.epochs, batch_size=64, shuffle=True, verbose=2)

        pred = to_usd(net.predict(X_te, verbose=0), d["mid_mean"], d["mid_std"])
        true = to_usd(d["y_test"], d["mid_mean"], d["mid_std"])
        tag = f"{a.model}_L{lvl}_w{a.window}_{'ofi' if a.ofi else 'lob'}"
        report(true, pred, title=tag, save_to=out / f"{tag}.png")
