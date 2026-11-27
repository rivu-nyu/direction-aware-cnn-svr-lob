"""CNN-SVR with the direction-aware loss.

v2 (default):
    1. flatten each (window x features) block and standardise it
    2. train Conv1D(50) -> Conv1D(50) -> Dense(1) end-to-end with MSE (30 epochs)
    3. use its output as the feature for a linear SVR head trained with the
       direction-aware loss, dynamic epsilon (eps=0.98, mu=0.98, Adam 1e-3, 50 epochs)
    4. compare against sklearn's RBF SVR fitted on the same features

v1 (--version 1): the conv stack has one filter and is never trained (random projection),
fixed epsilon, Adam 1e-2. Kept to reproduce the instability reported in the README.

    python scripts/run_cnn_svr.py --levels 10 --window 100
    python scripts/run_cnn_svr.py --version 1 --levels 5 --window 25 --repeats 3
"""
import argparse
import sys
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lob import models  # noqa: E402
from lob.data import prepare  # noqa: E402
from lob.evaluation import report, to_usd  # noqa: E402
from lob.losses import make_loss  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", type=int, choices=[1, 2], default=2)
    p.add_argument("--data", default=str(ROOT / "data" / "ETH_1min.csv"))
    p.add_argument("--levels", type=int, default=10)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--ofi", action="store_true")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--out", default=str(ROOT / "runs"))
    a = p.parse_args()

    from tensorflow.keras.optimizers import Adam

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = prepare(a.data, a.levels, a.window, a.ofi)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(d["X_train"].reshape(len(d["X_train"]), -1))[..., None]
    X_te = scaler.transform(d["X_test"].reshape(len(d["X_test"]), -1))[..., None]
    y_tr, y_te = d["y_train"], d["y_test"]
    true_usd = to_usd(y_te, d["mid_mean"], d["mid_std"])

    for run in range(1, a.repeats + 1):
        if a.version == 1:
            fx = models.conv1d_frozen_extractor(X_tr.shape[1])
            loss, lr, batch = make_loss(0.98, 0.98, dynamic_epsilon=False), 1e-2, 64
        else:
            fx = models.conv1d_trained_extractor(X_tr.shape[1])
            fx.compile(optimizer="adam", loss="mse")
            fx.fit(X_tr, y_tr, batch_size=64, epochs=30, verbose=2)
            loss, lr, batch = make_loss(0.98, 0.98, dynamic_epsilon=True), 1e-3, 32

        F_tr, F_te = fx.predict(X_tr, verbose=0), fx.predict(X_te, verbose=0)

        head = models.svr_head(F_tr.shape[1])
        head.compile(optimizer=Adam(learning_rate=lr), loss=loss)
        head.fit(F_tr, y_tr, validation_data=(F_te, y_te), epochs=50, batch_size=batch, verbose=2)
        tag = f"cnn_svr_v{a.version}_L{a.levels}_w{a.window}_run{run}"
        report(true_usd, to_usd(head.predict(F_te, verbose=0), d["mid_mean"], d["mid_std"]),
               title=tag, save_to=out / f"{tag}.png")

        if a.version == 2:
            rbf = SVR(kernel="rbf", epsilon=0.088).fit(F_tr, y_tr)
            report(true_usd, to_usd(rbf.predict(F_te), d["mid_mean"], d["mid_std"]),
                   title=tag + "_rbf_svr", save_to=out / f"{tag}_rbf_svr.png")
