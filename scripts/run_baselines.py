"""KNN, RBF-SVR and MLP baselines on flattened LOB windows.

    python scripts/run_baselines.py --model svr --levels 3 5 10 --windows 25 50 100 --C 10
    python scripts/run_baselines.py --model knn --levels 3 --windows 25
    python scripts/run_baselines.py --model mlp --levels 5 10 --windows 100 --ofi both
"""
import argparse
import csv
import sys
from itertools import product
from pathlib import Path

from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lob import models  # noqa: E402
from lob.data import prepare  # noqa: E402
from lob.evaluation import report  # noqa: E402


def run(model_name, data, levels, window, ofi, C, k, out_dir):
    d = prepare(data, levels, window, ofi, normalize_target=False)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(d["X_train"].reshape(len(d["X_train"]), -1))
    X_te = scaler.transform(d["X_test"].reshape(len(d["X_test"]), -1))
    y_tr, y_te = d["y_train"], d["y_test"]

    if model_name == "knn":
        m = models.knn(k)
    elif model_name == "svr":
        m = models.svr_rbf(C=C)
    else:
        m = models.mlp()

    if model_name == "mlp":           # MLP is trained on a standardised target
        mu, sd = y_tr.mean(), y_tr.std()
        m.fit(X_tr, (y_tr - mu) / sd)
        pred = m.predict(X_te) * sd + mu
    else:
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)

    tag = f"{model_name}_L{levels}_w{window}_{'ofi' if ofi else 'lob'}"
    return report(y_te, pred, title=tag, save_to=out_dir / f"{tag}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["knn", "svr", "mlp"], required=True)
    p.add_argument("--data", default=str(ROOT / "data" / "ETH_1min.csv"))
    p.add_argument("--levels", type=int, nargs="+", default=[3, 5, 10])
    p.add_argument("--windows", type=int, nargs="+", default=[25, 50, 100])
    p.add_argument("--ofi", choices=["yes", "no", "both"], default="both")
    p.add_argument("--C", type=float, default=10.0)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--out", default=str(ROOT / "runs"))
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ofi_opts = {"yes": [True], "no": [False], "both": [False, True]}[a.ofi]
    rows = []
    for lvl, w, ofi in product(a.levels, a.windows, ofi_opts):
        r = run(a.model, a.data, lvl, w, ofi, a.C, a.k, out)
        rows.append(dict(model=a.model, levels=lvl, window=w, ofi=ofi, **r))
    with open(out / f"{a.model}_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
