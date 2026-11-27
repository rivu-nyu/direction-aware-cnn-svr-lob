"""Build the summary figures in results/figures/ from the CSVs in results/metrics/.

Usage:  python scripts/make_figures.py
Only needs numpy, pandas and matplotlib (no TensorFlow, no raw data).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "results" / "metrics"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.titlecolor": TEXT, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def load(name):
    return pd.read_csv(MET / name)


# 1. Best test MSE per model family --------------------------------------------------
def best(df, label):
    r = df.loc[df.mse.idxmin()]
    return dict(model=label, mse=r.mse, r2=r.r2)


rows = [
    best(load("svr_rbf_grid.csv"), "SVR (RBF)"),
    best(load("knn.csv"), "KNN"),
    best(load("simple_conv_svr.csv"), "Frozen Conv1D + linear SVR"),
    best(load("lstm.csv"), "Stacked LSTM"),
    best(load("mlp.csv"), "MLP"),
    best(load("cnn_svr_v1_runs.csv"), "CNN-SVR v1 (best of 54 runs)"),
    best(load("cnn_lstm.csv"), "CNN-LSTM (DeepLOB-style)"),
]
v2 = load("cnn_svr_v2.csv")
rows.append(best(v2[v2.model.str.startswith("CNN + sklearn")], "CNN + RBF SVR"))
rows.append(best(v2[v2.model.str.startswith("CNN-SVR v2")], "CNN-SVR v2 (ours)"))
summary = pd.DataFrame(rows).sort_values("mse", ascending=False)
summary.to_csv(MET / "summary_best_per_model.csv", index=False)

fig, ax = plt.subplots(figsize=(8.5, 4.8))
colors = [BLUE if "ours" in m else GRAY for m in summary.model]
bars = ax.barh(summary.model, summary.mse, color=colors, height=0.62)
for b, (mse, r2) in zip(bars, zip(summary.mse, summary.r2)):
    ax.text(b.get_width() + 8, b.get_y() + b.get_height() / 2,
            f"MSE {mse:,.1f}   R² {r2:.4f}", va="center", color=TEXT, fontsize=9.5)
ax.set_xlim(0, summary.mse.max() * 1.45)
ax.set_xlabel("Test MSE on ETH mid-price (USD²) — lower is better")
ax.grid(axis="y", visible=False)
ax.set_title("Best configuration per model family")
fig.tight_layout()
fig.savefig(FIG / "summary_best_mse.png", dpi=160)
plt.close(fig)

# 2. Stability: CNN-SVR v1 (frozen random conv) vs v2 ---------------------------------
v1 = load("cnn_svr_v1_runs.csv")
v1 = v1[~v1.ofi]
cfgs = [(w, l) for w in (25, 50, 100) for l in (3, 5, 10)]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for i, (w, l) in enumerate(cfgs):
    runs = v1[(v1.window == w) & (v1.levels == l)].mse.values
    ax.plot([i, i], [runs.min(), runs.max()], color=GRID, lw=2, zorder=1)
    ax.scatter([i] * len(runs), runs, s=42, color=ORANGE, edgecolor="white", lw=1.5, zorder=2,
               label="v1 – 3 runs per config" if i == 0 else None)
v2best = v2[v2.model.str.startswith("CNN-SVR v2")].mse.min()
ax.axhline(v2best, color=BLUE, lw=2, label=f"v2 – window 100 (MSE {v2best:.1f})")
ax.set_yscale("log")
ax.set_xticks(range(len(cfgs)), [f"w={w}\nL={l}" for w, l in cfgs])
ax.set_ylabel("Test MSE (log scale)")
ax.set_xlabel("window size (w) / LOB levels (L), no OFI")
ax.set_title("CNN-SVR: frozen random conv (v1) is unstable; trained conv (v2) is not")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "cnn_svr_v1_vs_v2_stability.png", dpi=160)
plt.close(fig)

# 3. Effect of OFI features -------------------------------------------------------------
svr = load("svr_rbf_grid.csv")
pairs = {
    "KNN": load("knn.csv"),
    "SVR (C=10)": svr[svr.C == 10],
    "MLP (w=100)": load("mlp.csv"),
    "CNN-LSTM (w=100)": load("cnn_lstm.csv"),
}
labels, no_ofi, with_ofi = [], [], []
for k, df in pairs.items():
    labels.append(k)
    no_ofi.append(df[~df.ofi].mse.median())
    with_ofi.append(df[df.ofi].mse.median())
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.bar(x - 0.19, no_ofi, 0.36, color=BLUE, label="LOB only")
ax.bar(x + 0.19, with_ofi, 0.36, color=ORANGE, label="LOB + multi-level OFI")
ax.set_xticks(x, labels)
ax.set_ylabel("Median test MSE across configs")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False)
ax.set_title("OFI features: worse for KNN, SVR and CNN-LSTM; mixed for MLP")
fig.tight_layout()
fig.savefig(FIG / "ofi_effect.png", dpi=160)
plt.close(fig)

# 4. SVR regularisation sweep -----------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 4.2))
cs = sorted(svr.C.unique())
for lvl, c in zip((3, 5, 10), (BLUE, ORANGE, AQUA)):
    d = svr[(svr.levels == lvl) & (~svr.ofi)].groupby("C").r2.median().reindex(cs)
    ax.plot(range(len(cs)), d.values, marker="o", ms=7, lw=2, color=c, label=f"{lvl} levels",
            markeredgecolor="white", markeredgewidth=1.5)
ax.set_xticks(range(len(cs)), [f"C={c:g}" for c in cs])
ax.set_ylabel("Median test R² (over windows)")
ax.set_title("RBF-SVR: weaker regularisation (larger C) fits the price level better")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "svr_c_sweep.png", dpi=160)
plt.close(fig)

# 5. Direction-aware loss illustration -----------------------------------------------------
eps, mu = 0.98, 0.98
dev_true = 0.8                          # y - mean(y) for the true value (above the batch mean)
err = np.linspace(-3, 3, 601)           # y_pred - y_true
dev_pred = dev_true + err               # assume mean(y_pred) ~ mean(y_true)
eps_ins = np.maximum(0, np.abs(err) - eps)
ang = np.abs(np.arctan(dev_true) - np.arctan(dev_pred)) / (np.pi / 2)
total = eps_ins + mu * ang * np.abs(err)
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.plot(err, eps_ins, color=GRAY, lw=2, label="ε-insensitive term only (standard SVR)")
ax.plot(err, total, color=BLUE, lw=2, label="ε-insensitive + direction penalty (ours)")
ax.axvspan(-3, -dev_true, color=ORANGE, alpha=0.08, lw=0)
ax.text(-2.95, total.max() * 0.92, "prediction on the wrong side\nof the batch mean", color=TEXT2, fontsize=9)
ax.set_xlabel("prediction error  ŷ − y  (standardised units, true value 0.8σ above batch mean)")
ax.set_ylabel("per-sample loss")
ax.set_title("Direction-aware SVR loss (ε = 0.98, μ = 0.98)")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "direction_loss_shape.png", dpi=160)
plt.close(fig)

print("figures written to", FIG)
