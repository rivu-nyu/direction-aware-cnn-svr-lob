# Direction-Aware CNN-SVR for Mid-Price Forecasting from Crypto Limit Order Books

Masters ML course project. We try to predict the next-minute mid-price of ETH/USD from
the state of the limit order book (LOB), and compare classical regressors, recurrent
networks, a DeepLOB-style CNN-LSTM, and a CNN feature extractor followed by an SVR head
trained with a direction-aware loss we wrote for this project.

The best model, the CNN-SVR v2, reaches a test MSE of 28.0 USD² (R² 0.9980) on a held-out
2.2-day period. The CNN-LSTM gets 35.2 and the best classical baseline gets 178.

![Best configuration per model family](results/figures/summary_best_mse.png)

## Data

1-minute Coinbase ETH order book snapshots from the Kaggle dataset
[High frequency crypto limit order book data](https://www.kaggle.com/datasets/martinsn/high-frequency-crypto-limit-order-book-data).
That is 17,110 rows, about 12 days in April 2021. Download instructions are in
[`data/README.md`](data/README.md).

For each of the first L book levels (L = 3, 5 or 10) we build four features:

| feature | how it is computed |
|---|---|
| ask / bid volume | `asks_limit_notional_i`, `bids_limit_notional_i` |
| ask / bid price | `midpoint * (1 + asks_distance_i)`, same for bids |

That gives 4L features per minute. Optionally we add one **order flow imbalance (OFI)**
feature per level, following Cont, Kukanov & Stoikov (2014):

```
bid flow_t = +V_bid,t              if P_bid,t >  P_bid,t-1
             V_bid,t - V_bid,t-1   if P_bid,t == P_bid,t-1
             -V_bid,t              if P_bid,t <  P_bid,t-1

ask flow_t = -V_ask,t              if P_ask,t >  P_ask,t-1
             V_ask,t - V_ask,t-1   if P_ask,t == P_ask,t-1
             +V_ask,t              if P_ask,t <  P_ask,t-1

OFI_t      = bid flow_t - ask flow_t
```

Positive OFI means buying pressure, either from bids stepping up or from asks being pulled.

### Setup

- Chronological 80/20 split: 13,688 minutes for training, the rest for testing. No shuffling across the split.
- z-score normalisation using training-set statistics only.
- Sliding windows of T = 25, 50 or 100 minutes. The target is the mid-price at the minute right after the window.
- Metrics are MSE and R² on the mid-price in USD, after undoing the normalisation.

## Models

| model | input | notes |
|---|---|---|
| KNN | flattened window | k = 8 |
| SVR (RBF) | flattened window | C in {0.05, 0.1, 1, 10}, epsilon = 0.1 |
| MLP | flattened window | 16-8-4, ReLU, Adam, L2 = 0.01 |
| Stacked LSTM | T x 4L | LSTM 100-100-50 with dropout 0.2, then Dense 20, then 1 |
| CNN-LSTM | T x 4L x 1 | DeepLOB-style (Zhang et al., 2019): two conv blocks (1x2 stride 2, then 4x1), a 10x1 stride-10 temporal conv, an inception module (3x1, 5x1 and pool branches with 64 filters each), LSTM 64, linear output. MSE, Adam, 15 epochs |
| Conv1D + linear SVR | flattened window | one untrained Conv1D whose kernel and stride equal the per-minute feature count, so it collapses each snapshot to one number; then a linear SVR (C = 10) |
| CNN-SVR v1 | flattened window | untrained Conv1D feature extractor, then a linear head trained with the direction-aware loss (fixed epsilon) |
| CNN-SVR v2 | flattened window | trained Conv1D feature extractor, then a linear head trained with the direction-aware loss (dynamic epsilon) |

## The direction-aware SVR loss

A standard epsilon-insensitive loss ignores errors smaller than epsilon and charges
the rest linearly. It does not care whether the prediction is on the right side of the
move. For a trading signal, predicting "down" when the price goes up is worse than
overshooting an up-move by the same amount, so we added a penalty term for that.

For a batch with true values $y$ and predictions $\hat y$:

$$
\mathcal{L} = \frac{1}{N}\sum_i \Big[\ \max\big(0,\ |y_i-\hat y_i| - \varepsilon\big)
\;+\; \mu\,\frac{\big|\arctan(y_i-\bar y)-\arctan(\hat y_i-\bar{\hat y})\big|}{\pi/2}\,|y_i-\hat y_i|\ \Big]
$$

The second term compares the angle of each true value's deviation from the batch mean with
the angle of the predicted value's deviation. If the prediction is on the same side of the
mean and by a similar amount, the angle difference is close to 0 and so is the penalty. If
it is on the opposite side, the normalised angle difference approaches 2. An error that gets
the direction wrong can then cost up to $(1+2\mu)$ times more than an error of the same size
that gets the direction right. We used $\varepsilon = \mu = 0.98$.

![Shape of the loss](results/figures/direction_loss_shape.png)

The implementation is in [`src/lob/losses.py`](src/lob/losses.py). Because the SVR head is
a single `Dense(1)` layer, it is trained by gradient descent with Keras instead of a QP
solver. That is what makes a custom loss like this possible.

## What changed from v1 to v2, and why

The first version ([`07_cnn_svr_v1.ipynb`](notebooks/07_cnn_svr_v1.ipynb)) used a Conv1D
stack with a single filter that was never trained. It was a fixed random linear projection
of the window, and only the SVR head learned anything. We ran each of the 18 configurations
(3 windows x 3 levels x with/without OFI) three times. Some runs were among the best we
had, but others had R² as low as 0.65, and the spread within a single configuration was
often more than 10x in MSE:

![v1 vs v2 stability](results/figures/cnn_svr_v1_vs_v2_stability.png)

| | v1 | v2 | why |
|---|---|---|---|
| feature extractor | Conv1D(1) -> Conv1D(1), random weights, frozen | Conv1D(50) -> Conv1D(50) -> Dense(1), trained 30 epochs with MSE, then used as the feature map | With random weights the quality of the features depended on the initialisation. Training the extractor first removes that variance and gives the head a useful signal to work with. |
| epsilon | fixed 0.98 | 0.98 x std(y) of the batch | On standardised targets a fixed 0.98 is almost one standard deviation. In quiet batches the epsilon tube then swallowed nearly every error and only the direction term was active. Scaling epsilon by the batch std keeps the tube in proportion to how much the price is actually moving. |
| optimiser | Adam, lr 1e-2, batch 64 | Adam, lr 1e-3, batch 32 | The higher learning rate made the head oscillate between epochs. |
| comparison | none | sklearn RBF SVR (epsilon = 0.088) on the same features | To check whether the gain comes from the loss or only from the features. |

With the same trained features, the direction-aware head beat the RBF SVR at both depths
(10 levels: 28.0 vs 33.6, 5 levels: 28.8 vs 34.4). So the loss adds something on top of
the better features.

## Results

All numbers are test-set MSE (USD²) and R² on the ETH mid-price. The full per-configuration
results are in [`results/metrics/`](results/metrics).

| model | best config | MSE | R² |
|---|---|---|---|
| CNN-SVR v2, direction loss | 10 levels, T = 100 | **28.05** | **0.9980** |
| CNN-SVR v2, direction loss | 5 levels, T = 100 | 28.79 | 0.9980 |
| CNN features + RBF SVR | 10 levels, T = 100 | 33.56 | 0.9976 |
| CNN-LSTM (DeepLOB-style) | 5 levels, T = 100 | 35.20 | 0.9975 |
| MLP | 5 levels, T = 100 | 178.25 | 0.9874 |
| Stacked LSTM | 3 levels, T = 100 | 296.08 | 0.9790 |
| KNN | 3 levels, T = 25 | 554.73 | 0.9613 |
| SVR (RBF) | 3 levels, T = 100, C = 10 | 680.50 | 0.9518 |
| Conv1D + linear SVR | 5 levels, T = 100, OFI | 824.90 | 0.9416 |
| CNN-SVR v1 | median over 54 runs | 158.04 | 0.9889 |

CNN-SVR v2, 10 levels, direction-aware head:

![CNN-SVR v2 predictions](results/figures/predictions/cnn_svr_v2_10levels_direction_loss.png)

CNN-LSTM, 10 levels, and the stacked LSTM, 3 levels. The LSTM sits noticeably below the true price at the start of the test
period, while the CNN-LSTM tracks it closely throughout:

| CNN-LSTM | Stacked LSTM |
|---|---|
| ![](results/figures/predictions/cnn_lstm_10levels.png) | ![](results/figures/predictions/lstm_3levels.png) |

A bad CNN-SVR v1 run (3 levels, T = 25, R² 0.66), which is what the instability looks like in practice:

![v1 bad run](results/figures/predictions/cnn_svr_v1_unstable_run.png)

Other plots are in [`results/figures/predictions/`](results/figures/predictions).

### Observations

**Depth.** For the classical models, more levels usually made things worse. KNN and SVR
were best at 3 levels. Their distance metrics weight every feature equally, so the deeper,
noisier levels dilute the signal. The convolutional models did not have this problem and
were fine or slightly better at 5 to 10 levels, because the conv filters learn how much
weight to give each level.

**OFI did not help.** Adding OFI raised the median MSE for KNN, SVR and the CNN-LSTM. The MLP
is the exception, but that comparison rests on only two configurations each, and one of them
(10 levels, no OFI) looks like a bad optimisation run. At a 1-minute resolution, the
snapshot-to-snapshot differences that OFI is built from are mostly noise. OFI was designed
for event-level or second-level data.

![OFI effect](results/figures/ofi_effect.png)

**SVR regularisation.** The RBF SVR improved steadily as C went up (median R² 0.45 at
C = 0.05, 0.91 at C = 10). Heavy regularisation pulls predictions toward the training mean,
and that is costly when the test period trends away from it.

![SVR C sweep](results/figures/svr_c_sweep.png)

## Limitations

- **R² is inflated by persistence.** The target is the price one minute after the window, and
  the inputs include the bid and ask prices up to the last minute. A model that just repeats
  the last mid-price would already get a very high R². The useful comparison is between the
  models, not against zero. A persistence baseline and a directional-accuracy metric should be
  the first things added.
- **Single split, single asset.** One 80/20 split of 12 days of ETH data. There was no
  walk-forward validation and no testing on BTC or ADA.
- **Tuning on the test set.** Hyperparameters such as epsilon, mu and C were picked by
  looking at test performance. There was no separate validation split.
- **KNN neighbour sweep.** The notebook loops over k in {5, 10, 15, 20}, but `n_neighbors` was
  hard-coded to 8, so all four sweeps produced the same numbers. Only the k = 8 results are
  reported here.
- The deep models were trained once each (no seeds, no repeats), apart from the v1 runs.

## Repository layout

```
notebooks/            original experiment notebooks, with their outputs
  00_data_preprocessing.ipynb   LOB feature construction and OFI
  01_knn.ipynb                  KNN grid (levels x window x OFI)
  02_svr_rbf.ipynb              RBF-SVR grid (C x levels x window x OFI)
  03_mlp.ipynb
  04_lstm.ipynb
  05_cnn_lstm.ipynb             DeepLOB-style model, with and without OFI
  06_conv1d_linear_svr.ipynb
  07_cnn_svr_v1.ipynb           frozen conv + direction loss, 3 repeats per config
  08_cnn_svr_v2_5levels.ipynb   trained conv + dynamic-epsilon direction loss
  09_cnn_svr_v2_10levels.ipynb
src/lob/              the notebook code cleaned up into a small package
  data.py             loading, features, OFI, normalisation, windowing
  losses.py           direction-aware SVR loss
  models.py           all model definitions with the hyperparameters above
  evaluation.py       metrics and plots
scripts/
  run_baselines.py    KNN / SVR / MLP
  run_deep.py         LSTM / CNN-LSTM
  run_cnn_svr.py      CNN-SVR v1 and v2
  make_figures.py     rebuilds results/figures from results/metrics
results/
  metrics/            per-configuration MSE and R2 as CSV, parsed from the notebook outputs
  figures/            summary charts and prediction plots
data/                 put ETH_1min.csv here (not committed)
```

## Running it

```bash
pip install -r requirements.txt
# download ETH_1min.csv into data/ (see data/README.md)

python scripts/run_cnn_svr.py --levels 10 --window 100                    # v2
python scripts/run_cnn_svr.py --version 1 --levels 5 --window 25 --repeats 3
python scripts/run_deep.py --model cnn_lstm --levels 3 5 10 --window 100
python scripts/run_baselines.py --model svr --C 10
python scripts/make_figures.py
```

Outputs go to `runs/`. The notebooks are the original record of the experiments, and the
numbers in this README come from their saved outputs. The scripts reproduce the same pipeline
and hyperparameters, but deep-model results will vary a little between runs because no
seeds were fixed.

## References

- R. Cont, A. Kukanov, S. Stoikov. *The price impact of order book events.* Journal of Financial Econometrics, 2014.
- Z. Zhang, S. Zohren, S. Roberts. *DeepLOB: Deep convolutional neural networks for limit order books.* IEEE Transactions on Signal Processing, 2019.
- A. Ntakaris et al. *Benchmark dataset for mid-price forecasting of limit order book data with machine learning methods.* Journal of Forecasting, 2018.
