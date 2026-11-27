# Data

The experiments use `ETH_1min.csv` from the Kaggle dataset
"High frequency crypto limit order book data" (Coinbase order book snapshots
for BTC, ETH and ADA at 1 sec / 1 min / 5 min resolution, about 12 days in April 2021).

https://www.kaggle.com/datasets/martinsn/high-frequency-crypto-limit-order-book-data

Download it and put the file here:

    data/ETH_1min.csv

The CSV is not committed (size and licence). Columns used:

- `system_time`, `midpoint`
- `asks_distance_i`, `bids_distance_i` - distance of level i from the mid-price, as a fraction of the mid
- `asks_limit_notional_i`, `bids_limit_notional_i` - notional of limit orders at level i
