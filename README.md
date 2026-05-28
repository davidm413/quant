# Public.com TSLA Regime Engine

This project pulls Tesla (`TSLA`) historic bars from Public.com and feeds the close-price series into a Wasserstein-style market regime detector.

The default run follows the real-data setup from *Clustering Market Regimes Using the Wasserstein Distance*: one-hour log returns with stream-lift parameters `(h1, h2) = (35, 28)`. In hourly data, this roughly creates one trading-week return distributions and advances by about one trading day. Public.com's API currently allows hourly TSLA bars for `MONTH`, `WEEK`, and `DAY` periods; the default uses the longest compatible hourly range, `MONTH`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `PUBLIC_API_SECRET_KEY`. `PUBLIC_ACCOUNT_NUMBER` is optional for historic bars, but can be useful if you extend the script to account-specific endpoints.

## Run

```bash
python run_tsla_regime.py
```

Outputs:

- `outputs/tsla_regimes.csv`
- `outputs/tsla_regimes.png`

The script uses Public.com's `get_bars()` API, not yfinance.
