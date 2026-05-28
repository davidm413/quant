from __future__ import annotations

from typing import Literal

import pandas as pd
from mcp.server.fastmcp import FastMCP
from public_api_sdk import BarAggregation, BarPeriod

from public_data_feed import fetch_public_bars
from regime_engine import RegimeConfig, WassersteinRegimeEngine


mcp = FastMCP("regime-engine")


PeriodName = Literal["DAY", "WEEK", "MONTH", "QUARTER", "HALF_YEAR", "YEAR", "YTD", "FIVE_YEARS"]
AggregationName = Literal[
    "ONE_MINUTE",
    "FIVE_MINUTES",
    "TEN_MINUTES",
    "FIFTEEN_MINUTES",
    "THIRTY_MINUTES",
    "ONE_HOUR",
    "ONE_DAY",
    "ONE_WEEK",
    "ONE_MONTH",
    "THREE_MONTHS",
    "SIX_MONTHS",
    "ONE_YEAR",
]


def _build_config(
    n_clusters: int,
    window_length: int,
    step_size: int,
    n_init: int,
    random_state: int | None,
) -> RegimeConfig:
    return RegimeConfig(
        n_clusters=n_clusters,
        window_length=window_length,
        step_size=step_size,
        n_init=n_init,
        random_state=random_state,
    )


def _summarize_regimes(symbol: str, bars_count: int, regimes: pd.DataFrame) -> dict:
    latest = regimes.iloc[-1]
    records = regimes.tail(20).reset_index().rename(columns={"index": "timestamp"})
    records["timestamp"] = records["timestamp"].astype(str)

    return {
        "symbol": symbol.upper(),
        "bars_count": bars_count,
        "regime_windows": len(regimes),
        "latest_timestamp": str(regimes.index[-1]),
        "latest_close": float(latest["close"]),
        "latest_regime": str(latest["regime_name"]),
        "latest_regime_id": int(latest["regime"]),
        "high_volatility_windows": int((regimes["regime"] == 1).sum()),
        "recent_regimes": records.to_dict(orient="records"),
    }


@mcp.tool()
def analyze_price_series(
    prices: list[float],
    symbol: str = "CUSTOM",
    timestamps: list[str] | None = None,
    n_clusters: int = 2,
    window_length: int = 35,
    step_size: int = 28,
    n_init: int = 20,
    random_state: int | None = 42,
) -> dict:
    """Run Wasserstein market-regime detection on a supplied close-price series."""
    if timestamps is not None and len(timestamps) != len(prices):
        raise ValueError("timestamps must have the same length as prices.")

    index = pd.to_datetime(timestamps, utc=True) if timestamps is not None else None
    price_series = pd.Series(prices, index=index, name="close")
    engine = WassersteinRegimeEngine(
        _build_config(n_clusters, window_length, step_size, n_init, random_state)
    )
    regimes = engine.fit_predict(price_series)
    return _summarize_regimes(symbol, len(prices), regimes)


@mcp.tool()
def analyze_public_symbol(
    symbol: str = "TSLA",
    period: PeriodName = "MONTH",
    aggregation: AggregationName = "ONE_HOUR",
    n_clusters: int = 2,
    window_length: int = 35,
    step_size: int = 28,
    n_init: int = 20,
    random_state: int | None = 42,
) -> dict:
    """Fetch Public.com bars and run Wasserstein market-regime detection."""
    bars = fetch_public_bars(
        symbol.upper(),
        period=getattr(BarPeriod, period),
        aggregation=getattr(BarAggregation, aggregation),
    )
    engine = WassersteinRegimeEngine(
        _build_config(n_clusters, window_length, step_size, n_init, random_state)
    )
    regimes = engine.fit_predict(bars["close"])
    return _summarize_regimes(symbol, len(bars), regimes)


if __name__ == "__main__":
    mcp.run(transport="stdio")
