from __future__ import annotations

import os
from decimal import Decimal

import pandas as pd
from dotenv import load_dotenv
from public_api_sdk import (
    ApiKeyAuthConfig,
    BarAggregation,
    BarPeriod,
    InstrumentType,
    PublicApiClient,
    PublicApiClientConfiguration,
)


def create_public_client() -> PublicApiClient:
    load_dotenv()
    api_secret_key = os.getenv("PUBLIC_API_SECRET_KEY")
    account_number = os.getenv("PUBLIC_ACCOUNT_NUMBER") or None

    if not api_secret_key:
        raise RuntimeError(
            "Missing PUBLIC_API_SECRET_KEY. Copy .env.example to .env and set it."
        )

    return PublicApiClient(
        ApiKeyAuthConfig(api_secret_key=api_secret_key),
        config=PublicApiClientConfiguration(default_account_number=account_number),
    )


def fetch_public_bars(
    symbol: str,
    period: BarPeriod = BarPeriod.YEAR,
    aggregation: BarAggregation | None = BarAggregation.ONE_DAY,
) -> pd.DataFrame:
    client = create_public_client()
    try:
        response = client.get_bars(
            symbol=symbol,
            period=period,
            instrument_type=InstrumentType.EQUITY,
            aggregation=aggregation,
        )
    finally:
        client.close()

    records = [
        {
            "timestamp": bar.timestamp,
            "open": _to_float(bar.open),
            "high": _to_float(bar.high),
            "low": _to_float(bar.low),
            "close": _to_float(bar.close),
            "volume": _to_float(bar.volume),
        }
        for bar in response.regular_market.bars
    ]

    if not records:
        raise RuntimeError(f"Public.com returned no regular-market bars for {symbol}.")

    frame = pd.DataFrame.from_records(records)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values("timestamp").set_index("timestamp")
    return frame


def _to_float(value: Decimal | int | float | str) -> float:
    return float(value)
