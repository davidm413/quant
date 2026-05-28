from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
from typing import Any, Callable, Iterable, Iterator, Optional

import pandas as pd
from public_api_sdk import BarAggregation, BarPeriod, InstrumentType
from public_api_sdk.models.option import (
    OptionChainRequest,
    OptionExpirationsRequest,
    OrderLegRequest,
    PreflightMultiLegRequest,
)
from public_api_sdk.models.order import (
    LegInstrument,
    LegInstrumentType,
    OpenCloseIndicator,
    OrderExpirationRequest,
    OrderInstrument,
    OrderSide,
    OrderType,
    TimeInForce,
)

from public_data_feed import create_public_client
from trading_models import TradeProposal

try:
    from agno.tools import Toolkit
except ImportError:
    class Toolkit:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass


class PublicOptionsToolkit(Toolkit):
    """Agno-compatible Public.com toolkit for dry-run market data and preflight."""

    def __init__(
        self,
        client_factory: Callable[[], Any] = create_public_client,
        account_id: Optional[str] = None,
    ) -> None:
        self.client_factory = client_factory
        self.account_id = account_id
        tools = [
            self.get_bars,
            self.get_quotes,
            self.get_option_expirations,
            self.get_option_chain,
            self.get_option_greeks,
            self.get_accounts,
            self.preflight_trade,
        ]
        super().__init__(name="public_options", tools=tools, auto_register=True)

    def get_bars(
        self,
        symbol: str,
        period: str = "YEAR",
        aggregation: str = "ONE_DAY",
    ) -> list[dict[str, Any]]:
        frame = self.get_bars_dataframe(symbol, period=period, aggregation=aggregation)
        records = frame.reset_index().to_dict(orient="records")
        for record in records:
            record["timestamp"] = str(record["timestamp"])
        return records

    def get_bars_dataframe(
        self,
        symbol: str,
        period: str = "YEAR",
        aggregation: str = "ONE_DAY",
    ) -> pd.DataFrame:
        with self._client() as client:
            response = client.get_bars(
                symbol=symbol.upper(),
                period=getattr(BarPeriod, period),
                instrument_type=InstrumentType.EQUITY,
                aggregation=getattr(BarAggregation, aggregation) if aggregation else None,
            )
        return _bars_response_to_frame(response, symbol)

    def get_quotes(self, symbols: Iterable[str], instrument_type: str = "EQUITY") -> list[dict[str, Any]]:
        instruments = [
            OrderInstrument(symbol=symbol.upper(), type=getattr(InstrumentType, instrument_type))
            for symbol in symbols
        ]
        with self._client() as client:
            quotes = client.get_quotes(instruments, account_id=self.account_id)
        return [_to_plain(quote) for quote in quotes]

    def get_option_expirations(self, symbol: str) -> list[str]:
        request = OptionExpirationsRequest(
            instrument=OrderInstrument(symbol=symbol.upper(), type=InstrumentType.EQUITY)
        )
        with self._client() as client:
            response = client.get_option_expirations(request, account_id=self.account_id)
        return list(response.expirations)

    def get_option_chain(self, symbol: str, expiration_date: str) -> dict[str, Any]:
        request = OptionChainRequest(
            instrument=OrderInstrument(symbol=symbol.upper(), type=InstrumentType.EQUITY),
            expiration_date=expiration_date,
        )
        with self._client() as client:
            response = client.get_option_chain(request, account_id=self.account_id)
        chain = _to_plain(response)
        _annotate_chain_expiration(chain, expiration_date)
        return chain

    def get_option_greeks(self, osi_symbols: Iterable[str]) -> dict[str, Any]:
        with self._client() as client:
            response = client.get_option_greeks(list(osi_symbols), account_id=self.account_id)
        return _to_plain(response)

    def get_accounts(self) -> list[dict[str, Any]]:
        with self._client() as client:
            response = client.get_accounts()
        return [_to_plain(account) for account in response]

    def preflight_trade(self, proposal: TradeProposal | dict[str, Any], validate_order: bool = True) -> dict[str, Any]:
        proposal_model = proposal if isinstance(proposal, TradeProposal) else TradeProposal.model_validate(proposal)
        request = self.build_preflight_request(proposal_model, validate_order=validate_order)
        with self._client() as client:
            response = client.perform_multi_leg_preflight_calculation(request, account_id=self.account_id)
        return _to_plain(response)

    def build_preflight_request(
        self,
        proposal: TradeProposal,
        validate_order: bool = True,
    ) -> PreflightMultiLegRequest:
        legs = [
            OrderLegRequest(
                instrument=LegInstrument(symbol=leg.symbol, type=LegInstrumentType.OPTION),
                side=getattr(OrderSide, leg.side),
                open_close_indicator=getattr(OpenCloseIndicator, leg.open_close_indicator),
                ratio_quantity=leg.ratio_quantity,
            )
            for leg in proposal.legs
        ]
        return PreflightMultiLegRequest(
            order_type=OrderType.LIMIT,
            expiration=OrderExpirationRequest(time_in_force=TimeInForce.DAY),
            quantity=proposal.quantity,
            limit_price=Decimal(str(proposal.limit_price)),
            legs=legs,
            validate_order=validate_order,
        )

    @contextmanager
    def _client(self) -> Iterator[Any]:
        client = self.client_factory()
        try:
            yield client
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()


class EmptyMarketDataError(ValueError):
    pass


def _bars_response_to_frame(response: Any, symbol: str) -> pd.DataFrame:
    bars = getattr(getattr(response, "regular_market", None), "bars", None) or []
    records = [
        {
            "timestamp": bar.timestamp,
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
            "volume": float(bar.volume),
        }
        for bar in bars
    ]
    if not records:
        raise EmptyMarketDataError(f"Public.com returned no regular-market bars for {symbol.upper()}.")
    frame = pd.DataFrame.from_records(records)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.sort_values("timestamp").set_index("timestamp")


def _annotate_chain_expiration(chain: dict[str, Any], expiration_date: str) -> None:
    for side in ("calls", "puts"):
        for quote in chain.get(side, []) or []:
            details = quote.setdefault("option_details", {})
            details.setdefault("option_expire_date", expiration_date)


def _to_plain(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    if isinstance(value, tuple):
        return [_to_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    if hasattr(value, "model_dump"):
        return _to_plain(value.model_dump())
    if hasattr(value, "__dict__"):
        return {
            key: _to_plain(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return str(value)
