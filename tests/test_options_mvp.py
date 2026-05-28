from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from options_team import create_dry_run_ticket, learn_from_journal, monitor_journal
from public_options_toolkit import PublicOptionsToolkit
from regime_signal import analyze_regime_signal
from risk_engine import RiskConfig, review_trade
from strategy_engine import generate_trade_proposals
from trade_journal import TradeJournal
from trading_models import RegimeSignal


def test_regime_signal_adds_directional_bias() -> None:
    index = pd.date_range("2025-01-01", periods=80, freq="D", tz="UTC")
    close = pd.Series([100 + i * 0.5 for i in range(80)], index=index)
    bars = pd.DataFrame(
        {
            "open": close - 0.2,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1000,
        }
    )
    signal = analyze_regime_signal("TSLA", bars)
    assert signal.symbol == "TSLA"
    assert signal.directional_bias in {"bullish", "neutral"}
    assert signal.volatility_regime in {"low", "medium", "high"}
    assert signal.drivers


def test_strategy_mapping_generates_full_menu_alternative() -> None:
    signal = RegimeSignal(
        symbol="TSLA",
        volatility_regime="low",
        directional_bias="neutral",
        confidence=0.72,
        latest_close=200,
        realized_volatility=0.2,
        trend_strength=10,
        range_chop_score=0.8,
        recent_return=0.01,
    )
    proposals = generate_trade_proposals(signal, _chain())
    assert [proposal.strategy for proposal in proposals] == ["short_iron_condor", "short_strangle"]
    assert proposals[1].undefined_risk is True


def test_risk_review_allows_undefined_risk_dry_run_with_warning() -> None:
    signal = RegimeSignal(
        symbol="TSLA",
        volatility_regime="low",
        directional_bias="neutral",
        confidence=0.72,
        latest_close=200,
        realized_volatility=0.2,
        trend_strength=10,
        range_chop_score=0.8,
        recent_return=0.01,
    )
    strangle = generate_trade_proposals(signal, _chain())[1]
    review = review_trade(strangle, RiskConfig(max_loss=500, max_contracts=2), dry_run=True)
    assert review.approved is True
    assert review.adjusted_quantity == 1
    assert review.undefined_risk is True


def test_public_toolkit_builds_preflight_and_never_places_order() -> None:
    signal = RegimeSignal(
        symbol="TSLA",
        volatility_regime="high",
        directional_bias="bullish",
        confidence=0.8,
        latest_close=200,
        realized_volatility=0.5,
        trend_strength=35,
        range_chop_score=0.3,
        recent_return=0.04,
    )
    proposal = generate_trade_proposals(signal, _chain())[0]
    fake_client = FakePublicClient()
    toolkit = PublicOptionsToolkit(client_factory=lambda: fake_client)
    ticket = create_dry_run_ticket(proposal, review_trade(proposal), toolkit=toolkit, preflight=True)
    assert ticket.preflight is not None
    assert fake_client.preflight_called is True
    assert fake_client.place_called is False


def test_journal_monitor_and_learning(tmp_path) -> None:
    signal = RegimeSignal(
        symbol="TSLA",
        volatility_regime="high",
        directional_bias="bullish",
        confidence=0.8,
        latest_close=200,
        realized_volatility=0.5,
        trend_strength=35,
        range_chop_score=0.3,
        recent_return=0.04,
    )
    proposal = generate_trade_proposals(signal, _chain())[0]
    ticket = create_dry_run_ticket(proposal, review_trade(proposal))
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    journal.save_ticket(ticket)

    report = monitor_journal("TSLA", journal=journal, latest_underlying_price=212)
    note = learn_from_journal(journal=journal, symbol="TSLA")

    assert report.open_tickets == 1
    assert report.alerts
    assert note.metrics["ticket_count"] == 1


def _chain() -> dict:
    expiration = "2026-06-19"
    calls = [
        _quote("TSLA260619C00180000", "CALL", expiration, 180, 22, 23, 0.65),
        _quote("TSLA260619C00200000", "CALL", expiration, 200, 11, 12, 0.50),
        _quote("TSLA260619C00210000", "CALL", expiration, 210, 7, 8, 0.35),
        _quote("TSLA260619C00220000", "CALL", expiration, 220, 4, 5, 0.22),
        _quote("TSLA260619C00230000", "CALL", expiration, 230, 2, 3, 0.15),
    ]
    puts = [
        _quote("TSLA260619P00220000", "PUT", expiration, 220, 24, 25, -0.70),
        _quote("TSLA260619P00200000", "PUT", expiration, 200, 10, 11, -0.50),
        _quote("TSLA260619P00190000", "PUT", expiration, 190, 6, 7, -0.32),
        _quote("TSLA260619P00180000", "PUT", expiration, 180, 3, 4, -0.22),
        _quote("TSLA260619P00170000", "PUT", expiration, 170, 1, 2, -0.14),
    ]
    return {"calls": calls, "puts": puts}


def _quote(symbol: str, option_type: str, expiration: str, strike: float, bid: float, ask: float, delta: float) -> dict:
    return {
        "instrument": {"symbol": symbol},
        "bid": bid,
        "ask": ask,
        "volume": 100,
        "open_interest": 500,
        "option_details": {
            "strike_price": strike,
            "option_expire_date": expiration,
            "mid_price": (bid + ask) / 2,
            "greeks": {"delta": delta, "implied_volatility": 0.45},
        },
    }


class FakePublicClient:
    def __init__(self) -> None:
        self.preflight_called = False
        self.place_called = False

    def perform_multi_leg_preflight_calculation(self, request, account_id=None):
        self.preflight_called = True
        return SimpleNamespace(order_value=100, buying_power_requirement=250, legs=[])

    def place_multileg_order(self, *args, **kwargs):
        self.place_called = True
        raise AssertionError("MVP must not place live orders")

    def close(self) -> None:
        pass
