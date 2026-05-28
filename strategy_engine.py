from __future__ import annotations

from datetime import date, datetime
from typing import Any, Iterable, Optional

from trading_models import OptionContract, OptionLeg, RegimeSignal, TradeProposal


def generate_trade_proposals(
    signal: RegimeSignal,
    front_chain: Any,
    back_chain: Optional[Any] = None,
) -> list[TradeProposal]:
    calls, puts = normalize_chain(front_chain)
    back_calls, back_puts = normalize_chain(back_chain) if back_chain is not None else ([], [])

    primary_name, alternative_name = _strategy_names(signal)
    proposals: list[TradeProposal] = []
    for role, strategy in (("primary", primary_name), ("alternative", alternative_name)):
        proposal = _build_strategy(signal, strategy, role, calls, puts, back_calls, back_puts)
        if proposal is not None:
            proposals.append(proposal)
    return proposals


def choose_expirations(expirations: Iterable[str], today: Optional[date] = None) -> tuple[str, Optional[str]]:
    today = today or date.today()
    parsed = sorted((datetime.strptime(value, "%Y-%m-%d").date(), value) for value in expirations)
    if not parsed:
        raise ValueError("No option expirations were provided.")

    front = _nearest_dte(parsed, today, 21, 45) or parsed[0][1]
    back = _nearest_dte(parsed, today, 45, 75)
    if back == front:
        back = None
    return front, back


def normalize_chain(chain: Any) -> tuple[list[OptionContract], list[OptionContract]]:
    if chain is None:
        return [], []
    calls_raw = _field(chain, "calls") or []
    puts_raw = _field(chain, "puts") or []
    calls = [_contract_from_quote(raw, "CALL") for raw in calls_raw]
    puts = [_contract_from_quote(raw, "PUT") for raw in puts_raw]
    return [c for c in calls if c is not None], [p for p in puts if p is not None]


def _nearest_dte(parsed: list[tuple[date, str]], today: date, low: int, high: int) -> Optional[str]:
    candidates = [(abs((expiry - today).days - ((low + high) // 2)), value) for expiry, value in parsed if low <= (expiry - today).days <= high]
    if not candidates:
        return None
    return sorted(candidates)[0][1]


def _strategy_names(signal: RegimeSignal) -> tuple[str, str]:
    vol = signal.volatility_regime
    bias = signal.directional_bias
    if vol == "low" and bias == "neutral":
        return "short_iron_condor", "short_strangle"
    if vol == "low" and bias == "bullish":
        return "bull_put_credit_spread", "diagonal"
    if vol == "low" and bias == "bearish":
        return "bear_call_credit_spread", "diagonal"
    if vol == "medium" and bias == "bullish":
        return "bull_call_debit_spread", "diagonal"
    if vol == "medium" and bias == "bearish":
        return "bear_put_debit_spread", "diagonal"
    if vol == "high" and bias == "bullish":
        return "bull_call_debit_spread", "diagonal"
    if vol == "high" and bias == "bearish":
        return "bear_put_debit_spread", "diagonal"
    return "short_iron_condor", "calendar"


def _build_strategy(
    signal: RegimeSignal,
    strategy: str,
    role: str,
    calls: list[OptionContract],
    puts: list[OptionContract],
    back_calls: list[OptionContract],
    back_puts: list[OptionContract],
) -> Optional[TradeProposal]:
    builders = {
        "bull_put_credit_spread": _bull_put_credit_spread,
        "bear_call_credit_spread": _bear_call_credit_spread,
        "bull_call_debit_spread": _bull_call_debit_spread,
        "bear_put_debit_spread": _bear_put_debit_spread,
        "short_iron_condor": _short_iron_condor,
        "short_strangle": _short_strangle,
        "calendar": _calendar,
        "diagonal": _diagonal,
    }
    return builders[strategy](signal, role, calls, puts, back_calls, back_puts)


def _bull_put_credit_spread(signal: RegimeSignal, role: str, calls, puts, back_calls, back_puts):
    sell_put = _select_contract(puts, signal.latest_close, 0.25, below=True)
    buy_put = _protective_put(puts, sell_put)
    if not sell_put or not buy_put:
        return None
    credit = _positive((_bid(sell_put) or 0) - (_ask(buy_put) or 0))
    width = abs(sell_put.strike - buy_put.strike)
    return _proposal(signal, role, "bull_put_credit_spread", "Bullish credit spread using OTM put premium.", "credit", credit, [sell_put, buy_put], ["SELL", "BUY"], max_loss=max(0.0, (width - credit) * 100), max_profit=credit * 100)


def _bear_call_credit_spread(signal: RegimeSignal, role: str, calls, puts, back_calls, back_puts):
    sell_call = _select_contract(calls, signal.latest_close, 0.25, above=True)
    buy_call = _protective_call(calls, sell_call)
    if not sell_call or not buy_call:
        return None
    credit = _positive((_bid(sell_call) or 0) - (_ask(buy_call) or 0))
    width = abs(buy_call.strike - sell_call.strike)
    return _proposal(signal, role, "bear_call_credit_spread", "Bearish credit spread using OTM call premium.", "credit", credit, [sell_call, buy_call], ["SELL", "BUY"], max_loss=max(0.0, (width - credit) * 100), max_profit=credit * 100)


def _bull_call_debit_spread(signal: RegimeSignal, role: str, calls, puts, back_calls, back_puts):
    buy_call = _select_contract(calls, signal.latest_close, 0.55, above=False)
    sell_call = _select_contract([c for c in calls if buy_call and c.strike > buy_call.strike], signal.latest_close, 0.30, above=True)
    if not buy_call or not sell_call:
        return None
    debit = _positive((_ask(buy_call) or 0) - (_bid(sell_call) or 0))
    width = abs(sell_call.strike - buy_call.strike)
    return _proposal(signal, role, "bull_call_debit_spread", "Bullish defined-risk debit spread.", "debit", debit, [buy_call, sell_call], ["BUY", "SELL"], max_loss=debit * 100, max_profit=max(0.0, (width - debit) * 100))


def _bear_put_debit_spread(signal: RegimeSignal, role: str, calls, puts, back_calls, back_puts):
    buy_put = _select_contract(puts, signal.latest_close, 0.55, below=False)
    sell_put = _select_contract([p for p in puts if buy_put and p.strike < buy_put.strike], signal.latest_close, 0.30, below=True)
    if not buy_put or not sell_put:
        return None
    debit = _positive((_ask(buy_put) or 0) - (_bid(sell_put) or 0))
    width = abs(buy_put.strike - sell_put.strike)
    return _proposal(signal, role, "bear_put_debit_spread", "Bearish defined-risk debit spread.", "debit", debit, [buy_put, sell_put], ["BUY", "SELL"], max_loss=debit * 100, max_profit=max(0.0, (width - debit) * 100))


def _short_iron_condor(signal: RegimeSignal, role: str, calls, puts, back_calls, back_puts):
    sell_put = _select_contract(puts, signal.latest_close, 0.20, below=True)
    buy_put = _protective_put(puts, sell_put)
    sell_call = _select_contract(calls, signal.latest_close, 0.20, above=True)
    buy_call = _protective_call(calls, sell_call)
    if not all([sell_put, buy_put, sell_call, buy_call]):
        return None
    credit = _positive((_bid(sell_put) or 0) + (_bid(sell_call) or 0) - (_ask(buy_put) or 0) - (_ask(buy_call) or 0))
    width = max(abs(sell_put.strike - buy_put.strike), abs(buy_call.strike - sell_call.strike))
    return _proposal(signal, role, "short_iron_condor", "Neutral premium collection with defined wings.", "credit", credit, [sell_put, buy_put, sell_call, buy_call], ["SELL", "BUY", "SELL", "BUY"], max_loss=max(0.0, (width - credit) * 100), max_profit=credit * 100)


def _short_strangle(signal: RegimeSignal, role: str, calls, puts, back_calls, back_puts):
    sell_put = _select_contract(puts, signal.latest_close, 0.20, below=True)
    sell_call = _select_contract(calls, signal.latest_close, 0.20, above=True)
    if not sell_put or not sell_call:
        return None
    credit = _positive((_bid(sell_put) or 0) + (_bid(sell_call) or 0))
    stress_loss = max(0.0, (signal.latest_close * 0.20 - credit) * 100)
    proposal = _proposal(signal, role, "short_strangle", "Undefined-risk neutral premium sale for dry-run analysis only.", "credit", credit, [sell_put, sell_call], ["SELL", "SELL"], max_loss=None, max_profit=credit * 100, undefined_risk=True, stress_loss=stress_loss)
    proposal.warnings.append("Undefined risk: dry-run only, quantity capped by risk review.")
    return proposal


def _calendar(signal: RegimeSignal, role: str, calls, puts, back_calls, back_puts):
    front = _select_atm(calls, signal.latest_close) or _select_atm(puts, signal.latest_close)
    back_pool = back_calls if front and front.option_type == "CALL" else back_puts
    back = _select_contract([c for c in back_pool if front and c.strike == front.strike], signal.latest_close, 0.50) or _select_atm(back_pool, signal.latest_close)
    if not front or not back:
        return None
    debit = _positive((_ask(back) or 0) - (_bid(front) or 0))
    return _proposal(signal, role, "calendar", "Neutral time-spread using front-month sale and back-month purchase.", "debit", debit, [front, back], ["SELL", "BUY"], max_loss=debit * 100, max_profit=None)


def _diagonal(signal: RegimeSignal, role: str, calls, puts, back_calls, back_puts):
    use_calls = signal.directional_bias != "bearish"
    front_pool = calls if use_calls else puts
    back_pool = back_calls if use_calls else back_puts
    front = _select_contract(front_pool, signal.latest_close, 0.30, above=use_calls, below=not use_calls)
    back = _select_contract(back_pool, signal.latest_close, 0.55, above=False, below=False)
    if not front or not back:
        return None
    debit = _positive((_ask(back) or 0) - (_bid(front) or 0))
    return _proposal(signal, role, "diagonal", "Directional income spread across expirations.", "debit", debit, [front, back], ["SELL", "BUY"], max_loss=debit * 100, max_profit=None)


def _proposal(signal: RegimeSignal, role: str, strategy: str, thesis: str, debit_credit: str, limit_price: float, contracts: list[OptionContract], sides: list[str], max_loss: Optional[float], max_profit: Optional[float], undefined_risk: bool = False, stress_loss: Optional[float] = None) -> TradeProposal:
    legs = [
        OptionLeg(
            symbol=contract.symbol,
            side=side,
            option_type=contract.option_type,
            expiration_date=contract.expiration_date,
            strike=contract.strike,
            price=_bid(contract) if side == "SELL" else _ask(contract),
            delta=contract.delta,
        )
        for contract, side in zip(contracts, sides)
    ]
    expirations = sorted({contract.expiration_date for contract in contracts})
    return TradeProposal(
        symbol=signal.symbol,
        role=role,
        strategy=strategy,
        thesis=thesis,
        volatility_regime=signal.volatility_regime,
        directional_bias=signal.directional_bias,
        confidence=signal.confidence,
        limit_price=round(limit_price, 2),
        net_debit_credit=debit_credit,
        expiration_dates=expirations,
        legs=legs,
        max_loss=round(max_loss, 2) if max_loss is not None else None,
        max_profit=round(max_profit, 2) if max_profit is not None else None,
        undefined_risk=undefined_risk,
        stress_loss=round(stress_loss, 2) if stress_loss is not None else None,
        entry_underlying_price=signal.latest_close,
    )


def _contract_from_quote(raw: Any, option_type: str) -> Optional[OptionContract]:
    instrument = _field(raw, "instrument")
    details = _field(raw, "option_details") or {}
    greeks = _field(details, "greeks") or {}
    symbol = _field(instrument, "symbol") or _field(raw, "symbol")
    strike = _field(details, "strike_price") or _field(raw, "strike")
    expiration = _field(details, "option_expire_date") or _field(raw, "expiration_date")
    if symbol is None or strike is None or expiration is None:
        return None
    bid = _to_float(_field(raw, "bid"))
    ask = _to_float(_field(raw, "ask"))
    mid = _to_float(_field(details, "mid_price")) or ((bid + ask) / 2 if bid is not None and ask is not None else None)
    return OptionContract(
        symbol=str(symbol),
        option_type=option_type,
        expiration_date=str(expiration),
        strike=float(strike),
        bid=bid,
        ask=ask,
        mid=mid,
        delta=_to_float(_field(greeks, "delta")),
        implied_volatility=_to_float(_field(greeks, "implied_volatility")),
        volume=_to_int(_field(raw, "volume")),
        open_interest=_to_int(_field(raw, "open_interest")),
    )


def _select_contract(contracts: list[OptionContract], spot: float, target_abs_delta: float, above: bool = False, below: bool = False) -> Optional[OptionContract]:
    candidates = [c for c in contracts if _bid(c) is not None and _ask(c) is not None]
    if above:
        candidates = [c for c in candidates if c.strike >= spot]
    if below:
        candidates = [c for c in candidates if c.strike <= spot]
    if not candidates:
        return None

    def score(contract: OptionContract) -> tuple[float, float]:
        delta = abs(contract.delta) if contract.delta is not None else _delta_proxy(contract, spot)
        return (abs(delta - target_abs_delta), abs(contract.strike - spot))

    return sorted(candidates, key=score)[0]


def _select_atm(contracts: list[OptionContract], spot: float) -> Optional[OptionContract]:
    valid = [c for c in contracts if _bid(c) is not None and _ask(c) is not None]
    if not valid:
        return None
    return sorted(valid, key=lambda contract: abs(contract.strike - spot))[0]


def _protective_put(puts: list[OptionContract], sell_put: Optional[OptionContract]) -> Optional[OptionContract]:
    if sell_put is None:
        return None
    lower = [p for p in puts if p.expiration_date == sell_put.expiration_date and p.strike < sell_put.strike and _ask(p) is not None]
    return sorted(lower, key=lambda p: sell_put.strike - p.strike)[0] if lower else None


def _protective_call(calls: list[OptionContract], sell_call: Optional[OptionContract]) -> Optional[OptionContract]:
    if sell_call is None:
        return None
    higher = [c for c in calls if c.expiration_date == sell_call.expiration_date and c.strike > sell_call.strike and _ask(c) is not None]
    return sorted(higher, key=lambda c: c.strike - sell_call.strike)[0] if higher else None


def _delta_proxy(contract: OptionContract, spot: float) -> float:
    distance = abs(contract.strike - spot) / max(spot, 1)
    return max(0.05, min(0.65, 0.50 - distance * 2))


def _field(raw: Any, name: str) -> Any:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw.get(name)
    return getattr(raw, name, None)


def _to_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _bid(contract: OptionContract) -> Optional[float]:
    return contract.bid if contract.bid is not None else contract.mid


def _ask(contract: OptionContract) -> Optional[float]:
    return contract.ask if contract.ask is not None else contract.mid


def _positive(value: float) -> float:
    return max(0.01, round(float(value), 2))
