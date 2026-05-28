from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


VolatilityRegime = Literal["low", "medium", "high"]
DirectionalBias = Literal["bullish", "bearish", "neutral"]
TradeRole = Literal["primary", "alternative"]
OptionType = Literal["CALL", "PUT"]
OrderSide = Literal["BUY", "SELL"]
RiskDecision = Literal["APPROVE", "REJECT", "ADJUST"]


class RegimeSignal(BaseModel):
    symbol: str
    timestamp: str = Field(default_factory=utc_now_iso)
    volatility_regime: VolatilityRegime
    directional_bias: DirectionalBias
    confidence: float = Field(ge=0.0, le=1.0)
    latest_close: float
    realized_volatility: float
    trend_strength: float
    range_chop_score: float
    recent_return: float
    drivers: list[str] = Field(default_factory=list)


class OptionContract(BaseModel):
    symbol: str
    option_type: OptionType
    expiration_date: str
    strike: float
    bid: Optional[float] = None
    ask: Optional[float] = None
    mid: Optional[float] = None
    delta: Optional[float] = None
    implied_volatility: Optional[float] = None
    volume: Optional[int] = None
    open_interest: Optional[int] = None


class OptionLeg(BaseModel):
    symbol: str
    side: OrderSide
    option_type: Optional[OptionType] = None
    expiration_date: Optional[str] = None
    strike: Optional[float] = None
    ratio_quantity: int = 1
    open_close_indicator: Literal["OPEN", "CLOSE"] = "OPEN"
    price: Optional[float] = None
    delta: Optional[float] = None


class TradeProposal(BaseModel):
    proposal_id: str = Field(default_factory=lambda: str(uuid4()))
    symbol: str
    role: TradeRole
    strategy: str
    thesis: str
    volatility_regime: VolatilityRegime
    directional_bias: DirectionalBias
    confidence: float = Field(ge=0.0, le=1.0)
    quantity: int = 1
    order_type: Literal["LIMIT"] = "LIMIT"
    limit_price: float
    net_debit_credit: Literal["debit", "credit"]
    expiration_dates: list[str]
    legs: list[OptionLeg]
    max_loss: Optional[float] = None
    max_profit: Optional[float] = None
    undefined_risk: bool = False
    stress_loss: Optional[float] = None
    entry_underlying_price: Optional[float] = None
    warnings: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class RiskReview(BaseModel):
    proposal_id: str
    approved: bool
    decision: RiskDecision
    reasons: list[str] = Field(default_factory=list)
    adjusted_quantity: Optional[int] = None
    max_loss: Optional[float] = None
    max_loss_limit: float
    undefined_risk: bool = False
    dry_run_only: bool = True


class DryRunTicket(BaseModel):
    ticket_id: str = Field(default_factory=lambda: str(uuid4()))
    symbol: str
    proposal: TradeProposal
    review: RiskReview
    preflight: Optional[dict[str, Any]] = None
    preflight_error: Optional[str] = None
    status: Literal["OPEN", "REJECTED", "PREFLIGHT_FAILED"] = "OPEN"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class MonitoringItem(BaseModel):
    ticket_id: str
    strategy: str
    entry_underlying_price: Optional[float] = None
    latest_underlying_price: Optional[float] = None
    underlying_move_pct: Optional[float] = None
    status: str
    alerts: list[str] = Field(default_factory=list)


class MonitoringReport(BaseModel):
    symbol: str
    generated_at: str = Field(default_factory=utc_now_iso)
    open_tickets: int
    latest_underlying_price: Optional[float] = None
    items: list[MonitoringItem] = Field(default_factory=list)
    alerts: list[str] = Field(default_factory=list)


class LearningNote(BaseModel):
    note_id: str = Field(default_factory=lambda: str(uuid4()))
    symbol: Optional[str] = None
    generated_at: str = Field(default_factory=utc_now_iso)
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
