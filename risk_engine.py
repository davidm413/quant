from __future__ import annotations

import os
from dataclasses import dataclass

from trading_models import RiskReview, TradeProposal


@dataclass(frozen=True)
class RiskConfig:
    max_loss: float = 500.0
    max_contracts: int = 2
    minimum_confidence: float = 0.55
    allow_undefined_risk_dry_run: bool = True

    @classmethod
    def from_env(cls) -> "RiskConfig":
        return cls(
            max_loss=float(os.getenv("OPTIONS_MAX_LOSS", "500")),
            max_contracts=int(os.getenv("OPTIONS_MAX_CONTRACTS", "2")),
        )


def review_trade(proposal: TradeProposal, config: RiskConfig | None = None, dry_run: bool = True) -> RiskReview:
    config = config or RiskConfig.from_env()
    reasons: list[str] = []
    approved = True
    adjusted_quantity = min(proposal.quantity, config.max_contracts)

    if not dry_run:
        approved = False
        reasons.append("Live order placement is outside the MVP scope.")

    if proposal.confidence < config.minimum_confidence:
        approved = False
        reasons.append(f"Signal confidence {proposal.confidence:.2f} is below {config.minimum_confidence:.2f}.")

    if proposal.quantity > config.max_contracts:
        reasons.append(f"Quantity adjusted from {proposal.quantity} to {adjusted_quantity}.")

    effective_quantity = 1 if proposal.undefined_risk else adjusted_quantity
    total_max_loss = proposal.max_loss * effective_quantity if proposal.max_loss is not None else None

    if proposal.undefined_risk:
        reasons.append("Undefined risk strategy approved for dry-run analysis only.")
        adjusted_quantity = 1
        if not config.allow_undefined_risk_dry_run or not dry_run:
            approved = False
            reasons.append("Undefined-risk strategies are not permitted outside dry-run mode.")
    elif total_max_loss is not None and total_max_loss > config.max_loss:
        approved = False
        reasons.append(f"Estimated max loss ${total_max_loss:.2f} exceeds limit ${config.max_loss:.2f}.")

    if approved and not reasons:
        reasons.append("Proposal satisfies MVP dry-run risk limits.")

    return RiskReview(
        proposal_id=proposal.proposal_id,
        approved=approved,
        decision="APPROVE" if approved else "REJECT",
        reasons=reasons,
        adjusted_quantity=adjusted_quantity,
        max_loss=total_max_loss,
        max_loss_limit=config.max_loss,
        undefined_risk=proposal.undefined_risk,
        dry_run_only=True,
    )
