from __future__ import annotations

import os
from typing import Any, Optional

from dotenv import load_dotenv

from public_options_toolkit import EmptyMarketDataError, PublicOptionsToolkit
from regime_signal import analyze_regime_signal
from risk_engine import RiskConfig, review_trade
from strategy_engine import choose_expirations, generate_trade_proposals
from trade_journal import TradeJournal, create_agno_sqlite_db
from trading_models import DryRunTicket, LearningNote, MonitoringItem, MonitoringReport, TradeProposal


def create_model_from_env() -> Optional[Any]:
    load_dotenv()
    provider = os.getenv("AGNO_MODEL_PROVIDER", "").strip().lower()
    model_id = os.getenv("AGNO_MODEL_ID", "").strip()
    if not provider:
        return None
    if provider == "openai":
        from agno.models.openai import OpenAIChat

        return OpenAIChat(id=model_id or "gpt-5.4-mini")
    if provider == "anthropic":
        from agno.models.anthropic import Claude

        return Claude(id=model_id or "claude-sonnet-4-5")
    raise ValueError(f"Unsupported AGNO_MODEL_PROVIDER: {provider}")


def build_options_team(toolkit: PublicOptionsToolkit, db_path: str = "data/options_team.sqlite3") -> Optional[Any]:
    model = create_model_from_env()
    if model is None:
        return None
    try:
        from agno.agent import Agent
        from agno.team import Team
    except ImportError:
        return None

    db = create_agno_sqlite_db(db_path)
    members = [
        Agent(name="Regime Detection Agent", model=model, db=db, tools=[toolkit], instructions="Analyze volatility regime, directional bias, confidence, and drivers."),
        Agent(name="Options Strategy Agent", model=model, db=db, instructions="Map regime signals to options strategies and explain tradeoffs."),
        Agent(name="Risk Portfolio Agent", model=model, db=db, instructions="Approve, reject, or adjust proposals using configured dry-run risk caps."),
        Agent(name="Execution Agent", model=model, db=db, tools=[toolkit], instructions="Create dry-run tickets and call Public preflight only. Never place live orders."),
        Agent(name="Monitoring Agent", model=model, db=db, instructions="Monitor journaled dry-run tickets and propose adjustments."),
        Agent(name="Learning Reflection Agent", model=model, db=db, instructions="Summarize journal outcomes and update lessons."),
    ]
    return Team(name="Public.com Options Safety MVP", model=model, members=members, db=db)


def run_options_scan(
    symbol: str = "TSLA",
    preflight: bool = False,
    dry_run: bool = True,
    toolkit: Optional[PublicOptionsToolkit] = None,
    journal: Optional[TradeJournal] = None,
    risk_config: Optional[RiskConfig] = None,
) -> dict[str, Any]:
    if not dry_run:
        raise ValueError("The MVP supports dry-run mode only.")

    toolkit = toolkit or PublicOptionsToolkit()
    journal = journal or TradeJournal()
    risk_config = risk_config or RiskConfig.from_env()

    try:
        bars = toolkit.get_bars_dataframe(symbol, period="YEAR", aggregation="ONE_DAY")
    except EmptyMarketDataError as exc:
        return {
            "error": str(exc),
            "signal": None,
            "front_expiration": None,
            "back_expiration": None,
            "proposals": [],
            "tickets": [],
            "team_available": build_options_team(toolkit) is not None,
        }

    signal = analyze_regime_signal(symbol, bars)
    expirations = toolkit.get_option_expirations(symbol)
    front_expiration, back_expiration = choose_expirations(expirations)
    front_chain = toolkit.get_option_chain(symbol, front_expiration)
    back_chain = toolkit.get_option_chain(symbol, back_expiration) if back_expiration else None
    proposals = generate_trade_proposals(signal, front_chain, back_chain)

    tickets: list[DryRunTicket] = []
    for proposal in proposals:
        review = review_trade(proposal, risk_config, dry_run=True)
        ticket = create_dry_run_ticket(proposal, review, toolkit=toolkit, preflight=preflight and review.approved)
        journal.save_ticket(ticket)
        tickets.append(ticket)

    return {
        "signal": signal,
        "front_expiration": front_expiration,
        "back_expiration": back_expiration,
        "proposals": proposals,
        "tickets": tickets,
        "team_available": build_options_team(toolkit) is not None,
    }


def create_dry_run_ticket(
    proposal: TradeProposal,
    review,
    toolkit: Optional[PublicOptionsToolkit] = None,
    preflight: bool = False,
) -> DryRunTicket:
    status = "OPEN" if review.approved else "REJECTED"
    ticket = DryRunTicket(symbol=proposal.symbol, proposal=proposal, review=review, status=status)
    if preflight and review.approved:
        if toolkit is None:
            raise ValueError("A toolkit is required for preflight.")
        try:
            ticket.preflight = toolkit.preflight_trade(proposal)
        except Exception as exc:
            ticket.status = "PREFLIGHT_FAILED"
            ticket.preflight_error = str(exc)
    return ticket


def monitor_journal(
    symbol: str,
    journal: Optional[TradeJournal] = None,
    latest_underlying_price: Optional[float] = None,
) -> MonitoringReport:
    journal = journal or TradeJournal()
    tickets = journal.list_tickets(symbol=symbol.upper(), status="OPEN")
    items: list[MonitoringItem] = []
    alerts: list[str] = []
    for ticket in tickets:
        entry_price = ticket.proposal.entry_underlying_price
        move_pct = None
        item_alerts: list[str] = []
        if entry_price and latest_underlying_price:
            move_pct = latest_underlying_price / entry_price - 1
            if abs(move_pct) > 0.05:
                item_alerts.append(f"Underlying moved {move_pct:.2%} from entry.")
        if ticket.proposal.undefined_risk:
            item_alerts.append("Undefined-risk dry-run ticket needs manual review.")
        alerts.extend(item_alerts)
        items.append(
            MonitoringItem(
                ticket_id=ticket.ticket_id,
                strategy=ticket.proposal.strategy,
                entry_underlying_price=entry_price,
                latest_underlying_price=latest_underlying_price,
                underlying_move_pct=move_pct,
                status=ticket.status,
                alerts=item_alerts,
            )
        )
    return MonitoringReport(
        symbol=symbol.upper(),
        open_tickets=len(tickets),
        latest_underlying_price=latest_underlying_price,
        items=items,
        alerts=alerts,
    )


def learn_from_journal(journal: Optional[TradeJournal] = None, symbol: Optional[str] = None) -> LearningNote:
    journal = journal or TradeJournal()
    tickets = journal.list_tickets(symbol=symbol.upper() if symbol else None)
    by_strategy: dict[str, int] = {}
    approved = 0
    rejected = 0
    undefined = 0
    for ticket in tickets:
        strategy = ticket.proposal.strategy
        by_strategy[strategy] = by_strategy.get(strategy, 0) + 1
        approved += int(ticket.review.approved)
        rejected += int(not ticket.review.approved)
        undefined += int(ticket.proposal.undefined_risk)
    summary = (
        f"Reviewed {len(tickets)} dry-run tickets: {approved} approved, "
        f"{rejected} rejected, {undefined} undefined-risk ideas."
    )
    note = LearningNote(
        symbol=symbol.upper() if symbol else None,
        summary=summary,
        metrics={
            "ticket_count": len(tickets),
            "approved": approved,
            "rejected": rejected,
            "undefined_risk": undefined,
            "by_strategy": by_strategy,
        },
    )
    journal.save_learning_note(note)
    return note
