from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv

from options_team import run_options_scan


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run the dry-run Agno/Public.com options team.")
    parser.add_argument("--symbol", default=(os.getenv("WATCHLIST") or "TSLA").split(",")[0].strip())
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--preflight", action="store_true", help="Call Public multi-leg preflight; never submits orders.")
    args = parser.parse_args()

    result = run_options_scan(symbol=args.symbol, dry_run=args.dry_run, preflight=args.preflight)
    if result.get("error"):
        print(result["error"])
        print("No dry-run tickets were created.")
        return

    signal = result["signal"]
    print(f"{signal.symbol} regime: {signal.volatility_regime} vol / {signal.directional_bias} bias")
    print(f"Confidence: {signal.confidence:.2f}; latest close: {signal.latest_close:.2f}")
    print(f"Expirations: front={result['front_expiration']} back={result['back_expiration']}")
    print(f"Agno team available: {result['team_available']}")
    for ticket in result["tickets"]:
        proposal = ticket.proposal
        print(
            f"{proposal.role}: {proposal.strategy} {proposal.net_debit_credit} "
            f"limit={proposal.limit_price:.2f} status={ticket.status} approved={ticket.review.approved}"
        )
        for reason in ticket.review.reasons:
            print(f"  - {reason}")
        if ticket.preflight_error:
            print(f"  - preflight error: {ticket.preflight_error}")


if __name__ == "__main__":
    main()
