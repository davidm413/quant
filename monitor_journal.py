from __future__ import annotations

import argparse
from typing import Optional

from options_team import monitor_journal
from public_options_toolkit import PublicOptionsToolkit


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor dry-run journal tickets.")
    parser.add_argument("--symbol", default="TSLA")
    parser.add_argument("--with-live-price", action="store_true", help="Fetch latest Public bar for movement checks.")
    args = parser.parse_args()

    latest_price: Optional[float] = None
    if args.with_live_price:
        bars = PublicOptionsToolkit().get_bars_dataframe(args.symbol, period="DAY", aggregation="ONE_DAY")
        latest_price = float(bars["close"].iloc[-1])

    report = monitor_journal(args.symbol, latest_underlying_price=latest_price)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
