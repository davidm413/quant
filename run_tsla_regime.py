from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from public_api_sdk import BarAggregation, BarPeriod

from public_data_feed import fetch_public_bars
from regime_engine import RegimeConfig, WassersteinRegimeEngine


SYMBOL = "TSLA"
OUTPUT_DIR = Path("outputs")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    bars = fetch_public_bars(
        SYMBOL,
        period=BarPeriod.MONTH,
        aggregation=BarAggregation.ONE_HOUR,
    )

    engine = WassersteinRegimeEngine(
        RegimeConfig(
            n_clusters=2,
            window_length=35,
            step_size=28,
            n_init=20,
            random_state=42,
        )
    )
    regimes = engine.fit_predict(bars["close"])

    output_csv = OUTPUT_DIR / "tsla_regimes.csv"
    output_plot = OUTPUT_DIR / "tsla_regimes.png"
    regimes.to_csv(output_csv)
    plot_regimes(regimes, output_plot)

    latest = regimes.iloc[-1]
    high_vol_count = int((regimes["regime"] == 1).sum())
    print(f"Fetched {len(bars)} Public.com bars for {SYMBOL}.")
    print(f"Generated {len(regimes)} regime windows.")
    print(f"Latest regime: {latest['regime_name']} at close {latest['close']:.2f}.")
    print(f"High-volatility windows: {high_vol_count}/{len(regimes)}.")
    print(f"Wrote {output_csv} and {output_plot}.")


def plot_regimes(regimes, output_path: Path) -> None:
    colors = regimes["regime"].map({0: "#1f77b4", 1: "#d62728"})

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(regimes.index, regimes["close"], color="#222222", linewidth=1.2)
    ax.scatter(
        regimes.index,
        regimes["close"],
        c=colors,
        s=28,
        label="Regime windows",
    )
    ax.set_title("TSLA Market Regimes from Public.com Data")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close")
    ax.grid(True, alpha=0.25)

    low = plt.Line2D([], [], marker="o", linestyle="", color="#1f77b4", label="Low volatility")
    high = plt.Line2D([], [], marker="o", linestyle="", color="#d62728", label="High volatility")
    ax.legend(handles=[low, high])
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
