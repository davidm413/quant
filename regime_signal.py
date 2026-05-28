from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from regime_engine import RegimeConfig, WassersteinRegimeEngine
from trading_models import DirectionalBias, RegimeSignal, VolatilityRegime


def analyze_regime_signal(
    symbol: str,
    bars: pd.DataFrame,
    config: Optional[RegimeConfig] = None,
) -> RegimeSignal:
    frame = bars.dropna(subset=["close"]).copy()
    if len(frame) < 30:
        raise ValueError("At least 30 bars are required for regime and bias analysis.")

    closes = frame["close"].astype(float)
    returns = np.log(closes).diff().dropna()
    latest_close = float(closes.iloc[-1])

    realized_volatility = float(returns.tail(min(30, len(returns))).std() * math.sqrt(252))
    recent_return = float(closes.iloc[-1] / closes.iloc[max(0, len(closes) - 6)] - 1)
    ma_fast = closes.rolling(10).mean()
    ma_slow = closes.rolling(30).mean()
    ma_spread = float((ma_fast.iloc[-1] - ma_slow.iloc[-1]) / latest_close)
    trend_strength = _adx_like_trend_strength(frame)
    range_chop_score = _range_chop_score(closes)

    volatility_regime = _cluster_volatility_regime(closes, config)
    directional_bias = _directional_bias(ma_spread, recent_return, trend_strength, range_chop_score)
    confidence = _confidence(volatility_regime, directional_bias, trend_strength, range_chop_score, recent_return)
    drivers = _drivers(
        volatility_regime,
        directional_bias,
        realized_volatility,
        trend_strength,
        range_chop_score,
        recent_return,
        ma_spread,
    )

    return RegimeSignal(
        symbol=symbol.upper(),
        volatility_regime=volatility_regime,
        directional_bias=directional_bias,
        confidence=confidence,
        latest_close=latest_close,
        realized_volatility=realized_volatility,
        trend_strength=trend_strength,
        range_chop_score=range_chop_score,
        recent_return=recent_return,
        drivers=drivers,
    )


def _cluster_volatility_regime(
    closes: pd.Series,
    config: Optional[RegimeConfig],
) -> VolatilityRegime:
    n_returns = len(closes) - 1
    if config is None:
        window_length = min(35, max(10, n_returns // 4))
        step_size = min(7, max(1, window_length // 4))
        n_clusters = 3 if n_returns - window_length + 1 >= 3 else 2
        config = RegimeConfig(
            n_clusters=n_clusters,
            window_length=window_length,
            step_size=step_size,
            n_init=10,
            random_state=42,
        )

    engine = WassersteinRegimeEngine(config)
    regimes = engine.fit_predict(closes)
    latest_cluster = int(regimes["regime"].iloc[-1])
    if config.n_clusters <= 2:
        return "low" if latest_cluster == 0 else "high"
    return ["low", "medium", "high"][min(latest_cluster, 2)]


def _directional_bias(
    ma_spread: float,
    recent_return: float,
    trend_strength: float,
    range_chop_score: float,
) -> DirectionalBias:
    if range_chop_score > 0.70 and trend_strength < 22:
        return "neutral"
    if ma_spread > 0.01 and recent_return > 0.005:
        return "bullish"
    if ma_spread < -0.01 and recent_return < -0.005:
        return "bearish"
    if trend_strength > 25 and recent_return > 0.01:
        return "bullish"
    if trend_strength > 25 and recent_return < -0.01:
        return "bearish"
    return "neutral"


def _adx_like_trend_strength(frame: pd.DataFrame) -> float:
    if not {"high", "low", "close"}.issubset(frame.columns) or len(frame) < 20:
        return 0.0

    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    close = frame["close"].astype(float)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    true_range = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)

    period = 14
    atr = true_range.rolling(period).mean()
    plus_di = 100 * pd.Series(plus_dm, index=frame.index).rolling(period).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=frame.index).rolling(period).mean() / atr
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)).replace([np.inf, -np.inf], np.nan)
    value = float(dx.rolling(period).mean().iloc[-1])
    if math.isnan(value):
        return 0.0
    return max(0.0, min(value, 100.0))


def _range_chop_score(closes: pd.Series) -> float:
    window = closes.tail(min(20, len(closes)))
    total_move = abs(float(window.iloc[-1] - window.iloc[0]))
    path_length = float(window.diff().abs().sum())
    if path_length <= 0:
        return 1.0
    return max(0.0, min(1.0, 1.0 - total_move / path_length))


def _confidence(
    volatility_regime: VolatilityRegime,
    directional_bias: DirectionalBias,
    trend_strength: float,
    range_chop_score: float,
    recent_return: float,
) -> float:
    score = 0.55
    if volatility_regime in {"low", "high"}:
        score += 0.08
    if directional_bias == "neutral":
        score += min(0.18, range_chop_score * 0.18)
    else:
        score += min(0.18, trend_strength / 100 * 0.18)
        score += min(0.08, abs(recent_return) * 2)
    return round(max(0.0, min(score, 0.95)), 3)


def _drivers(
    volatility_regime: VolatilityRegime,
    directional_bias: DirectionalBias,
    realized_volatility: float,
    trend_strength: float,
    range_chop_score: float,
    recent_return: float,
    ma_spread: float,
) -> list[str]:
    return [
        f"Wasserstein volatility cluster: {volatility_regime}",
        f"Directional bias: {directional_bias}",
        f"30-bar realized volatility: {realized_volatility:.2%}",
        f"ADX-style trend strength: {trend_strength:.1f}",
        f"Range/chop score: {range_chop_score:.2f}",
        f"Recent return: {recent_return:.2%}",
        f"Fast/slow moving-average spread: {ma_spread:.2%}",
    ]
