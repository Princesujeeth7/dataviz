from __future__ import annotations

from math import log

import numpy as np
import pandas as pd


def _as_float(value: float | int | np.floating | np.integer) -> float:

    if pd.isna(value):
        return 0.0
    return float(value)


def _safe_ratio(numerator: float, denominator: float) -> float:

    if denominator == 0 or pd.isna(denominator):
        return 0.0
    return float(numerator / denominator)


def _compute_true_range(window: pd.DataFrame) -> pd.Series:

    high = window["High"].astype(float)
    low = window["Low"].astype(float)
    prev_close = window["Close"].astype(float).shift(1)

    ranges = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1).fillna(high - low)


def _compute_rsi(close: pd.Series, period: int = 14) -> float:

    if close.empty:
        return 50.0

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    effective_period = min(period, max(len(close) - 1, 1))
    avg_gain = gain.rolling(window=effective_period, min_periods=1).mean()
    avg_loss = loss.rolling(window=effective_period, min_periods=1).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return _as_float(rsi.fillna(100).iloc[-1] if avg_loss.iloc[-1] == 0 else rsi.fillna(50).iloc[-1])


def _compute_roc(close: pd.Series, period: int = 5) -> float:

    if close.empty:
        return 0.0

    effective_period = min(period, max(len(close) - 1, 1))
    base_price = float(close.iloc[-(effective_period + 1)])
    latest_price = float(close.iloc[-1])
    return _safe_ratio(latest_price - base_price, base_price)


def _compute_max_drawdown(close: pd.Series) -> float:

    if close.empty:
        return 0.0

    running_peak = close.cummax().replace(0, np.nan)
    drawdown = (close / running_peak) - 1.0
    return _as_float(drawdown.min())


def compute_features(window: pd.DataFrame) -> dict[str, float]:

    required_columns = {"Open", "High", "Low", "Close", "Volume"}
    missing = required_columns.difference(window.columns)
    if missing:
        raise ValueError(f"Window is missing required columns: {', '.join(sorted(missing))}.")

    if window.empty:
        raise ValueError("Window must contain at least one row.")

    clean_window = (
        window.loc[:, ["Open", "High", "Low", "Close", "Volume"]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .reset_index(drop=True)
    )
    if clean_window.empty:
        raise ValueError("Window contains no valid OHLCV rows after cleaning.")

    open_ = clean_window["Open"].astype(float)
    high = clean_window["High"].astype(float)
    low = clean_window["Low"].astype(float)
    close = clean_window["Close"].astype(float)
    volume = clean_window["Volume"].astype(float)

    first_close = float(close.iloc[0])
    last_close = float(close.iloc[-1])
    returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    true_range = _compute_true_range(clean_window)

    sma10 = close.rolling(window=min(10, len(close)), min_periods=1).mean().iloc[-1]
    sma20 = close.rolling(window=min(20, len(close)), min_periods=1).mean().iloc[-1]
    ema10 = close.ewm(span=min(10, len(close)), adjust=False).mean().iloc[-1]
    ema20 = close.ewm(span=min(20, len(close)), adjust=False).mean().iloc[-1]

    rolling_mean_20 = close.rolling(window=min(20, len(close)), min_periods=1).mean()
    rolling_std_20 = close.rolling(window=min(20, len(close)), min_periods=1).std(ddof=0).fillna(0.0)
    bollinger_upper = rolling_mean_20.iloc[-1] + (2.0 * rolling_std_20.iloc[-1])
    bollinger_lower = rolling_mean_20.iloc[-1] - (2.0 * rolling_std_20.iloc[-1])

    atr_period = min(14, len(clean_window))
    atr14 = true_range.rolling(window=atr_period, min_periods=1).mean().iloc[-1]

    body_size = (close - open_).abs()
    upper_wick = high - pd.concat([open_, close], axis=1).max(axis=1)
    lower_wick = pd.concat([open_, close], axis=1).min(axis=1) - low

    momentum_lookback = min(5, len(close) - 1) if len(close) > 1 else 0
    momentum_last = 0.0 if momentum_lookback == 0 else float(last_close - close.iloc[-(momentum_lookback + 1)])

    features = {
        "first_close": first_close,
        "last_close": last_close,
        "return_window": _safe_ratio(last_close - first_close, first_close),
        "log_return": 0.0 if first_close <= 0 or last_close <= 0 else float(log(last_close / first_close)),
        "mean_close": _as_float(close.mean()),
        "std_close": _as_float(close.std(ddof=0)),
        "min_close": _as_float(close.min()),
        "max_close": _as_float(close.max()),
        "volatility": _as_float(returns.std(ddof=0)) if not returns.empty else 0.0,
        "true_range_mean": _as_float(true_range.mean()),
        "true_range_std": _as_float(true_range.std(ddof=0)),
        "max_drawdown": _compute_max_drawdown(close),
        "avg_body_size": _as_float(body_size.mean()),
        "avg_upper_wick": _as_float(upper_wick.mean()),
        "avg_lower_wick": _as_float(lower_wick.mean()),
        "bullish_ratio": _as_float((close > open_).mean()),
        "bearish_ratio": _as_float((close < open_).mean()),
        "RSI_14": _compute_rsi(close, period=14),
        "ROC": _compute_roc(close, period=5),
        "momentum_last": momentum_last,
        "SMA_10": _as_float(sma10),
        "SMA_20": _as_float(sma20),
        "EMA_10": _as_float(ema10),
        "EMA_20": _as_float(ema20),
        "price_vs_sma10": _safe_ratio(last_close, float(sma10)),
        "Bollinger_upper": _as_float(bollinger_upper),
        "Bollinger_lower": _as_float(bollinger_lower),
        "Bollinger_width": _safe_ratio(float(bollinger_upper - bollinger_lower), float(rolling_mean_20.iloc[-1])),
        "ATR_14": _as_float(atr14),
        "avg_volume": _as_float(volume.mean()),
        "volume_std": _as_float(volume.std(ddof=0)),
        "volume_trend": _safe_ratio(float(volume.iloc[-1]), float(volume.mean())),
    }

    return features
