from __future__ import annotations

import pandas as pd


def compute_labels(
    window: pd.DataFrame,
    future_data: pd.DataFrame,
    future_steps: int = 5,
    threshold: float = 0.002,
    volatility_threshold: float = 0.01,
) -> dict[str, float | int]:

    if window.empty:
        raise ValueError("Window must contain at least one row.")

    if len(future_data) < future_steps:
        raise ValueError("Not enough future data is available to compute labels.")

    last_close = float(pd.to_numeric(window["Close"], errors="coerce").iloc[-1])
    next_close = float(pd.to_numeric(future_data["Close"], errors="coerce").iloc[0])
    future_close_k = float(pd.to_numeric(future_data["Close"], errors="coerce").iloc[future_steps - 1])

    if pd.isna(last_close) or pd.isna(next_close) or pd.isna(future_close_k):
        raise ValueError("Encountered NaN close prices while computing labels.")

    next_direction = 1 if next_close > last_close else 0
    future_return_k = 0.0 if last_close == 0 else float((future_close_k - last_close) / last_close)

    if future_return_k > threshold:
        future_class = 1
    elif future_return_k < -threshold:
        future_class = -1
    else:
        future_class = 0

    high_volatility = 1 if abs(future_return_k) > volatility_threshold else 0

    return {
        "next_direction": next_direction,
        "future_return_k": future_return_k,
        "future_class": future_class,
        "high_volatility": high_volatility,
    }
