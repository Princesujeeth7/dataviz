from __future__ import annotations

import os
import re

import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd
import plotly.graph_objects as go


def _sanitize_filename(value: str) -> str:

    sanitized = re.sub(r"[^A-Za-z0-9_.-]", "_", value)
    return sanitized.strip("_") or "unknown"


def _format_timestamp_for_name(timestamp: pd.Timestamp) -> str:

    if pd.isna(timestamp):
        return "unknown"
    return pd.Timestamp(timestamp).strftime("%Y%m%d_%H%M%S")


def build_image_path(window_data: pd.DataFrame, ticker: str, output_dir: str) -> str:

    window_start = _format_timestamp_for_name(window_data["Timestamp"].iloc[0])
    window_end = _format_timestamp_for_name(window_data["Timestamp"].iloc[-1])
    safe_ticker = _sanitize_filename(ticker.upper())
    filename = f"{safe_ticker}_{window_start}_{window_end}.png"
    return os.path.join(output_dir, filename)


def create_candlestick_figure(data: pd.DataFrame, title: str) -> go.Figure:

    figure = go.Figure(
        data=[
            go.Candlestick(
                x=data["Timestamp"],
                open=data["Open"],
                high=data["High"],
                low=data["Low"],
                close=data["Close"],
                name="OHLC",
            )
        ]
    )
    figure.update_layout(
        title=title,
        xaxis_title="Timestamp",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        template="plotly_white",
        height=600,
    )
    return figure




def save_candlestick_image(window_data: pd.DataFrame, ticker: str, output_dir: str) -> str:

    os.makedirs(output_dir, exist_ok=True)
    output_path = build_image_path(window_data, ticker=ticker, output_dir=output_dir)

    if os.path.exists(output_path):
        return output_path

    df = window_data.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df.set_index("Timestamp", inplace=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]]

    mpf.plot(
        df,
        type="candle",
        style="charles",
        volume=False,
        savefig=dict(fname=output_path, dpi=80),
    )
    plt.close("all")

    return output_path


def generate_sliding_window_images(
    data: pd.DataFrame,
    ticker: str,
    window_size: int,
    step_size: int,
    output_dir: str,
    max_start_exclusive: int | None = None,
) -> list[str]:

    if window_size <= 0:
        raise ValueError("Window size must be greater than 0.")

    if step_size <= 0:
        raise ValueError("Step size must be greater than 0.")

    if data.empty:
        raise ValueError("The dataset is empty. Fetch data before generating images.")

    if window_size > len(data):
        raise ValueError("Window size cannot be greater than the dataset length.")

    default_stop = len(data) - window_size + 1
    stop = default_stop if max_start_exclusive is None else min(default_stop, max_start_exclusive)
    if stop <= 0:
        return []

    image_paths: list[str] = []

    for start_index in range(0, stop, step_size):
        window_data = data.iloc[start_index : start_index + window_size].copy()
        image_path = save_candlestick_image(window_data, ticker=ticker, output_dir=output_dir)
        image_paths.append(image_path)

    return image_paths
