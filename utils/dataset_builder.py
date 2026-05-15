from __future__ import annotations

import os

import numpy as np
import pandas as pd

from utils.chart_generator import build_image_path
from utils.feature_engineering import compute_features


FUTURE_K = 5
FUTURE_CLASS_THRESHOLD = 0.002
FEATURE_COLUMNS = [
    "first_close",
    "last_close",
    "return_window",
    "log_return",
    "mean_close",
    "std_close",
    "min_close",
    "max_close",
    "volatility",
    "true_range_mean",
    "true_range_std",
    "max_drawdown",
    "avg_body_size",
    "avg_upper_wick",
    "avg_lower_wick",
    "bullish_ratio",
    "bearish_ratio",
    "RSI_14",
    "ROC",
    "momentum_last",
    "SMA_10",
    "SMA_20",
    "EMA_10",
    "EMA_20",
    "price_vs_sma10",
    "Bollinger_upper",
    "Bollinger_lower",
    "Bollinger_width",
    "ATR_14",
    "avg_volume",
    "volume_std",
    "volume_trend",
    "volume_ratio",
]
DATASET_COLUMNS = [
    "image_path",
    "start_index",
    "end_index",
    *FEATURE_COLUMNS,
    "next_direction",
    "future_return",
    "future_class",
]


def clean_unused_images(output_dir: str = "dataset") -> dict[str, list[str]]:

    images_dir = os.path.join(output_dir, "images")
    csv_path = os.path.join(output_dir, "features.csv")

    if not os.path.isdir(images_dir):
        return {"deleted": [], "skipped": []}

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find dataset CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    if "image_path" not in df.columns:
        raise ValueError("The dataset CSV does not contain an 'image_path' column.")

    referenced_images = {
        os.path.basename(str(path).replace("/", os.sep).replace("\\", os.sep))
        for path in df["image_path"].dropna().astype(str)
    }
    existing_images = {
        name for name in os.listdir(images_dir) if name.lower().endswith(".png")
    }

    unused_images = sorted(existing_images - referenced_images)
    deleted_paths: list[str] = []
    skipped_paths: list[str] = []

    for image_name in unused_images:
        image_path = os.path.join(images_dir, image_name)
        try:
            os.remove(image_path)
        except OSError:
            skipped_paths.append(image_path)
        else:
            deleted_paths.append(image_path)

    return {
        "deleted": deleted_paths,
        "skipped": skipped_paths,
    }


def _safe_float(value: float | int | np.floating | np.integer) -> float:

    if pd.isna(value):
        return float("nan")
    return float(value)


def _safe_ratio(numerator: float, denominator: float) -> float:

    if denominator == 0 or pd.isna(denominator):
        return float("nan")
    return float(numerator / denominator)


def build_dataset(
    data: pd.DataFrame,
    ticker: str,
    window_size: int,
    step_size: int,
    output_dir: str,
) -> pd.DataFrame:

    required_columns = {"Timestamp", "Open", "High", "Low", "Close", "Volume"}
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}.")

    if window_size <= 0:
        raise ValueError("Window size must be greater than 0.")

    if step_size <= 0:
        raise ValueError("Step size must be greater than 0.")

    clean_data = data.copy()
    clean_data["Timestamp"] = pd.to_datetime(clean_data["Timestamp"], errors="coerce")
    numeric_columns = ["Open", "High", "Low", "Close", "Volume"]
    clean_data[numeric_columns] = clean_data[numeric_columns].apply(pd.to_numeric, errors="coerce")
    clean_data = clean_data.dropna(subset=["Timestamp", *numeric_columns]).reset_index(drop=True)

    if len(clean_data) <= window_size + FUTURE_K:
        raise ValueError("Not enough rows to build the dataset with the requested window size and future horizon.")

    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    rows: list[dict[str, object]] = []

    for i in range(0, len(clean_data) - window_size - FUTURE_K, step_size):
        window = clean_data.iloc[i : i + window_size].copy()
        if len(window) < window_size:
            continue

        last_close = float(window.iloc[-1]["Close"])
        next_close = float(clean_data.iloc[i + window_size]["Close"])
        future_close = float(clean_data.iloc[i + window_size + FUTURE_K]["Close"])

        technical_features = compute_features(window)
        if "volume_ratio" not in technical_features:
            technical_features["volume_ratio"] = technical_features.get("volume_trend", float("nan"))
        future_return = _safe_ratio(future_close - last_close, last_close)

        if future_return > FUTURE_CLASS_THRESHOLD:
            future_class = 1
        elif abs(future_return) <= FUTURE_CLASS_THRESHOLD:
            future_class = 0
        else:
            future_class = -1

        image_path = build_image_path(window, ticker=ticker, output_dir=images_dir)

        row = {
            "image_path": image_path,
            "start_index": i,
            "end_index": i + window_size,
            **{column: _safe_float(technical_features.get(column, float("nan"))) for column in FEATURE_COLUMNS},
            "next_direction": 1 if next_close > last_close else 0,
            "future_return": future_return,
            "future_class": future_class,
        }
        rows.append(row)

    df = pd.DataFrame(rows, columns=DATASET_COLUMNS)
    if not df.empty:
        df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    csv_path = os.path.join(output_dir, "features.csv")
    df.to_csv(csv_path, index=False)
    print(f"Dataset saved at {csv_path}")
    return df
