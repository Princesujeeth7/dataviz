from __future__ import annotations

from datetime import date, datetime, timedelta
import os

import pandas as pd
import requests
import yfinance as yf


INTRADAY_INTERVALS = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}
YFINANCE_CACHE_DIR = os.path.join(".cache", "yfinance")
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"


def _configure_yfinance_cache() -> None:

    os.makedirs(YFINANCE_CACHE_DIR, exist_ok=True)
    try:
        yf.cache.set_cache_location(YFINANCE_CACHE_DIR)
    except Exception:
        pass
    try:
        yf.set_tz_cache_location(YFINANCE_CACHE_DIR)
    except Exception:
        pass


def _normalize_datetime_range(start_date: date, end_date: date) -> tuple[datetime, datetime]:

    start_dt = datetime.combine(start_date, datetime.min.time())
    end_dt = datetime.combine(end_date + timedelta(days=1), datetime.min.time())
    return start_dt, end_dt


def _validate_interval_date_range(start_date: date, end_date: date, interval: str) -> str | None:

    if interval not in INTRADAY_INTERVALS:
        return None

    days_requested = (end_date - start_date).days
    if interval == "1m" and days_requested > 7:
        return "Yahoo Finance allows up to 7 days of data for the 1m interval."
    if interval in {"2m", "5m", "15m", "30m", "60m", "90m", "1h"} and days_requested > 60:
        return f"Yahoo Finance allows up to 60 days of data for the {interval} interval."

    return None


def _fetch_yahoo_chart_data(
    ticker: str,
    start_dt: datetime,
    end_dt: datetime,
    interval: str,
) -> tuple[pd.DataFrame | None, str | None]:

    session = requests.Session()
    session.trust_env = False
    params = {
        "period1": int(start_dt.timestamp()),
        "period2": int(end_dt.timestamp()),
        "interval": interval,
        "events": "history",
        "includeAdjustedClose": "true",
    }
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        response = session.get(
            YAHOO_CHART_URL.format(ticker=ticker),
            params=params,
            headers=headers,
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        return None, f"Failed to fetch data from Yahoo Finance: {exc}"
    except ValueError as exc:
        return None, f"Yahoo Finance returned an invalid response: {exc}"

    chart = payload.get("chart", {})
    error = chart.get("error")
    if error:
        description = error.get("description") or error.get("code") or "Unknown Yahoo Finance error."
        return None, str(description)

    results = chart.get("result") or []
    if not results:
        return None, f"No data returned for ticker '{ticker}'."

    result = results[0]
    timestamps = result.get("timestamp") or []
    quote_data = (result.get("indicators", {}).get("quote") or [{}])[0]
    if not timestamps or not quote_data:
        return None, f"No OHLCV rows returned for ticker '{ticker}'."

    frame = pd.DataFrame(
        {
            "Timestamp": pd.to_datetime(timestamps, unit="s"),
            "Open": quote_data.get("open"),
            "High": quote_data.get("high"),
            "Low": quote_data.get("low"),
            "Close": quote_data.get("close"),
            "Volume": quote_data.get("volume"),
        }
    )
    numeric_columns = ["Open", "High", "Low", "Close", "Volume"]
    frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=["Timestamp", "Open", "High", "Low", "Close"]).reset_index(drop=True)
    if frame.empty:
        return None, f"No usable OHLCV rows returned for ticker '{ticker}'."

    frame.sort_values("Timestamp", inplace=True)
    frame.reset_index(drop=True, inplace=True)
    return frame, None


def fetch_stock_data(
    ticker: str,
    start_date: date,
    end_date: date,
    interval: str,
) -> tuple[pd.DataFrame | None, str | None]:

    clean_ticker = ticker.strip().upper()
    if not clean_ticker:
        return None, "Please enter a valid stock ticker."

    interval_error = _validate_interval_date_range(start_date, end_date, interval)
    if interval_error:
        return None, interval_error

    start_dt, end_dt = _normalize_datetime_range(start_date, end_date)

    direct_data, direct_error = _fetch_yahoo_chart_data(clean_ticker, start_dt, end_dt, interval)
    if direct_data is not None and not direct_data.empty:
        return direct_data, None

    _configure_yfinance_cache()

    try:
        data = yf.download(
            tickers=clean_ticker,
            start=start_dt,
            end=end_dt,
            interval=interval,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception as exc:
        return None, f"Failed to fetch data from Yahoo Finance: {exc}"

    if data is None or data.empty:
        return None, (
            f"No data returned for ticker '{clean_ticker}'. Yahoo direct error: {direct_error or 'none'}. "
            "Please verify the ticker symbol, date range, and timeframe."
        )

    
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    expected_columns = ["Open", "High", "Low", "Close", "Volume"]
    missing_columns = [column for column in expected_columns if column not in data.columns]
    if missing_columns:
        return None, f"The dataset is missing required columns: {', '.join(missing_columns)}."

    data = data.reset_index()
    index_column = "Datetime" if "Datetime" in data.columns else "Date"
    data[index_column] = pd.to_datetime(data[index_column])
    data = data[[index_column, "Open", "High", "Low", "Close", "Volume"]].copy()
    data.rename(columns={index_column: "Timestamp"}, inplace=True)
    data.sort_values("Timestamp", inplace=True)
    data.reset_index(drop=True, inplace=True)

    return data, None
