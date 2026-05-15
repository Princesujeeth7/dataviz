from __future__ import annotations

from typing import Any

import requests
import streamlit as st


YAHOO_SEARCH_URLS = [
    "https://query1.finance.yahoo.com/v1/finance/search",
    "https://query2.finance.yahoo.com/v1/finance/search",
]
DEFAULT_LIMIT = 8


class TickerSearchError(Exception):
    pass


def _normalize_quote(item: dict[str, Any]) -> dict[str, str] | None:

    symbol = str(item.get("symbol", "")).strip().upper()
    name = str(item.get("shortname") or item.get("longname") or item.get("name") or "").strip()
    exchange = str(item.get("exchange") or item.get("exchDisp") or "").strip()
    quote_type = str(item.get("quoteType") or "").strip().lower()

    if not symbol:
        return None

    if quote_type and quote_type not in {"equity", "etf", "mutualfund", "index", "crypto", "currency"}:
        return None

    return {
        "symbol": symbol,
        "name": name or symbol,
        "exchange": exchange or "Unknown Exchange",
    }


def _fetch_yahoo_search(query: str, limit: int) -> dict[str, Any]:

    params = {
        "q": query,
        "quotesCount": limit,
        "newsCount": 0,
        "listsCount": 0,
        "enableFuzzyQuery": True,
        "quotesQueryId": "tss_match_phrase_query",
    }
    headers = {"User-Agent": "Mozilla/5.0"}
    session = requests.Session()
    session.trust_env = False

    errors: list[str] = []
    for url in YAHOO_SEARCH_URLS:
        try:
            response = session.get(url, params=params, headers=headers, timeout=10)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            errors.append(f"{url}: {exc}")
        except ValueError as exc:
            errors.append(f"{url}: invalid JSON response ({exc})")

    raise TickerSearchError(
        "Ticker search is temporarily unavailable. Please check your internet connection and try again."
    )


@st.cache_data(show_spinner=False, ttl=3600)
def search_tickers(query: str, limit: int = DEFAULT_LIMIT) -> list[dict[str, str]]:

    clean_query = query.strip()
    if not clean_query:
        return []

    payload = _fetch_yahoo_search(clean_query, limit)
    results: list[dict[str, str]] = []
    seen_symbols: set[str] = set()

    for item in payload.get("quotes", []):
        result = _normalize_quote(item)
        if result is None:
            continue

        symbol = result["symbol"]
        if symbol in seen_symbols:
            continue

        seen_symbols.add(symbol)
        results.append(result)

        if len(results) >= limit:
            break

    return results
