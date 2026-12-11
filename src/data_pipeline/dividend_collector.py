"""
Cash dividends per share by ex-date, from Yahoo Finance (yfinance), saved to
data/dividends/{code}.parquet. The backtest picks them up automatically.

    python -m src.data_pipeline.dividend_collector            # the major-stock list
    python -m src.data_pipeline.dividend_collector 005930 000660

Yahoo adjusts past dividends for splits, matching the split-adjusted prices used here.
KOSPI tickers use the .KS suffix, KOSDAQ .KQ; both are tried.
"""

import os
import sys

import pandas as pd

OUT_DIR = "data/dividends"


def fetch_dividends(code: str) -> pd.Series | None:
    import yfinance as yf
    for suffix in (".KS", ".KQ"):
        try:
            s = yf.Ticker(code + suffix).dividends
        except Exception:
            continue
        if s is not None and len(s):
            s.index = pd.to_datetime(s.index).tz_localize(None)
            return s.rename("Dividend").astype(float)
    return None


def collect(codes) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    status = {}
    for code in codes:
        s = fetch_dividends(code)
        if s is None:
            status[code] = "no data"
            continue
        s.to_frame().to_parquet(f"{OUT_DIR}/{code}.parquet")
        status[code] = f"{len(s)} dividends, {s.index.min().date()} ~ {s.index.max().date()}"
    return status


if __name__ == "__main__":
    codes = sys.argv[1:]
    if not codes:
        from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
        codes = [s["Code"] for s in MAJOR_KOSPI_STOCKS]
    for code, msg in collect(codes).items():
        print(code, msg)
