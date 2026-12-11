"""
Long investor-flow history (individual / foreign / institutional) from KRX via pykrx.

The KIS API returns only about the last 30 trading days, which is too short to
backtest flow-based rules. KRX has the full history but requires a login since 2025:
put KRX_ID and KRX_PW (a free data.krx.co.kr account) in .env.

    python -m src.data_pipeline.investor_history                 # major-stock list, 10 years
    python -m src.data_pipeline.investor_history 005930 --years 5

Output columns match the KIS collector, so the backtest sees the same names:
  *_Net_Buy_Amt (KRW), *_Net_Buy_Qty, *_Buy_Qty, *_Sell_Qty, *_Vol (buy + sell)
The result is merged into data/investor/{code}_investor.parquet; KIS rows win on
overlapping dates.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import time

import pandas as pd

OUT_DIR = "data/investor"
_GROUPS = {"개인": "Individual", "외국인합계": "Foreign", "기관합계": "Institutional"}


def _krx():
    from dotenv import load_dotenv
    load_dotenv()
    if not (os.getenv("KRX_ID") and os.getenv("KRX_PW")):
        raise RuntimeError("KRX 로그인 정보가 없다. .env에 KRX_ID와 KRX_PW를 넣어야 한다 (data.krx.co.kr 계정).")
    from pykrx import stock
    return stock


def fetch_investor_history(code: str, start: str, end: str, api=None, chunk_years: int = 1,
                           pause: float = 0.5) -> pd.DataFrame:
    """
    Daily flows for one ticker between start and end (YYYYMMDD), fetched a year at a
    time. `api` is the pykrx `stock` module (injectable for tests).
    """
    api = api or _krx()
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    parts = []
    while s <= e:
        ce = min(e, s + pd.DateOffset(years=chunk_years) - pd.Timedelta(days=1))
        a, b = s.strftime("%Y%m%d"), ce.strftime("%Y%m%d")
        frames = {
            "Net_Buy_Amt": api.get_market_trading_value_by_date(a, b, code, on="순매수"),
            "Net_Buy_Qty": api.get_market_trading_volume_by_date(a, b, code, on="순매수"),
            "Buy_Qty": api.get_market_trading_volume_by_date(a, b, code, on="매수"),
            "Sell_Qty": api.get_market_trading_volume_by_date(a, b, code, on="매도"),
        }
        cols = {}
        for kind, f in frames.items():
            if f is None or f.empty:
                continue
            for kr, en in _GROUPS.items():
                if kr in f.columns:
                    cols[f"{en}_{kind}"] = pd.to_numeric(f[kr], errors="coerce")
        if cols:
            parts.append(pd.DataFrame(cols))
        s = ce + pd.Timedelta(days=1)
        time.sleep(pause)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts)
    df.index = pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    for en in _GROUPS.values():
        if f"{en}_Buy_Qty" in df and f"{en}_Sell_Qty" in df:
            df[f"{en}_Vol"] = df[f"{en}_Buy_Qty"] + df[f"{en}_Sell_Qty"]
    df.index.name = "Date"
    return df


def merge_with_existing(history: pd.DataFrame, existing: pd.DataFrame | None) -> pd.DataFrame:
    """Combine KRX history with existing (KIS) data; existing rows win on the same date."""
    if existing is None or existing.empty:
        return history
    existing = existing.copy()
    existing.index = pd.to_datetime(existing.index)
    merged = pd.concat([history, existing])
    return merged[~merged.index.duplicated(keep="last")].sort_index()


def collect(codes, years: int = 10) -> dict:
    end = dt.date.today()
    start = end - dt.timedelta(days=365 * years)
    os.makedirs(OUT_DIR, exist_ok=True)
    status = {}
    for code in codes:
        try:
            hist = fetch_investor_history(code, start.strftime("%Y%m%d"), end.strftime("%Y%m%d"))
        except RuntimeError:
            raise
        except Exception as e:
            status[code] = f"error: {e}"
            continue
        if hist.empty:
            status[code] = "no data"
            continue
        path = f"{OUT_DIR}/{code}_investor.parquet"
        existing = pd.read_parquet(path) if os.path.exists(path) else None
        merged = merge_with_existing(hist, existing)
        merged.to_parquet(path)
        status[code] = f"{len(merged)} days, {merged.index.min().date()} ~ {merged.index.max().date()}"
    return status


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("codes", nargs="*")
    p.add_argument("--years", type=int, default=10)
    args = p.parse_args()
    codes = args.codes
    if not codes:
        from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
        codes = [s["Code"] for s in MAJOR_KOSPI_STOCKS]
    for c, msg in collect(codes, args.years).items():
        print(c, msg)
