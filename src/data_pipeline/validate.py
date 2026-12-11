"""
Data checks for stored OHLCV files.

check_ohlcv(df) returns a list of issues, each a dict:
    {"level": "error" | "warning" | "info", "check": str, "count": int, "message": str, "dates": [...]}

Errors make backtests wrong (bad prices, impossible bars, moves beyond the KRX
limit that point to an unadjusted split). Warnings deserve a look (missing trading
days, rows from a different source, a last row that may be intraday). Info is context.
"""

from __future__ import annotations

import datetime as dt
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

PRICE_LIMIT = 0.30


def _issue(level, check, idx, message) -> Dict:
    dates = [d.date().isoformat() for d in list(idx)[:10]]
    return {"level": level, "check": check, "count": len(idx), "message": message, "dates": dates}


def check_ohlcv(df: pd.DataFrame, calendar: Optional[pd.DatetimeIndex] = None,
                file_mtime: Optional[dt.datetime] = None) -> List[Dict]:
    """
    calendar   trading days to compare against (e.g. the KOSPI index dates)
    file_mtime when the file was last written, in KST, to spot an intraday last row
    """
    issues: List[Dict] = []
    if df is None or df.empty:
        return [{"level": "error", "check": "empty", "count": 0, "message": "데이터가 없습니다", "dates": []}]

    idx = pd.to_datetime(df.index)
    if idx.has_duplicates:
        issues.append(_issue("error", "duplicate_dates", idx[idx.duplicated()], "같은 날짜가 여러 번 있습니다"))
    if not idx.is_monotonic_increasing:
        issues.append(_issue("warning", "unsorted", idx[:1], "날짜 순서가 정렬되어 있지 않습니다"))
    df = df.copy()
    df.index = idx
    df = df[~df.index.duplicated()].sort_index()

    px = df[["Open", "High", "Low", "Close"]].astype(float)
    bad = px.isna().any(axis=1) | (px <= 0).any(axis=1)
    halted = bad & (px["Close"] > 0) & (df.get("Volume", pd.Series(0, index=df.index)).fillna(0) <= 0)
    if halted.any():
        issues.append(_issue("warning", "halt_rows", df.index[halted],
                             "시가·고가·저가가 0이고 거래량이 0인 날 (거래정지). 백테스트에서는 체결하지 않습니다"))
    if (bad & ~halted).any():
        issues.append(_issue("error", "bad_price", df.index[bad & ~halted], "가격이 비어 있거나 0 이하입니다"))

    ok = ~bad
    body_hi = px[["Open", "Close"]].max(axis=1)
    body_lo = px[["Open", "Close"]].min(axis=1)
    gap = np.maximum((body_hi - px["High"]) / body_hi, (px["Low"] - body_lo) / body_lo)
    impossible = ok & (gap > 0.001)
    rounding = ok & (gap > 1e-9) & ~impossible
    if impossible.any():
        issues.append(_issue("error", "impossible_bar", df.index[impossible],
                             "고가 < 시가·종가 이거나 저가 > 시가·종가인 봉이 있습니다"))
    if rounding.any():
        issues.append(_issue("info", "adjustment_rounding", df.index[rounding],
                             "수정주가 반올림으로 고가·저가가 시가·종가를 1틱 이내로 벗어납니다 (백테스트 전에 보정됨)"))

    ret = px["Close"].pct_change()
    jumps = ret.abs() > PRICE_LIMIT + 0.005
    if jumps.any():
        issues.append(_issue("error", "beyond_price_limit", df.index[jumps.fillna(False)],
                             "하루 등락이 ±30% 가격제한폭을 넘습니다. 수정주가가 섞였거나 액면분할이 반영되지 않았을 수 있습니다"))

    if "Volume" in df.columns:
        zero = (df["Volume"].fillna(0) <= 0) & ok
        if zero.any():
            issues.append(_issue("info", "zero_volume", df.index[zero], "거래량 0인 날 (거래정지 가능성)"))

    if calendar is not None and len(calendar):
        cal = pd.DatetimeIndex(calendar)
        cal = cal[(cal >= df.index.min()) & (cal <= df.index.max())]
        missing = cal.difference(df.index)
        if len(missing):
            issues.append(_issue("warning", "missing_days", missing, "지수에는 있는데 이 종목에는 없는 거래일입니다"))
        extra = df.index.difference(pd.DatetimeIndex(calendar))
        extra = extra[extra <= pd.DatetimeIndex(calendar).max()]
        if len(extra):
            issues.append(_issue("warning", "extra_days", extra, "지수에는 없는 날짜의 행입니다"))

    for col in ("Code", "Name"):
        if col in df.columns:
            na = df[col].isna()
            if na.any() and not na.all():
                issues.append(_issue("warning", "mixed_source", df.index[na],
                                     f"일부 행에만 {col} 정보가 없습니다. 다른 경로로 받은 데이터가 섞였을 수 있습니다"))
                break

    if "Change" in df.columns:
        chg = df["Change"].astype(float)
        mism = ok & chg.notna() & ret.notna() & ((chg - ret).abs() > 1e-4)
        if mism.any():
            issues.append(_issue("info", "change_mismatch", df.index[mism],
                                 "Change 컬럼이 종가 변화율과 다릅니다 (원천 데이터의 기준가 차이일 수 있음)"))

    if file_mtime is not None:
        last = df.index.max()
        if last.date() == file_mtime.date() and file_mtime.time() < dt.time(15, 40):
            issues.append(_issue("warning", "intraday_last_row", df.index[-1:],
                                 f"마지막 행({last.date()})이 장 마감 전({file_mtime:%H:%M})에 저장되어 장중 값일 수 있습니다"))
    return issues


def check_file(path: str, calendar: Optional[pd.DatetimeIndex] = None) -> List[Dict]:
    df = pd.read_parquet(path)
    kst = dt.timezone(dt.timedelta(hours=9))
    mtime = dt.datetime.fromtimestamp(os.path.getmtime(path), tz=kst).replace(tzinfo=None)
    return check_ohlcv(df, calendar=calendar, file_mtime=mtime)


def summarize(issues_by_symbol: Dict[str, List[Dict]]) -> pd.DataFrame:
    rows = []
    for sym, issues in issues_by_symbol.items():
        for i in issues:
            rows.append({"symbol": sym, **{k: (", ".join(v) if isinstance(v, list) else v) for k, v in i.items()}})
    return pd.DataFrame(rows, columns=["symbol", "level", "check", "count", "message", "dates"])
