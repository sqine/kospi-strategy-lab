"""
스마트 데이터 로더.
로컬 parquet 캐시를 확인하고 부족한 기간만 추가 다운로드.
데이터 소스: FinanceDataReader(OHLCV), yfinance(매크로), KIS(수급).
"""

import os
import pandas as pd
import datetime
import time

from src.shared.constants.paths import OHLCV_DIR


# ─── 지표 기반 warm-up 일수 계산 ──────────────────────────────────────────────

def calc_warmup_days(indicators: list[dict]) -> int:
    """
    Calendar days of history to load before the analysis window so every indicator
    has a full window on its first day (trading days from warmup_rows, ×1.6 for
    weekends and holidays, plus a margin).
    """
    from src.analysis.indicators import warmup_rows
    rows = warmup_rows(indicators) or 20
    return int(rows * 1.6) + 15


# ─── 로컬 캐시 날짜 범위 확인 ──────────────────────────────────────────────────

def _parquet_path(symbol: str) -> str:
    return os.path.join(OHLCV_DIR, f"{symbol}.parquet")


def _load_local(symbol: str) -> pd.DataFrame | None:
    """로컬 parquet 로드. 없으면 None."""
    path = _parquet_path(symbol)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index)
        return df.sort_index()
    except Exception:
        return None


def check_date_coverage(
    local_df: pd.DataFrame | None,
    need_start: datetime.date,
    need_end: datetime.date,
) -> list[tuple[str, str]]:
    """
    로컬 데이터에서 빠진 기간을 (start_str, end_str) 리스트로 반환.
    빈 리스트 = 데이터 충분.
    """
    if local_df is None or local_df.empty:
        return [(need_start.strftime("%Y-%m-%d"), need_end.strftime("%Y-%m-%d"))]

    data_start = local_df.index.min().date()
    data_end = local_df.index.max().date()

    gaps = []
    if need_start < data_start:
        gaps.append((
            need_start.strftime("%Y-%m-%d"),
            (data_start - datetime.timedelta(days=1)).strftime("%Y-%m-%d"),
        ))
    if need_end > data_end:
        gaps.append((
            (data_end + datetime.timedelta(days=1)).strftime("%Y-%m-%d"),
            need_end.strftime("%Y-%m-%d"),
        ))
    return gaps


# ─── 데이터 다운로드 ──────────────────────────────────────────────────────────

def _download_ohlcv_fdr(symbol: str, start: str, end: str) -> pd.DataFrame | None:
    """FinanceDataReader에서 OHLCV 다운로드."""
    try:
        import FinanceDataReader as fdr
        df = fdr.DataReader(symbol, start=start, end=end)
        if df is not None and not df.empty:
            df.index = pd.to_datetime(df.index)
            df.index.name = "Date"
            return df
    except Exception:
        pass
    return None


def download_ohlcv(symbol: str, start: str, end: str) -> pd.DataFrame | None:
    """OHLCV 다운로드. FinanceDataReader 사용."""
    return _download_ohlcv_fdr(symbol, start, end)


# ─── 스마트 로드 (캐시 확인 → 부족분 다운로드 → 병합 저장) ─────────────────────

OVERLAP_DAYS = 7            # calendar days re-downloaded before the last saved day
BASIS_TOLERANCE = 0.002     # relative close difference that signals a new adjustment basis
MARKET_CLOSE_KST = datetime.time(15, 40)


def _now_kst() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9)))


def drop_unfinished_today(df: pd.DataFrame, now: datetime.datetime | None = None) -> pd.DataFrame:
    """Drop today's row if the KRX session has not closed yet (it would be an intraday snapshot)."""
    if df is None or df.empty:
        return df
    now = now or _now_kst()
    if df.index.max().date() == now.date() and now.time() < MARKET_CLOSE_KST:
        return df[df.index.date != now.date()]
    return df


def merge_adjusted(local: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """
    Merge newly downloaded adjusted prices into the local history.
    Returns (merged, basis_changed). If overlapping days disagree (a split or other
    adjustment happened since the last download), the caller must re-download the
    whole history instead of using `merged`.
    """
    overlap = local.index.intersection(new.index)
    # the last local row may have been an intraday snapshot; compare the days before it
    overlap = overlap[overlap < local.index.max()] if len(overlap) > 1 else overlap
    if len(overlap):
        a = local.loc[overlap, "Close"].astype(float)
        b = new.loc[overlap, "Close"].astype(float)
        if ((a - b).abs() / b.abs()).max() > BASIS_TOLERANCE:
            return local, True
    merged = pd.concat([local, new])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged, False


def smart_load_ohlcv(
    symbol: str,
    start_date: datetime.date,
    end_date: datetime.date,
    *,
    warmup_days: int = 0,
    save_cache: bool = True,
) -> pd.DataFrame | None:
    """
    OHLCV smart load.
    1. Read the local parquet.
    2. Move start_date back by warmup_days.
    3. Download only the missing ranges; the range after the last saved day starts
       OVERLAP_DAYS earlier so recent rows are refreshed and the adjustment basis can
       be checked.
    4. If the basis changed (split etc.), re-download the full history.
    5. Never cache today's row before the market closes.
    """
    actual_start = start_date - datetime.timedelta(days=warmup_days)

    local_df = _load_local(symbol)
    gaps = check_date_coverage(local_df, actual_start, end_date)
    if local_df is not None and not local_df.empty and any(
            pd.Timestamp(g[0]) > local_df.index.max() for g in gaps):
        gaps = [(max(local_df.index.min(), local_df.index.max() - pd.Timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d"), g[1])
                if pd.Timestamp(g[0]) > local_df.index.max() else g for g in gaps]

    if not gaps:
        return local_df.loc[str(actual_start):str(end_date)]

    new_parts = []
    for gap_start, gap_end in gaps:
        part = download_ohlcv(symbol, gap_start, gap_end)
        if part is not None and not part.empty:
            new_parts.append(part)
        time.sleep(0.3)  # API rate limit 방지

    if not new_parts:
        return local_df.loc[str(actual_start):str(end_date)] if local_df is not None else None

    new_df = drop_unfinished_today(pd.concat(new_parts).sort_index())
    if local_df is not None and not local_df.empty:
        merged, basis_changed = merge_adjusted(local_df, new_df)
        if basis_changed:
            full_start = min(local_df.index.min().date(), actual_start).strftime("%Y-%m-%d")
            full = download_ohlcv(symbol, full_start, end_date.strftime("%Y-%m-%d"))
            merged = drop_unfinished_today(full.sort_index()) if full is not None else local_df
    else:
        merged = new_df
    merged = merged.copy()
    merged["Code"] = symbol

    if save_cache:
        os.makedirs(OHLCV_DIR, exist_ok=True)
        merged.to_parquet(_parquet_path(symbol))

    return merged.loc[str(actual_start):str(end_date)]


# ─── 배치 다운로드 (스크리너용) ────────────────────────────────────────────────

def batch_download_ohlcv(
    stock_list: list[dict],
    start_date: datetime.date,
    end_date: datetime.date,
    *,
    warmup_days: int = 0,
    progress_callback=None,
) -> dict[str, pd.DataFrame]:
    """
    여러 종목의 OHLCV를 스마트하게 배치 다운로드.
    progress_callback(current_idx, total, symbol, name, status) 형태로 진행률 알림.
    """
    results = {}
    total = len(stock_list)

    for i, stock in enumerate(stock_list):
        symbol = stock["Code"]
        name = stock.get("Name", symbol)

        try:
            df = smart_load_ohlcv(
                symbol, start_date, end_date, warmup_days=warmup_days
            )
            if df is not None and not df.empty:
                results[symbol] = df
                status = "ok"
            else:
                status = "empty"
        except Exception as e:
            status = f"error: {e}"

        if progress_callback:
            progress_callback(i + 1, total, symbol, name, status)

    return results
