"""
KOSPI 전종목 목록 관리.
FinanceDataReader에서 가져오거나 로컬 캐시 사용.
"""

import os
import pandas as pd
import datetime

from src.shared.constants.paths import KOSPI_STOCKS_CACHE_PATH


def fetch_kospi_stocks() -> pd.DataFrame:
    """
    온라인에서 KOSPI 종목 목록을 가져온다.
    FinanceDataReader 사용.
    반환 DataFrame columns: Code, Name, Sector(optional), Market
    """
    df = _try_fdr()
    if df is not None and not df.empty:
        return df

    return pd.DataFrame(columns=["Code", "Name", "Sector", "Market"])


def _try_fdr() -> pd.DataFrame | None:
    try:
        import FinanceDataReader as fdr

        df = fdr.StockListing("KOSPI")
        if df is not None and not df.empty:
            # FDR 컬럼명 정규화
            col_map = {}
            for c in df.columns:
                cl = c.lower()
                if cl in ("code", "symbol", "ticker", "isu_srt_cd"):
                    col_map[c] = "Code"
                elif cl in ("name", "isu_abbrv", "종목명"):
                    col_map[c] = "Name"
                elif cl in ("sector", "업종명"):
                    col_map[c] = "Sector"
            df = df.rename(columns=col_map)
            for col in ["Code", "Name", "Sector"]:
                if col not in df.columns:
                    df[col] = ""
            df["Market"] = "KOSPI"
            return df[["Code", "Name", "Sector", "Market"]].reset_index(drop=True)
    except Exception:
        pass
    return None


def save_kospi_stocks(df: pd.DataFrame) -> None:
    """종목 목록을 로컬 캐시에 저장."""
    os.makedirs(os.path.dirname(KOSPI_STOCKS_CACHE_PATH), exist_ok=True)
    df.to_parquet(KOSPI_STOCKS_CACHE_PATH, index=False)


def load_kospi_stocks(force_refresh: bool = False) -> pd.DataFrame:
    """
    KOSPI 종목 목록 로드.
    1. force_refresh=True 면 온라인에서 새로 가져옴
    2. 로컬 캐시가 있으면 사용 (7일 이내)
    3. 없으면 온라인 시도 → 실패 시 MAJOR_KOSPI_STOCKS fallback
    """
    cache_ok = False
    if not force_refresh and os.path.exists(KOSPI_STOCKS_CACHE_PATH):
        age_days = (
            datetime.datetime.now().timestamp() - os.path.getmtime(KOSPI_STOCKS_CACHE_PATH)
        ) / 86400
        if age_days < 7:
            cache_ok = True

    if cache_ok:
        try:
            return pd.read_parquet(KOSPI_STOCKS_CACHE_PATH)
        except Exception:
            pass

    # 온라인 시도
    df = fetch_kospi_stocks()
    if not df.empty:
        save_kospi_stocks(df)
        return df

    # 캐시가 오래됐더라도 있으면 사용
    if os.path.exists(KOSPI_STOCKS_CACHE_PATH):
        try:
            return pd.read_parquet(KOSPI_STOCKS_CACHE_PATH)
        except Exception:
            pass

    # 최종 fallback: MAJOR_KOSPI_STOCKS
    from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
    return pd.DataFrame(MAJOR_KOSPI_STOCKS)
