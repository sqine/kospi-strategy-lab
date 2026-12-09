"""
Market screener engine — snapshot generation.
코스피 전종목 지원, 스마트 로컬 캐시, 지표 기반 자동 기간 설정.
"""

import os
import datetime
import pandas as pd

from src.analysis.indicators import calculate_indicators
from src.shared.constants.paths import OHLCV_DIR, SCREENER_SNAPSHOT_PATH
from src.data_pipeline.smart_loader import (
    calc_warmup_days,
    smart_load_ohlcv,
    batch_download_ohlcv,
)

# 기본 스크리너 지표 설정
SCREENER_INDICATORS = [
    {"id": "RSI_14", "type": "RSI", "period": 14},
    {"id": "MA_20", "type": "MA", "period": 20},
    {"id": "MA_60", "type": "MA", "period": 60},
    {"id": "MACD", "type": "MACD", "fast": 12, "slow": 26, "signal": 9},
    {"id": "BB", "type": "Bollinger", "period": 20, "num_std": 2},
]


def get_warmup_for_indicators(indicators: list[dict] | None = None) -> int:
    """
    지표 목록에서 필요한 warm-up 캘린더 일수를 계산.
    기본값: SCREENER_INDICATORS 사용.
    """
    inds = indicators or SCREENER_INDICATORS
    return calc_warmup_days(inds)


def update_screener_snapshot(
    stock_list: list[dict] | None = None,
    indicators: list[dict] | None = None,
    analysis_days: int = 7,
    output_path: str = SCREENER_SNAPSHOT_PATH,
    progress_callback=None,
) -> bool:
    """
    전종목 스크리너 스냅샷 생성.

    Parameters
    ----------
    stock_list : 종목 목록 [{"Code": "005930", "Name": "삼성전자"}, ...]
                 None이면 로컬 캐시된 종목 목록 사용
    indicators : 지표 설정. None이면 SCREENER_INDICATORS 사용
    analysis_days : 분석 기간 (일). 기본 7일 (warm-up은 자동 추가)
    output_path : 스냅샷 저장 경로
    progress_callback : (current, total, symbol, name, status) 콜백
    """
    inds = indicators or SCREENER_INDICATORS
    warmup = calc_warmup_days(inds)

    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=analysis_days)

    # 종목 목록 결정
    if stock_list is None:
        stock_list = _get_stock_list_from_local()

    if not stock_list:
        return False

    snapshot_data = []
    total = len(stock_list)

    for i, stock in enumerate(stock_list):
        symbol = stock["Code"]
        name = stock.get("Name", symbol)

        try:
            df = smart_load_ohlcv(
                symbol, start_date, end_date, warmup_days=warmup
            )

            if df is None or df.empty or len(df) < 5:
                status = "skip (insufficient data)"
                if progress_callback:
                    progress_callback(i + 1, total, symbol, name, status)
                continue

            # 지표 계산
            df_ind = calculate_indicators(df, inds)

            # 등락률
            df_ind["Pct_Change_1D"] = df_ind["Close"].pct_change(1) * 100
            df_ind["Pct_Change_5D"] = df_ind["Close"].pct_change(5) * 100

            # 최신 행
            latest = df_ind.iloc[-1:].copy()
            # Code / Name / Sector 항상 덮어쓰기 (누락 방지)
            latest["Code"] = symbol
            latest["Name"] = name
            latest["Sector"] = stock.get("Sector", "")

            snapshot_data.append(latest)
            status = "ok"

        except Exception as e:
            status = f"error: {e}"

        if progress_callback:
            progress_callback(i + 1, total, symbol, name, status)

    if snapshot_data:
        full_snapshot = pd.concat(snapshot_data, ignore_index=False)
        full_snapshot["Snapshot_Date"] = full_snapshot.index

        # Code/Name이 비어있는 행 제거
        full_snapshot = full_snapshot.dropna(subset=["Code", "Name"])
        full_snapshot = full_snapshot[
            (full_snapshot["Code"].astype(str).str.strip() != "")
            & (full_snapshot["Name"].astype(str).str.strip() != "")
        ]

        if full_snapshot.empty:
            return False

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        full_snapshot.to_parquet(output_path)
        return True

    return False


def _get_stock_list_from_local() -> list[dict]:
    """
    로컬 OHLCV 디렉토리에 있는 종목 코드로 목록 생성.
    종목명은 parquet 파일 내 Name 컬럼에서 추출 시도.
    KOSPI 종목 목록(캐시/온라인)에서 섹터 정보를 매칭한다.
    """
    if not os.path.exists(OHLCV_DIR):
        return []

    # 섹터 매핑: KOSPI 종목 목록 또는 하드코딩 fallback에서 가져옴
    sector_map = {}
    try:
        from src.data_pipeline.stock_universe import load_kospi_stocks
        kospi_df = load_kospi_stocks()
        if not kospi_df.empty and "Sector" in kospi_df.columns:
            for _, row in kospi_df.iterrows():
                sector_map[str(row["Code"])] = str(row.get("Sector", ""))
    except Exception:
        pass
    # fallback: MAJOR_KOSPI_STOCKS
    if not sector_map:
        try:
            from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
            for s in MAJOR_KOSPI_STOCKS:
                sector_map[s["Code"]] = s.get("Sector", "")
        except Exception:
            pass

    stock_list = []
    for fname in os.listdir(OHLCV_DIR):
        if fname.endswith(".parquet"):
            code = fname.replace(".parquet", "")
            name = code
            try:
                df = pd.read_parquet(os.path.join(OHLCV_DIR, fname), columns=["Name"])
                if "Name" in df.columns and not df.empty:
                    name = df["Name"].iloc[0]
            except Exception:
                pass
            stock_list.append({
                "Code": code,
                "Name": name,
                "Sector": sector_map.get(code, ""),
            })

    return stock_list


if __name__ == "__main__":
    update_screener_snapshot()
