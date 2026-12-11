import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
from src.data_pipeline.kis_collector import KISClient
from src.data_pipeline.collector import MAJOR_KOSPI_STOCKS
import time

def sync_investor_data(symbol, force_start_date=None):
    """
    로컬 데이터를 로드하고, 부족한 기간만 API에서 수집하여 업데이트함.
    """
    data_dir = 'data/investor'
    os.makedirs(data_dir, exist_ok=True)
    file_path = f"{data_dir}/{symbol}_investor.parquet"
    
    existing_df = None
    if os.path.exists(file_path):
        try:
            existing_df = pd.read_parquet(file_path)
            existing_df.index = pd.to_datetime(existing_df.index)
        except Exception as e:
            print(f"Error loading existing data for {symbol}: {e}")
            
    # 수집 목표 종료일
    end_date = datetime.now().strftime('%Y%m%d')
    
    # 수집 목표 시작일 설정
    if force_start_date:
        start_date = force_start_date
    elif existing_df is not None and not existing_df.empty:
        # 마지막 날짜의 하루 뒤부터 수집 시도 (중복 방지를 위해 하루 전부터 하는 경우도 있음)
        last_date = existing_df.index.max()
        # 이미 최신이면 스킵
        if last_date.date() >= datetime.now().date() - timedelta(days=1):
            print(f"Data for {symbol} is already up to date ({last_date.date()})")
            return existing_df
        start_date = (last_date - timedelta(days=1)).strftime('%Y%m%d') # 약간 중복되게 가져와서 merge
    else:
        # 데이터가 아예 없으면 기본 5년치
        start_date = (datetime.now() - timedelta(days=1825)).strftime('%Y%m%d')

    print(f"Syncing investor data for {symbol}: {start_date} ~ {end_date}")
    
    # KIS API를 통해 수집
    new_df = None
    client = KISClient()
    try:
        client.get_access_token()
        new_df = client.fetch_investor_data(symbol, start_date, end_date)
    except Exception as e:
        print(f"KIS API collection failed during sync for {symbol}: {e}")

    # KIS API 및 가상 데이터 모두 실패 시
    if new_df is None:
        return existing_df

    # 기존 데이터와 병합
    if existing_df is not None:
        combined_df = pd.concat([existing_df, new_df])
        # 인덱스 중복 제거 (최신 데이터가 우선)
        combined_df = combined_df[~combined_df.index.duplicated(keep='last')].sort_index()
    else:
        combined_df = new_df.sort_index()
    
    # 저장
    combined_df.to_parquet(file_path)
    return combined_df

def collect_investor_data(symbol, start_date=None, end_date=None):
    """
    기존 호환성을 유지하면서 sync_investor_data를 호출함.
    """
    return sync_investor_data(symbol, force_start_date=start_date)

def main():
    print(f"Syncing investor data for {len(MAJOR_KOSPI_STOCKS)} stocks...")
    for s in MAJOR_KOSPI_STOCKS:
        symbol = s['Code']
        print(f"Processing {s['Name']} ({symbol})...")
        sync_investor_data(symbol)
        time.sleep(0.2)
            
if __name__ == "__main__":
    main()
