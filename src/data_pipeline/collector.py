import FinanceDataReader as fdr
import pandas as pd
import os
from datetime import datetime, timedelta
from tqdm import tqdm
import time
from src.analysis.screener_engine import update_screener_snapshot

# 데이터 수집 이슈로 인해 주요 대형주 리스트를 우선 사용 (나중에 전체 KOSPI 100으로 확장)
MAJOR_KOSPI_STOCKS = [
    {'Code': '005930', 'Name': '삼성전자'}, {'Code': '000660', 'Name': 'SK하이닉스'},
    {'Code': '373220', 'Name': 'LG에너지솔루션'}, {'Code': '207940', 'Name': '삼성바이오로직스'},
    {'Code': '005380', 'Name': '현대차'}, {'Code': '000270', 'Name': '기아'},
    {'Code': '068270', 'Name': '셀트리온'}, {'Code': '005490', 'Name': 'POSCO홀딩스'},
    {'Code': '035420', 'Name': 'NAVER'}, {'Code': '006400', 'Name': '삼성SDI'},
    {'Code': '051910', 'Name': 'LG화학'}, {'Code': '035720', 'Name': '카카오'},
    {'Code': '003670', 'Name': '포스코퓨처엠'}, {'Code': '012330', 'Name': '현대모비스'},
    {'Code': '032830', 'Name': '삼성생명'}, {'Code': '000810', 'Name': '삼성화재'},
    {'Code': '015760', 'Name': '한국전력'}, {'Code': '033780', 'Name': 'KT&G'},
    {'Code': '086790', 'Name': '하나금융지주'}, {'Code': '003550', 'Name': 'LG'},
    {'Code': '066570', 'Name': 'LG전자'}, {'Code': '000720', 'Name': '현대건설'},
    {'Code': '138040', 'Name': '메리츠금융지주'}, {'Code': '005935', 'Name': '삼성전자우'},
    {'Code': '010130', 'Name': '고려아연'}, {'Code': '011200', 'Name': 'HMM'},
    {'Code': '047050', 'Name': '포스코인터내셔널'}, {'Code': '034730', 'Name': 'SK'},
    {'Code': '018260', 'Name': '삼성에스디에스'}, {'Code': '028260', 'Name': '삼성물산'}
]

def collect_ohlcv_data(stock_list, years=20):
    """
    지정된 종목들의 OHLCV 데이터를 수집하여 저장
    """
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=365 * years)).strftime('%Y-%m-%d')
    
    data_dir = 'data/ohlcv'
    os.makedirs(data_dir, exist_ok=True)
    
    print(f"Collecting OHLCV data from {start_date} to {end_date} using FinanceDataReader...")
    
    for stock in tqdm(stock_list, desc="Downloading OHLCV"):
        symbol = stock['Code']
        name = stock['Name']
        
        try:
            df = fdr.DataReader(symbol, start=start_date, end=end_date)
            if not df.empty:
                df.index = pd.to_datetime(df.index)
                df.index.name = 'Date'
                df['Code'] = symbol
                df['Name'] = name
                filename = f"{data_dir}/{symbol}.parquet"
                df.to_parquet(filename)
                time.sleep(0.5)
        except Exception as e:
            print(f"Error fetching OHLCV for {name} ({symbol}): {e}")

if __name__ == "__main__":
    # 1. 종목 리스트 확보
    df_list = pd.DataFrame(MAJOR_KOSPI_STOCKS)
    os.makedirs('data', exist_ok=True)
    df_list.to_csv('data/kospi_100_list.csv', index=False)
    print(f"Using major stocks list for initial development. Total: {len(df_list)} stocks.")
    
    # 2. 데이터 수집
    collect_ohlcv_data(MAJOR_KOSPI_STOCKS)
    
    # 3. 스크리너 스냅샷 업데이트
    print("Updating screener snapshot...")
    update_screener_snapshot()
    
    print("Data collection completed.")
