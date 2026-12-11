import pandas as pd
import os
import glob

# Constants from dashboard (simplified or imported if possible)
MAJOR_KOSPI_STOCKS = [
    {'Code': '005930', 'Name': '삼성전자', 'Sector': 'Semiconductor'},
    {'Code': '000660', 'Name': 'SK하이닉스', 'Sector': 'Semiconductor'},
    {'Code': '005935', 'Name': '삼성전자우', 'Sector': 'Semiconductor'},
    {'Code': '373220', 'Name': 'LG에너지솔루션', 'Sector': 'Energy/Battery'},
    {'Code': '006400', 'Name': '삼성SDI', 'Sector': 'Energy/Battery'},
    {'Code': '051910', 'Name': 'LG화학', 'Sector': 'Energy/Battery'},
    {'Code': '003670', 'Name': '포스코퓨처엠', 'Sector': 'Energy/Battery'},
    {'Code': '207940', 'Name': '삼성바이오로직스', 'Sector': 'Bio/Healthcare'},
    {'Code': '068270', 'Name': '셀트리온', 'Sector': 'Bio/Healthcare'},
    {'Code': '005380', 'Name': '현대차', 'Sector': 'Automotive'},
    {'Code': '000270', 'Name': '기아', 'Sector': 'Automotive'},
    {'Code': '012330', 'Name': '현대모비스', 'Sector': 'Automotive'},
    {'Code': '032830', 'Name': '삼성생명', 'Sector': 'Finance'},
    {'Code': '000810', 'Name': '삼성화재', 'Sector': 'Finance'},
    {'Code': '086790', 'Name': '하나금융지주', 'Sector': 'Finance'},
    {'Code': '138040', 'Name': '메리츠금융지주', 'Sector': 'Finance'},
    {'Code': '035420', 'Name': 'NAVER', 'Sector': 'Platform/Tech'},
    {'Code': '035720', 'Name': '카카오', 'Sector': 'Platform/Tech'},
    {'Code': '018260', 'Name': '삼성에스디에스', 'Sector': 'Platform/Tech'},
    {'Code': '066570', 'Name': 'LG전자', 'Sector': 'IT/Hardware'},
    {'Code': '005490', 'Name': 'POSCO홀딩스', 'Sector': 'Materials/Steel'},
    {'Code': '010130', 'Name': '고려아연', 'Sector': 'Materials/Steel'},
    {'Code': '000720', 'Name': '현대건설', 'Sector': 'Construction'},
    {'Code': '011200', 'Name': 'HMM', 'Sector': 'Logistics/Trading'},
    {'Code': '047050', 'Name': '포스코인터내셔널', 'Sector': 'Logistics/Trading'},
    {'Code': '015760', 'Name': '한국전력', 'Sector': 'Utilities'},
    {'Code': '033780', 'Name': 'KT&G', 'Sector': 'Consumer/Others'},
    {'Code': '003550', 'Name': 'LG', 'Sector': 'Consumer/Others'},
    {'Code': '034730', 'Name': 'SK', 'Sector': 'Consumer/Others'},
    {'Code': '028260', 'Name': '삼성물산', 'Sector': 'Consumer/Others'}
]

def sector_index(closes: dict) -> pd.Series:
    """
    Equal-weight sector index from member closes: each day's index return is the
    average return of the members that traded on both that day and the previous one,
    chained from 100. A stock only counts from its first trading day, so a later
    listing does not distort earlier history (the old method averaged price levels
    normalised to each stock's own first day).
    """
    prices = pd.concat(closes, axis=1).sort_index()
    prices = prices.where(prices > 0)
    rets = prices.pct_change(fill_method=None)
    daily = rets.mean(axis=1, skipna=True).fillna(0.0)
    daily.iloc[0] = 0.0
    return 100 * (1 + daily).cumprod()


def generate_sector_indices():
    """섹터별 지수를 계산하고 파일로 저장 (구성 종목 일별 수익률의 동일가중 평균을 누적)"""
    ohlcv_dir = 'data/ohlcv'
    sector_dir = 'data/sectors'
    os.makedirs(sector_dir, exist_ok=True)

    groups = {}
    for stock in MAJOR_KOSPI_STOCKS:
        path = f"{ohlcv_dir}/{stock['Code']}.parquet"
        if os.path.exists(path):
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index)
            groups.setdefault(stock['Sector'], {})[stock['Code']] = df['Close'].astype(float)

    for sector, closes in groups.items():
        idx = sector_index(closes)
        members = pd.concat(closes, axis=1).notna().sum(axis=1).reindex(idx.index)
        safe_name = sector.replace('/', '_')
        pd.DataFrame({'Close': idx, 'Members': members}).to_parquet(f"{sector_dir}/{safe_name}.parquet")
        print(f"{sector}: {len(closes)} stocks -> {safe_name}.parquet")


if __name__ == "__main__":
    generate_sector_indices()
