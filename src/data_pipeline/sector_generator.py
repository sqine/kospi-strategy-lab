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

def generate_sector_indices():
    """섹터별 지수를 계산하고 파일로 저장"""
    ohlcv_dir = 'data/ohlcv'
    sector_dir = 'data/sectors'
    os.makedirs(sector_dir, exist_ok=True)
    
    sector_groups = {}
    
    for stock in MAJOR_KOSPI_STOCKS:
        path = f"{ohlcv_dir}/{stock['Code']}.parquet"
        if os.path.exists(path):
            df = pd.read_parquet(path)
            # 기준일(첫날) 대비 수익률 계산 (Normalization)
            norm_price = (df['Close'] / df['Close'].iloc[0]) * 100
            
            sector = stock['Sector']
            if sector not in sector_groups:
                sector_groups[sector] = []
            sector_groups[sector].append(norm_price)
            
    for sector, series_list in sector_groups.items():
        # 섹터 내 종목들의 평균 수익률을 섹터 지수로 정의
        sector_idx = pd.concat(series_list, axis=1).mean(axis=1)
        sector_df = pd.DataFrame({'Close': sector_idx})
        
        # 파일명 산정 (슬래시 제거)
        safe_name = sector.replace('/', '_')
        sector_df.to_parquet(f"{sector_dir}/{safe_name}.parquet")
        print(f"Sector indices for {sector} saved as {safe_name}.parquet")

if __name__ == "__main__":
    generate_sector_indices()
