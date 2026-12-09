import pandas as pd
import numpy as np
import os
import glob

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return macd, signal_line

def generate_technical_features(df):
    """
    OHLCV 데이터프레임에 기술적 지표 추가
    """
    df = df.copy()
    # 1. 이동평균선
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA60'] = df['Close'].rolling(window=60).mean()
    df['MA120'] = df['Close'].rolling(window=120).mean()
    
    # 2. 이격도 (Disparity)
    df['Disparity5'] = df['Close'] / df['MA5']
    df['Disparity20'] = df['Close'] / df['MA20']
    
    # 3. RSI
    df['RSI14'] = calculate_rsi(df['Close'], 14)
    
    # 4. MACD
    macd, signal = calculate_macd(df['Close'])
    df['MACD'] = macd
    df['MACD_Signal'] = signal
    df['MACD_Hist'] = macd - signal
    
    # 5. 수익률 (Returns)
    df['Return_Daily'] = df['Close'].pct_change()
    df['Return_Weekly'] = df['Close'].pct_change(periods=5)
    
    # 6. 거래량 변화
    df['Vol_MA5'] = df['Volume'].rolling(window=5).mean()
    df['Vol_Ratio'] = df['Volume'] / df['Vol_MA5']
    
    return df

def process_all_stocks():
    raw_data_dir = 'data/ohlcv'
    output_dir = 'data/features'
    os.makedirs(output_dir, exist_ok=True)
    
    files = glob.glob(f"{raw_data_dir}/*.parquet")
    print(f"Processing technical features for {len(files)} stocks...")
    
    for file in files:
        symbol = os.path.basename(file).split('.')[0]
        try:
            df = pd.read_parquet(file)
            df_features = generate_technical_features(df)
            
            # 결측치 제거 (지표 계산에 필요한 초기 기간 제외)
            df_features = df_features.dropna()
            
            output_file = f"{output_dir}/{symbol}_tech.parquet"
            df_features.to_parquet(output_file)
        except Exception as e:
            print(f"Error processing {symbol}: {e}")

if __name__ == "__main__":
    process_all_stocks()
    print("Technical feature engineering completed.")
