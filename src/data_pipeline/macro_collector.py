import pandas as pd
import os
import json
from datetime import datetime, timedelta
import pandas_datareader.data as web
import yfinance as yf

CONFIG_PATH = 'data/config/macro_settings.json'

def load_macro_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding='utf-8') as f:
            return json.load(f)
    return {"active_indicators": [], "library": []}

def collect_macro_data(progress_callback=None):
    """
    macro_settings.json에 설정된 지표들을 동적으로 수집
    """
    data_dir = 'data/macro'
    os.makedirs(data_dir, exist_ok=True)
    
    config = load_macro_config()
    active_indicators = config.get("active_indicators", [])
    
    if not active_indicators:
        print("No active indicators configured in macro_settings.json")
        return

    total = len(active_indicators)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365 * 20)
    start_str = start_date.strftime('%Y-%m-%d')
    end_str = end_date.strftime('%Y-%m-%d')
    
    print(f"Collecting {total} active macro indicators...")
    failed_indicators = []
    
    for i, ind in enumerate(active_indicators):
        name = ind['id']
        symbol = ind['symbol']
        source = ind['source']
        
        if progress_callback:
            progress_callback(i, total, ind['name'])
            
        try:
            success = False
            if source == 'yfinance':
                data = yf.download(symbol, start=start_str, end=end_str)
                if not data.empty:
                    if isinstance(data.columns, pd.MultiIndex):
                        data.columns = data.columns.get_level_values(0)
                    
                    data = data[['Close']].copy()
                    data.columns = ['Value']
                    data.index = pd.to_datetime(data.index)
                    data.to_parquet(f"{data_dir}/{name}.parquet")
                    print(f"[yfinance] {name} ({symbol}) collected.")
                    success = True
                else:
                    print(f"[yfinance] No data for {name} ({symbol})")
                    
            elif source == 'fred':
                df = web.DataReader(symbol, 'fred', start_date, end_date)
                if df is not None and not df.empty:
                    df.columns = ['Value']
                    df.index = pd.to_datetime(df.index)
                    df.to_parquet(f"{data_dir}/{name}.parquet")
                    print(f"[FRED] {name} ({symbol}) collected.")
                    success = True
                else:
                    print(f"[FRED] No data for {name} ({symbol})")
            
            if not success:
                failed_indicators.append(ind['name'])
                    
        except Exception as e:
            print(f"Error collecting {name} ({symbol}) via {source}: {e}")
            failed_indicators.append(ind['name'])
    
    if progress_callback:
        progress_callback(total, total, "완료")
        
    return failed_indicators

if __name__ == "__main__":
    collect_macro_data()
