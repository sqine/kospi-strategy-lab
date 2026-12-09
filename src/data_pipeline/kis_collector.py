import os
import requests
import json
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv
from tqdm import tqdm
import time

# .env 파일 로드
load_dotenv()

class KISClient:
    def __init__(self):
        self.app_key = os.getenv("KIS_APPKEY")
        self.app_secret = os.getenv("KIS_SECRET")
        self.mode = os.getenv("KIS_MODE", "paper")
        self.base_url = "https://openapi.koreainvestment.com:9443" if self.mode == "real" else "https://openapivts.koreainvestment.com:29443"
        self.access_token = None

    def get_access_token(self):
        token_cache = ".kis_token_cache.json"
        
        # 캐시된 토큰 확인
        if os.path.exists(token_cache):
            with open(token_cache, "r") as f:
                cache = json.load(f)
                # 만료 시간 확인 (단순히 20시간 정도로 설정 / 보통 24시간 유효)
                cache_time = datetime.fromisoformat(cache["timestamp"])
                if datetime.now() - cache_time < timedelta(hours=20):
                    self.access_token = cache["access_token"]
                    print("Using cached access token.")
                    return

        url = f"{self.base_url}/oauth2/tokenP"
        body = {
            "grant_type": "client_credentials",
            "appkey": self.app_key,
            "appsecret": self.app_secret
        }
        res = requests.post(url, data=json.dumps(body))
        if res.status_code == 200:
            self.access_token = res.json()["access_token"]
            # 캐시 저장
            with open(token_cache, "w") as f:
                json.dump({"access_token": self.access_token, "timestamp": datetime.now().isoformat()}, f)
            print("Access token acquired and cached.")
        else:
            print(f"Failed to get access token: {res.text}")
            raise Exception("Authentication failed")

    def test_connection(self):
        """
        현재가 조회 (FHKST01010100) 테스트
        """
        print(f"Testing connection to {self.base_url} (Mode: {self.mode})...")
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-price"
        headers = {
            "Content-Type": "application/json",
            "authorization": f"Bearer {self.access_token}",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": "FHKST01010100",
            "custtype": "P"
        }
        params = {
            "FID_COND_MRKT_DIV_CODE": "J",
            "FID_INPUT_ISCD": "005930"
        }
        res = requests.get(url, headers=headers, params=params)
        if res.status_code == 200:
            print("Connection test successful (Current Price fetched).")
        else:
            print(f"Connection test failed: {res.status_code} - {res.text}")

    def fetch_investor_data(self, symbol, start_date, end_date):
        """
        주식별 투자자 매매 추이 (FHKST01010900)
        FID_INPUT_DATE_1을 사용하여 과거 데이터로 페이징 처리
        """
        tr_id = "FHKST01010900"
        path = "/uapi/domestic-stock/v1/quotations/inquire-investor"
        url = f"{self.base_url}{path}"
        
        headers = {
            "Content-Type": "application/json",
            "authorization": f"Bearer {self.access_token}",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": tr_id,
            "custtype": "P"
        }
        
        all_dfs = []
        curr_date = end_date

        cols_map = {
            'stck_bsop_date': 'Date',
            'prsn_ntby_qty': 'Individual_Net_Buy_Qty',
            'frgn_ntby_qty': 'Foreign_Net_Buy_Qty',
            'orgn_ntby_qty': 'Institutional_Net_Buy_Qty',
            'prsn_ntby_tr_pbmn': 'Individual_Net_Buy_Amt',
            'frgn_ntby_tr_pbmn': 'Foreign_Net_Buy_Amt',
            'orgn_ntby_tr_pbmn': 'Institutional_Net_Buy_Amt',
            'prsn_shnu_vol': 'Individual_Buy_Qty',
            'frgn_shnu_vol': 'Foreign_Buy_Qty',
            'orgn_shnu_vol': 'Institutional_Buy_Qty',
            'prsn_seln_vol': 'Individual_Sell_Qty',
            'frgn_seln_vol': 'Foreign_Sell_Qty',
            'orgn_seln_vol': 'Institutional_Sell_Qty'
        }

        # KIS API는 FID_INPUT_DATE_1 기준 ~30거래일만 반환하므로
        # 윈도우 방식으로 반복 요청 (최대 1000회 = ~30000거래일)
        max_iterations = 1000
        empty_streak = 0

        for _ in range(max_iterations):
            if curr_date < start_date:
                break

            params = {
                "FID_COND_MRKT_DIV_CODE": "J",
                "FID_INPUT_ISCD": symbol,
                "FID_INPUT_DATE_1": curr_date
            }

            try:
                res = requests.get(url, headers=headers, params=params)
                if res.status_code != 200:
                    break

                data = res.json()
                if data.get('rt_cd') != '0':
                    break

                output = data.get('output', [])
                if not output:
                    empty_streak += 1
                    if empty_streak >= 3:
                        break  # 연속 3회 빈 응답이면 중단
                    # 비어있으면 30일 전으로 건너뛰기
                    curr_dt = datetime.strptime(curr_date, '%Y%m%d')
                    curr_date = (curr_dt - timedelta(days=30)).strftime('%Y%m%d')
                    time.sleep(0.1)
                    continue

                empty_streak = 0
                df_chunk = pd.DataFrame(output)
                df_chunk.columns = [c.lower() for c in df_chunk.columns]

                avail = {k: v for k, v in cols_map.items() if k in df_chunk.columns}
                if 'stck_bsop_date' not in avail:
                    break

                df_chunk = df_chunk[list(avail.keys())].rename(columns=avail)
                all_dfs.append(df_chunk)

                # 다음 윈도우: chunk에서 가장 오래된 날짜의 하루 전
                oldest_date_str = df_chunk['Date'].iloc[-1]
                if oldest_date_str <= start_date:
                    break

                oldest_dt = datetime.strptime(oldest_date_str, '%Y%m%d')
                curr_date = (oldest_dt - timedelta(days=1)).strftime('%Y%m%d')

                time.sleep(0.1)  # QPS 제약 방지

            except Exception as e:
                print(f"Error in loop for {symbol}: {e}")
                break
                
        if not all_dfs:
            return None
            
        df = pd.concat(all_dfs).drop_duplicates(subset=['Date'])
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date').sort_index()
        
        # 숫자 형변환
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        # 파생 지표
        if 'Individual_Buy_Qty' in df.columns and 'Individual_Sell_Qty' in df.columns:
            df['Individual_Vol'] = df['Individual_Buy_Qty'] + df['Individual_Sell_Qty']
            df['Foreign_Vol'] = df['Foreign_Buy_Qty'] + df['Foreign_Sell_Qty']
            df['Institutional_Vol'] = df['Institutional_Buy_Qty'] + df['Institutional_Sell_Qty']
            
        return df

def main():
    try:
        from src.data_pipeline.collector import MAJOR_KOSPI_STOCKS
    except ImportError:
        # Fallback if pythonpath not set
        MAJOR_KOSPI_STOCKS = [
            {"Name": "삼성전자", "Code": "005930"},
            {"Name": "SK하이닉스", "Code": "000660"},
            {"Name": "LG에너지솔루션", "Code": "373220"},
            {"Name": "삼성바이오로직스", "Code": "207940"},
            {"Name": "현대차", "Code": "005380"}
        ]

    client = KISClient()
    if not client.app_key or not client.app_secret:
        print("KIS API credentials not found in .env. Please fill them in.")
        return

    client.get_access_token()
    client.test_connection()
    
    data_dir = 'data/investor'
    os.makedirs(data_dir, exist_ok=True)
    
    end_date = datetime.now().strftime('%Y%m%d')
    start_date = (datetime.now() - timedelta(days=100)).strftime('%Y%m%d') # 최근 100일 (일일 API 제약 고려)
    
    print(f"Collecting investor data for {len(MAJOR_KOSPI_STOCKS)} stocks via KIS API...")
    
    for s in tqdm(MAJOR_KOSPI_STOCKS):
        symbol = s['Code']
        df = client.fetch_investor_data(symbol, start_date, end_date)
        if df is not None:
            df.to_parquet(f"{data_dir}/{symbol}_investor.parquet")
        time.sleep(0.1) # QPS 제약 방지

if __name__ == "__main__":
    main()
