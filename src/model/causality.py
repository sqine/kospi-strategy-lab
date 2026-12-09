import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests
import os
import glob

class CausalityAnalyzer:
    def __init__(self, max_lag=5):
        self.max_lag = max_lag

    def test_granger_causality(self, df, column_x, column_y):
        """
        column_x가 column_y의 원인인지 검정 (Granger Causality)
        """
        # 데이터 정합성 확인
        data = df[[column_y, column_x]].dropna()
        if len(data) < self.max_lag * 2:
            return None
            
        try:
            # grangercausalitytests returns a dictionary
            results = grangercausalitytests(data, maxlag=self.max_lag, verbose=False)
            
            # 최소 p-value를 찾음 (유의수준 0.05 이하인 경우 인과관계가 있다고 판단)
            min_p_value = 1.0
            for lag in range(1, self.max_lag + 1):
                p_value = results[lag][0]['ssr_ftest'][1]
                if p_value < min_p_value:
                    min_p_value = p_value
            
            return min_p_value
        except Exception as e:
            print(f"Error testing causality for {column_x} -> {column_y}: {e}")
            return None

def analyze_all_stocks():
    feature_dir = 'data/features'
    output_dir = 'data/analysis'
    os.makedirs(output_dir, exist_ok=True)
    
    files = glob.glob(f"{feature_dir}/*_tech.parquet")
    analyzer = CausalityAnalyzer(max_lag=10)
    
    summary_results = []
    
    for file in files:
        symbol = os.path.basename(file).split('_')[0]
        df = pd.read_parquet(file)
        
        # 주가 변화량(Return_Daily)을 종속변수로 설정
        target = 'Return_Daily'
        potential_causes = ['RSI14', 'MACD_Hist', 'Vol_Ratio', 'Disparity20']
        
        causality_scores = {}
        for cause in potential_causes:
            p_val = analyzer.test_granger_causality(df, cause, target)
            causality_scores[cause] = p_val
            
        causality_scores['Symbol'] = symbol
        summary_results.append(causality_scores)
        
    df_results = pd.DataFrame(summary_results)
    df_results.to_csv(f"{output_dir}/causality_summary.csv", index=False)
    print("Causality analysis completed.")

if __name__ == "__main__":
    analyze_all_stocks()
