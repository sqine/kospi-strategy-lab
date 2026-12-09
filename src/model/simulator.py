import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
import os
import glob

class ScenarioSimulator:
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def find_analogues(self, current_state, historical_df, feature_cols):
        """
        현재 상태와 유사한 과거 시나리오들을 찾음
        """
        X = historical_df[feature_cols].dropna()
        if len(X) < self.n_neighbors:
            return None
            
        knn = NearestNeighbors(n_neighbors=self.n_neighbors)
        knn.fit(X)
        
        # current_state: 1D array of features
        distances, indices = knn.kneighbors([current_state])
        
        # 유사 시점의 인덱스 반환
        return X.index[indices[0]]

    def calculate_expected_delta(self, historical_df, analogue_indices, horizon=5):
        """
        유사 시점들의 이후 N일간(horizon) 수익률을 기반으로 기댓값 산출
        """
        returns = []
        for idx in analogue_indices:
            try:
                # 해당 시점 이후의 수익률 확인
                # historical_df에서 idx 이후의 5영업일 데이터 확인
                loc = historical_df.index.get_loc(idx)
                if loc + horizon < len(historical_df):
                    future_price = historical_df.iloc[loc + horizon]['Close']
                    current_price = historical_df.iloc[loc]['Close']
                    ret = (future_price - current_price) / current_price
                    returns.append(ret)
            except:
                continue
        
        if not returns:
            return 0.0
            
        return np.mean(returns), np.std(returns)

def run_simulations_all_stocks():
    feature_dir = 'data/features'
    output_dir = 'data/simulation'
    os.makedirs(output_dir, exist_ok=True)
    
    files = glob.glob(f"{feature_dir}/*_tech.parquet")
    feature_cols = ['RSI14', 'MACD_Hist', 'Vol_Ratio', 'Disparity20']
    
    simulator = ScenarioSimulator(n_neighbors=10)
    final_projections = []
    
    for file in files:
        symbol = os.path.basename(file).split('_')[0]
        df = pd.read_parquet(file)
        
        if df.empty or len(df) < 100:
            continue
            
        # 가장 최근 상태 (T)
        current_state = df[feature_cols].iloc[-1].values
        
        # 과거 데이터 (T - 5 까지) - Look-ahead bias 방지
        historical_df = df.iloc[:-5] 
        
        analogues = simulator.find_analogues(current_state, historical_df, feature_cols)
        
        if analogues is not None:
            expected_return, std_dev = simulator.calculate_expected_delta(historical_df, analogues)
            
            final_projections.append({
                'Symbol': symbol,
                'Expected_Return_Weekly': expected_return,
                'Risk_Std': std_dev,
                'Confidence': 1.0 / (std_dev + 0.01) # 단순 신뢰도 지표
            })
            
    df_sim = pd.DataFrame(final_projections)
    df_sim.to_csv(f"{output_dir}/expected_returns.csv", index=False)
    print("Simulation completed.")

if __name__ == "__main__":
    run_simulations_all_stocks()
