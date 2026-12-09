"""
Scenario simulator — KNN-based analogue finding.
Moved from src/model/simulator.py.
"""

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
import os
import glob


class ScenarioSimulator:
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def find_analogues(self, current_state, historical_df, feature_cols):
        X = historical_df[feature_cols].dropna()
        if len(X) < self.n_neighbors:
            return None
        knn = NearestNeighbors(n_neighbors=self.n_neighbors)
        knn.fit(X)
        distances, indices = knn.kneighbors([current_state])
        return X.index[indices[0]]

    def calculate_expected_delta(self, historical_df, analogue_indices, horizon=5):
        returns = []
        for idx in analogue_indices:
            try:
                loc = historical_df.index.get_loc(idx)
                if loc + horizon < len(historical_df):
                    future_price = historical_df.iloc[loc + horizon]['Close']
                    current_price = historical_df.iloc[loc]['Close']
                    ret = (future_price - current_price) / current_price
                    returns.append(ret)
            except Exception:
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

        current_state = df[feature_cols].iloc[-1].values
        historical_df = df.iloc[:-5]
        analogues = simulator.find_analogues(current_state, historical_df, feature_cols)

        if analogues is not None:
            expected_return, std_dev = simulator.calculate_expected_delta(historical_df, analogues)
            final_projections.append({
                'Symbol': symbol,
                'Expected_Return_Weekly': expected_return,
                'Risk_Std': std_dev,
                'Confidence': 1.0 / (std_dev + 0.01)
            })

    df_sim = pd.DataFrame(final_projections)
    df_sim.to_csv(f"{output_dir}/expected_returns.csv", index=False)
    print("Simulation completed.")


if __name__ == "__main__":
    run_simulations_all_stocks()
