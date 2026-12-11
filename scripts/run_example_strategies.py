"""
Run every example strategy (data/config/strategies/ex*.json) on Samsung Electronics
and SK hynix with the app's default settings, and write a summary table.

Usage (from the project root, after collecting OHLCV for 005930 and 000660):
    python scripts/run_example_strategies.py
Output: results/example_strategies/summary.csv and summary.md
"""

import glob
import json
import os
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.entities.strategy.engine import (  # noqa: E402
    backtest, backtest_kwargs_from_strategy, prepare_strategy_data,
)

STOCKS = {"005930": "Samsung Electronics", "000660": "SK hynix"}
START, END = "2023-01-01", "2026-03-13"
INITIAL_CASH = 10_000_000
OUT = ROOT / "results" / "example_strategies"


def main():
    rows = []
    data = {code: prepare_strategy_data(code, START, END)[0] for code in STOCKS}
    for path in sorted(glob.glob("data/config/strategies/ex*.json")):
        s = json.load(open(path, encoding="utf-8"))
        kw = backtest_kwargs_from_strategy(
            s, initial_cash=INITIAL_CASH,
            commission_rate=s.get("commission_rate"), sell_tax_rate=s.get("sell_tax_rate"),
            execution=s.get("execution"),
        )
        for code, name in STOCKS.items():
            m = backtest(data[code], s.get("buy_signal"), s.get("sell_signal"), **kw)["metrics"]
            rows.append({
                "strategy": Path(path).stem, "name": s["name"], "stock": name,
                "return_pct": m["total_return"], "cagr_pct": m["cagr"], "mdd_pct": m["max_drawdown"],
                "sharpe": m["sharpe"], "exits": m["n_exits"], "win_rate_pct": m["win_rate"],
                "exposure_pct": m["exposure_pct"], "costs_krw": m["total_fees"] + m["total_taxes"],
            })
    # buy & hold reference
    for code, name in STOCKS.items():
        m = backtest(data[code], None, None, initial_cash=INITIAL_CASH, buy_mode="dca", dca_freq="monthly",
                     dca_use_amount=True, dca_qty_or_amount=INITIAL_CASH)["metrics"]
        rows.append({"strategy": "buy_and_hold", "name": "Buy & hold (all-in on day one)", "stock": name,
                     "return_pct": m["total_return"], "cagr_pct": m["cagr"], "mdd_pct": m["max_drawdown"],
                     "sharpe": m["sharpe"], "exits": m["n_exits"], "win_rate_pct": m["win_rate"],
                     "exposure_pct": m["exposure_pct"], "costs_krw": m["total_fees"] + m["total_taxes"]})

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "summary.csv", index=False)
    (OUT / "summary.md").write_text(df.to_markdown(index=False))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
