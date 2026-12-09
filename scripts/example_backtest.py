"""
Reproducible example backtest for the README.

Runs the engine the Strategy Builder page uses (src.entities.strategy.engine.backtest)
on one strategy, two ways: the app's defaults (next-day open, fees and tax) and
same-day close without costs (how the engine worked before), plus buy & hold.

Usage (from the project root, after collecting data/ohlcv/005930.parquet):
    python scripts/example_backtest.py
Outputs: results/example_backtest/{metrics.json, trades.csv, equity.csv, equity.png}
"""

import json
import os
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)                      # loaders use paths relative to the project root
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.entities.strategy.engine import backtest, prepare_strategy_data  # noqa: E402

TICKER, NAME = "005930", "Samsung Electronics"
START, END = "2023-01-01", "2026-03-13"
INITIAL_CASH = 10_000_000          # KRW

# Bollinger(20, 2σ) + RSI(14) mean reversion, as built in the Strategy Builder
BUY_RULE = {"logic": "AND", "conditions": [
    {"type": "compare", "col_a": "Close", "op": "<=", "col_b": "bollinger20_lower"},
    {"type": "compare", "col_a": "rsi14", "op": "<=", "use_constant": True, "constant_value": 35.0},
]}
SELL_RULE = {"logic": "OR", "conditions": [
    {"type": "compare", "col_a": "Close", "op": ">=", "col_b": "bollinger20_mid"},
    {"type": "holding_days", "threshold_days": 30},
]}
SIZING = dict(signal_buy_qty=10, sell_mode="pct", sell_pct=1.0, buy_mode="signal")

RUNS = {
    "default": dict(execution="next_open"),          # 0.015% commission, 0.20% sell tax
    "same_close_no_costs": dict(execution="close", commission_rate=0.0, sell_tax_rate=0.0),
}

OUT = ROOT / "results" / "example_backtest"
KEYS = ("total_return", "cagr", "sharpe", "max_drawdown", "win_rate", "n_exits", "buy_count",
        "avg_holding_days", "exposure_pct", "total_fees", "total_taxes", "final_value")


def main():
    df, _ = prepare_strategy_data(TICKER, START, END)
    results = {name: backtest(df, BUY_RULE, SELL_RULE, initial_cash=INITIAL_CASH, **SIZING, **kw)
               for name, kw in RUNS.items()}

    # Buy & hold through the same engine: one DCA buy with all the cash, forced sale at the end
    bh = backtest(df, None, None, initial_cash=INITIAL_CASH, buy_mode="dca", dca_freq="monthly",
                  dca_use_amount=True, dca_qty_or_amount=INITIAL_CASH, execution="next_open")

    summary = {
        "setup": {
            "ticker": TICKER, "name": NAME,
            "period": [str(df.index[0].date()), str(df.index[-1].date())],
            "trading_days": len(df), "initial_cash": INITIAL_CASH,
            "buy_rule": "Close <= Bollinger(20,2) lower AND RSI(14) <= 35 -> buy 10 shares",
            "sell_rule": "Close >= Bollinger(20) middle OR held >= 30 days -> sell 100%",
        },
        **{name: {k: r["metrics"][k] for k in KEYS} for name, r in results.items()},
        "buy_and_hold": {k: bh["metrics"][k] for k in ("total_return", "cagr", "max_drawdown",
                                                       "total_fees", "total_taxes", "final_value")},
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    results["default"]["trades"].to_csv(OUT / "trades.csv")
    equity = pd.DataFrame({name: r["portfolio_value"]["portfolio_value"] for name, r in results.items()})
    equity["buy_and_hold"] = bh["portfolio_value"]["portfolio_value"]
    equity.to_csv(OUT / "equity.csv")
    plot(equity / 1e6, results["default"]["trades"])
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def plot(equity, trades):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    ax.plot(equity.index, equity["buy_and_hold"], color="#9aa0a6", lw=1.3, label="Buy & hold")
    ax.plot(equity.index, equity["default"], color="#1f6feb", lw=1.8,
            label="Bollinger+RSI (next-day open, fees + tax)")
    for date, t in trades.iterrows():
        buy = str(t["action"]).startswith("BUY")
        ax.scatter(date, equity.loc[date, "default"], marker="^" if buy else "v",
                   color="#2da44e" if buy else "#cf222e", s=28, zorder=3)
    ax.set_ylabel("Portfolio value (KRW, millions)")
    ax.set_title(f"{NAME} ({TICKER}), {equity.index[0].date()} – {equity.index[-1].date()}, "
                 f"start {INITIAL_CASH / 1e6:.0f}M KRW", fontsize=10)
    ax.grid(alpha=.3)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "equity.png")


if __name__ == "__main__":
    main()
