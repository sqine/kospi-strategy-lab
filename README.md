# KOSPI Strategy Lab — chat-first strategy backtesting for Korean stocks

KOSPI Strategy Lab is a Streamlit app for building rule-based trading strategies on Korean stocks, backtesting them, and comparing them across market regimes and simulated price paths. Every page is a chat: you run actions with buttons or slash commands (`/백테스트`, `/전략비교`), the results (metrics, charts, tables) are posted into the conversation, and an LLM agent (Gemini, OpenAI, Claude, or a local model via Ollama) answers follow-up questions using the page's data as context.

![Example backtest](results/example_backtest/equity.png)

> Personal research tool. Not investment advice. Known correctness issues and their fixes are tracked in [TODO.md](TODO.md).

## Contents

1. [Features](#features)
2. [Quick start](#quick-start)
3. [Building a strategy](#building-a-strategy)
4. [How the backtest works](#how-the-backtest-works)
5. [Trading costs](#trading-costs)
6. [Example result](#example-result)
7. [Example strategies](#example-strategies)
8. [Comparing strategies and scenarios](#comparing-strategies-and-scenarios)
9. [Robustness report](#robustness-report)
10. [Known limitations](#known-limitations)
11. [Project structure](#project-structure)

## Features

| Page | What it does |
|---|---|
| **Market Screener** | Snapshot of ~950 KOSPI tickers with returns and indicators. Filters can be set by hand or by chatting with the agent ("RSI under 30 and foreign net buying"); the agent proposes filter/watchlist changes and applies them only after you approve. |
| **Stock Analysis** | Price chart with configurable indicators (MA, EMA, Bollinger, RSI, MACD, Stochastic, ATR, CCI, OBV, MFI, Parabolic SAR, volume MA/ROC; ADX, ROC, CMF, StdDev and rolling quantiles can be added in `data/config/indicators.json`) and investor flow (individual / foreign / institutional net buying). |
| **Comparative Analysis** | Return and volatility of several stocks side by side. |
| **Strategy Builder** | Define buy/sell rules from indicators, choose position sizing, run a backtest, save the strategy as JSON. |
| **Strategy Comparison** | Run saved strategies × stocks × scenarios (historical periods or simulated paths) and compare metrics in tables and heatmaps. |
| **Robustness Report** | One strategy on one stock: same-exposure benchmark, bootstrap intervals, regimes, parameter sensitivity, walk-forward. Report layout, downloadable as Markdown. |
| **Macro & Market** | Macro series from FRED / yfinance (rates, FX, VIX, oil …) next to the market. |
| **Data Overview / Settings** | Data coverage, data refresh, chart and AI model settings. |

How the chat works:

- **Slash commands** trigger page actions: `/분석`, `/비교`, `/백테스트`, `/저장`, `/전략비교`, `/갱신`, `/초기화`.
- **Instant interpretation**: after a run, a rule-based interpreter (`src/widgets/ai_chat/data_interpreter.py`, no LLM call) grades the result and explains it in the chat.
- **LLM agent**: answers free-form questions with the current page data as context. On the Screener page it can call tools (`set_filter`, `add_filter`, `get_screener_results`, `add_to_watchlist`, `classify_by_sector`, …). Read-only tools run immediately; tools that change state wait for your approval.
- On the Strategy Builder page the agent explains and critiques results but **cannot edit rules itself** — rules are edited in the condition dialog.

## Quick start

Requires Python 3.10+.

```bash
pip install -r requirements.txt
cp .env.example .env        # add GOOGLE_API_KEY; KIS keys only for investor-flow data
```

Collect data (not stored in the repo):

```bash
python -m src.data_pipeline.collector         # daily OHLCV, FinanceDataReader
python -m src.data_pipeline.kis_collector     # investor flow, Korea Investment & Securities API
python -m src.data_pipeline.macro_collector   # macro series, FRED / yfinance
python -m src.data_pipeline.sector_generator  # sector indices from OHLCV
python -m src.data_pipeline.dividend_collector  # cash dividends, Yahoo Finance (optional)
python -m src.data_pipeline.investor_history    # 10-year investor flows from KRX (needs KRX_ID/KRX_PW in .env)
```

The Screener snapshot and the price files can also be updated from the app (Data Overview page), which also has a data-quality check.

Check the stored prices before trusting a backtest:

```bash
python scripts/validate_data.py    # writes data/quality/ohlcv_issues.csv
```

It flags:

- bad or zero prices, impossible bars, and moves beyond the ±30% limit (a sign of mixed adjustment bases)
- halt days, and trading days missing compared with the KOSPI index
- rows from a different source, and a last row saved before the market closed

The incremental loader re-downloads the full history when a split changes the adjustment basis. It never caches today's row before 15:40 KST.

Run the app from the project root (paths are relative to it):

```bash
PYTHONPATH=. streamlit run src/app.py         # http://localhost:8501
```

| Variable | Needed for |
|---|---|
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | Chat agent. Only the key for the provider you pick is needed; a local OpenAI-compatible server (Ollama, LM Studio, vLLM) needs none. Choose provider, model and server address in **Settings → AI 모델** (saved to `data/config/ai_config.json`). Without a key the app still runs; chat answers are unavailable but the rule-based interpretation still appears. |
| `KIS_APPKEY`, `KIS_SECRET`, `KIS_CANO`, `KIS_ACNT_PRDT_CD`, `KIS_MODE` | Investor-flow collection. Read-only quote endpoints; no orders are placed. |
| `KRX_ID`, `KRX_PW` | Long investor-flow history via pykrx. KRX requires a (free) data.krx.co.kr login since 2025. The KIS API alone returns only about the last 30 trading days. |

## Building a strategy

A strategy is a JSON file in `data/config/strategies/`. You build it in **Strategy Builder**: pick a stock and period in the sidebar, set money and sizing, then open **매수 조건 편집 / 매도 조건 편집** to add conditions.

### Conditions

Each signal (buy or sell) is a group of conditions joined by `AND` or `OR`.

| Type | Fires when |
|---|---|
| `compare` | `A op B`, where `op` ∈ `> < >= <= ==` and B is another column or a constant |
| `price_cross_above` | A crosses above B today (golden cross) |
| `price_cross_below` | A crosses below B today (dead cross) |
| `bb_touch_lower` / `bb_touch_upper` | Close at or beyond the lower / upper Bollinger band |
| `always` | Every day |
| `holding_days` (sell only) | The current position has been open at least *n* calendar days |

Options on every condition:

- **`min_consec`** — the condition must hold *n* days in a row.
- **`gate_rules`** — extra conditions that must also be true (nested AND).
- Group-level **`consecutive`** — the whole group must hold *n* days in a row.

### What A and B can be

Any column produced by `prepare_strategy_data()`:

- Price: `Close` (Open/High/Low/Volume are excluded from rules).
- Indicators from `data/config/indicators.json`, e.g. `ma20`, `ema12`, `rsi14`, `bollinger20_lower` / `_mid` / `_upper` / `_pctb`, `macd_20_macd_signal`, `atr14`.
- Investor flow: `inv_qty_외인`, `inv_amt_기관`, `buy_qty_개인`, … (only if investor data was collected).
- Derived versions of every numeric column: `_pct_chg`, `_log_chg`, and 100-day rolling `_max`, `_min`, `_q1`, `_median`, `_q3`, `_mean` (e.g. `Close_q3`, `rsi14_median`).
- `avg_cost_basis` — the position's average buy price, updated during the backtest. A compare rule can scale its right-hand column with `col_b_mult` ("B × 배수" in the editor): `Close >= avg_cost_basis × 1.10` is a 10% take-profit, `Close <= avg_cost_basis × 0.95` a 5% stop-loss.
- `days_held` — calendar days since the current position was opened (what `holding_days` uses).

### Position sizing

| Setting | Options |
|---|---|
| Buy mode | `signal` (buy on signal), `dca` (buy on a schedule), `signal+dca` |
| Signal buy quantity | Fixed number of shares per signal (adds to the position each time the signal fires) |
| Sell mode | `fixed` (sell *n* shares) or `pct` (sell *x*% of the position; 100% = close it) |
| DCA | Frequency (weekly = first trading day of the week, biweekly, monthly = first trading day of the month) and either shares or a KRW amount per purchase |
| Short selling | Optional. Forces `fixed` sell mode. |
| Execution / costs | Next-day open or same-day close; commission and sell tax rates (see [Trading costs](#trading-costs)) |
| Initial cash | Default 10,000,000 KRW. Not saved with the strategy; it's a test setting. |

### Example strategy file

```json
{
  "name": "Bollinger_RSI_Mean_Reversion",
  "buy_mode": "signal",
  "signal_buy_qty": 10,
  "buy_signal": {
    "logic": "AND",
    "conditions": [
      {"type": "compare", "col_a": "Close", "op": "<=", "col_b": "bollinger20_lower"},
      {"type": "compare", "col_a": "rsi14", "op": "<=", "use_constant": true, "constant_value": 35}
    ]
  },
  "sell_signal": {
    "logic": "AND",
    "conditions": [
      {"type": "compare", "col_a": "Close", "op": ">=", "col_b": "bollinger20_mid"}
    ]
  },
  "sell_mode": "pct",
  "sell_pct": 1.0
}
```

Click **백테스트 실행** (or type `/백테스트`) to run it and **전략 저장** (`/저장`) to save it.

## How the backtest works

Engine: `src/entities/strategy/engine.py` → `backtest()`. A daily, event-loop backtest on one stock.

1. **Signals** are computed from each day's close. Rules that use position-dependent columns (`avg_cost_basis`, `holding_days`) are re-evaluated day by day on a trailing window, so cross and "n days in a row" conditions still work inside them.
2. **Execution** (`execution`):
   - `next_open` (default): a signal on day *t* is filled at day *t+1*'s **open**. Scheduled DCA buys fill at the open of their day. No look-ahead.
   - `close`: fills at the same close the signal was computed from. Optimistic; kept for comparison.
3. **Order of a day**: DCA buy → yesterday's pending buy → yesterday's pending sell → evaluate today's signals.
4. **Cash**: buys are cut to the number of shares cash can pay for (including commission); a buy that can't afford one share is skipped. Short sales are not cash-limited and there is no margin model.
5. **Halts**: no order fills on a day with zero volume (e.g. the 2018 Samsung split halt); pending orders wait for the next trading day. Halt rows stored with zero Open/High/Low are turned into flat bars at the last close before indicators are computed.
6. **Income**: idle cash earns `cash_rate` (annual, accrued daily; default 0). If `data/dividends/{code}.parquet` exists, cash dividends are credited on the ex-date (first trading day on or after it) net of 15.4% dividend tax; a short position pays them. Prices are split-adjusted but not dividend-adjusted, so without dividend data a buy & hold result understates the real return.
7. **Costs**: commission on every fill, sell tax on every sell (see [Trading costs](#trading-costs)). Both are recorded per trade (`fee`, `tax` columns).
8. **End of period**: an open position is closed at the last close, with costs (`SELL(FORCED)` / `COVER(FORCED)`).
9. **Outputs**: trade log, daily portfolio value / cash / holdings, recorded signals, metrics.

### Metrics

| Metric | Definition |
|---|---|
| Total return | Final value / initial cash − 1, after costs |
| CAGR | Annualised from calendar days (÷ 365.25) |
| Sharpe | Mean / std of daily portfolio returns × √252 over the **whole period** (cash days count as 0%), risk-free rate 0 |
| MDD | Largest peak-to-trough drop of portfolio value |
| Win rate | Share of exits (full or partial, incl. the forced final exit) with a positive return **after costs, against average cost** |
| Exposure | Average share of portfolio value held in the stock |
| Avg holding days | Quantity-weighted calendar days from entry to exit |
| Fees / taxes | Total commission and sell tax paid |
| Max trade profit / loss | Best / worst exit return after costs |

`run_parameter_sweep()` re-runs the backtest over a grid of parameters (e.g. buy quantity, sell %, commission) and returns one row of metrics per combination.

## Trading costs

Defaults, editable in the Strategy Builder sidebar (**체결 및 비용**) and in Strategy Comparison (**실행 파라미터**):

| Cost | Default | Applied to |
|---|---|---|
| Commission (`commission_rate`) | 0.015% | Every buy and sell |
| Sell tax (`sell_tax_rate`) | 0.20% | Every sell, including short sales |
| Slippage | — | Not modelled; `next_open` execution is the main protection against fill optimism |

The 0.20% sell tax is the 2026 KOSPI rate (securities transaction tax 0.05% + rural special tax 0.15%). The rate was 0.20% in 2023, 0.18% in 2024 and 0.15% in 2025; the engine uses one rate for the whole backtest, so set it lower for tests that mostly cover 2024–25. KOSDAQ is 0.20% with no rural tax. Commission depends on the broker.

## Example result

Reproduce with:

```bash
python scripts/example_backtest.py   # writes results/example_backtest/
```

**Setup**

| | |
|---|---|
| Stock | Samsung Electronics (005930) |
| Period | 2023-01-02 – 2026-03-13 (778 trading days) |
| Initial cash | 10,000,000 KRW |
| Buy | Close ≤ Bollinger(20, 2σ) lower **and** RSI(14) ≤ 35 → buy 10 shares |
| Sell | Close ≥ Bollinger(20) middle **or** held ≥ 30 days → sell 100% |

**Results**

| | App defaults (next-day open, 0.015% + 0.20%) | Same-day close, no costs | Buy & hold (defaults) |
|---|---|---|---|
| Total return | +0.89% | +1.60% | +229.67% |
| CAGR | +0.28% | +0.50% | +45.31% |
| Max drawdown | −3.88% | −3.83% | −43.14% |
| Sharpe | 0.18 | 0.31 | — |
| Win rate (6 exits) | 83% | 83% | — |
| Exposure | 0.9% | 0.8% | — |
| Costs (fee + tax, KRW) | 2,415 + 16,206 | 0 | 6,453 + 66,060 |
| Final value (KRW) | 10,089,379 | 10,160,000 | 32,967,487 |

**Reading it**

- The 30-day rule cut one losing position: four buys between 70,100 and 65,100 KRW in Sep 2024 were sold at 60,000 on 2024-10-08 (−12% vs. average cost after costs). The other five exits were gains.
- Realistic execution and costs took 0.7 percentage points off a 1.6% result, about 44% of it, from 19 fills.
- The strategy is almost never invested (10 shares ≈ 0.5–0.75M KRW per signal against 10M cash), so its return stays near zero whatever the signals do. Buy & hold took the 2025–26 rally and its −43% drawdown along the way. To compare signal quality rather than position size, raise `signal_buy_qty` or use amount-based sizing.

Files: `results/example_backtest/metrics.json`, `trades.csv` (default run, with per-trade fee and tax), `equity.csv`, `equity.png`.

## Example strategies

Six ready-made strategies are in `data/config/strategies/ex*.json`. Load them in Strategy Builder (**저장된 전략 불러오기**) or run them all at once:

```bash
python scripts/run_example_strategies.py   # writes results/example_strategies/summary.csv
```

| File | Idea | Rules |
|---|---|---|
| `ex1_golden_cross` | Trend following | Buy 30 shares when MA5 crosses above MA20; sell all when it crosses below |
| `ex2_trend_filtered_cross` | Trend following with a filter | Same as ex1, but buy only while Close > MA120 (a gate on the cross condition) |
| `ex3_bollinger_rsi_reversion` | Mean reversion with a time stop | Buy 30 when Close ≤ lower Bollinger band and RSI(14) ≤ 35; sell all at the middle band or after 30 days |
| `ex4_rsi_profit_only_exit` | Oversold entry, exit only in profit | Buy 30 after RSI(14) ≤ 30 for 2 days in a row; sell half when Close > average cost and RSI ≥ 60 |
| `ex5_monthly_dca` | Baseline | Buy 500,000 KRW worth on the first trading day of every month; never sell |
| `ex6_dca_plus_dip` | DCA plus dip buying | ex5 plus 10 extra shares whenever Close < lower Bollinger band |

Results with the app defaults (next-day open, 0.015% commission, 0.20% sell tax), 10M KRW, 2023-01-02 – 2026-03-13, prices only (no dividends, no cash interest):

| Strategy | Samsung return | Samsung MDD | SK hynix return | SK hynix MDD | Avg. exposure (Samsung / SK hynix) |
|---|---|---|---|---|---|
| ex1 golden cross | +31.2% | −9.9% | +193.6% | −26.7% | 14% / 39% |
| ex2 + MA120 filter | +34.7% | −9.7% | +106.0% | −39.1% | 13% / 30% |
| ex3 Bollinger + RSI | +2.7% | −11.2% | +13.7% | −25.0% | 3% / 5% |
| ex4 RSI, profit-only exit | +1.7% | −24.4% | +17.5% | −23.1% | 26% / 6% |
| ex5 monthly DCA | +160.2% | −42.2% | +618.1% | −34.0% | 74% / 74% |
| ex6 DCA + dips | +175.1% | −43.0% | +844.9% | −36.5% | 84% / 88% |
| Buy & hold | +229.7% | −43.1% | +1107.8% | −36.6% | 100% / 100% |

How to read this:

- 2023–26 was a strong rally for both stocks, especially SK hynix, so being invested beat everything. Return mostly tracks exposure: none of the signal strategies beat buy & hold, and they were in cash most of the time. The lower drawdowns of ex1–ex4 come from that same low exposure.
- The MA120 filter (ex2) helped on Samsung and hurt on SK hynix. One period and two stocks are not enough to say a filter works. Check it on other stocks and in Strategy Comparison's bear-market and simulated scenarios before trusting it.
- ex5 runs out of cash after 20 months (20 × 500,000 KRW = the 10M budget), after which it simply holds.
- Win rate is misleading on its own: ex4 shows 89–100% because it never sells at a loss, but it can sit through −24% drawdowns while waiting.

The full table, including Sharpe, number of exits, win rate and costs, is in `results/example_strategies/summary.md`.

## Comparing strategies and scenarios

**Strategy Comparison** runs every selected (strategy × stock × scenario) combination through the same engine.

**Historical scenarios**: last 1/2/3 years (counted back from the last day of data, shown in the sidebar), 2020 COVID crash, 2020 rebound, 2021 bull market, 2022 bear market, 2023 rebound, or a custom range. Indicators use real history before each scenario's start, so short scenarios are not distorted by warm-up.

**Simulated scenarios** (`src/entities/scenario/simulate.py`) answer "how would this strategy do on many plausible futures that look like this stock's past?". For each selected stock, the page builds hundreds of paths from that stock's own history and reports the *distribution* of results.

| Method | How a path is built |
|---|---|
| Block bootstrap (default) | Resamples real trading days in blocks (stationary bootstrap, mean block 20 days). Each day keeps its real close-to-close return, overnight gap, high/low excursions and volume, so fat tails, intraday ranges and volatility clustering are preserved. |
| GARCH-t | GARCH(1,1) with Student-t errors fitted to the history. Persistence is capped at 0.99 and the long-run variance is set to the sample variance (variance targeting), so volatility reverts instead of staying at its latest level. Starts at the long-run level by default, or at the last day's level. Gaps, high/low excursions and volume are drawn from real days. |

Controls, both methods:

- **Volatility**: a stable multiplier on daily deviations, e.g. 1.5× stress, 2×, 3×.
- **Trend**: the *median* annual return of the path set, calibrated exactly. The default is neutral (0%), so a strategy cannot look good just because the past period trended. "Past average" extrapolates the fit window's trend and is labelled as such.
- **Price limit**: daily moves are clipped to the KRX ±30% limit.
- **Seed**: the same seed gives the same paths.

Results for simulated scenarios show:

- the median return with the 5–95% range
- the probability of a loss
- the probability of beating buy & hold on the same path
- a box plot of returns per path
- a median equity curve with a 5–95% band

Investor-flow columns do not exist on simulated paths. Conditions using them are always false, and the page says so.

What the simulation can and cannot tell you: it tests whether a rule's result survives different orderings and intensities of the *same kind* of market the stock has had. It does not create regimes the history never contained (a bootstrap of a calm period will not produce a crash unless you add volatility), and it keeps no dependence between stocks.

## Robustness report

The **강건성 보고서** page checks one strategy on one stock in five ways. Each section has a short explanation, one chart and one table. The report can be downloaded as a standalone HTML file (with the charts) or as Markdown (text and tables).

| Section | What it answers |
|---|---|
| 1. Summary | Strategy against two benchmarks: buy & hold, and a *same-exposure* benchmark that always holds the strategy's average exposure (rebalanced daily, no costs). The second comparison separates timing skill from simply being more or less invested. |
| 2. Confidence intervals | Stationary block bootstrap (blocks of about 20 days, 1,000 resamples) of daily returns. Gives intervals for annual return, Sharpe, max drawdown and excess return over the same-exposure benchmark. If the excess interval contains 0, the strategy is not distinguishable from holding the same amount. |
| 3. Market regimes | Each day is labelled from the KOSPI index, using only data up to that day. Trend: above or below the 120-day average. Volatility: 20-day volatility above or below its median so far. Strategy and benchmark returns are compared within each of the four regimes. |
| 4. Parameter sensitivity | Every numeric threshold (RSI level, holding days, consecutive days…) is moved one at a time by ±10–20% (small integers by ±1–2). Large swings mean the current value is likely a lucky spot. |
| 5. Walk-forward | On a rolling training window (default 504 days), pick the best threshold combination by Sharpe, then run it on the next window (default 126 days). The gap between training and test Sharpe measures overfitting. The test windows are also compared with the original thresholds. |

Example: 예시3 (Bollinger + RSI) on Samsung, 2016–2026, default costs, next-open fills:

- It returned +0.8% a year against +1.3% for the same-exposure benchmark (5% average exposure). The 90% interval for the excess return is −2.6% to +1.9%, so the signals add nothing measurable.
- It did better than the benchmark only in falling, high-volatility markets (+2.0%p) and worse in rising, high-volatility ones (−3.0%p).
- Walk-forward Sharpe dropped from 0.65 in training to 0.42 in testing.

Growth of 100 on a log scale (strategy, same-exposure benchmark, full buy & hold) with drawdowns below:

![Summary: equity and drawdown](docs/images/robustness_summary.png)

Bootstrap distribution of the excess return. The shaded band is the 90% interval; it contains 0:

![Confidence interval](docs/images/robustness_ci.png)

Annual return in each market regime, with the share of days in each:

![Market regimes](docs/images/robustness_regime.png)

Training vs test Sharpe for each walk-forward window:

![Walk-forward](docs/images/robustness_walk_forward.png)

## Known limitations

1. **Single stock per backtest**: no portfolio-level allocation or rebalancing across stocks.
2. **No slippage, volume limit or partial fills.** Fills are at the open (or close) price.
3. **One sell-tax rate per run**: the historical KOSPI rate changes (0.20% → 0.18% → 0.15% → 0.20%) are not applied by year.
4. **Shorts** have no margin, borrow fee or cash limit.
5. **Sharpe** uses a 0% risk-free rate.
6. **Survivorship**: the stock list is today's listed stocks, so delisted companies never appear. Sector indices now chain the daily returns of members that were trading on each day (a later listing no longer distorts earlier history), but membership is still today's list.

### Changelog: engine fixes

| Before | Now |
|---|---|
| No commission or tax | 0.015% commission per fill and 0.20% sell tax by default, both configurable and reported |
| Filled at the same close the signal was computed from | Default fill at the next day's open; same-close fill is an option |
| Signal buys ignored cash, so cash could go negative | Buys are limited to affordable shares |
| Win rate compared each sell with the *last* buy price | Win rate uses each exit's return after costs vs. average cost |
| Sharpe used only days with a position | Sharpe uses the whole equity curve |
| `holding_days` sell condition was never evaluated | Implemented (days since the position was opened) |
| Rules using `avg_cost_basis` were evaluated on one row, which broke cross and "n days in a row" conditions in the same group | Evaluated on a trailing window |
| Strategy Builder / Comparison didn't pass DCA frequency and amount (always weekly, 1 share) | DCA frequency, quantity or amount are set in the sidebar and saved with the strategy |
| Strategy Comparison table read non-existent metric keys, so return / MDD / Sharpe showed 0 | Fixed; exposure column added |
| Strategy Builder chat context crashed on trade-log columns `type` / `quantity` | Uses `action` / `qty` |
| Loading a saved strategy kept the sidebar's previous values (and a file with an old `buy_mode` such as `"compare"` could crash the page) | Sidebar is reset to the loaded strategy; old values are normalised |
| Results chart crashed on plotly 6 (`titlefont` was removed) | Uses `title.font` |
| The condition editor opened empty, so pressing 적용 on a loaded strategy wiped its rules | The editor lists the current rules; they are kept unless you add new ones or tick "현재 조건 모두 삭제" |
| The chat grade could say "우수" for a run that was ~1% invested | Low exposure caps the grade at "보통" and says why |

Tests: `python -m pytest` (`tests/test_engine.py`).

## Project structure

```
src/
  app.py                     entry point, navigation
  pages/                     one folder per page (screener, analysis, comparison,
                             strategy_builder, strategy_comparison, macro, overview, settings)
  entities/strategy/         backtest engine, strategy file I/O, charts
  entities/scenario/         simulated paths (block bootstrap, GARCH-t)
  entities/robustness/       benchmark, bootstrap intervals, sensitivity, walk-forward, regimes, report
  widgets/ai_chat/           chat UI, slash commands, rule-based interpreter
  agents/                    LLM providers (llm.py), tool-calling agent, strategy and screener tools
  analysis/indicators.py     indicator calculations
  data_pipeline/             collectors (FinanceDataReader, KIS, FRED/yfinance) and loaders
  shared/                    constants, styles, formatting
data/config/                 indicators, saved strategies, AI/chart settings (tracked)
data/{ohlcv,investor,macro,…}  collected market data (not tracked)
scripts/example_backtest.py  reproducible example for this README
results/example_backtest/    its output
tests/                       engine tests (python -m pytest)
```

## Data sources

- Daily OHLCV: [FinanceDataReader](https://github.com/FinanceData/FinanceDataReader)
- Investor flow (individual / foreign / institutional): Korea Investment & Securities Open API
- Macro: FRED, yfinance

- Cash dividends: Yahoo Finance via yfinance (`python -m src.data_pipeline.dividend_collector`)

Market data is not included in the repository; run the collectors to build it locally.
