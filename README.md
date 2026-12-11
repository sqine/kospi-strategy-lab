# KOSPI Strategy Lab

**Find out whether a trading rule for a Korean stock actually holds up, not just whether it made money once.**

KOSPI Strategy Lab is a Streamlit app for rule-based strategies on KOSPI stocks. You describe a rule (in the editor or in plain Korean to an LLM), and the app backtests it with realistic fills and costs. It then checks the result against a fair benchmark, across market regimes, on hundreds of simulated price paths, and with walk-forward tests. Every step reports in short sentences, a chart and a table.

> Personal research tool. It places no orders and is not investment advice. Known issues and their fixes are tracked in [TODO.md](TODO.md).

## Contents

1. [What it is for](#1-what-it-is-for)
2. [How to use it](#2-how-to-use-it)
3. [Example: reading the results](#3-example-reading-the-results)
4. [Data management](#4-data-management)
5. [Reference](#5-reference)

---

## 1. What it is for

A single backtest usually answers the wrong question. A rule that returned +25% over ten years may have done so because it was invested 8% of the time in a stock that went up sevenfold, because one lucky period carried it, or because its thresholds happen to fit that one history. This app is built to separate those cases.

**Why use it**

| You want to know… | What the app does |
|---|---|
| Did the rule really make that money? | Fills at the **next day's open**, charges **commission and sell tax**, limits buys to available cash, skips halt days. Costs are reported per trade. |
| Is the timing worth anything, or is it just how much was invested? | Compares the strategy with a **same-exposure benchmark**: holding the same average share of the stock, every day, at no cost. |
| Could it be luck? | **Bootstrap confidence intervals** for return, Sharpe, drawdown and excess return. |
| Does it work only in one kind of market? | Splits performance by **market regime** (KOSPI trend × volatility), using only data available on each day. |
| Did I pick thresholds that fit the past? | **Parameter sensitivity** (each threshold moved ±10–20%) and **walk-forward** testing (choose on one window, test on the next). |
| What range of outcomes should I expect? | Runs the rule on **hundreds of simulated paths** built from the stock's own history (block bootstrap or GARCH-t) and reports the distribution, the chance of a loss and the chance of beating buy & hold. |
| I don't want to write JSON. | Describe the rule in plain Korean. An **LLM** (Gemini, OpenAI, Claude or a local model) turns it into a rule, the app **validates** it, and nothing changes until you **approve** it. |
| Can I trust the data? | A **data-quality check** flags bad bars, mixed price-adjustment bases, missing days, halts and rows saved before the close. |

**What it is not**: a trading bot, a portfolio optimiser or a source of recommendations. Each backtest covers one stock, and results describe the past.

---

## 2. How to use it

### Install and run

Requires Python 3.10+.

```bash
pip install -r requirements.txt
cp .env.example .env              # add the API key for the LLM you want (optional)
PYTHONPATH=. streamlit run src/app.py     # http://localhost:8501
```

Market data is not in the repository. On first run, open **데이터 현황** and sync prices, or use the command-line collectors ([Data management](#4-data-management)).

### The workflow

| Step | Page | What you do | What you get |
|---|---|---|---|
| 1. Data | **데이터 현황** | Tick "업데이트 필요" and press **동기화**; run **점검 실행** for the quality check | Up-to-date prices, investor flows and macro series; a list of data problems |
| 2. Rule | **전략 수립** | Describe the rule in the chat, or open **매수/매도 조건 편집** | A rule shown in plain words, saved as JSON |
| 3. Backtest | **전략 수립** | **백테스트 실행** or `/백테스트` | Metrics, trade chart, equity and drawdown, trade log, a short interpretation |
| 4. Scenarios | **전략 비교 분석** | Pick strategies, stocks, historical periods; switch on **가상 시나리오** | A table of every combination, a heatmap, return distributions on simulated paths |
| 5. Robustness | **강건성 보고서** | Pick one strategy and stock, press **보고서 생성** | A five-part report with charts; download as HTML or Markdown |

The other pages support the research: **마켓 스크리너** (filter ~950 KOSPI stocks, by hand or by chat), **주가 분석** (price chart with indicators and investor flows), **종목 비교**, **매크로 분석**.

### The chat and the LLM

Every page is a chat. Three things happen there:

- **Buttons and slash commands** run the page's actions: `/백테스트`, `/저장`, `/전략비교`, `/분석`, `/비교`, `/갱신`, `/초기화`.
- **Instant interpretation**: after each run, a rule-based interpreter (no LLM call, works offline) grades the result and points out problems such as low exposure or too few trades.
- **LLM agent**: answers questions using the page's current data as context. On **전략 수립** and **마켓 스크리너** it can also act through tools, always with your approval.

Writing a strategy in plain language, with real output from `gemini-3-flash-preview`:

**1. Ask.** "RSI가 30 아래로 떨어지면 20주 사고, 평균 단가보다 10% 오르면 전부 팔고 7% 떨어지면 손절해줘. 결과도 바로 보여줘"

The agent first looks up which columns exist (`get_strategy_columns`), then proposes a rule. The app validates the proposal before you see it: unknown columns, wrong operators or invalid quantities go back to the model as errors to fix. **수락** applies the rule; **거절** leaves everything unchanged.

![Proposal waiting for approval](docs/images/chat_proposal.png)

**2. Approve.** The rule is applied to the sidebar and the backtest runs. "10% above average cost" became `Close ≥ avg_cost_basis × 1.1`, and the 7% stop became `Close ≤ avg_cost_basis × 0.93`.

![Applied rule and first results](docs/images/chat_result.png)

**3. Ask follow-up questions** ("이 결과 믿을 만해? 뭘 더 확인해야 해?"). The agent sees the metrics, the last trades and the current rule. It is instructed to mention overfitting and exposure, and not to give investment advice.

LLM providers (choose in **설정 → AI 모델**; only the chosen provider's key is needed):

| Provider | Key in `.env` | Notes |
|---|---|---|
| Google Gemini | `GOOGLE_API_KEY` | Default (`gemini-3.1-flash-lite-preview`) |
| OpenAI | `OPENAI_API_KEY` | Optional server address for compatible APIs |
| Anthropic Claude | `ANTHROPIC_API_KEY` | |
| Ollama / LM Studio / vLLM | none | Any OpenAI-compatible server, e.g. `http://localhost:11434/v1` |

Temporary errors (rate limits, overload) are retried automatically. Without any key the app still works; only free-form chat answers are unavailable.

### Charts

All charts share one style: blue for the strategy, orange for sells or the same-exposure benchmark, gray for buy & hold, one y-axis per panel. Each chart sits next to a table with the same numbers.

| Page | Charts |
|---|---|
| 전략 수립 | Price with filled trades · cumulative return vs buy & hold with drawdown · account value after each fill · distribution of exit returns |
| 전략 비교 분석 | Strategy × stock heatmap · box plot of returns on simulated paths · cumulative return per scenario (small multiples; simulated scenarios show the median and 5–95% band) |
| 강건성 보고서 | Growth of 100 (log) with drawdown · bootstrap distribution of excess return · return by regime · sensitivity lines · walk-forward train vs test Sharpe |
| 주가 분석 / 종목 비교 / 매크로 | Price and indicators, investor flows, relative returns, macro series |

---

## 3. Example: reading the results

The rule from the chat above, on Samsung Electronics (005930), 2013-12-18 to 2026-03-17, 10M KRW, next-day-open fills, 0.015% commission, 0.20% sell tax.

### 3.1 The backtest

| Total return | CAGR | Sharpe | Max drawdown | Buys / exits | Win rate | Avg. exposure |
|---|---|---|---|---|---|---|
| +25.4% | +1.9% | 0.34 | −18.0% | 72 / 15 | 87% | 8.3% |

![Filled trades](docs/images/builder_trades.png)

![Cumulative return and drawdown](docs/images/builder_equity.png)

How to read it:

- **Exposure explains most of the gap to buy & hold.** The stock rose about sevenfold; the strategy held it 8% of the time. Its return says little about signal quality until you compare it with holding the same amount (3.3).
- **The 7% stop did not cap losses at 7%.** The rule buys 20 more shares on every RSI dip (14 buys in 2022, 16 in 2024), so the position grows while the average cost, and with it the stop, keeps moving down. Portfolio drawdown reached −18%. The trade chart shows these clusters of buys.
- **An 87% win rate is not an edge by itself**: 13 exits gained 7–13%, but the two stop-outs lost 8.5% each after the next-day open and costs, on positions built from many buys.

### 3.2 Other periods and simulated paths

**전략 비교 분석** runs every (strategy × stock × scenario) combination. Here: two example strategies (예시1 golden cross, 예시3 Bollinger + RSI), Samsung and SK hynix, three historical periods, and 200 block-bootstrap paths of 250 days built from the last three years (neutral median trend).

![Returns on simulated paths](docs/images/compare_simulation_box.png)

![Cumulative return per scenario](docs/images/compare_cumulative.png)

On simulated paths, 예시1 on Samsung had a median return of −0.2% with a 5–95% range of −17.9% to +40.3%; 예시3 had +2.7% with −17.5% to +16.4%. The trend-following rule's wide spread comes from riding the occasional strong trend, which a neutral-trend simulation produces only sometimes. The historical panels point the same way: in the last year's rally 예시1 made +36% on Samsung and +215% on SK hynix against 0% and +7% for 예시3, while in 2021 and 2022 예시3 ended ahead on SK hynix.

### 3.3 The robustness report

예시3 (Bollinger + RSI with a 30-day time stop) on Samsung, 2016–2026, default costs:

- Annual return +0.8%, against +1.3% for the same-exposure benchmark (5% average exposure). The 90% interval for the excess return is −2.6% to +1.9%: **the signals add nothing measurable**.
- Better than the benchmark only in falling, high-volatility markets (+2.0%p), worse in rising, high-volatility ones (−3.0%p).
- Walk-forward Sharpe fell from 0.65 in training to 0.42 in testing.

Growth of 100 on a log scale (strategy, same-exposure benchmark, full buy & hold), with drawdowns below:

![Summary: equity and drawdown](docs/images/robustness_summary.png)

Bootstrap distribution of the excess return. The shaded band is the 90% interval; it contains 0:

![Confidence interval](docs/images/robustness_ci.png)

Annual return in each market regime, with the share of days in each:

![Market regimes](docs/images/robustness_regime.png)

Training vs test Sharpe for each walk-forward window:

![Walk-forward](docs/images/robustness_walk_forward.png)

### 3.4 Reproducible examples

Six ready-made strategies are in `data/config/strategies/ex*.json`. Load them in 전략 수립 (**저장된 전략 불러오기**) or run them all:

```bash
python scripts/run_example_strategies.py   # results/example_strategies/summary.csv
python scripts/example_backtest.py         # results/example_backtest/ (one run in detail)
```

| File | Idea | Rules |
|---|---|---|
| `ex1_golden_cross` | Trend following | Buy 30 shares when MA5 crosses above MA20; sell all when it crosses below |
| `ex2_trend_filtered_cross` | Trend following with a filter | Same as ex1, but buy only while Close > MA120 |
| `ex3_bollinger_rsi_reversion` | Mean reversion with a time stop | Buy 30 when Close ≤ lower Bollinger band and RSI(14) ≤ 35; sell all at the middle band or after 30 days |
| `ex4_rsi_profit_only_exit` | Oversold entry, exit only in profit | Buy 30 after RSI(14) ≤ 30 for 2 days in a row; sell half when Close > average cost and RSI ≥ 60 |
| `ex5_monthly_dca` | Baseline | Buy 500,000 KRW worth on the first trading day of every month; never sell |
| `ex6_dca_plus_dip` | DCA plus dip buying | ex5 plus 10 extra shares whenever Close < lower Bollinger band |

Results with the app defaults, 10M KRW, 2023-01-02 to 2026-03-13, prices only (no dividends, no cash interest):

| Strategy | Samsung return | Samsung MDD | SK hynix return | SK hynix MDD | Avg. exposure (Samsung / SK hynix) |
|---|---|---|---|---|---|
| ex1 golden cross | +31.2% | −9.9% | +193.6% | −26.7% | 14% / 39% |
| ex2 + MA120 filter | +34.7% | −9.7% | +106.0% | −39.1% | 13% / 30% |
| ex3 Bollinger + RSI | +2.7% | −11.2% | +13.7% | −25.0% | 3% / 5% |
| ex4 RSI, profit-only exit | +1.7% | −24.4% | +17.5% | −23.1% | 26% / 6% |
| ex5 monthly DCA | +160.2% | −42.2% | +618.1% | −34.0% | 74% / 74% |
| ex6 DCA + dips | +175.1% | −43.0% | +844.9% | −36.5% | 84% / 88% |
| Buy & hold | +229.7% | −43.1% | +1107.8% | −36.6% | 100% / 100% |

- 2023–26 was a strong rally, so return mostly tracks exposure. None of the signal strategies beat buy & hold; their lower drawdowns come from being in cash.
- The MA120 filter (ex2) helped on Samsung and hurt on SK hynix. One period and two stocks are not enough to call a filter useful.
- ex4's 89–100% win rate comes from never selling at a loss, while sitting through −24% drawdowns.

The full table (Sharpe, exits, win rate, costs) is in `results/example_strategies/summary.md`.

### 3.5 What to take from a run

1. Look at **exposure** before return. Low exposure means the result mostly reflects position size.
2. Compare with the **same-exposure benchmark**, and check whether the **interval** for the difference excludes 0.
3. Check that the edge is not confined to one **regime**.
4. Small **threshold changes** should not flip the result, and **walk-forward** test Sharpe should stay close to training.
5. On **simulated paths**, look at the loss probability and the 5% tail, not just the median.

---

## 4. Data management

### Sources and storage

Everything is stored locally as Parquet under `data/` (not tracked by git), except configuration in `data/config/` (tracked).

| Data | Source | Stored in | Key needed |
|---|---|---|---|
| Daily OHLCV (~950 KOSPI stocks) | FinanceDataReader | `data/ohlcv/{code}.parquet` | none |
| Investor flows (individual / foreign / institution) | KIS Open API (last ~30 days); KRX via pykrx (10 years) | `data/investor/{code}_investor.parquet` | `KIS_*`; `KRX_ID`/`KRX_PW` |
| Macro (rates, FX, VIX, oil, indices) | FRED, yfinance | `data/macro/{name}.parquet` | none |
| Cash dividends (optional) | Yahoo Finance via yfinance | `data/dividends/{code}.parquet` | none |
| Sector indices | Built from OHLCV | `data/sectors/{sector}.parquet` | none |
| Screener snapshot | Built from OHLCV | `data/screener_snapshot.parquet` | none |
| Indicators, strategies, AI settings, filters | You | `data/config/*.json`, `data/config/strategies/*.json` | |

### Updating

In the app (normal use):

- **데이터 현황**: the OHLCV, investor-flow and macro sections each list what is out of date. Tick "업데이트 필요" and press **동기화**. An estimate of the time needed is shown first.
- **마켓 스크리너**: **스냅샷 갱신** rebuilds the screener table.
- **설정**: manage macro series and indicator definitions.

From the command line (first setup or bulk refresh):

```bash
python -m src.data_pipeline.collector           # daily OHLCV
python -m src.data_pipeline.kis_collector       # investor flows, recent (KIS)
python -m src.data_pipeline.investor_history    # investor flows, 10 years (KRX login)
python -m src.data_pipeline.macro_collector     # macro series
python -m src.data_pipeline.sector_generator    # sector indices
python -m src.data_pipeline.dividend_collector  # cash dividends (optional)
```

How updates keep the data consistent:

- **Incremental with overlap**: each sync re-downloads the last 7 days and merges, so late corrections replace stale rows.
- **Adjustment changes**: if a split changes the price-adjustment basis, the overlap no longer matches and the full history is downloaded again, so old and new prices are never mixed.
- **No partial days**: a row for today is not saved before 15:40 KST, so an intraday price never becomes a "close".
- **Sector indices** chain the daily returns of members trading on each day, so a later listing does not distort earlier history.

### Checking

**데이터 현황 → 점검 실행**, or:

```bash
python scripts/validate_data.py    # writes data/quality/ohlcv_issues.csv
```

It flags bad or zero prices, impossible bars (e.g. High < Low), daily moves beyond the ±30% price limit (a sign of mixed adjustment bases), halt days, trading days missing compared with the KOSPI index, rows from a different source, and a last row saved before the close. Rows from a different source and intraday rows are fixed by the next OHLCV sync.

How the backtest treats imperfect data: indicators are computed on the full history before the test window is cut, so the first weeks are not distorted by warm-up. No order fills on a zero-volume (halt) day; pending orders wait. Conditions on investor-flow columns are false where that data is missing, and on simulated paths (the comparison page says so).

### Configuration and keys

`.env` (never committed):

| Variable | Needed for |
|---|---|
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | The chat agent; only the chosen provider's key |
| `KIS_APPKEY`, `KIS_SECRET`, `KIS_CANO`, `KIS_ACNT_PRDT_CD`, `KIS_MODE` | Recent investor flows. Read-only quote endpoints; no orders are placed |
| `KRX_ID`, `KRX_PW` | 10-year investor-flow history; KRX requires a free data.krx.co.kr login |

Tracked in git: `data/config/` (indicators, strategies, AI and macro settings, screener filters). Not tracked: market data, `chart_settings.json`, `watchlists.json`, `reports/`.

---

## 5. Reference

### Strategy format

A strategy is a JSON file in `data/config/strategies/`. Each signal (buy or sell) is a group of conditions joined by `AND` or `OR`.

| Type | Fires when |
|---|---|
| `compare` | `A op B`, where `op` ∈ `> < >= <= ==` and B is another column (optionally × `col_b_mult`) or a constant |
| `price_cross_above` | A crosses above B today |
| `price_cross_below` | A crosses below B today |
| `bb_touch_lower` / `bb_touch_upper` | Close at or beyond the lower / upper Bollinger band |
| `always` | Every day |
| `holding_days` (sell only) | The current position has been open at least *n* calendar days |

Options: `min_consec` (hold *n* days in a row), `gate_rules` (extra conditions, nested AND), group-level `consecutive`.

Columns A and B can be:

- `Close` (Open/High/Low/Volume are excluded from rules).
- Indicators from `data/config/indicators.json`, e.g. `ma20`, `ema12`, `rsi14`, `bollinger20_lower` / `_mid` / `_upper` / `_pctb`, `macd_20_macd_signal`, `atr14`.
- Investor flows: `inv_qty_외인`, `inv_amt_기관`, `buy_qty_개인`, … (if collected).
- Derived versions of every numeric column: `_pct_chg`, `_log_chg`, and 100-day rolling `_max`, `_min`, `_q1`, `_median`, `_q3`, `_mean`.
- `avg_cost_basis`: the position's average buy price. With `col_b_mult` ("B × 배수" in the editor), `Close >= avg_cost_basis × 1.10` is a 10% take-profit and `Close <= avg_cost_basis × 0.95` a 5% stop-loss.
- `days_held`: calendar days since the position was opened.

Position sizing:

| Setting | Options |
|---|---|
| Buy mode | `signal`, `dca` (on a schedule), `signal+dca` |
| Signal buy quantity | Fixed shares per signal (adds to the position each time) |
| Sell mode | `fixed` (*n* shares) or `pct` (*x*% of the position) |
| DCA | Weekly / biweekly / monthly, shares or a KRW amount |
| Short selling | Optional; forces `fixed` sell mode |
| Execution / costs | Next-day open or same-day close; commission and sell tax |
| Initial cash | Default 10,000,000 KRW (a test setting, not saved) |

```json
{
  "name": "Bollinger_RSI_Mean_Reversion",
  "buy_mode": "signal",
  "signal_buy_qty": 10,
  "buy_signal": {"logic": "AND", "conditions": [
    {"type": "compare", "col_a": "Close", "op": "<=", "col_b": "bollinger20_lower"},
    {"type": "compare", "col_a": "rsi14", "op": "<=", "use_constant": true, "constant_value": 35}
  ]},
  "sell_signal": {"logic": "AND", "conditions": [
    {"type": "compare", "col_a": "Close", "op": ">=", "col_b": "bollinger20_mid"}
  ]},
  "sell_mode": "pct",
  "sell_pct": 1.0
}
```

### How the backtest works

`src/entities/strategy/engine.py` → `backtest()`: a daily event loop on one stock.

1. **Signals** are computed from each day's close. Rules using position-dependent columns (`avg_cost_basis`, `holding_days`) are re-evaluated day by day on a trailing window, so cross and "n days in a row" conditions still work.
2. **Execution**: `next_open` (default) fills a signal from day *t* at day *t+1*'s open; `close` fills at the same close (optimistic, kept for comparison).
3. **Order of a day**: DCA buy → yesterday's pending buy → yesterday's pending sell → today's signals.
4. **Sells act on positions that existed when the signal formed**: no sell while flat, and a sell signal on the same day as a buy signal is ignored, so shares are never bought and sold at the same price (short-selling strategies excepted).
5. **Cash**: buys are cut to what cash can pay for, including commission. Shorts are not cash-limited (no margin model).
6. **Halts**: nothing fills on a zero-volume day; pending orders wait.
7. **Income**: idle cash earns `cash_rate` (default 0). With `data/dividends/{code}.parquet`, cash dividends are credited on the ex-date net of 15.4% tax. Prices are split-adjusted but not dividend-adjusted, so without dividend data buy & hold is understated.
8. **End of period**: an open position is closed at the last close, with costs.

| Metric | Definition |
|---|---|
| Total return | Final value / initial cash − 1, after costs |
| CAGR | Annualised from calendar days |
| Sharpe | Mean / std of daily portfolio returns × √252 over the whole period, risk-free rate 0 |
| MDD | Largest peak-to-trough drop of portfolio value |
| Win rate | Share of exits with a positive return after costs, against average cost |
| Exposure | Average share of portfolio value held in the stock |

### Trading costs

| Cost | Default | Applied to |
|---|---|---|
| Commission | 0.015% | Every buy and sell |
| Sell tax | 0.20% | Every sell |
| Slippage | — | Not modelled; next-open execution is the main protection |

0.20% is the 2026 KOSPI rate (securities transaction tax 0.05% + rural special tax 0.15%). It was 0.18% in 2024 and 0.15% in 2025; one rate is used for the whole backtest.

### Simulated scenarios

`src/entities/scenario/simulate.py` builds paths from the stock's own history:

| Method | How a path is built |
|---|---|
| Block bootstrap (default) | Resamples real days in blocks (mean 20 days). Each day keeps its return, overnight gap, high/low range and volume, so fat tails and volatility clustering survive. |
| GARCH-t | GARCH(1,1) with Student-t errors; persistence capped at 0.99, long-run variance set to the sample variance. Gaps, ranges and volume come from real days. |

Controls: volatility multiplier (stress), median annual trend (default 0%, calibrated exactly), ±30% daily price limit, seed. The simulation reshuffles the kind of market the stock has had; it does not invent regimes the history never contained, and it keeps no dependence between stocks.

### Robustness report methods

| Section | Method |
|---|---|
| Summary | Strategy vs buy & hold and vs a same-exposure benchmark (rebalanced daily, no costs) |
| Confidence intervals | Stationary block bootstrap (blocks of ~20 days, 1,000 resamples) of daily returns |
| Market regimes | KOSPI above/below its 120-day average × 20-day volatility above/below its median so far; no look-ahead |
| Sensitivity | Each numeric threshold moved ±10–20% (small integers ±1–2) |
| Walk-forward | Best threshold combination by Sharpe on 504 days, applied to the next 126 days, repeated |

### Known limitations

1. One stock per backtest; no portfolio allocation.
2. No slippage, volume limit or partial fills.
3. One sell-tax rate per run.
4. Shorts have no margin, borrow fee or cash limit.
5. Sharpe uses a 0% risk-free rate.
6. Survivorship: the stock list is today's listed stocks.

### Changelog: correctness fixes

| Before | Now |
|---|---|
| No commission or tax | 0.015% commission and 0.20% sell tax by default, reported per trade |
| Filled at the close the signal was computed from | Default fill at the next day's open |
| Buys ignored cash | Buys limited to affordable shares |
| Win rate compared each sell with the last buy price | Exit return after costs vs average cost |
| Sharpe used only days with a position | Whole equity curve |
| `holding_days` was never evaluated | Implemented |
| `avg_cost_basis` rules were evaluated on one row | Evaluated on a trailing window |
| A sell signal while flat, or on the same day as a buy, sold the new shares at their own fill price | Sells act only on positions that existed when the signal formed |
| The trade chart marked every raw signal day (thousands for a stop-loss rule) | Marks filled trades only |
| Indicators started from the first day of the test window | Computed on the full history, then cut |
| Comparison table read non-existent metric keys | Fixed; exposure column added |
| Loading a strategy kept the sidebar's previous values | Sidebar is synced to the loaded strategy |
| The condition editor opened empty and could wipe rules | Lists current rules; keeps them unless you add new ones |

### Project structure

```
src/
  app.py                     entry point, navigation
  pages/                     one folder per page
  entities/strategy/         backtest engine, strategy files, rule descriptions, charts
  entities/scenario/         simulated paths (block bootstrap, GARCH-t)
  entities/robustness/       benchmark, intervals, sensitivity, walk-forward, regimes, report, charts
  widgets/ai_chat/           chat UI, slash commands, rule-based interpreter
  agents/                    LLM providers (llm.py), tool-calling agent, strategy and screener tools
  analysis/indicators.py     indicator calculations
  data_pipeline/             collectors, loaders, validation
  shared/                    constants, palette, styles, formatting
data/config/                 indicators, strategies, settings (tracked)
scripts/                     example runs, data validation
results/                     example outputs (tracked)
docs/images/                 README screenshots
tests/                       python -m pytest
```
