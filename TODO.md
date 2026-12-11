# TODO — correctness audit and fixes

Found by reviewing the code and re-running it on real data (Dec 2026). Items are fixed one at a time; each fix is its own commit.

Legend: `[x]` done · `[ ]` open · **P0** wrong or misleading results · **P1** biased results · **P2** missing capability

## 1. Remove fabricated / unsound outputs

- [x] **P0** `src/agents/reporter.py` writes a "recommendation report" whose picks, expected returns and test results (e.g. "RSI14 p < 0.05") are hard-coded strings, not computed. Delete it.
- [x] **P0** Remove the unused analogue (KNN) forecaster and Granger causality scripts (`src/model/`, `src/entities/scenario/simulator.py`) and the multi-agent "decision committee" that consumed them. Problems: features not scaled (MACD in KRW dominates the distance), neighbours are adjacent days (not independent), Granger p-value picked as the minimum over 10 lags with no multiple-testing correction.

- [x] **P1** The stock-analysis page can generate random "synthetic" investor-flow data when real data is missing (`generate_synthetic_investor_data`). It is labelled in the chart, but random numbers correlated with same-day price change look like a real signal. Remove it.

## 2. Data integrity

- [x] **P1** Indicator warm-up: indicators are computed on the sliced backtest window with `min_periods=1`, so MA120 is wrong for ~5 months after the start, MACD ~4 months, RSI ~1.5 months. Short scenarios (e.g. the 6-month "2020 crash") are affected for most of their length. Load a warm-up buffer before the start date and leave values empty until a window is full.
- [x] **P1** Data validation report per ticker: missing trading days, rows without metadata, a possibly intraday last row, non-positive prices, zero volume, Close/Change mismatch.
- [x] **P1** Adjusted-price consistency: the incremental loader appends newly downloaded adjusted prices to the old file, so a split or adjustment between downloads mixes two price bases. Re-download the full history instead of appending.
- [x] **P1** Halt days were stored with Open/High/Low = 0 (e.g. Samsung 2018-04-30 – 05-03, the split halt), distorting high/low indicators and allowing fills on days with no trading. Bars are repaired before indicators; the engine does not fill on zero-volume days.
- [x] **P1** A download during market hours cached today's intraday row as final and never refreshed it. Today's row is no longer cached before the close, and the last saved days are re-downloaded on every update.
- [x] **P2** Show the data-quality report in the Data Overview page (now a script: `scripts/validate_data.py`).
- [x] **P1** Dividends are not included (prices are split-adjusted only), and idle cash earns 0%. Add total-return data and a cash interest rate option.
- [x] **P1** Survivorship: sector indices averaged price levels normalised to each stock's first day, so a later listing distorted history. Now they chain daily returns of members trading that day. The universe itself is still today's list (documented; delisted stocks would need a point-in-time constituent source).
- [x] **P2** Investor-flow history is only ~30 days (KIS API limit). Added a KRX (pykrx) collector for 10-year history; it needs a KRX login (KRX_ID/KRX_PW). Not run live yet.

## 3. Scenarios and simulation

- [x] **P0** GARCH stress multiplier compounds into the next day's variance (`beta × m²` > 1 for m ≥ 1.5): every stress preset explodes to inf/NaN prices.
- [x] **P0** GARCH "normal" scenario simulates ~80% annual volatility vs ~35% realised (Samsung 2023–26): persistence fits at 1.000 and the path starts from the latest (high) conditional variance with no mean reversion.
- [x] **P0** Trend presets are mislabelled: "−10%/yr" gives a median of −11% but a mean of +41% because of the inflated volatility; "keep fitted μ" extrapolates the 3-year rally (+38%/yr log drift).
- [x] **P1** Normal innovations under-state tails (simulated excess kurtosis 1.5 vs 4.9 real); the ±30% daily price limit is not applied.
- [x] **P1** No seed: paths change on every page interaction. 1–10 paths are shown one by one instead of as a distribution with intervals.
- [x] **P1** Synthetic paths set Open = High = Low = Close and Volume = 0. Volume/high-low indicators (MFI, OBV, ATR, CCI, Stochastic) silently degenerate, investor-flow conditions silently never fire, and the warning text wrongly says they are "replaced by Close".
- [x] **P1** Add block bootstrap of real OHLCV returns as the default simulator (keeps tails, volume and short-range dependence).
- [x] **P1** "Last 1/2/3 years" was measured from today, not from the end of the data (data ending in March gave "last year" = 3 months). Now counted back from the last data day.
- [x] **P1** Historical scenarios are hand-picked date ranges, mostly 6–12 months. Classify regimes from the index (trend × volatility) instead. Done in the robustness report; the fixed presets remain for quick looks.

## 4. Evaluation

- [x] **P1** Everything is in-sample: strategies, examples and parameter sweeps are judged on the period they were designed on. Add walk-forward / train-test splits.
- [x] **P1** Compare against buy & hold at the same average exposure, not only full buy & hold.
- [x] **P2** Parameter-sensitivity view (how much results move when a threshold changes), using `run_parameter_sweep`.
- [x] **P2** Report intervals (bootstrap) for return, Sharpe and MDD instead of single numbers.

## 5. Other

- [x] **P2** Pluggable LLM providers (Gemini, OpenAI, Claude, local/Ollama). `google.generativeai` has reached end of support. → `src/agents/llm.py`: one `complete()` interface over google-genai, OpenAI, Anthropic and any OpenAI-compatible server; tools are JSON Schema `ToolSpec`s; provider chosen in Settings.
- [x] **P0** A sell signal while flat (e.g. `Close <= avg_cost_basis x 0.93`, true when average cost is 0) or on the same day as a buy sold the new shares at their own fill price. → Sells act only on positions that existed when the signal formed; regression test added.
- [x] **P2** README: chat usage guide with screenshots, repositioned around robustness testing. → README rewritten: purpose, usage (chat, LLM, charts), worked example, data management, reference.
