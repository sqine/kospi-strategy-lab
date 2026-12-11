"""Data integrity: halt days, incremental loader, validation."""
import datetime as dt

import numpy as np
import pandas as pd

from src.data_pipeline.smart_loader import drop_unfinished_today, merge_adjusted
from src.data_pipeline.validate import check_ohlcv
from src.entities.strategy.engine import backtest, clean_ohlcv

DAYS = pd.bdate_range("2024-01-01", periods=8)


def bars(close, volume=None):
    close = np.asarray(close, float)
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Volume": volume if volume is not None else [1000] * len(close)}, index=DAYS[:len(close)])


def rule(col):
    return {"logic": "AND", "conditions": [{"type": "compare", "col_a": col, "op": ">=",
                                            "use_constant": True, "constant_value": 1}]}


def test_no_fill_on_halt_day_order_waits_for_next_trading_day():
    df = bars([100, 100, 100, 110, 120], volume=[1000, 1000, 0, 0, 1000])
    df.loc[DAYS[2:4], ["Open", "High", "Low"]] = 0          # stored halt rows
    df["flag"] = 0
    df.loc[DAYS[1], "flag"] = 1                             # signal on day 1 -> fill would be day 2 (halted)
    r = backtest(clean_ohlcv(df), rule("flag"), None, initial_cash=1000, signal_buy_qty=1,
                 commission_rate=0, sell_tax_rate=0, execution="next_open")
    buy = r["trades"][r["trades"]["action"] == "BUY"]
    assert list(buy.index) == [DAYS[4]] and buy["price"].iloc[0] == 120


def test_clean_ohlcv_repairs_bars():
    df = bars([100, 101, 102])
    df.loc[DAYS[1], ["Open", "High", "Low"]] = 0
    df.loc[DAYS[2], "High"] = 101.99                        # 1-tick rounding below the close
    c = clean_ohlcv(df)
    assert (c.loc[DAYS[1], ["Open", "High", "Low"]] == 101).all()
    assert c.loc[DAYS[2], "High"] == 102


def test_merge_detects_new_adjustment_basis():
    local = bars([100, 101, 102, 103, 104])
    same = bars([102, 103, 104, 105, 106]).set_axis(DAYS[2:7])
    merged, changed = merge_adjusted(local, same)
    assert not changed and len(merged) == 7 and merged["Close"].iloc[-1] == 106
    split = same.copy()
    split[["Open", "High", "Low", "Close"]] /= 2                   # history re-based after a 2:1 split
    _, changed = merge_adjusted(local, split)
    assert changed


def test_merge_replaces_intraday_last_row():
    local = bars([100, 101, 102, 103, 99])                          # last row was an intraday snapshot
    final = bars([102, 103, 104]).set_axis(DAYS[2:5])               # final close for that day is 104
    merged, changed = merge_adjusted(local, final)
    assert not changed and merged.loc[DAYS[4], "Close"] == 104


def test_drop_unfinished_today():
    df = bars([100, 101])
    today = df.index[-1]
    before_close = dt.datetime.combine(today.date(), dt.time(11, 0))
    after_close = dt.datetime.combine(today.date(), dt.time(16, 0))
    assert len(drop_unfinished_today(df, before_close)) == 1
    assert len(drop_unfinished_today(df, after_close)) == 2


def test_validator_flags_real_problems():
    df = bars([100, 100, 100, 160, 161, 162], volume=[1000, 0, 1000, 1000, 1000, 1000])
    df.loc[DAYS[1], ["Open", "High", "Low"]] = 0                  # halt
    df.loc[DAYS[4], "High"] = 150                                 # impossible bar (High < Close)
    df["Code"] = ["X"] * 5 + [None]                               # last row from another source
    checks = {i["check"]: i for i in check_ohlcv(df, calendar=DAYS[:7],
                                                 file_mtime=dt.datetime.combine(DAYS[5].date(), dt.time(10)))}
    assert checks["halt_rows"]["level"] == "warning"
    assert checks["beyond_price_limit"]["dates"] == [DAYS[3].date().isoformat()]
    assert checks["impossible_bar"]["level"] == "error"
    assert "missing_days" not in checks
    assert "mixed_source" in checks and "intraday_last_row" in checks


def test_sector_index_ignores_listing_level():
    from src.data_pipeline.sector_generator import sector_index
    idx = pd.bdate_range("2024-01-01", periods=4)
    a = pd.Series([100.0, 110.0, 110.0, 121.0], index=idx)         # +10%, 0, +10%
    b = pd.Series([None, None, 5.0, 5.5], index=idx)               # listed on day 3, +10% on day 4
    s = sector_index({"A": a, "B": b})
    assert list(s.round(6)) == [100, 110, 110, 121]                # new listing at 5 KRW doesn't drag the level


def test_investor_history_mapping_and_merge():
    from src.data_pipeline.investor_history import fetch_investor_history, merge_with_existing
    days = pd.bdate_range("2023-12-28", periods=4)

    class FakeKRX:
        def _f(self, a, b, base):
            d = days[(days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))]
            return pd.DataFrame({"기관합계": base, "기타법인": 1, "개인": base * 2, "외국인합계": -base, "전체": 0}, index=d)

        def get_market_trading_value_by_date(self, a, b, code, on):
            return self._f(a, b, 1_000_000)

        def get_market_trading_volume_by_date(self, a, b, code, on):
            return self._f(a, b, {"순매수": 10, "매수": 100, "매도": 90}[on])

    h = fetch_investor_history("005930", "20231228", "20240102", api=FakeKRX(), pause=0)
    assert list(h.index) == list(days)                              # fetched across a year boundary
    assert h["Individual_Net_Buy_Amt"].iloc[0] == 2_000_000 and h["Foreign_Net_Buy_Qty"].iloc[0] == -10
    assert h["Institutional_Vol"].iloc[0] == 190
    kis = pd.DataFrame({"Individual_Net_Buy_Amt": [7.0]}, index=[days[-1]])
    m = merge_with_existing(h, kis)
    assert len(m) == 4 and m.loc[days[-1], "Individual_Net_Buy_Amt"] == 7.0
