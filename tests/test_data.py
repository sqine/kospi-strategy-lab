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
