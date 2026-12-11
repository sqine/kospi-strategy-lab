"""Behaviour tests for src/entities/strategy/engine.py (run: python -m pytest tests)."""
import numpy as np
import pandas as pd
import pytest

from src.entities.strategy.engine import backtest, backtest_kwargs_from_strategy

DAYS = pd.bdate_range("2024-01-01", periods=10)


def frame(close, open_=None):
    close = np.asarray(close, dtype=float)
    open_ = close if open_ is None else np.asarray(open_, dtype=float)
    return pd.DataFrame({"Open": open_, "High": np.maximum(open_, close), "Low": np.minimum(open_, close),
                         "Close": close, "Volume": 1000, "flag_buy": 0, "flag_sell": 0},
                        index=DAYS[:len(close)])


def rule(col):
    return {"logic": "AND", "conditions": [
        {"type": "compare", "col_a": col, "op": ">=", "use_constant": True, "constant_value": 1}]}


def test_costs_on_one_round_trip_close_execution():
    df = frame([100] * 5)
    df.loc[DAYS[1], "flag_buy"] = 1
    df.loc[DAYS[3], "flag_sell"] = 1
    r = backtest(df, rule("flag_buy"), rule("flag_sell"), initial_cash=10_000, signal_buy_qty=10,
                 sell_mode="pct", sell_pct=1.0, commission_rate=0.001, sell_tax_rate=0.002, execution="close")
    # buy 1000 + fee 1; sell 1000 - fee 1 - tax 2
    assert r["metrics"]["final_value"] == pytest.approx(10_000 - 4)
    assert r["metrics"]["total_fees"] == 2 and r["metrics"]["total_taxes"] == 2
    assert r["metrics"]["win_rate"] == 0.0          # flat price, costs make it a loss
    assert r["trade_returns"][0] < 0


def test_next_open_fills_at_following_open():
    df = frame(close=[100, 100, 100, 120, 120], open_=[100, 100, 110, 115, 120])
    df.loc[DAYS[1], "flag_buy"] = 1                 # signal on day 1 close
    r = backtest(df, rule("flag_buy"), None, initial_cash=10_000, signal_buy_qty=1,
                 commission_rate=0, sell_tax_rate=0, execution="next_open")
    first = r["trades"].iloc[0]
    assert first.name == DAYS[2] and first["price"] == 110


def test_buys_limited_by_cash():
    df = frame([100] * 6)
    df["flag_buy"] = 1
    r = backtest(df, rule("flag_buy"), None, initial_cash=250, signal_buy_qty=1,
                 commission_rate=0.001, sell_tax_rate=0, execution="close")
    pv = r["portfolio_value"]
    assert (pv["cash"] >= 0).all()
    assert pv["holdings"].max() == 2                # 250 cash buys only two 100-shares (+fees)


def test_win_rate_uses_average_cost():
    # buy at 100, 60 (avg 80), sell at 70 -> a loss even though 70 > last buy (60)
    df = frame([100, 60, 70, 70])
    df.loc[DAYS[0], "flag_buy"] = 1
    df.loc[DAYS[1], "flag_buy"] = 1
    df.loc[DAYS[2], "flag_sell"] = 1
    r = backtest(df, rule("flag_buy"), rule("flag_sell"), initial_cash=10_000, signal_buy_qty=1,
                 sell_mode="pct", sell_pct=1.0, commission_rate=0, sell_tax_rate=0, execution="close")
    assert r["metrics"]["n_exits"] == 1
    assert r["metrics"]["win_rate"] == 0.0
    assert r["trade_returns"][0] == pytest.approx(70 / 80 * 100 - 100)


def test_holding_days_sell_rule_fires():
    df = frame([100] * 10)
    df.loc[DAYS[0], "flag_buy"] = 1
    sell = {"logic": "OR", "conditions": [{"type": "holding_days", "threshold_days": 7}]}
    r = backtest(df, rule("flag_buy"), sell, initial_cash=10_000, signal_buy_qty=1,
                 sell_mode="pct", sell_pct=1.0, commission_rate=0, sell_tax_rate=0, execution="close")
    sells = r["trades"][r["trades"]["action"] == "SELL"]
    assert len(sells) == 1
    assert (sells.index[0] - DAYS[0]).days >= 7


def test_avg_cost_rule_with_cross_condition_in_same_group():
    # dynamic rule (avg_cost_basis) mixed with a cross rule must still see history
    close = [100, 100, 90, 110, 120, 120]
    df = frame(close)
    df["ma"] = 105.0
    df.loc[DAYS[0], "flag_buy"] = 1
    sell = {"logic": "AND", "conditions": [
        {"type": "price_cross_above", "col_a": "Close", "col_b": "ma"},
        {"type": "compare", "col_a": "Close", "op": ">", "col_b": "avg_cost_basis"},
    ]}
    r = backtest(df, rule("flag_buy"), sell, initial_cash=10_000, signal_buy_qty=1,
                 sell_mode="pct", sell_pct=1.0, commission_rate=0, sell_tax_rate=0, execution="close")
    sells = r["trades"][r["trades"]["action"] == "SELL"]
    assert list(sells.index) == [DAYS[3]]


def test_dca_by_amount_monthly():
    idx = pd.bdate_range("2024-01-01", "2024-04-30")
    df = pd.DataFrame({"Open": 100.0, "High": 100.0, "Low": 100.0, "Close": 100.0, "Volume": 1}, index=idx)
    kw = backtest_kwargs_from_strategy({"buy_mode": "dca", "dca_freq": "monthly",
                                        "dca_use_amount": True, "dca_amount": 350},
                                       initial_cash=10_000, commission_rate=0, sell_tax_rate=0)
    r = backtest(df, None, None, **kw)
    buys = r["trades"][r["trades"]["action"] == "BUY(DCA)"]
    assert len(buys) == 4 and (buys["qty"] == 3).all()


def test_short_round_trip():
    df = frame([100, 100, 80, 80])
    df.loc[DAYS[0], "flag_sell"] = 1
    df.loc[DAYS[2], "flag_buy"] = 1
    r = backtest(df, rule("flag_buy"), rule("flag_sell"), initial_cash=1_000, signal_buy_qty=1,
                 sell_mode="fixed", sell_qty=1, allow_short=True, commission_rate=0,
                 sell_tax_rate=0, execution="close")
    assert r["metrics"]["final_value"] == pytest.approx(1_020)
    assert r["metrics"]["win_rate"] == 100.0


def test_forced_exit_pays_costs():
    df = frame([100, 100, 100])
    df.loc[DAYS[0], "flag_buy"] = 1
    r = backtest(df, rule("flag_buy"), None, initial_cash=1_000, signal_buy_qty=1,
                 commission_rate=0.01, sell_tax_rate=0.01, execution="close")
    assert r["trades"].iloc[-1]["action"] == "SELL(FORCED)"
    assert r["metrics"]["final_value"] == pytest.approx(1_000 - 1 - 1 - 1)


def test_cash_interest_accrues_daily():
    df = frame([100] * 10)
    r = backtest(df, None, None, initial_cash=1_000_000, cash_rate=0.03,
                 commission_rate=0, sell_tax_rate=0)
    expected = 1_000_000 * (1.03 ** (1 / 252)) ** 9
    assert r["metrics"]["final_value"] == pytest.approx(expected, abs=1)
    assert r["metrics"]["total_interest"] == pytest.approx(expected - 1_000_000, abs=1)


def test_dividends_credited_on_ex_date_after_tax():
    from src.entities.strategy.engine import attach_dividends
    df = frame([100] * 6)
    df.loc[DAYS[0], "flag_buy"] = 1
    # ex-date on a Saturday moves to the next trading day
    divs = pd.Series([5.0], index=[DAYS[2] + pd.Timedelta(days=(5 - DAYS[2].weekday()) % 7)])
    df = attach_dividends(df, divs)
    r = backtest(df, rule("flag_buy"), None, initial_cash=10_000, signal_buy_qty=10,
                 commission_rate=0, sell_tax_rate=0, execution="close", dividend_tax_rate=0.154)
    assert df["Dividend"].sum() == 5.0 and df.index[df["Dividend"] > 0][0].weekday() == 0
    assert r["metrics"]["total_dividends"] == pytest.approx(10 * 5 * 0.846, abs=0.5)   # reported in whole won
    assert r["metrics"]["final_value"] == pytest.approx(10_000 + 42.3, abs=0.5)


def test_short_position_pays_dividend():
    from src.entities.strategy.engine import attach_dividends
    df = frame([100] * 5)
    df.loc[DAYS[0], "flag_sell"] = 1
    df = attach_dividends(df, pd.Series([5.0], index=[DAYS[2]]))
    r = backtest(df, None, rule("flag_sell"), initial_cash=1_000, sell_mode="fixed", sell_qty=1, allow_short=True,
                 commission_rate=0, sell_tax_rate=0, execution="close")
    assert r["metrics"]["total_dividends"] == pytest.approx(-5.0)


def test_col_b_multiplier_take_profit():
    import pandas as pd
    from src.entities.strategy.engine import _compute_primary
    df = pd.DataFrame({"Close": [100.0, 105.0, 110.5, 111.0], "avg_cost_basis": [100.0] * 4})
    rule = {"type": "compare", "col_a": "Close", "op": ">=", "col_b": "avg_cost_basis", "col_b_mult": 1.10}
    assert _compute_primary(df, rule).tolist() == [False, False, True, True]
    rule.pop("col_b_mult")
    assert _compute_primary(df, rule).tolist() == [True] * 4


def test_no_same_day_round_trip_and_no_sell_while_flat():
    """A stop-loss on avg_cost_basis must not fire while flat, and a buy is never sold at its own fill."""
    import numpy as np
    import pandas as pd
    from src.entities.strategy.engine import backtest
    idx = pd.bdate_range("2024-01-01", periods=120)
    close = pd.Series(100 + np.sin(np.arange(120) / 5) * 10, index=idx)
    df = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                       "Volume": 1000, "rsi14": np.where(np.arange(120) % 15 == 0, 20, 50)}, index=idx)
    strat = {"buy_mode": "signal", "signal_buy_qty": 10,
             "buy_signal": {"logic": "AND", "conditions": [
                 {"type": "compare", "col_a": "rsi14", "op": "<=", "use_constant": True, "constant_value": 30}]},
             "sell_signal": {"logic": "OR", "conditions": [
                 {"type": "compare", "col_a": "Close", "op": ">=", "col_b": "avg_cost_basis", "col_b_mult": 1.1},
                 {"type": "compare", "col_a": "Close", "op": "<=", "col_b": "avg_cost_basis", "col_b_mult": 0.93}]}}
    for execution in ("next_open", "close"):
        res = backtest(df, strat["buy_signal"], strat["sell_signal"], initial_cash=1_000_000, signal_buy_qty=10,
                       sell_mode="pct", sell_pct=1.0, execution=execution)
        t = res["trades"]
        buys = t[t["action"] == "BUY"]
        sells = t[t["action"].str.startswith("SELL")]
        assert len(buys) > 0
        same_day = set(buys.index) & set(sells.index)
        assert not same_day, (execution, same_day)

    # same-day buy and static sell signal: the buy stands, the sell waits
    strat2 = {"buy_mode": "signal", "signal_buy_qty": 10,
              "buy_signal": {"logic": "AND", "conditions": [{"type": "always"}]},
              "sell_signal": {"logic": "AND", "conditions": [{"type": "always"}]}}
    res = backtest(df.iloc[:10], strat2["buy_signal"], strat2["sell_signal"], initial_cash=1_000_000,
                   signal_buy_qty=10, sell_mode="pct", sell_pct=1.0)
    assert res["metrics"]["n_exits"] <= 1          # only the forced close at the end
