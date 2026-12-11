"""
Strategy backtest engine.
Moved from src/analysis/strategy_engine.py.
"""

import pandas as pd
import numpy as np
import json
from typing import List, Dict, Any, Optional, Tuple


# ─────────────────────────────────────────
# Signal Computation
# ─────────────────────────────────────────

def _ensure_col(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns


def _compute_primary(df: pd.DataFrame, rule: Dict[str, Any]) -> pd.Series:
    """Return boolean Series for a single primary condition."""
    t = rule.get("type")
    col_a = rule.get("col_a")
    col_b = rule.get("col_b")
    bb_id = rule.get("bb_id")

    s = pd.Series(False, index=df.index)

    if t == "compare":
        op = rule.get("op", ">")
        if _ensure_col(df, col_a):
            if rule.get("use_constant", False):
                target = float(rule.get("constant_value", 0))
            else:
                # optional multiplier on B: Close >= avg_cost_basis * 1.10 (take profit),
                # Close <= bb_lower * 1.02 (near the lower band)
                target = df[col_b] * float(rule.get("col_b_mult", 1.0)) if _ensure_col(df, col_b) else None

            if target is not None:
                a_vals = df[col_a]
                if op == ">": s = a_vals > target
                elif op == "<": s = a_vals < target
                elif op == ">=": s = a_vals >= target
                elif op == "<=": s = a_vals <= target
                elif op == "==": s = a_vals == target

    elif t == "price_cross_above":
        if _ensure_col(df, col_a) and _ensure_col(df, col_b):
            a, b = df[col_a], df[col_b]
            s = (a > b) & (a.shift(1) <= b.shift(1))

    elif t == "price_cross_below":
        if _ensure_col(df, col_a) and _ensure_col(df, col_b):
            a, b = df[col_a], df[col_b]
            s = (a < b) & (a.shift(1) >= b.shift(1))

    elif t == "bb_touch_lower":
        pctb_col = f"{bb_id}_pctb"
        lower_col = f"{bb_id}_lower"
        if _ensure_col(df, pctb_col):
            s = df[pctb_col] <= 0
        elif _ensure_col(df, lower_col):
            s = df["Close"] <= df[lower_col]

    elif t == "bb_touch_upper":
        pctb_col = f"{bb_id}_pctb"
        upper_col = f"{bb_id}_upper"
        if _ensure_col(df, pctb_col):
            s = df[pctb_col] >= 1
        elif _ensure_col(df, upper_col):
            s = df["Close"] >= df[upper_col]

    elif t == "always":
        s = pd.Series(True, index=df.index)

    elif t == "holding_days":
        # Days since the current position was opened; filled in by backtest()
        if _ensure_col(df, "days_held"):
            s = df["days_held"] >= float(rule.get("threshold_days", 1))

    gate_rules = rule.get("gate_rules", [])
    if not isinstance(gate_rules, list):
        gate_rules = [gate_rules]

    old_gate = rule.get("gate_rule")
    if old_gate:
        gate_rules.append(old_gate)

    for g_rule in gate_rules:
        if not g_rule: continue
        if "conditions" in g_rule:
            gate_s = compute_signal(df, g_rule)
        else:
            gate_s = _compute_primary(df, g_rule)
        s = s & gate_s

    min_consec = rule.get("min_consec", 1)
    if min_consec > 1:
        s = _apply_consecutive(s, min_consec)

    return s


def _apply_consecutive(signal: pd.Series, n: int) -> pd.Series:
    if n <= 1:
        return signal
    rolling_sum = signal.rolling(window=n).sum()
    return rolling_sum >= n


def compute_signal(df: pd.DataFrame, rule_group: Dict[str, Any]) -> pd.Series:
    conditions = rule_group.get("conditions", [])
    logic = rule_group.get("logic", "AND")
    consecutive = rule_group.get("consecutive", 1)
    gate_rule = rule_group.get("gate", None)

    if not conditions:
        return pd.Series(False, index=df.index)

    signals = [_compute_primary(df, c) for c in conditions]
    if logic == "OR":
        combined = pd.concat(signals, axis=1).any(axis=1)
    else:
        combined = pd.concat(signals, axis=1).all(axis=1)

    if consecutive > 1:
        combined = _apply_consecutive(combined, consecutive)

    if gate_rule:
        gate_signal = compute_signal(df, gate_rule)
        combined = combined & gate_signal

    return combined.fillna(False)


# ─────────────────────────────────────────
# DCA Date Generator
# ─────────────────────────────────────────

def generate_dca_dates(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    s = pd.Series(False, index=index)
    if freq == "weekly":
        for i, date in enumerate(index):
            if date.weekday() == 0:
                s.iloc[i] = True
            elif i > 0 and date.weekday() < index[i - 1].weekday():
                s.iloc[i] = True
    elif freq == "biweekly":
        last_triggered = None
        for i, date in enumerate(index):
            if last_triggered is None or (date - last_triggered).days >= 14:
                s.iloc[i] = True
                last_triggered = date
    elif freq == "monthly":
        seen_months = set()
        for i, date in enumerate(index):
            key = (date.year, date.month)
            if key not in seen_months:
                s.iloc[i] = True
                seen_months.add(key)
    return s


# ─────────────────────────────────────────
# Backtest Engine
# ─────────────────────────────────────────

# Columns whose values depend on the simulated position. Rules that reference
# them are re-evaluated day by day instead of once up front.
DYNAMIC_COLS = ("avg_cost_basis", "days_held")

DEFAULT_COMMISSION_RATE = 0.00015   # 0.015% per side (typical online brokerage)
DEFAULT_SELL_TAX_RATE = 0.0020      # KOSPI 2026: transaction tax 0.05% + rural special tax 0.15%
DEFAULT_DIVIDEND_TAX_RATE = 0.154   # Korean dividend income tax incl. local tax


def _rule_is_dynamic(rule_group: Optional[Dict]) -> bool:
    if not rule_group:
        return False
    s = json.dumps(rule_group, ensure_ascii=False)
    return any(c in s for c in DYNAMIC_COLS) or '"holding_days"' in s


def _rule_lookback(rule_group: Optional[Dict]) -> int:
    """Rows of history needed to evaluate a rule group on a trailing window."""
    if not rule_group:
        return 2
    n = 1

    def walk(obj):
        nonlocal n
        if isinstance(obj, dict):
            for k in ("min_consec", "consecutive"):
                v = obj.get(k)
                if isinstance(v, (int, float)):
                    n = max(n, int(v))
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(rule_group)
    return n + 2   # +1 for shift(1) in cross rules, +1 margin


def backtest(
    df: pd.DataFrame,
    buy_rule_group: Optional[Dict],
    sell_rule_group: Optional[Dict],
    initial_cash: float = 10_000_000,
    signal_buy_qty: int = 1,
    sell_mode: str = "fixed",
    sell_qty: int = 1,
    sell_pct: float = 0.5,
    buy_mode: str = "signal",
    dca_freq: str = "weekly",
    dca_qty_or_amount: float = 1,
    dca_use_amount: bool = False,
    allow_short: bool = False,
    commission_rate: float = DEFAULT_COMMISSION_RATE,
    sell_tax_rate: float = DEFAULT_SELL_TAX_RATE,
    execution: str = "next_open",
    cash_rate: float = 0.0,
    dividend_tax_rate: float = DEFAULT_DIVIDEND_TAX_RATE,
) -> Dict[str, Any]:
    """
    Daily single-stock backtest.

    execution:
        "next_open" — a signal computed from day t's close is filled at day t+1's open
                      (default; no look-ahead). Scheduled DCA buys fill at the open
                      of their scheduled day.
        "close"     — signals and DCA fill at the same day's close (optimistic).
    Costs: commission_rate on every fill, sell_tax_rate on every sell (including
    short sales). Buys are limited to what cash can pay for; shorts are not.
    """
    empty = {"trades": pd.DataFrame(), "portfolio_value": pd.DataFrame(), "metrics": {},
             "buy_signal": pd.Series(dtype=bool), "sell_signal": pd.Series(dtype=bool),
             "dca_signal": pd.Series(dtype=bool), "trade_returns": []}
    if df is None or df.empty or "Close" not in df.columns:
        return empty
    if execution not in ("next_open", "close"):
        raise ValueError(f"execution must be 'next_open' or 'close', got {execution!r}")

    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if "Open" not in df.columns:
        df["Open"] = df["Close"]
    for c in DYNAMIC_COLS:
        df[c] = 0.0

    has_dynamic_buy = _rule_is_dynamic(buy_rule_group)
    has_dynamic_sell = _rule_is_dynamic(sell_rule_group)
    lb_buy = _rule_lookback(buy_rule_group)
    lb_sell = _rule_lookback(sell_rule_group)

    buy_signal_static = compute_signal(df, buy_rule_group) if buy_rule_group else pd.Series(False, index=df.index)
    sell_signal_static = compute_signal(df, sell_rule_group) if sell_rule_group else pd.Series(False, index=df.index)
    # Recorded signals (dynamic rules are filled in during the loop)
    buy_signal_rec = buy_signal_static.copy()
    sell_signal_rec = sell_signal_static.copy()

    dca_signal = pd.Series(False, index=df.index)
    if buy_mode in ("dca", "signal+dca"):
        dca_signal = generate_dca_dates(df.index, dca_freq)
    use_signal_buys = buy_mode in ("signal", "signal+dca")

    # ── state ──
    st = {
        "cash": float(initial_cash), "holdings": 0, "avg_cost": 0.0,
        "entry_ord": 0.0,          # quantity-weighted entry date (holding-period metric)
        "open_ord": None,          # date the current position was opened (holding_days rule)
        "fees": 0.0, "taxes": 0.0, "dividends": 0.0, "interest": 0.0,
    }
    trades_list, portfolio_values = [], []
    holding_periods, trade_returns = [], []

    def record(date, action, price, qty, fee, tax, mark):
        trades_list.append({
            "date": date, "action": action, "price": price, "qty": qty,
            "fee": round(fee, 2), "tax": round(tax, 2),
            "cash": round(st["cash"], 2), "holdings": st["holdings"],
            "portfolio_value": round(st["cash"] + st["holdings"] * mark, 2),
        })

    def close_out(date, qty_closed, price, side):
        """Log the realised return of closing qty_closed units, net of costs."""
        c, t = commission_rate, sell_tax_rate
        if side == "long":
            ret = price * (1 - c - t) / (st["avg_cost"] * (1 + c)) - 1
        else:   # short: sold at avg_cost (paid c+t), bought back at price (pays c)
            ret = st["avg_cost"] * (1 - c - t) / (price * (1 + c)) - 1
        trade_returns.append(ret * 100)
        holding_periods.append((date.toordinal() - st["entry_ord"], qty_closed))

    def do_buy(date, price, qty, action, mark, cash_limited=True):
        if qty <= 0 or price <= 0:
            return
        h = st["holdings"]
        if cash_limited and h >= 0:
            affordable = int(st["cash"] // (price * (1 + commission_rate)))
            qty = min(qty, affordable)
        elif cash_limited and h < 0:
            # covering a short is always allowed; adding a new long beyond the cover needs cash
            cover = min(qty, -h)
            extra = qty - cover
            cash_after_cover = st["cash"] - cover * price * (1 + commission_rate)
            affordable = max(0, int(cash_after_cover // (price * (1 + commission_rate))))
            qty = cover + min(extra, affordable)
        if qty <= 0:
            return
        fee = qty * price * commission_rate
        ord_ = date.toordinal()
        if h < 0:
            cover = min(-h, qty)
            close_out(date, cover, price, "short")
            new_h = h + qty
            if new_h > 0:
                st["avg_cost"], st["entry_ord"], st["open_ord"] = price, float(ord_), ord_
            elif new_h == 0:
                st["avg_cost"], st["entry_ord"], st["open_ord"] = 0.0, 0.0, None
        else:
            new_h = h + qty
            if h == 0:
                st["avg_cost"], st["entry_ord"], st["open_ord"] = price, float(ord_), ord_
            else:
                st["avg_cost"] = (st["avg_cost"] * h + price * qty) / new_h
                st["entry_ord"] = (st["entry_ord"] * h + ord_ * qty) / new_h
        st["cash"] -= qty * price + fee
        st["holdings"] = new_h
        st["fees"] += fee
        record(date, action, price, qty, fee, 0.0, mark)

    def do_sell(date, price, mark):
        h = st["holdings"]
        if price <= 0:
            return
        if sell_mode == "pct" and h > 0:
            qty = max(1, int(h * sell_pct))
        else:
            qty = sell_qty
        if h > 0:
            qty = qty if allow_short else min(qty, h)
        elif not allow_short:
            return
        if qty <= 0:
            return
        fee = qty * price * commission_rate
        tax = qty * price * sell_tax_rate
        ord_ = date.toordinal()
        new_h = h - qty
        if h > 0:
            close_out(date, min(h, qty), price, "long")
            if new_h < 0:
                st["avg_cost"], st["entry_ord"], st["open_ord"] = price, float(ord_), ord_
            elif new_h == 0:
                st["avg_cost"], st["entry_ord"], st["open_ord"] = 0.0, 0.0, None
        else:   # opening / adding to a short
            if h == 0:
                st["avg_cost"], st["entry_ord"], st["open_ord"] = price, float(ord_), ord_
            else:
                st["avg_cost"] = (st["avg_cost"] * -h + price * qty) / -new_h
                st["entry_ord"] = (st["entry_ord"] * -h + ord_ * qty) / -new_h
        st["cash"] += qty * price - fee - tax
        st["holdings"] = new_h
        st["fees"] += fee
        st["taxes"] += tax
        record(date, "SELL", price, qty, fee, tax, mark)

    def signal_today(i, date, rule_group, static, dynamic, lookback, rec):
        if not rule_group:
            return False
        if not dynamic:
            return bool(static.iloc[i])
        df.iat[i, df.columns.get_loc("avg_cost_basis")] = st["avg_cost"]
        df.iat[i, df.columns.get_loc("days_held")] = (
            date.toordinal() - st["open_ord"] if st["open_ord"] is not None else 0)
        window = df.iloc[max(0, i - lookback + 1): i + 1]
        fired = bool(compute_signal(window, rule_group).iloc[-1])
        rec.iloc[i] = fired
        return fired

    pending_buy = pending_sell = False
    next_open = execution == "next_open"

    closes = df["Close"].to_numpy(dtype=float)
    opens = df["Open"].to_numpy(dtype=float)
    dates = df.index
    # No fills on days without trading (halts); orders wait for the next trading day.
    tradable = (df["Volume"].fillna(0) > 0).to_numpy() if "Volume" in df.columns else np.ones(len(df), bool)
    # Cash dividends per share on their ex-dates (column added by prepare_strategy_data when available)
    divs = df["Dividend"].fillna(0).to_numpy(dtype=float) if "Dividend" in df.columns else np.zeros(len(df))
    daily_cash_rate = (1 + cash_rate) ** (1 / 252) - 1

    for i in range(len(df)):
        date = dates[i]
        close = closes[i]
        open_ = opens[i] if (not np.isnan(opens[i]) and opens[i] > 0) else close
        if pd.isna(close) or close <= 0:
            last = portfolio_values[-1]["close"] if portfolio_values else 0
            portfolio_values.append({"date": date, "portfolio_value": st["cash"] + st["holdings"] * last,
                                     "cash": st["cash"], "holdings": st["holdings"], "close": last})
            continue

        fill_px = open_ if next_open else close

        # 0) overnight items: interest on cash held since the last trading day, dividends on ex-date
        if i > 0 and daily_cash_rate and st["cash"] > 0:
            interest = st["cash"] * daily_cash_rate
            st["cash"] += interest
            st["interest"] += interest
        if divs[i] and st["holdings"]:
            # longs receive the dividend net of tax; a short position pays it in full
            amount = st["holdings"] * divs[i] * ((1 - dividend_tax_rate) if st["holdings"] > 0 else 1.0)
            st["cash"] += amount
            st["dividends"] += amount

        can_fill = bool(tradable[i])

        # 1) scheduled DCA buy (a DCA date that falls on a halt is skipped)
        if can_fill and dca_signal.iloc[i] and not (allow_short and st["holdings"] < 0):
            qty = int(dca_qty_or_amount // fill_px) if dca_use_amount else int(dca_qty_or_amount)
            do_buy(date, fill_px, qty, "BUY(DCA)", close)

        # 2) orders from earlier signals (next_open mode); kept pending through halts
        carried_buy = carried_sell = False
        if next_open:
            if can_fill:
                if pending_buy:
                    do_buy(date, open_, int(signal_buy_qty), "BUY", close)
                if pending_sell:
                    do_sell(date, open_, close)
            else:
                carried_buy, carried_sell = pending_buy, pending_sell
            pending_buy = pending_sell = False

        # 3) today's signals, evaluated on today's close
        is_buy = use_signal_buys and signal_today(
            i, date, buy_rule_group, buy_signal_static, has_dynamic_buy, lb_buy, buy_signal_rec)
        if next_open:
            pending_buy = is_buy or carried_buy
        elif is_buy and can_fill:
            do_buy(date, close, int(signal_buy_qty), "BUY", close)

        # A sell signal acts only on a position that existed when the signal was formed.
        # - Flat: nothing to sell (and avg_cost_basis is 0, so "Close <= avg_cost_basis x 0.93"
        #   would be true every flat day).
        # - Buy signal on the same day: the sell is ignored; otherwise the new shares would be
        #   bought and sold at the same price, paying costs for nothing.
        # Short-selling strategies keep the old behaviour (a sell may open a short).
        buy_now = pending_buy if next_open else is_buy
        can_sell = (st["holdings"] > 0 and not buy_now) or allow_short
        is_sell = can_sell and signal_today(
            i, date, sell_rule_group, sell_signal_static, has_dynamic_sell, lb_sell, sell_signal_rec)
        if next_open:
            pending_sell = is_sell or carried_sell
        elif is_sell and can_fill:
            do_sell(date, close, close)

        portfolio_values.append({"date": date, "portfolio_value": st["cash"] + st["holdings"] * close,
                                 "cash": st["cash"], "holdings": st["holdings"], "close": close})

    # Close any open position at the last close
    if st["holdings"] != 0 and portfolio_values:
        last_date = portfolio_values[-1]["date"]
        last_price = portfolio_values[-1]["close"]
        h = st["holdings"]
        fee = abs(h) * last_price * commission_rate
        if h > 0:
            tax = h * last_price * sell_tax_rate
            close_out(last_date, h, last_price, "long")
            st["cash"] += h * last_price - fee - tax
            action = "SELL(FORCED)"
        else:
            tax = 0.0
            close_out(last_date, -h, last_price, "short")
            st["cash"] -= -h * last_price + fee
            action = "COVER(FORCED)"
        st["fees"] += fee
        st["taxes"] += tax
        st["holdings"] = 0
        record(last_date, action, last_price, abs(h), fee, tax, last_price)
        portfolio_values[-1]["portfolio_value"] = st["cash"]
        portfolio_values[-1]["cash"] = st["cash"]
        portfolio_values[-1]["holdings"] = 0

    trades_df = pd.DataFrame(trades_list).set_index("date") if trades_list else pd.DataFrame()
    pv_df = pd.DataFrame(portfolio_values).set_index("date") if portfolio_values else pd.DataFrame()
    metrics = _compute_metrics(pv_df, initial_cash, trades_df, holding_periods, trade_returns,
                               st["fees"], st["taxes"])
    metrics["total_dividends"] = float(round(st["dividends"], 0))
    metrics["total_interest"] = float(round(st["interest"], 0))
    return {
        "trades": trades_df,
        "portfolio_value": pv_df,
        "buy_signal": buy_signal_rec.fillna(False).astype(bool),
        "sell_signal": sell_signal_rec.fillna(False).astype(bool),
        "dca_signal": dca_signal,
        "metrics": metrics,
        "trade_returns": trade_returns,
    }


def _compute_metrics(pv_df, initial_cash, trades_df, holding_periods, trade_returns=None,
                     total_fees=0.0, total_taxes=0.0):
    if pv_df.empty or "portfolio_value" not in pv_df.columns:
        return {}
    trade_returns = trade_returns or []

    pv = pv_df["portfolio_value"]
    final_value = float(pv.iloc[-1])
    total_return = (final_value - initial_cash) / initial_cash * 100

    n_days = (pv_df.index[-1] - pv_df.index[0]).days
    n_years = n_days / 365.25
    cagr = ((final_value / initial_cash) ** (1 / max(n_years, 0.01)) - 1) * 100 if final_value > 0 else -100.0

    # Sharpe on the full equity curve (idle cash days count as 0% days), risk-free = 0
    daily_returns = pv.pct_change().dropna()
    sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) \
        if len(daily_returns) > 1 and daily_returns.std() > 0 else 0.0

    drawdown = pv / pv.cummax() - 1
    max_drawdown = drawdown.min() * 100

    # Exposure: average share of portfolio value held in the stock (absolute, so shorts count)
    exposure = 0.0
    if {"holdings", "close"} <= set(pv_df.columns):
        gross = (pv_df["holdings"].abs() * pv_df["close"]) / pv.where(pv > 0)
        exposure = float(gross.fillna(0).mean() * 100)

    def clean(x, default=0.0):
        return default if x is None or np.isnan(x) or np.isinf(x) else x

    # Win rate: share of closed positions (incl. partial exits) with a positive return
    # after costs, measured against the position's average cost.
    win_rate = (sum(r > 0 for r in trade_returns) / len(trade_returns) * 100) if trade_returns else 0.0

    avg_holding_days = 0.0
    if holding_periods:
        tq = sum(q for _, q in holding_periods)
        avg_holding_days = sum(d * q for d, q in holding_periods) / tq if tq > 0 else 0.0

    n_trades = len(trades_df) if not trades_df.empty else 0
    buy_count = int(trades_df["action"].str.startswith("BUY").sum()) if n_trades else 0

    out = {
        "total_return": round(clean(total_return), 2),
        "cagr": round(clean(cagr, -100.0 if final_value <= 0 else 0.0), 3),
        "sharpe": round(clean(sharpe), 2),
        "max_drawdown": round(clean(max_drawdown), 2),
        "n_trades": n_trades,
        "buy_count": buy_count,
        "n_exits": len(trade_returns),
        "win_rate": round(win_rate, 2),
        "avg_holding_days": round(avg_holding_days, 1),
        "exposure_pct": round(exposure, 1),
        "final_value": round(final_value, 0),
        "invested": initial_cash,
        "total_fees": round(total_fees, 0),
        "total_taxes": round(total_taxes, 0),
        "max_trade_profit_pct": round(max(trade_returns), 2) if trade_returns else 0.0,
        "max_trade_loss_pct": round(min(trade_returns), 2) if trade_returns else 0.0,
    }
    # plain Python numbers (JSON-friendly)
    return {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) if isinstance(v, (int, float, np.number)) else v
            for k, v in out.items()}


BACKTEST_PARAM_KEYS = (
    "initial_cash", "signal_buy_qty", "sell_mode", "sell_qty", "sell_pct", "buy_mode",
    "dca_freq", "dca_qty_or_amount", "dca_use_amount", "allow_short",
    "commission_rate", "sell_tax_rate", "execution", "cash_rate", "dividend_tax_rate",
)


def backtest_kwargs_from_strategy(strategy_def: Dict[str, Any], **overrides) -> Dict[str, Any]:
    """Map a saved strategy JSON (plus UI overrides) to backtest() keyword arguments."""
    s = dict(strategy_def or {})
    use_amount = bool(s.get("dca_use_amount", False))
    kw = {
        "signal_buy_qty": int(s.get("signal_buy_qty", 1)),
        "sell_mode": s.get("sell_mode", "fixed"),
        "sell_qty": int(s.get("sell_qty", 1)),
        "sell_pct": float(s.get("sell_pct", 0.5)),
        "buy_mode": s.get("buy_mode", "signal") if s.get("buy_mode") in ("signal", "dca", "signal+dca") else "signal",
        "dca_freq": s.get("dca_freq", "weekly"),
        "dca_use_amount": use_amount,
        "dca_qty_or_amount": float(s.get("dca_amount", 500_000)) if use_amount else int(s.get("dca_qty", 1)),
        "allow_short": bool(s.get("allow_short", False)),
    }
    if kw["allow_short"] and kw["sell_mode"] == "pct":
        kw["sell_mode"] = "fixed"
    if "cash_rate" in s:
        kw["cash_rate"] = float(s["cash_rate"])
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return {k: v for k, v in kw.items() if k in BACKTEST_PARAM_KEYS}


def run_parameter_sweep(
    df: pd.DataFrame,
    buy_rule_group: Optional[Dict],
    sell_rule_group: Optional[Dict],
    param_ranges: Dict[str, List[Any]],
    base_params: Dict[str, Any],
) -> pd.DataFrame:
    import itertools

    keys = list(param_ranges.keys())
    results = []
    for combo in itertools.product(*param_ranges.values()):
        params = {**base_params, **dict(zip(keys, combo))}
        kw = {k: v for k, v in params.items() if k in BACKTEST_PARAM_KEYS}
        metrics = backtest(df=df, buy_rule_group=buy_rule_group,
                           sell_rule_group=sell_rule_group, **kw).get("metrics", {})
        row = dict(zip(keys, combo))
        row.update({k: metrics.get(k, 0) for k in
                    ("total_return", "sharpe", "max_drawdown", "win_rate", "exposure_pct")})
        results.append(row)
    return pd.DataFrame(results)


DERIVED_WINDOW = 100   # rows in the rolling window behind *_max/_min/_q1/_median/_q3/_mean


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add change and rolling-statistic columns for every numeric column
    (e.g. Close_pct_chg, rsi14_q3). Rolling statistics need a full
    DERIVED_WINDOW of history; before that they are NaN.
    """
    base_cols = [c for c in df.columns if c not in ("Open", "High", "Low", "Volume")]
    base_cols = [c for c in base_cols if pd.api.types.is_numeric_dtype(df[c])]
    new = {}
    for col in base_cols:
        x = df[col]
        new[f"{col}_pct_chg"] = x.pct_change(fill_method=None) * 100
        new[f"{col}_log_chg"] = np.log(x / x.shift(1).replace(0, np.nan))
        rolling = x.rolling(DERIVED_WINDOW, min_periods=DERIVED_WINDOW)
        new[f"{col}_max"] = rolling.max()
        new[f"{col}_min"] = rolling.min()
        new[f"{col}_q1"] = rolling.quantile(0.25)
        new[f"{col}_median"] = rolling.quantile(0.50)
        new[f"{col}_q3"] = rolling.quantile(0.75)
        new[f"{col}_mean"] = rolling.mean()
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    if "Close" in df.columns:
        df["max_20w"] = df["Close_max"]
        df["q1_20w"] = df["Close_q1"]
        df["q2_20w"] = df["Close_median"]
        df["q3_20w"] = df["Close_q3"]
    return df


def clean_ohlcv(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """
    Make bars usable for indicators and fills:
    - drop duplicate dates, sort
    - halt days (Open/High/Low missing or 0, Volume 0) become flat bars at the close with Volume 0;
      the engine does not fill orders on zero-volume days
    - High/Low are widened to enclose Open/Close (split back-adjustment rounds by a tick)
    """
    df = ohlcv[~ohlcv.index.duplicated(keep="last")].sort_index().copy()
    for c in ("Open", "High", "Low", "Close"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df = df[df["Close"] > 0]
    if {"Open", "High", "Low"} <= set(df.columns):
        for c in ("Open", "High", "Low"):
            bad = df[c].isna() | (df[c] <= 0)
            df.loc[bad, c] = df.loc[bad, "Close"]
        df["High"] = df[["High", "Open", "Close"]].max(axis=1)
        df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
    return df


def required_history_rows(config) -> int:
    """Rows to load before the backtest start so every column is fully formed on day one."""
    from src.analysis.indicators import warmup_rows
    return warmup_rows(config) + DERIVED_WINDOW + 5


def build_feature_frame(ohlcv: pd.DataFrame, start=None, end=None, investor: Optional[pd.DataFrame] = None,
                        config=None) -> Tuple[Optional[pd.DataFrame], Optional[List[str]]]:
    """
    Compute indicators and derived columns on `ohlcv` (which may include history before
    `start`), then trim to [start, end]. Values at `start` therefore use real history
    instead of a truncated window.
    """
    from src.analysis.indicators import calculate_indicators
    from src.data_pipeline.loader import load_indicator_config

    if ohlcv is None or ohlcv.empty:
        return None, None
    config = config if config is not None else load_indicator_config()
    df = clean_ohlcv(ohlcv)
    if end is not None:
        df = df.loc[:pd.Timestamp(end)]
    if start is not None:
        start_ts = pd.Timestamp(start)
        pos = int(df.index.searchsorted(start_ts))
        df = df.iloc[max(0, pos - required_history_rows(config)):]

    if investor is not None and not investor.empty:
        inv_map = {
            'Individual_Net_Buy_Qty': 'inv_qty_개인',
            'Foreign_Net_Buy_Qty': 'inv_qty_외인',
            'Institutional_Net_Buy_Qty': 'inv_qty_기관',
            'Individual_Net_Buy_Amt': 'inv_amt_개인',
            'Foreign_Net_Buy_Amt': 'inv_amt_외인',
            'Institutional_Net_Buy_Amt': 'inv_amt_기관',
            'Individual_Vol': 'inv_vol_개인',
            'Foreign_Vol': 'inv_vol_외인',
            'Institutional_Vol': 'inv_vol_기관',
            'Individual_Buy_Qty': 'buy_qty_개인',
            'Foreign_Buy_Qty': 'buy_qty_외인',
            'Institutional_Buy_Qty': 'buy_qty_기관',
            'Individual_Sell_Qty': 'sell_qty_개인',
            'Foreign_Sell_Qty': 'sell_qty_외인',
            'Institutional_Sell_Qty': 'sell_qty_기관',
        }
        inv = investor.rename(columns={k: v for k, v in inv_map.items() if k in investor.columns})
        df = df.join(inv, how='left')

    df = calculate_indicators(df, config)
    df = add_derived_columns(df)
    if start is not None:
        df = df.loc[pd.Timestamp(start):]
    if df.empty:
        return None, None

    available_cols = [c for c in df.columns if c not in ["Open", "High", "Low", "Volume"]]
    if "avg_cost_basis" not in available_cols:
        available_cols.append("avg_cost_basis")
    return df, available_cols


def prepare_strategy_data(ticker_symbol: str, start_date, end_date) -> Tuple[Optional[pd.DataFrame], Optional[List[str]]]:
    """Load a ticker's full history and build backtest features for [start_date, end_date]."""
    from src.data_pipeline.loader import load_ohlcv, load_investor_data

    ohlcv = load_ohlcv(ticker_symbol)          # full history, used as warm-up before start_date
    df, cols = build_feature_frame(ohlcv, start_date, end_date, investor=load_investor_data(ticker_symbol))
    if df is not None:
        df = attach_dividends(df, load_dividends(ticker_symbol))
    return df, cols


def load_dividends(ticker_symbol: str) -> Optional[pd.Series]:
    """Cash dividend per share by ex-date from data/dividends/{code}.parquet, if collected."""
    import os
    path = f"data/dividends/{ticker_symbol}.parquet"
    if not os.path.exists(path):
        return None
    d = pd.read_parquet(path)
    s = d["Dividend"] if "Dividend" in d.columns else d.iloc[:, 0]
    s.index = pd.to_datetime(s.index).tz_localize(None) if getattr(s.index, "tz", None) else pd.to_datetime(s.index)
    return s.astype(float)


def attach_dividends(df: pd.DataFrame, dividends: Optional[pd.Series]) -> pd.DataFrame:
    """Put each dividend on the first trading day on or after its ex-date (column 'Dividend')."""
    df = df.copy()
    df["Dividend"] = 0.0
    if dividends is None or dividends.empty:
        return df
    pos = df.index.searchsorted(dividends.index)
    for p, amount in zip(pos, dividends.to_numpy()):
        if p < len(df):
            df.iloc[p, df.columns.get_loc("Dividend")] += amount
    return df
