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
            # Resolve target: another column or a constant
            if rule.get("use_constant", False):
                target = float(rule.get("constant_value", 0))
            else:
                target = df[col_b] if _ensure_col(df, col_b) else None
            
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

    # ── Apply per-condition gates (AND filters) ──
    # Support both 'gate_rule' (single) for backward compatibility and 'gate_rules' (list)
    gate_rules = rule.get("gate_rules", [])
    if not isinstance(gate_rules, list):
        gate_rules = [gate_rules]
    
    # Also check the old single 'gate_rule' key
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

    # ── Apply per-condition consecutive requirement ──
    # Requirement: primary AND all gates must be true for N consecutive days.
    min_consec = rule.get("min_consec", 1)
    if min_consec > 1:
        s = _apply_consecutive(s, min_consec)

    return s


def _apply_consecutive(signal: pd.Series, n: int) -> pd.Series:
    """Only keep True on the N-th consecutive True (rolling window = n, all True)."""
    if n <= 1:
        return signal
    rolling_sum = signal.rolling(window=n).sum()
    return rolling_sum >= n


def compute_signal(df: pd.DataFrame, rule_group: Dict[str, Any]) -> pd.Series:
    """
    Compute a combined signal from a rule group.
    rule_group = {
        "conditions": [<primary_rule>, ...],  # AND-combined
        "logic": "AND" | "OR",
        "consecutive": int (default 1),
        "gate": <another rule_group or None>
    }
    Returns boolean Series.
    """
    conditions = rule_group.get("conditions", [])
    logic = rule_group.get("logic", "AND")
    consecutive = rule_group.get("consecutive", 1)
    gate_rule = rule_group.get("gate", None)

    if not conditions:
        return pd.Series(False, index=df.index)

    # Combine primary conditions
    signals = [_compute_primary(df, c) for c in conditions]
    if logic == "OR":
        combined = pd.concat(signals, axis=1).any(axis=1)
    else:
        combined = pd.concat(signals, axis=1).all(axis=1)

    # Apply consecutive filter
    if consecutive > 1:
        combined = _apply_consecutive(combined, consecutive)

    # Apply gate condition (AND gate)
    if gate_rule:
        gate_signal = compute_signal(df, gate_rule)
        combined = combined & gate_signal

    return combined.fillna(False)


# ─────────────────────────────────────────
# DCA Date Generator
# ─────────────────────────────────────────

def generate_dca_dates(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    """Return boolean Series True on DCA purchase days."""
    s = pd.Series(False, index=index)
    if freq == "weekly":
        # Every Monday (or next trading day in index)
        for i, date in enumerate(index):
            if date.weekday() == 0:  # Monday
                s.iloc[i] = True
            elif i > 0 and date.weekday() < index[i - 1].weekday():
                # week boundary crossed (for non-Monday trading calendars)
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
) -> Dict[str, Any]:
    if df is None or df.empty or "Close" not in df.columns:
        return {"trades": pd.DataFrame(), "portfolio_value": pd.Series(dtype=float), "metrics": {}}

    df = df.copy()
    df.index = pd.to_datetime(df.index)

    # Compute static signals
    buy_signal_static = compute_signal(df, buy_rule_group) if buy_rule_group else pd.Series(False, index=df.index)
    sell_signal_static = compute_signal(df, sell_rule_group) if sell_rule_group else pd.Series(False, index=df.index)

    # DCA dates
    dca_signal = pd.Series(False, index=df.index)
    if buy_mode in ("dca", "signal+dca"):
        dca_signal = generate_dca_dates(df.index, dca_freq)

    # State variables
    cash = initial_cash
    holdings = 0
    trades_list = []
    portfolio_values = []
    weighted_entry_ordinal = 0.0
    avg_cost_basis = 0.0
    holding_periods = []
    trade_returns = []

    def check_dynamic(rule_group):
        if not rule_group: return False
        return "avg_cost_basis" in json.dumps(rule_group)

    has_dynamic_buy = check_dynamic(buy_rule_group)
    has_dynamic_sell = check_dynamic(sell_rule_group)

    if "avg_cost_basis" not in df.columns:
        df["avg_cost_basis"] = 0.0

    for date, row in df.iterrows():
        price = float(row["Close"])
        if pd.isna(price) or price <= 0:
            portfolio_values.append({"date": date, "portfolio_value": cash + holdings * (price if not pd.isna(price) else 0), "cash": cash, "holdings": holdings, "close": 0})
            continue

        trade_today = []

        # 1. DCA buy
        if dca_signal[date] and not (allow_short and holdings < 0):
            qty = max(1, int(dca_qty_or_amount // price)) if dca_use_amount else int(dca_qty_or_amount)
            cost = qty * price
            if cash >= cost and qty > 0:
                new_holdings = holdings + qty
                current_ord = date.toordinal()
                if holdings == 0:
                    weighted_entry_ordinal = float(current_ord)
                    avg_cost_basis = float(price)
                else:
                    weighted_entry_ordinal = (weighted_entry_ordinal * holdings + current_ord * qty) / new_holdings
                    avg_cost_basis = (avg_cost_basis * holdings + price * qty) / new_holdings
                cash -= cost
                holdings = new_holdings
                trade_today.append({"date": date, "action": "BUY(DCA)", "price": price, "qty": qty, "cash": cash, "holdings": holdings, "portfolio_value": cash + holdings * price})

        # 2. Signal Buy
        if has_dynamic_buy:
            temp_df = df.loc[[date]].copy()
            temp_df.at[date, "avg_cost_basis"] = avg_cost_basis
            is_buy_triggered = compute_signal(temp_df, buy_rule_group).iloc[0]
        else:
            is_buy_triggered = buy_signal_static.get(date, False)

        if is_buy_triggered:
            qty = signal_buy_qty
            cost = qty * price
            if qty > 0:
                old_holdings = holdings
                new_holdings = holdings + qty
                current_ord = date.toordinal()
                if old_holdings < 0:
                    cover_qty = min(abs(old_holdings), qty)
                    trade_ret = (avg_cost_basis / price - 1) * 100
                    trade_returns.append(trade_ret)
                    days_held = current_ord - weighted_entry_ordinal
                    holding_periods.append((days_held, cover_qty))
                    if qty > abs(old_holdings):
                        weighted_entry_ordinal = float(current_ord)
                        avg_cost_basis = float(price)
                    elif new_holdings == 0:
                        weighted_entry_ordinal = 0.0
                        avg_cost_basis = 0.0
                else:
                    if old_holdings == 0:
                        weighted_entry_ordinal = float(current_ord)
                        avg_cost_basis = float(price)
                    else:
                        weighted_entry_ordinal = (weighted_entry_ordinal * old_holdings + current_ord * qty) / new_holdings
                        avg_cost_basis = (avg_cost_basis * old_holdings + price * qty) / new_holdings
                cash -= cost
                holdings = new_holdings
                trade_today.append({"date": date, "action": "BUY", "price": price, "qty": qty, "cash": cash, "holdings": holdings, "portfolio_value": cash + holdings * price})

        # 3. Sell Logic
        if has_dynamic_sell:
            temp_df = df.loc[[date]].copy()
            temp_df.at[date, "avg_cost_basis"] = avg_cost_basis
            is_sell_triggered = compute_signal(temp_df, sell_rule_group).iloc[0]
        else:
            is_sell_triggered = sell_signal_static.get(date, False)

        if is_sell_triggered:
            qty_to_sell = max(1, int(holdings * sell_pct)) if sell_mode == "pct" and holdings > 0 else sell_qty
            if qty_to_sell > 0 or (allow_short and qty_to_sell != 0):
                actual_qty_sold = qty_to_sell
                old_holdings = holdings
                new_holdings = holdings - actual_qty_sold
                current_ord = date.toordinal()
                if old_holdings > 0:
                    units_closed = min(old_holdings, actual_qty_sold)
                    trade_ret = (price / avg_cost_basis - 1) * 100 if avg_cost_basis > 0 else 0
                    trade_returns.append(trade_ret)
                    days_held = current_ord - weighted_entry_ordinal
                    holding_periods.append((days_held, units_closed))
                    if actual_qty_sold > old_holdings:
                        if allow_short:
                            weighted_entry_ordinal = float(current_ord)
                            avg_cost_basis = float(price)
                        else:
                            actual_qty_sold = old_holdings
                            new_holdings = 0
                    elif new_holdings == 0:
                        weighted_entry_ordinal = 0.0
                        avg_cost_basis = 0.0
                else:
                    if allow_short:
                        if old_holdings == 0:
                            weighted_entry_ordinal = float(current_ord)
                            avg_cost_basis = float(price)
                        else:
                            weighted_entry_ordinal = (weighted_entry_ordinal * abs(old_holdings) + current_ord * actual_qty_sold) / abs(new_holdings)
                            avg_cost_basis = (avg_cost_basis * abs(old_holdings) + price * actual_qty_sold) / abs(new_holdings)
                    else:
                        actual_qty_sold = 0
                if actual_qty_sold != 0:
                    cash += actual_qty_sold * price
                    holdings = new_holdings
                    trade_today.append({"date": date, "action": "SELL", "price": price, "qty": actual_qty_sold, "cash": cash, "holdings": holdings, "portfolio_value": cash + holdings * price})

        trades_list.extend(trade_today)
        portfolio_values.append({"date": date, "portfolio_value": cash + holdings * price, "cash": cash, "holdings": holdings, "close": price})

    # Final Forced Sell/Cover
    if holdings != 0 and not df.empty:
        last_date = df.index[-1]
        last_price = float(df.iloc[-1]["Close"])
        final_qty = holdings
        action = "SELL(FORCED)" if final_qty > 0 else "COVER(FORCED)"
        if final_qty > 0:
            trade_ret = (last_price / avg_cost_basis - 1) * 100 if avg_cost_basis > 0 else 0
        else:
            trade_ret = (avg_cost_basis / last_price - 1) * 100 if last_price > 0 else 0
        trade_returns.append(trade_ret)
        days_held = last_date.toordinal() - weighted_entry_ordinal
        holding_periods.append((days_held, abs(final_qty)))
        cash += final_qty * last_price
        holdings = 0
        trades_list.append({"date": last_date, "action": action, "price": last_price, "qty": abs(final_qty), "cash": cash, "holdings": holdings, "portfolio_value": cash})

    trades_df = pd.DataFrame(trades_list).set_index("date") if trades_list else pd.DataFrame()
    pv_df = pd.DataFrame(portfolio_values).set_index("date") if portfolio_values else pd.DataFrame()
    metrics = _compute_metrics(pv_df, initial_cash, trades_df, holding_periods, trade_returns)
    return {
        "trades": trades_df,
        "portfolio_value": pv_df,
        "buy_signal": buy_signal_static,
        "sell_signal": sell_signal_static,
        "dca_signal": dca_signal,
        "metrics": metrics,
        "trade_returns": trade_returns,
    }


def _compute_metrics(pv_df: pd.DataFrame, initial_cash: float, trades_df: pd.DataFrame, 
                     holding_periods: List[Tuple[int, int]], trade_returns: List[float] = None) -> Dict:
    if pv_df.empty or "portfolio_value" not in pv_df.columns:
        return {}

    final_value = pv_df["portfolio_value"].iloc[-1]
    total_return = (final_value - initial_cash) / initial_cash * 100

    # CAGR
    n_days = (pv_df.index[-1] - pv_df.index[0]).days
    n_years = n_days / 365.25
    cagr = ((final_value / initial_cash) ** (1 / max(n_years, 0.01)) - 1) * 100 if final_value > 0 else -100.0

    # Daily returns — 포지션 보유 기간만 사용 (현금 100% 기간의 0% 수익률 제외)
    daily_returns = pv_df["portfolio_value"].pct_change().dropna()
    if "holdings" in pv_df.columns:
        # 전일 또는 당일 보유량이 0이 아닌 날만 포함
        has_position = (pv_df["holdings"] != 0) | (pv_df["holdings"].shift(1, fill_value=0) != 0)
        active_returns = daily_returns[has_position.iloc[1:].values] if len(has_position) > 1 else daily_returns
    else:
        active_returns = daily_returns

    # Sharpe (annualized, risk-free = 0)
    sharpe = (active_returns.mean() / (active_returns.std() + 1e-9)) * np.sqrt(252) if len(active_returns) > 1 else 0.0

    # Max Drawdown
    rolling_max = pv_df["portfolio_value"].cummax()
    drawdown = (pv_df["portfolio_value"] - rolling_max) / (rolling_max + 1e-9)
    max_drawdown = drawdown.min() * 100

    # Robustness checks
    if np.isnan(sharpe) or np.isinf(sharpe): sharpe = 0.0
    if np.isnan(max_drawdown) or np.isinf(max_drawdown): max_drawdown = 0.0
    if np.isnan(total_return) or np.isinf(total_return): total_return = 0.0
    if np.isnan(cagr) or np.isinf(cagr): cagr = -100.0 if final_value <= 0 else 0.0

    # Win rate (sell trades)
    win_rate = None
    if not trades_df.empty and "action" in trades_df.columns:
        sell_trades = trades_df[trades_df["action"] == "SELL"]
        if len(sell_trades) > 0:
            # Simple: compare sell price to most recent buy price
            wins = 0
            last_buy_price = None
            for _, t in trades_df.iterrows():
                if "BUY" in t.get("action", ""):
                    last_buy_price = t["price"]
                elif t.get("action") == "SELL" and last_buy_price is not None:
                    wins += 1 if t["price"] > last_buy_price else 0
            win_rate = wins / len(sell_trades) * 100

    # Weighted Average Holding Period
    avg_holding_days = 0
    if holding_periods:
        total_days_qty = sum(days * qty for days, qty in holding_periods)
        total_qty = sum(qty for days, qty in holding_periods)
        avg_holding_days = total_days_qty / total_qty if total_qty > 0 else 0

    n_trades = len(trades_df) if not trades_df.empty else 0

    max_trade_profit = max(trade_returns) if trade_returns else 0.0
    max_trade_loss = min(trade_returns) if trade_returns else 0.0

    metrics = {
        "total_return": round(total_return, 2),
        "cagr": round(cagr, 3),
        "sharpe": round(sharpe, 2),
        "max_drawdown": round(max_drawdown, 2),
        "n_trades": n_trades,
        "win_rate": round(win_rate, 2) if win_rate is not None else 0.0,
        "avg_holding_days": round(avg_holding_days, 1),
        "final_value": round(final_value, 0),
        "invested": initial_cash,
        "max_trade_profit_pct": round(max_trade_profit, 2),
        "max_trade_loss_pct": round(max_trade_loss, 2),
    }
    return metrics

def run_parameter_sweep(
    df: pd.DataFrame,
    buy_rule_group: Optional[Dict],
    sell_rule_group: Optional[Dict],
    param_ranges: Dict[str, List[Any]],
    base_params: Dict[str, Any],
) -> pd.DataFrame:
    """
    Perform sensitivity analysis by sweeping through parameter ranges.
    """
    import itertools
    
    keys = list(param_ranges.keys())
    values = list(param_ranges.values())
    combinations = list(itertools.product(*values))
    
    results = []
    
    for combo in combinations:
        current_params = base_params.copy()
        for i, key in enumerate(keys):
            current_params[key] = combo[i]
            
        bt_res = backtest(
            df=df,
            buy_rule_group=buy_rule_group,
            sell_rule_group=sell_rule_group,
            initial_cash=current_params.get("initial_cash", 10_000_000),
            signal_buy_qty=current_params.get("signal_buy_qty", 1),
            sell_mode=current_params.get("sell_mode", "fixed"),
            sell_qty=current_params.get("sell_qty", 1),
            sell_pct=current_params.get("sell_pct", 0.5),
            buy_mode=current_params.get("buy_mode", "signal"),
            allow_short=current_params.get("allow_short", False),
        )
        
        metrics = bt_res.get("metrics", {})
        res_entry = {keys[i]: combo[i] for i in range(len(keys))}
        res_entry.update({
            "total_return": metrics.get("total_return", 0),
            "sharpe": metrics.get("sharpe", 0),
            "max_drawdown": metrics.get("max_drawdown", 0),
            "win_rate": metrics.get("win_rate", 0),
        })
        results.append(res_entry)
        
    return pd.DataFrame(results)

def prepare_strategy_data(ticker_symbol: str, start_date, end_date) -> Tuple[Optional[pd.DataFrame], Optional[List[str]]]:
    """
    Load data, calculate basic indicators, and add strategy-specific rolling metrics.
    Isolated from Streamlit UI logic.
    """
    from src.data_pipeline.loader import load_ohlcv, load_indicator_config
    from src.analysis.indicators import calculate_indicators
    
    df = load_ohlcv(ticker_symbol, start_date, end_date)
    if df is None or df.empty:
        return None, None
        
    config = load_indicator_config()
    
    # Load and merge investor data
    from src.data_pipeline.loader import load_investor_data
    inv_df = load_investor_data(ticker_symbol)
    if inv_df is not None and not inv_df.empty:
        # User requested Korean labels like 'inv_qty_외인'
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
        inv_df = inv_df.rename(columns={k: v for k, v in inv_map.items() if k in inv_df.columns})
        # Merge on index (Date)
        df = df.join(inv_df, how='left')
        
    df = calculate_indicators(df, config)
    
    # Expand rolling metrics to all available indicators
    # Metrics: Max, Min, Q1, Median, Q3, Mean
    # Window: 100 (approx. 2 years of weekly data or 5 months of daily)
    # Filter only numeric columns to avoid DataError
    base_cols = [c for c in df.columns if c not in ["Open", "High", "Low", "Volume"]]
    base_cols = [c for c in base_cols if pd.api.types.is_numeric_dtype(df[c])]
    
    for col in base_cols:
        # 1. Performance Variants
        df[f"{col}_pct_chg"] = df[col].pct_change() * 100
        # Use log1p or safe log to avoid -inf
        df[f"{col}_log_chg"] = np.log(df[col] / df[col].shift(1).replace(0, np.nan))
        
        # 2. Rolling Stats (Window 100)
        rolling = df[col].rolling(100, min_periods=1)
        df[f"{col}_max"] = rolling.max()
        df[f"{col}_min"] = rolling.min()
        df[f"{col}_q1"] = rolling.quantile(0.25)
        df[f"{col}_median"] = rolling.quantile(0.50)
        df[f"{col}_q3"] = rolling.quantile(0.75)
        df[f"{col}_mean"] = rolling.mean()
        
    # Maintain backward compatibility for 'Close' (old names)
    if "Close" in df.columns:
        df["max_20w"] = df["Close_max"]
        df["q1_20w"] = df["Close_q1"]
        df["q2_20w"] = df["Close_median"]
        df["q3_20w"] = df["Close_q3"]
    
    available_cols = [c for c in df.columns if c not in ["Open", "High", "Low", "Volume"]]
    if "avg_cost_basis" not in available_cols:
        available_cols.append("avg_cost_basis")
    
    return df, available_cols
