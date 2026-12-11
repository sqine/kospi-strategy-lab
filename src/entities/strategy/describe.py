"""
Human-readable descriptions of strategy rules (Korean UI text).
Used by the Strategy Builder sidebar, the condition editor and the chat agent.
"""

from typing import Any, Dict, Optional

_OP_TEXT = {">": ">", "<": "<", ">=": "≥", "<=": "≤", "==": "="}


def describe_condition(c: Dict[str, Any]) -> str:
    """One-line description of a single condition (or a nested group)."""
    if "conditions" in c:
        return describe_group(c)
    t = c.get("type")
    if t == "compare":
        rhs = c.get("constant_value") if c.get("use_constant") else c.get("col_b")
        if not c.get("use_constant") and c.get("col_b_mult") not in (None, 1, 1.0):
            rhs = f"{rhs} × {float(c['col_b_mult']):g}"
        text = f"{c.get('col_a')} {_OP_TEXT.get(c.get('op', '>'), c.get('op'))} {rhs}"
    elif t == "price_cross_above":
        text = f"{c.get('col_a')}이(가) {c.get('col_b')} 상향 돌파"
    elif t == "price_cross_below":
        text = f"{c.get('col_a')}이(가) {c.get('col_b')} 하향 돌파"
    elif t == "bb_touch_lower":
        text = f"볼린저 하단 터치 ({c.get('bb_id')})"
    elif t == "bb_touch_upper":
        text = f"볼린저 상단 터치 ({c.get('bb_id')})"
    elif t == "holding_days":
        text = f"보유 {c.get('threshold_days')}일 이상"
    elif t == "always":
        text = "항상"
    else:
        text = str(t)
    if int(c.get("min_consec", 1) or 1) > 1:
        text += f" ({c['min_consec']}일 연속)"
    gates = [g for g in (c.get("gate_rules") or []) if g]
    if gates:
        text += " · 게이트: " + ", ".join(describe_condition(g) for g in gates)
    return text


def describe_group(group: Optional[Dict[str, Any]]) -> str:
    if not group or not group.get("conditions"):
        return "없음"
    joiner = " 그리고 " if group.get("logic", "AND") == "AND" else " 또는 "
    text = joiner.join(describe_condition(c) for c in group["conditions"])
    if int(group.get("consecutive", 1) or 1) > 1:
        text = f"({text}) {group['consecutive']}일 연속"
    return text


def describe_strategy(s: Dict[str, Any]) -> str:
    """Multi-line markdown summary of a whole strategy definition."""
    lines = []
    if s.get("name"):
        lines.append(f"**{s['name']}**")
    buy_mode = s.get("buy_mode", "signal")
    if buy_mode in ("signal", "signal+dca"):
        lines.append(f"- 매수: {describe_group(s.get('buy_signal'))} → {s.get('signal_buy_qty', 1)}주")
    if buy_mode in ("dca", "signal+dca"):
        freq = {"weekly": "매주", "biweekly": "2주마다", "monthly": "매월"}.get(s.get("dca_freq", "weekly"), s.get("dca_freq"))
        amt = f"{s.get('dca_amount', 0):,.0f}원어치" if s.get("dca_use_amount") else f"{s.get('dca_qty', 1)}주"
        lines.append(f"- 적립: {freq} {amt}")
    sell = s.get("sell_signal")
    if sell and sell.get("conditions"):
        size = f"{s.get('sell_qty', 1)}주" if s.get("sell_mode", "fixed") == "fixed" else f"보유의 {float(s.get('sell_pct', 0.5)) * 100:.0f}%"
        lines.append(f"- 매도: {describe_group(sell)} → {size}")
    else:
        lines.append("- 매도: 없음 (기간 끝에 일괄 청산)")
    if s.get("allow_short"):
        lines.append("- 공매도 허용")
    return "\n".join(lines)
