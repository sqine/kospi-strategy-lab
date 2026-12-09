"""
Number / ratio formatting utilities.
These were previously in src/data_pipeline/loader.py.
"""

import streamlit as st

_PRICE_UNIT_SCALE = {
    "원":   (1,          ""),
    "천원": (1000,       "천"),
    "만원": (10000,      "만"),
    "억원": (100000000,  "억"),
}


def format_number(value, unit_override=None):
    """가격/수량 포맷: Close, MA, Volume 등 절대값 표시. 설정의 price_format 적용."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    fmt = st.session_state.get('price_format', {"unit": "원", "use_separator": True, "decimal_places": 0})
    unit = unit_override if unit_override is not None else fmt.get('unit', '원')
    decimals = fmt.get('decimal_places', 0)
    use_sep = fmt.get('use_separator', True)
    scale, suffix = _PRICE_UNIT_SCALE.get(unit, (1, unit))
    scaled = value / scale if scale != 0 else value
    formatted = f"{scaled:,.{decimals}f}" if use_sep else f"{scaled:.{decimals}f}"
    return f"{formatted}{suffix}" if suffix else formatted


def format_ratio(value, show_symbol_override=None):
    """비율/표준화값 포맷: RSI, Stochastic, Bollinger %B, 등락률 등."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    fmt = st.session_state.get('ratio_format', {"decimal_places": 2, "show_pct_symbol": True})
    decimals = fmt.get('decimal_places', 2)
    show_pct = show_symbol_override if show_symbol_override is not None else fmt.get('show_pct_symbol', True)
    formatted = f"{value:.{decimals}f}"
    return f"{formatted}%" if show_pct else formatted
