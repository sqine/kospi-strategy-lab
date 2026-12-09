import json
import os
import pandas as pd
import streamlit as st

# --- Constants ---
MAJOR_KOSPI_STOCKS = [
    {'Code': '005930', 'Name': '삼성전자', 'Sector': 'Semiconductor'},
    {'Code': '000660', 'Name': 'SK하이닉스', 'Sector': 'Semiconductor'},
    {'Code': '005935', 'Name': '삼성전자우', 'Sector': 'Semiconductor'},
    {'Code': '373220', 'Name': 'LG에너지솔루션', 'Sector': 'Energy/Battery'},
    {'Code': '006400', 'Name': '삼성SDI', 'Sector': 'Energy/Battery'},
    {'Code': '051910', 'Name': 'LG화학', 'Sector': 'Energy/Battery'},
    {'Code': '003670', 'Name': '포스코퓨처엠', 'Sector': 'Energy/Battery'},
    {'Code': '207940', 'Name': '삼성바이오로직스', 'Sector': 'Bio/Healthcare'},
    {'Code': '068270', 'Name': '셀트리온', 'Sector': 'Bio/Healthcare'},
    {'Code': '005380', 'Name': '현대차', 'Sector': 'Automotive'},
    {'Code': '000270', 'Name': '기아', 'Sector': 'Automotive'},
    {'Code': '012330', 'Name': '현대모비스', 'Sector': 'Automotive'},
    {'Code': '032830', 'Name': '삼성생명', 'Sector': 'Finance'},
    {'Code': '000810', 'Name': '삼성화재', 'Sector': 'Finance'},
    {'Code': '086790', 'Name': '하나금융지주', 'Sector': 'Finance'},
    {'Code': '138040', 'Name': '메리츠금융지주', 'Sector': 'Finance'},
    {'Code': '035420', 'Name': 'NAVER', 'Sector': 'Platform/Tech'},
    {'Code': '035720', 'Name': '카카오', 'Sector': 'Platform/Tech'},
    {'Code': '018260', 'Name': '삼성에스디에스', 'Sector': 'Platform/Tech'},
    {'Code': '066570', 'Name': 'LG전자', 'Sector': 'IT/Hardware'},
    {'Code': '005490', 'Name': 'POSCO홀딩스', 'Sector': 'Materials/Steel'},
    {'Code': '010130', 'Name': '고려아연', 'Sector': 'Materials/Steel'},
    {'Code': '000720', 'Name': '현대건설', 'Sector': 'Construction'},
    {'Code': '011200', 'Name': 'HMM', 'Sector': 'Logistics/Trading'},
    {'Code': '047050', 'Name': '포스코인터내셔널', 'Sector': 'Logistics/Trading'},
    {'Code': '015760', 'Name': '한국전력', 'Sector': 'Utilities'},
    {'Code': '033780', 'Name': 'KT&G', 'Sector': 'Consumer/Others'},
    {'Code': '003550', 'Name': 'LG', 'Sector': 'Consumer/Others'},
    {'Code': '034730', 'Name': 'SK', 'Sector': 'Consumer/Others'},
    {'Code': '028260', 'Name': '삼성물산', 'Sector': 'Consumer/Others'}
]

_PRICE_UNIT_SCALE = {
    "원": (1, ""),
    "천원": (1000, "천"),
    "만원": (10000, "만"),
    "억원": (100000000, "억")
}

# --- Utils ---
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
    """비율/표준화값 포맷: RSI, Stochastic, Bollinger %B, 등락률 등 무차원 지수 표시.
    settings의 ratio_format 적용. % 기호는 가격 단위와 무관하게 별도 관리."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    fmt = st.session_state.get('ratio_format', {"decimal_places": 2, "show_pct_symbol": True})
    decimals = fmt.get('decimal_places', 2)
    show_pct = show_symbol_override if show_symbol_override is not None else fmt.get('show_pct_symbol', True)
    formatted = f"{value:.{decimals}f}"
    return f"{formatted}%" if show_pct else formatted


# --- Indicator Management Helpers ---
INDICATOR_CONFIG_PATH = "data/config/indicators.json"

def load_indicator_config():
    if os.path.exists(INDICATOR_CONFIG_PATH):
        try:
            with open(INDICATOR_CONFIG_PATH, "r") as f:
                return json.load(f)
        except:
            return []
    return []

def save_indicator_config(config):
    os.makedirs(os.path.dirname(INDICATOR_CONFIG_PATH), exist_ok=True)
    with open(INDICATOR_CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=4)

@st.cache_data
def load_ohlcv(symbol, start_date=None, end_date=None):
    path = f"data/ohlcv/{symbol}.parquet"
    if os.path.exists(path):
        mtime = os.path.getmtime(path)
        df = _load_data_internal(path, mtime)
        if start_date and end_date:
            df = df.loc[start_date:end_date]
        return df
    return None

@st.cache_data
def load_macro_data(name):
    path = f"data/macro/{name}.parquet"
    if os.path.exists(path):
        mtime = os.path.getmtime(path)
        return _load_data_internal(path, mtime)
    return None

@st.cache_data
def load_investor_data(symbol):
    path = f"data/investor/{symbol}_investor.parquet"
    if os.path.exists(path):
        mtime = os.path.getmtime(path)
        return _load_data_internal(path, mtime)
    return None

def _load_data_internal(path, mtime):
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    return df.sort_index()

def get_macro_col(df):
    """지표 데이터프레임에서 유효한 데이터 컬럼명을 안전하게 반환"""
    if df is None or df.empty:
        return None
    for col in ['Price', 'Value', 'Close', 'Adj Close']:
        if col in df.columns:
            return col
    return df.columns[0] if not df.columns.empty else None
