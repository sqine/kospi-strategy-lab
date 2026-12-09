"""
Indicator metadata constants — type, category, overlay/subplot classification.
Used by: settings page (Custom Indicators tab), analysis sidebar.
"""

INDICATOR_METADATA = {
    'MA':         {'name': '이동평균선 (SMA)',     'category': 'Trend',        'type': 'overlay'},
    'EMA':        {'name': '지수이동평균 (EMA)',    'category': 'Trend',        'type': 'overlay'},
    'MACD':       {'name': 'MACD',                'category': 'Trend',        'type': 'subplot'},
    'ADX':        {'name': 'ADX',                 'category': 'Trend',        'type': 'subplot'},
    'SAR':        {'name': 'Parabolic SAR',       'category': 'Trend',        'type': 'overlay'},
    'RSI':        {'name': 'RSI',                 'category': 'Momentum',     'type': 'subplot'},
    'Stochastic': {'name': 'Stochastic',          'category': 'Momentum',     'type': 'subplot'},
    'ROC':        {'name': 'ROC',                 'category': 'Momentum',     'type': 'subplot'},
    'CCI':        {'name': 'CCI',                 'category': 'Momentum',     'type': 'subplot'},
    'ATR':        {'name': 'ATR',                 'category': 'Volatility',   'type': 'subplot'},
    'Bollinger':  {'name': 'Bollinger Bands',     'category': 'Volatility',   'type': 'overlay'},
    'StdDev':     {'name': '표준편차',             'category': 'Volatility',   'type': 'subplot'},
    'OBV':        {'name': 'OBV',                 'category': 'SupplyDemand', 'type': 'subplot'},
    'MFI':        {'name': 'MFI',                 'category': 'SupplyDemand', 'type': 'subplot'},
    'CMF':        {'name': 'Chaikin Money Flow',  'category': 'SupplyDemand', 'type': 'subplot'},
}
