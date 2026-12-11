import pandas as pd
import numpy as np


def warmup_rows(config_list) -> int:
    """
    Trading days of history an indicator set needs before its values are reliable.
    Rolling indicators need one full window; exponentially weighted ones (EMA, MACD,
    RSI) need about three spans to forget their starting value.
    """
    rows = 0
    for c in config_list or []:
        t, p = c.get("type"), int(c.get("period", 14) or 14)
        if t in ("EMA", "RSI"):
            need = 3 * p
        elif t == "MACD":
            need = 3 * int(c.get("slow", 26)) + int(c.get("signal", 9))
        elif t == "Stochastic":
            need = int(c.get("k_period", 9)) + 2 * int(c.get("d_period", 3))
        elif t == "ADX":
            need = 2 * p
        elif t in ("OBV", "SAR"):
            need = 0      # path-dependent; their level depends on where the data starts
        else:
            need = p
        rows = max(rows, need)
    return rows

def calculate_indicators(df, config_list):
    """
    Apply multiple technical indicators to a DataFrame based on configuration.
    
    df: pd.DataFrame with ['Open', 'High', 'Low', 'Close', 'Volume']
    config_list: List of dicts, e.g., [{'id': 'rsi_14', 'type': 'RSI', 'period': 14}]
    """
    if df is None or df.empty or not config_list:
        return df

    df = df.copy()
    
    # Ensure mandatory columns exist
    required = ['Open', 'High', 'Low', 'Close', 'Volume']
    if not all(col in df.columns for col in required):
        return df

    for config in config_list:
        ind_type = config.get('type')
        period = config.get('period', 14)
        ind_id = config.get('id')
        
        if ind_type == 'MA':
            # Moving Average (Simple)
            df[ind_id] = df['Close'].rolling(window=period, min_periods=period).mean()
            
        elif ind_type == 'EMA':
            # Exponential Moving Average
            df[ind_id] = df['Close'].ewm(span=period, adjust=False, min_periods=period).mean()
            
        elif ind_type == 'RSI':
            # Relative Strength Index
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0))
            loss = (-delta.where(delta < 0, 0))
            avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
            avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
            rs = avg_gain / (avg_loss + 1e-9)
            df[ind_id] = 100 - (100 / (1 + rs))
            
        elif ind_type == 'MACD':
            # MACD (12, 26, 9) - ignore period in config if it's fixed, 
            # or use it as signal period if provided. 
            # Standard: fast=12, slow=26, signal=9
            fast = config.get('fast', 12)
            slow = config.get('slow', 26)
            signal = config.get('signal', 9)
            
            ema_fast = df['Close'].ewm(span=fast, adjust=False, min_periods=fast).mean()
            ema_slow = df['Close'].ewm(span=slow, adjust=False, min_periods=slow).mean()
            macd_line = ema_fast - ema_slow
            signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
            
            df[f"{ind_id}_macd"] = macd_line
            df[f"{ind_id}_signal"] = signal_line
            df[f"{ind_id}_hist"] = macd_line - signal_line

        elif ind_type == 'Stochastic':
            # Stochastic Oscillator (Slow)
            k_period = config.get('k_period', 9)
            d_period = config.get('d_period', 3)
            
            low_min = df['Low'].rolling(window=k_period, min_periods=k_period).min()
            high_max = df['High'].rolling(window=k_period, min_periods=k_period).max()
            
            fast_k = 100 * (df['Close'] - low_min) / (high_max - low_min + 1e-9)
            df[f"{ind_id}_k"] = fast_k.rolling(window=d_period, min_periods=d_period).mean() # Slow K
            df[f"{ind_id}_d"] = df[f"{ind_id}_k"].rolling(window=d_period, min_periods=d_period).mean() # Slow D

        elif ind_type == 'Bollinger':
            # Bollinger Bands
            std = df['Close'].rolling(window=period, min_periods=period).std()
            ma = df['Close'].rolling(window=period, min_periods=period).mean()
            num_std = config.get('num_std', 2)
            
            upper = ma + (num_std * std)
            lower = ma - (num_std * std)
            df[f"{ind_id}_upper"] = upper
            df[f"{ind_id}_lower"] = lower
            df[f"{ind_id}_mid"] = ma
            df[f"{ind_id}_pctb"] = (df['Close'] - lower) / (upper - lower + 1e-9)

        elif ind_type == 'ATR':
            # Average True Range
            high = df['High']
            low = df['Low']
            close_prev = df['Close'].shift(1)
            
            tr1 = high - low
            tr2 = (high - close_prev).abs()
            tr3 = (low - close_prev).abs()
            
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            df[ind_id] = tr.rolling(window=period, min_periods=period).mean()

        elif ind_type == 'ADX':
            # Average Directional Index (Simplified)
            high = df['High']
            low = df['Low']
            close_prev = df['Close'].shift(1)
            
            up_move = high.diff()
            down_move = low.diff().abs()
            
            plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
            minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
            
            # Use ATR for TR flattening
            tr1 = high - low
            tr2 = (high - close_prev).abs()
            tr3 = (low - close_prev).abs()
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = tr.rolling(window=period, min_periods=period).mean()
            
            plus_di = 100 * (pd.Series(plus_dm, index=df.index).rolling(window=period, min_periods=period).mean() / (atr + 1e-9))
            minus_di = 100 * (pd.Series(minus_dm, index=df.index).rolling(window=period, min_periods=period).mean() / (atr + 1e-9))
            
            dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
            df[ind_id] = dx.rolling(window=period, min_periods=period).mean()

        elif ind_type == 'ROC':
            # Rate of Change
            df[ind_id] = ((df['Close'] - df['Close'].shift(period)) / (df['Close'].shift(period) + 1e-9)) * 100

        elif ind_type == 'CCI':
            # Commodity Channel Index
            tp = (df['High'] + df['Low'] + df['Close']) / 3
            ma = tp.rolling(window=period, min_periods=period).mean()
            md = tp.rolling(window=period, min_periods=period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
            df[ind_id] = (tp - ma) / (0.015 * md + 1e-9)

        elif ind_type == 'OBV':
            # On-Balance Volume
            obv = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()
            df[ind_id] = obv

        elif ind_type == 'MFI':
            # Money Flow Index
            tp = (df['High'] + df['Low'] + df['Close']) / 3
            mf = tp * df['Volume']
            
            tp_diff = tp.diff()
            pos_mf = mf.where(tp_diff > 0, 0).rolling(window=period, min_periods=period).sum()
            neg_mf = mf.where(tp_diff < 0, 0).rolling(window=period, min_periods=period).sum()
            
            mfr = pos_mf / (neg_mf + 1e-9)
            df[ind_id] = 100 - (100 / (1 + mfr))

        elif ind_type == 'CMF':
            # Chaikin Money Flow
            mfv = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low'] + 1e-9) * df['Volume']
            df[ind_id] = mfv.rolling(window=period, min_periods=period).sum() / (df['Volume'].rolling(window=period, min_periods=period).sum() + 1e-9)

        elif ind_type == 'SAR':
            # Parabolic SAR (Simple Implementation)
            # This is recursive, so it's slower. 
            high = df['High'].values
            low = df['Low'].values
            sar = np.zeros(len(df))
            
            # Initial values
            is_long = True
            sar[0] = low[0]
            ep = high[0]
            af = 0.02
            
            for i in range(1, len(df)):
                sar[i] = sar[i-1] + af * (ep - sar[i-1])
                
                if is_long:
                    if low[i] < sar[i]:
                        is_long = False
                        sar[i] = ep
                        ep = low[i]
                        af = 0.02
                    else:
                        if high[i] > ep:
                            ep = high[i]
                            af = min(af + 0.02, 0.2)
                else:
                    if high[i] > sar[i]:
                        is_long = True
                        sar[i] = ep
                        ep = high[i]
                        af = 0.02
                    else:
                        if low[i] < ep:
                            ep = low[i]
                            af = min(af + 0.02, 0.2)
                            
            df[ind_id] = sar

        elif ind_type == 'StdDev':
            # Standard Deviation
            df[ind_id] = df['Close'].rolling(window=period, min_periods=period).std()

        elif ind_type == 'Quantile':
            # Rolling Quantile
            q = config.get('q', 0.5)
            df[ind_id] = df['Close'].rolling(window=period, min_periods=period).quantile(q)

        elif ind_type == 'VOL_MA':
            # Volume Moving Average
            df[ind_id] = df['Volume'].rolling(window=period, min_periods=period).mean()

        elif ind_type == 'VOL_ROC':
            # Volume Rate of Change
            df[ind_id] = ((df['Volume'] - df['Volume'].shift(period)) / (df['Volume'].shift(period) + 1e-9)) * 100

        elif ind_type == 'INVESTOR':
            # Investor Net Buy indicators - just pass through known columns if they exist
            # These are merged in strategy_engine.py
            target_cols = [
                'Individual_Net_Buy_Qty', 'Foreign_Net_Buy_Qty', 'Institutional_Net_Buy_Qty',
                'Individual_Net_Buy_Amt', 'Foreign_Net_Buy_Amt', 'Institutional_Net_Buy_Amt'
            ]
            for col in target_cols:
                if col in df.columns:
                    df[f"{ind_id}_{col}"] = df[col]

    return df
