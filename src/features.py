import pandas as pd
import numpy as np
import ta

def engineering_features(df_input, config):
    df = df_input.copy()
    
    # Ensure 'close' exists
    if 'close' not in df.columns and 'adj close' in df.columns:
        df['close'] = df['adj close']
        
    # Basic Returns
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    
    # Technical Indicators
    # Check if config allows technical indicators
    if config['features'].get('use_technical_indicators', True):
        # RSI
        df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
        # MACD
        macd = ta.trend.MACD(df['close'])
        df['macd'] = macd.macd()
        df['macd_diff'] = macd.macd_diff()
        # Bollinger Bands
        bb = ta.volatility.BollingerBands(df['close'])
        df['bb_width'] = bb.bollinger_wband()
        # ATR
        atr = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'])
        df['atr'] = atr.average_true_range()
    
    # Rolling Stats
    for window in config['features']['rolling_windows']:
        df[f'vol_{window}'] = df['log_ret'].rolling(window).std()
        df[f'mom_{window}'] = df['close'].pct_change(window)

    # Lags
    for lag in config['features']['lags']:
        df[f'ret_lag_{lag}'] = df['log_ret'].shift(lag)

    # Date Features
    df['day_of_week'] = df.index.dayofweek
    df['month'] = df.index.month

    # Target: Predict next 'horizon' days return
    horizon = config['models'].get('target_horizon', 1)
    df['target'] = df['close'].shift(-horizon) / df['close'] - 1
    
    df = df.dropna()
    return df