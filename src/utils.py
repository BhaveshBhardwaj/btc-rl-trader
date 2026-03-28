"""
Shared utilities for Bitcoin trading RL bot.
Consolidates data processing, indicators, and common functions.
"""

import pandas as pd
import numpy as np
import pandas_ta as ta
import yfinance as yf


def fetch_bitcoin_data(period: str = "730d", interval: str = "1h") -> pd.DataFrame:
    """
    Fetch Bitcoin data from yfinance.
    
    Args:
        period: Time period (e.g., "730d", "2y", "5y")
        interval: Candle interval (e.g., "1h", "1d")
    
    Returns:
        DataFrame with normalized column names
    """
    print(f"Fetching BTC data: {period} at {interval} interval...")
    df = yf.download("BTC-USD", period=period, interval=interval, progress=False)
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]
    
    return df


def add_technical_indicators(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """
    Add standard technical indicators to OHLCV data.
    
    Returns:
        (DataFrame with indicators, list of feature column names)
    """
    df = df.copy()
    
    # Core Price Action
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    df['realized_vol'] = df['log_ret'].rolling(20).std()
    df['ann_vol'] = df['realized_vol'] * np.sqrt(365)
    
    # Momentum
    df['rsi'] = ta.rsi(df['close'], length=14) / 100.0
    
    # Trend
    macd = ta.macd(df['close'])
    df['macd_hist'] = macd.iloc[:, 1] / df['close']
    
    # Moving Averages (for regime detection)
    df['sma_50'] = ta.sma(df['close'], length=50)
    df['sma_200'] = ta.sma(df['close'], length=200)
    df['dist_sma200'] = (df['close'] - df['sma_200']) / df['sma_200']
    
    # Volatility (Bollinger Bands)
    bb = ta.bbands(df['close'], length=20)
    df['bb_width'] = (bb[bb.columns[2]] - bb[bb.columns[0]]) / df['close']
    
    # Volume Flow
    df['obv_change'] = ta.obv(df['close'], df['volume']).pct_change().fillna(0)
    
    # Time Encoding (if timestamp available)
    if 'date' in df.columns:
        times = pd.to_datetime(df['date'])
    elif 'datetime' in df.columns:
        times = pd.to_datetime(df['datetime'])
    else:
        times = df.index
    
    df['sin_hour'] = np.sin(2 * np.pi * times.dt.hour / 24)
    df['cos_hour'] = np.cos(2 * np.pi * times.dt.hour / 24)
    
    df.dropna(inplace=True)
    
    feature_cols = [
        'log_ret', 'realized_vol', 'rsi', 'macd_hist',
        'dist_sma200', 'bb_width', 'obv_change', 'sin_hour', 'cos_hour'
    ]
    
    # Clip outliers
    df[feature_cols] = df[feature_cols].clip(lower=-5, upper=5).replace([np.inf, -np.inf], 0)
    
    return df, feature_cols


def load_local_data(path: str) -> pd.DataFrame:
    """Load BTC data from local CSV file with proper column formatting."""
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    
    # Normalize datetime column names
    if 'open time' in df.columns:
        df['date'] = pd.to_datetime(df['open time'])
    
    return df


def join_csv_files(source_dir: str, output_file: str) -> None:
    """
    Join multiple Binance CSV files into a single sorted CSV.
    Properly handles timestamp format (ms vs µs).
    """
    import glob
    import os
    
    all_files = glob.glob(os.path.join(source_dir, "**/*.csv"), recursive=True)
    
    if not all_files:
        print(f"No CSV files found in: {source_dir}")
        return
    
    print(f"Found {len(all_files)} files. Joining...")
    
    data_list = []
    for f in all_files:
        temp_df = pd.read_csv(f, header=None)
        data_list.append(temp_df)
    
    df = pd.concat(data_list, ignore_index=True)
    
    # Assign standard Binance column names
    df.columns = [
        "Open time", "Open", "High", "Low", "Close", "Volume",
        "Close time", "Quote asset volume", "Number of trades",
        "Taker buy base asset volume", "Taker buy quote asset volume", "Ignore"
    ]
    
    # Handle timestamp format glitch
    df['Open time'] = pd.to_numeric(df['Open time'], errors='coerce')
    df['Open time'] = np.where(df['Open time'] > 1e14, df['Open time'] / 1000, df['Open time'])
    df['Open time'] = pd.to_datetime(df['Open time'], unit='ms')
    
    # Clean and sort
    df = df.drop(columns=['Ignore'])
    df = df.sort_values('Open time').reset_index(drop=True)
    
    # Save
    df.to_csv(output_file, index=False)
    print(f"Saved consolidated data to: {output_file}")
