"""Price loading and features. Every feature uses only past and current candles."""

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["log_ret", "realized_vol", "rsi", "macd_hist", "dist_sma50", "bb_width", "volume_z"]
PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
PERIODS_PER_YEAR = 365  # daily candles; Bitcoin trades every day
KLINE_COLUMNS = 12


def fetch_daily(period: str = "10y", ticker: str = "BTC-USD") -> pd.DataFrame:
    """Download daily candles from Yahoo Finance, leaving out today's unfinished candle."""
    import yfinance

    frame = yfinance.download(ticker, period=period, interval="1d", progress=False)
    if frame is None or frame.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame.columns = [str(column).lower() for column in frame.columns]
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    return validate(frame[frame.index < today])


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.columns = [column.lower() for column in frame.columns]
    date = next((name for name in ("date", "datetime", "open time") if name in frame), None)
    if date is None:
        raise ValueError(f"{path} needs a date column")
    return validate(frame.set_index(pd.to_datetime(frame[date])))


def load_binance_folder(folder: Path) -> pd.DataFrame:
    """Join Binance kline CSVs (with or without header rows) and resample them to daily."""
    paths = sorted(Path(folder).rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files in {folder}")
    raw = pd.concat([pd.read_csv(path, header=None, dtype=str) for path in paths])
    if raw.shape[1] != KLINE_COLUMNS:
        raise ValueError(f"Expected {KLINE_COLUMNS} Binance kline columns, got {raw.shape[1]}")
    raw = raw.iloc[:, :6].apply(pd.to_numeric, errors="coerce").dropna()
    raw.columns = ["time", *PRICE_COLUMNS]
    # Files from 2025 onwards use microseconds instead of milliseconds.
    milliseconds = raw.pop("time").where(lambda t: t < 1e14, lambda t: t / 1000)
    raw.index = pd.to_datetime(milliseconds, unit="ms")
    raw = raw[~raw.index.duplicated()].sort_index()
    daily = raw.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return validate(daily)


def validate(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(PRICE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing price columns: {sorted(missing)}")
    frame = frame[PRICE_COLUMNS].astype(float).dropna().sort_index()
    frame = frame[~frame.index.duplicated()]
    if (frame["close"] <= 0).any():
        raise ValueError("Close prices must be positive")
    return frame


def add_features(prices: pd.DataFrame) -> pd.DataFrame:
    frame = prices.copy()
    close = frame["close"]
    frame["log_ret"] = np.log(close).diff()
    frame["realized_vol"] = frame["log_ret"].rolling(20).std()
    frame["ann_vol"] = frame["realized_vol"] * np.sqrt(PERIODS_PER_YEAR)

    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    frame["rsi"] = (gain / (gain + loss)).fillna(0.5)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    frame["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close

    frame["sma_50"] = close.rolling(50).mean()
    frame["dist_sma50"] = close / frame["sma_50"] - 1
    frame["bb_width"] = 4 * close.rolling(20).std() / close

    volume = np.log1p(frame["volume"])
    deviation = volume.rolling(20).std().replace(0, np.nan)
    frame["volume_z"] = ((volume - volume.rolling(20).mean()) / deviation).fillna(0)

    frame = frame.iloc[50:].dropna()
    frame[FEATURES] = frame[FEATURES].clip(-5, 5)
    if frame.empty:
        raise ValueError("At least 51 candles are needed to compute features")
    return frame


def split(frame: pd.DataFrame, train_share: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split. Shuffling would leak the future into training."""
    if not 0 < train_share < 1:
        raise ValueError("train_share must be between 0 and 1")
    cut = int(len(frame) * train_share)
    return frame.iloc[:cut], frame.iloc[cut:]
