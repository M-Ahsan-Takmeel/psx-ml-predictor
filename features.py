"""Zero-leakage feature engineering and target pipeline for PSX daily OHLCV data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import psxdata

FEATURE_COLUMNS: list[str] = [
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "price_to_sma_10",
    "price_to_sma_20",
    "price_to_sma_50",
    "rsi_14",
    "volatility_10d",
    "vol_chg_5d",
]


def load_psx_ohlcv(symbol: str, lookback_years: int = 5) -> pd.DataFrame:
    """Fetch OHLCV data via psxdata, sort ascending, deduplicate, and filter lookback."""
    raw = psxdata.stocks(symbol)
    if raw.empty:
        raise ValueError(f"No data returned by psxdata for symbol '{symbol}'.")

    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    latest_date = df.index.max()
    cutoff_date = latest_date - pd.DateOffset(years=lookback_years)
    df = df.loc[df.index >= cutoff_date].copy()

    df["volume"] = df["volume"].astype("float64").replace(0.0, np.nan)
    return df


def compute_wilder_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder's RSI using strictly backward-looking exponential smoothing."""
    delta = close.diff(1)
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    zero_loss_mask = avg_loss == 0.0
    return rsi.where(~zero_loss_mask, np.where(avg_gain == 0.0, 50.0, 100.0))


def build_feature_dataset(symbol: str, lookback_years: int = 5) -> pd.DataFrame:
    """Build leak-free features, next-day return, and binary direction target."""
    df = load_psx_ohlcv(symbol=symbol, lookback_years=lookback_years)
    close = df["close"].astype("float64")
    volume = df["volume"]

    # Strictly backward-looking features computed at close of day t
    df["ret_1d"] = close.pct_change(1, fill_method=None)
    df["ret_5d"] = close.pct_change(5, fill_method=None)
    df["ret_10d"] = close.pct_change(10, fill_method=None)

    df["price_to_sma_10"] = close / close.rolling(10).mean()
    df["price_to_sma_20"] = close / close.rolling(20).mean()
    df["price_to_sma_50"] = close / close.rolling(50).mean()

    df["rsi_14"] = compute_wilder_rsi(close, window=14)
    df["volatility_10d"] = df["ret_1d"].rolling(10).std()
    df["vol_chg_5d"] = volume.pct_change(5, fill_method=None)

    # Next-day return (for backtest only) and binary direction target
    next_close = close.shift(-1)
    df["next_ret"] = next_close / close - 1.0
    df["target"] = np.where(next_close.notna(), (next_close > close).astype(float), np.nan)

    required_cols = ["open", "high", "low", "close", "volume", *FEATURE_COLUMNS, "next_ret", "target"]
    df = df[required_cols].dropna().copy()
    df["target"] = df["target"].astype(int)

    # Zero-leakage / numerical integrity assertions
    assert df.index.is_monotonic_increasing, f"{symbol}: index is not sorted ascending."
    assert not df.index.has_duplicates, f"{symbol}: duplicate dates remain."
    assert not df.isna().any().any(), f"{symbol}: NaN values remain after dropna()."
    numeric_values = df[FEATURE_COLUMNS + ["next_ret", "target"]].to_numpy(dtype=float)
    assert np.isfinite(numeric_values).all(), f"{symbol}: non-finite (inf) values remain."

    return df
