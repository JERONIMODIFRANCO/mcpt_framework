"""
data.py
-------
Data loading and preprocessing utilities for OHLCV price data.

Supports Freqtrade's feather format and generic CSV files.
All functions return DataFrames with a 'date' column as timezone-aware
datetime and standard OHLCV columns [open, high, low, close, volume].
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

REQUIRED_COLUMNS = {"open", "high", "low", "close", "volume"}

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data/"))


def get_data_path(filename: str) -> Path:
    """Resolve data file path from environment variable."""
    return DATA_DIR / filename


def load_feather(path: str | Path) -> pd.DataFrame:
    """
    Load OHLCV data from a Freqtrade feather file.

    Parameters
    ----------
    path : str or Path
        Path to the .feather file.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns [date, open, high, low, close, volume].
        date is timezone-aware UTC datetime.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If required columns are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_feather(path)
    df = _validate_and_clean(df)
    return df


def load_csv(path: str | Path, date_column: str = "date") -> pd.DataFrame:
    """
    Load OHLCV data from a CSV file.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file.
    date_column : str
        Name of the date column. Default 'date'.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns [date, open, high, low, close, volume].
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path, parse_dates=[date_column])
    if date_column != "date":
        df = df.rename(columns={date_column: "date"})

    df = _validate_and_clean(df)
    return df


def _validate_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate columns, parse dates, sort, and remove duplicates.

    Parameters
    ----------
    df : pd.DataFrame
        Raw OHLCV DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.

    Raises
    ------
    ValueError
        If required OHLCV columns are missing.
    """
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Parse and normalize date
    df["date"] = pd.to_datetime(df["date"], utc=True)

    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)

    # Drop duplicates
    n_before = len(df)
    df = df.drop_duplicates(subset=["date"]).reset_index(drop=True)
    n_after = len(df)
    if n_before != n_after:
        print(f"  [data] Removed {n_before - n_after} duplicate rows.")

    # Drop rows with NaN in OHLCV
    df = df.dropna(subset=list(REQUIRED_COLUMNS)).reset_index(drop=True)

    # Basic sanity checks
    if (df["high"] < df["low"]).any():
        print("  [data] Warning: some bars have high < low.")
    if (df["close"] <= 0).any():
        print("  [data] Warning: some close prices are <= 0.")

    return df[["date", "open", "high", "low", "close", "volume"]]


def describe(df: pd.DataFrame) -> None:
    """
    Print a summary of the loaded dataset.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame.
    """
    print(f"  Rows:       {len(df)}")
    print(f"  From:       {df['date'].min()}")
    print(f"  To:         {df['date'].max()}")
    print(f"  Duration:   {(df['date'].max() - df['date'].min()).days} days")
    print(f"  Close min:  {df['close'].min():.4f}")
    print(f"  Close max:  {df['close'].max():.4f}")
