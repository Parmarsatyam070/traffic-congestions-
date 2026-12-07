"""Data loading, inspection, and cleaning utilities for Traffic Congestion Prediction."""

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume",
]

# Physically impossible hourly rainfall cutoff (e.g., 9831.3 mm outlier on 2016-07-11)
MAX_VALID_RAIN_1H_MM = 500.0


def _first_mode(series: pd.Series) -> str:
    """Return the most frequent value in a Series."""
    modes = series.mode(dropna=True)
    if not modes.empty:
        return str(modes.iloc[0])
    return str(series.iloc[0])


def _consolidate_holiday(series: pd.Series) -> str:
    """Preserve a non-'None' holiday name if present for a timestamp."""
    non_none = [str(val).strip() for val in series if str(val).strip() not in ("", "None")]
    if non_none:
        return non_none[0]
    return "None"


def load_raw_data(filepath: str | Path) -> pd.DataFrame:
    """Load the raw CSV while keeping literal 'None' strings in holiday."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{path}'. "
            "Place Metro_Interstate_Traffic_Volume.csv inside data/raw/."
        )
    if path.stat().st_size == 0:
        raise ValueError(f"Raw dataset at '{path}' is empty.")

    df = pd.read_csv(path, keep_default_na=False)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    return df


def clean_traffic_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw traffic data, consolidate repeated timestamps, and flag sensor errors."""
    df = raw_df.copy()
    raw_rows = len(df)

    df["date_time"] = pd.to_datetime(df["date_time"], errors="raise")
    for text_col in ["holiday", "weather_main", "weather_description"]:
        df[text_col] = df[text_col].astype(str).str.strip()

    for num_col in ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="raise")

    df = df.drop_duplicates().reset_index(drop=True)
    rows_after_exact_dedup = len(df)
    exact_duplicates_removed = raw_rows - rows_after_exact_dedup

    # Flag physically impossible sensor readings as NaN for train-only median imputation later
    zero_temp_mask = df["temp"] == 0.0
    zero_temp_count = int(zero_temp_mask.sum())
    df.loc[zero_temp_mask, "temp"] = np.nan

    invalid_rain_mask = (df["rain_1h"] < 0.0) | (df["rain_1h"] > MAX_VALID_RAIN_1H_MM)
    invalid_rain_count = int(invalid_rain_mask.sum())
    df.loc[invalid_rain_mask, "rain_1h"] = np.nan

    if (df["snow_1h"] < 0.0).any():
        raise ValueError("Found negative values in snow_1h.")
    if ((df["clouds_all"] < 0) | (df["clouds_all"] > 100)).any():
        raise ValueError("Found clouds_all values outside [0, 100].")
    if (df["traffic_volume"] < 0).any():
        raise ValueError("Found negative values in traffic_volume.")

    # Verify repeated timestamps share identical traffic_volume before consolidating
    volume_nunique_per_ts = df.groupby("date_time")["traffic_volume"].nunique()
    conflicting_timestamps = volume_nunique_per_ts[volume_nunique_per_ts > 1]
    if not conflicting_timestamps.empty:
        sample_ts = list(conflicting_timestamps.index[:5])
        raise ValueError(
            f"Found {len(conflicting_timestamps)} repeated timestamps with conflicting "
            f"traffic_volume values (e.g., {sample_ts}). Investigate before aggregating."
        )

    unique_timestamps = int(df["date_time"].nunique())
    repeated_rows_consolidated = rows_after_exact_dedup - unique_timestamps

    consolidated_df = (
        df.sort_values("date_time")
        .groupby("date_time", as_index=False, sort=True)
        .agg(
            holiday=("holiday", _consolidate_holiday),
            temp=("temp", "median"),
            rain_1h=("rain_1h", "max"),
            snow_1h=("snow_1h", "max"),
            clouds_all=("clouds_all", "median"),
            weather_main=("weather_main", _first_mode),
            weather_description=("weather_description", _first_mode),
            traffic_volume=("traffic_volume", "first"),
        )
    )

    consolidated_df["traffic_volume"] = consolidated_df["traffic_volume"].astype(int)
    consolidated_df = consolidated_df.sort_values("date_time").reset_index(drop=True)

    cleaning_report = {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_duplicates_removed,
        "rows_after_exact_dedup": rows_after_exact_dedup,
        "unique_timestamps": unique_timestamps,
        "repeated_timestamp_rows_consolidated": repeated_rows_consolidated,
        "conflicting_volume_timestamps": 0,
        "zero_temp_replaced_with_nan": zero_temp_count,
        "invalid_rain_replaced_with_nan": invalid_rain_count,
        "zero_traffic_volume_retained": int((consolidated_df["traffic_volume"] == 0).sum()),
        "final_shape": consolidated_df.shape,
        "date_range": f"{consolidated_df['date_time'].min()} -> {consolidated_df['date_time'].max()}",
    }

    return consolidated_df, cleaning_report


def load_cleaned_data(filepath: str | Path) -> pd.DataFrame:
    """Load the cleaned CSV safely while preserving 'None' in holiday."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at '{path}'.")
    if path.stat().st_size == 0:
        raise ValueError(f"Cleaned dataset at '{path}' is empty.")

    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df["date_time"] = pd.to_datetime(df["date_time"], errors="raise")
    return df


def save_cleaned_data(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save the cleaned dataset to data/processed/."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def run_data_cleaning(
    raw_path: str | Path,
    processed_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load, clean, and optionally save the cleaned traffic dataset."""
    raw_df = load_raw_data(raw_path)
    cleaned_df, report = clean_traffic_data(raw_df)
    if processed_path is not None:
        save_cleaned_data(cleaned_df, processed_path)
    return cleaned_df, report
