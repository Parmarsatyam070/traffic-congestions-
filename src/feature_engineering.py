"""Feature engineering, chronological splitting, and preprocessing pipelines."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "traffic_volume"

NUMERICAL_FEATURES = [
    "temp_c",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_rush_hour",
    "is_holiday",
    "hour_sin",
    "hour_cos",
]

CATEGORICAL_FEATURES = [
    "weather_main",
]

FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar, cyclical hour, full-day holiday, and Celsius temperature features."""
    feat_df = df.copy()
    feat_df["date_time"] = pd.to_datetime(feat_df["date_time"], errors="raise")

    feat_df["hour"] = feat_df["date_time"].dt.hour.astype(int)
    feat_df["day_of_week"] = feat_df["date_time"].dt.dayofweek.astype(int)
    feat_df["month"] = feat_df["date_time"].dt.month.astype(int)

    feat_df["is_weekend"] = feat_df["day_of_week"].isin([5, 6]).astype(int)
    feat_df["is_rush_hour"] = (
        (feat_df["is_weekend"] == 0)
        & (feat_df["hour"].between(7, 9) | feat_df["hour"].between(16, 18))
    ).astype(int)

    # Raw UCI holidays are tagged only at 00:00:00; propagate them across all 24 hours
    # of that date while keeping the original 'holiday' column untouched.
    holiday_clean = feat_df["holiday"].astype(str).str.strip()
    is_named_holiday = holiday_clean.ne("None") & holiday_clean.ne("")
    calendar_dates = feat_df["date_time"].dt.date

    holiday_date_map = {}
    for dt_val, hol_name in zip(calendar_dates[is_named_holiday], holiday_clean[is_named_holiday]):
        holiday_date_map.setdefault(dt_val, str(hol_name))

    feat_df["holiday_propagated"] = calendar_dates.map(holiday_date_map).fillna("None")
    feat_df["is_holiday"] = feat_df["holiday_propagated"].ne("None").astype(int)

    radians = 2.0 * np.pi * feat_df["hour"] / 24.0
    feat_df["hour_sin"] = np.sin(radians)
    feat_df["hour_cos"] = np.cos(radians)

    # Keep missing temperatures as NaN so median imputation uses training data only
    feat_df["temp_c"] = feat_df["temp"] - 273.15

    return feat_df


def split_features_and_target(
    featured_df: pd.DataFrame,
    include_target: bool = True,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Select input feature matrix X and optional regression target y."""
    missing = [col for col in FEATURE_COLUMNS if col not in featured_df.columns]
    if missing:
        raise ValueError(f"Missing engineered feature columns: {missing}")

    X = featured_df[FEATURE_COLUMNS].copy()
    if TARGET_COLUMN in X.columns:
        raise AssertionError("Target column must never be included in feature matrix X.")

    if not include_target:
        return X, None

    if TARGET_COLUMN not in featured_df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in DataFrame.")

    y = featured_df[TARGET_COLUMN].copy()
    return X, y


def chronological_train_test_split(
    featured_df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data chronologically by unique timestamps without shuffling."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be strictly between 0 and 1.")

    df_sorted = featured_df.copy()
    df_sorted["date_time"] = pd.to_datetime(df_sorted["date_time"], errors="raise")
    df_sorted = df_sorted.sort_values("date_time").reset_index(drop=True)

    unique_ts = np.sort(df_sorted["date_time"].unique())
    split_idx = int(len(unique_ts) * train_ratio)
    if split_idx <= 0 or split_idx >= len(unique_ts):
        raise ValueError("Dataset is too small to split into non-empty train and test sets.")

    cutoff_ts = unique_ts[split_idx]
    train_df = df_sorted[df_sorted["date_time"] < cutoff_ts].copy().reset_index(drop=True)
    test_df = df_sorted[df_sorted["date_time"] >= cutoff_ts].copy().reset_index(drop=True)

    if train_df["date_time"].max() >= test_df["date_time"].min():
        raise AssertionError("Chronological split failed: training timestamps overlap testing.")

    return train_df, test_df


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Build leakage-safe preprocessing pipeline (median imputation + optional scaling + one-hot)."""
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(steps=num_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
