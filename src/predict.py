"""Inference and volume-based traffic level classification utilities."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import (
    FEATURE_COLUMNS,
    engineer_features,
    split_features_and_target,
)

DEFAULT_LOW_THRESHOLD = 2000.0
DEFAULT_HIGH_THRESHOLD = 4500.0

VOLUME_CATEGORY_NOTE = (
    "Traffic categories (Low, Moderate, Heavy Traffic) are derived from configurable "
    "predicted traffic volume thresholds (vehicles/hour), not directly measured road "
    "congestion or travel speed."
)


@dataclass(frozen=True)
class TrafficThresholds:
    """Configurable traffic volume cutoffs (vehicles/hour)."""

    low_max: float = DEFAULT_LOW_THRESHOLD
    moderate_max: float = DEFAULT_HIGH_THRESHOLD

    def __post_init__(self) -> None:
        if self.low_max < 0:
            raise ValueError("low_max threshold cannot be negative.")
        if self.moderate_max <= self.low_max:
            raise ValueError("moderate_max threshold must be greater than low_max.")


def classify_traffic_volume(
    predicted_volume: float,
    thresholds: TrafficThresholds | None = None,
) -> str:
    """Classify predicted hourly traffic volume into Low, Moderate, or Heavy Traffic.

    Note: Classification reflects volume thresholds (vehicles/hour), not directly
    measured road congestion or vehicle speed.
    """
    cfg = thresholds or TrafficThresholds()
    if predicted_volume < cfg.low_max:
        return "Low Traffic"
    if predicted_volume < cfg.moderate_max:
        return "Moderate Traffic"
    return "Heavy Traffic"


def load_trained_model(model_path: str | Path) -> Any:
    """Load a persisted scikit-learn Pipeline saved with Joblib."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. Run 'python main.py' to train and save the model first."
        )
    return joblib.load(path)


def build_inference_features(
    date_time: str | datetime | pd.Timestamp,
    temp_c: float,
    rain_1h: float,
    snow_1h: float,
    clouds_all: float,
    weather_main: str,
    holiday: str = "None",
) -> pd.DataFrame:
    """Validate raw user inputs and compute the exact feature matrix expected by the model."""
    parsed_dt = pd.to_datetime(date_time, errors="raise")
    if pd.isna(parsed_dt):
        raise ValueError("date_time must be a valid non-empty date/time value.")

    try:
        temp_c_val = float(temp_c)
        rain_val = float(rain_1h)
        snow_val = float(snow_1h)
        clouds_val = float(clouds_all)
    except (TypeError, ValueError) as exc:
        raise ValueError("Weather numeric inputs (temp_c, rain_1h, snow_1h, clouds_all) must be numeric.") from exc

    if not np.isfinite(temp_c_val) or temp_c_val < -60.0 or temp_c_val > 60.0:
        raise ValueError("Temperature (temp_c) must be a finite value between -60 °C and 60 °C.")
    if not np.isfinite(rain_val) or rain_val < 0.0 or rain_val > 500.0:
        raise ValueError("Rainfall (rain_1h) must be between 0.0 and 500.0 mm/h.")
    if not np.isfinite(snow_val) or snow_val < 0.0 or snow_val > 100.0:
        raise ValueError("Snowfall (snow_1h) must be between 0.0 and 100.0 mm/h.")
    if not np.isfinite(clouds_val) or clouds_val < 0.0 or clouds_val > 100.0:
        raise ValueError("Cloud coverage (clouds_all) must be between 0 and 100%.")
    if weather_main is None or not str(weather_main).strip():
        raise ValueError("weather_main must be a non-empty weather condition string.")

    holiday_clean = str(holiday).strip() if (holiday is not None and str(holiday).strip()) else "None"

    raw_row = pd.DataFrame(
        [
            {
                "date_time": parsed_dt,
                "holiday": holiday_clean,
                "temp": temp_c_val + 273.15,
                "rain_1h": rain_val,
                "snow_1h": snow_val,
                "clouds_all": clouds_val,
                "weather_main": str(weather_main).strip(),
            }
        ]
    )

    featured_df = engineer_features(raw_row)
    X_infer, _ = split_features_and_target(featured_df, include_target=False)
    return X_infer[FEATURE_COLUMNS]


def predict_traffic_volume(
    model: Any,
    date_time: str | datetime | pd.Timestamp,
    temp_c: float,
    rain_1h: float,
    snow_1h: float,
    clouds_all: float,
    weather_main: str,
    holiday: str = "None",
    thresholds: TrafficThresholds | None = None,
) -> dict[str, Any]:
    """Predict hourly traffic volume and map it to a volume-based traffic category."""
    X_infer = build_inference_features(
        date_time=date_time,
        temp_c=temp_c,
        rain_1h=rain_1h,
        snow_1h=snow_1h,
        clouds_all=clouds_all,
        weather_main=weather_main,
        holiday=holiday,
    )

    raw_pred = float(model.predict(X_infer)[0])
    predicted_volume = max(0.0, raw_pred)
    cfg = thresholds or TrafficThresholds()
    category = classify_traffic_volume(predicted_volume, thresholds=cfg)

    return {
        "predicted_traffic_volume": round(predicted_volume, 1),
        "traffic_category": category,
        "thresholds": {"low_max": cfg.low_max, "moderate_max": cfg.moderate_max},
        "scope_note": VOLUME_CATEGORY_NOTE,
        "engineered_features": X_infer.iloc[0].to_dict(),
    }
