"""Interactive Streamlit Dashboard for Traffic Congestion Prediction."""

import json
import sys
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable whether launched via `streamlit run app/app.py`
# from project root or `streamlit run app.py` from inside app/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import load_cleaned_data
from src.feature_engineering import engineer_features
from src.predict import (
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    VOLUME_CATEGORY_NOTE,
    TrafficThresholds,
    load_trained_model,
    predict_traffic_volume,
)

CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_traffic_data.csv"
BEST_MODEL_PATH = PROJECT_ROOT / "models" / "best_traffic_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"
TEST_PREDS_PATH = PROJECT_ROOT / "models" / "test_predictions.csv"
MANUAL_LOSS_PATH = PROJECT_ROOT / "models" / "manual_linear_regression_loss.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

DEFAULT_WEATHER_OPTIONS = [
    "Clear",
    "Clouds",
    "Drizzle",
    "Fog",
    "Haze",
    "Mist",
    "Rain",
    "Smoke",
    "Snow",
    "Squall",
    "Thunderstorm",
]

DEFAULT_HOLIDAY_OPTIONS = [
    "None",
    "Christmas Day",
    "Columbus Day",
    "Independence Day",
    "Labor Day",
    "Martin Luther King Jr Day",
    "Memorial Day",
    "New Years Day",
    "State Fair",
    "Thanksgiving Day",
    "Veterans Day",
    "Washingtons Birthday",
]

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


st.set_page_config(
    page_title="Traffic Congestion Prediction System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_best_model() -> Any:
    """Load the persisted best model pipeline once and cache across refreshes."""
    return load_trained_model(BEST_MODEL_PATH)


@st.cache_data
def get_featured_dataset() -> pd.DataFrame:
    """Load cleaned historical traffic data and apply shared feature engineering."""
    cleaned_df = load_cleaned_data(CLEANED_DATA_PATH)
    featured_df = engineer_features(cleaned_df)
    featured_df["day_name"] = featured_df["date_time"].dt.day_name()
    featured_df["month_name"] = featured_df["date_time"].dt.month_name().str[:3]
    featured_df["year"] = featured_df["date_time"].dt.year
    return featured_df


@st.cache_data
def get_model_metrics() -> dict[str, Any]:
    """Load saved evaluation metrics from models/model_metrics.json."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Metrics file not found at '{METRICS_PATH}'. Run 'python main.py' first."
        )
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def get_test_predictions() -> pd.DataFrame:
    """Load saved chronological test predictions for the best model."""
    if not TEST_PREDS_PATH.exists():
        raise FileNotFoundError(
            f"Test predictions file not found at '{TEST_PREDS_PATH}'. Run 'python main.py' first."
        )
    df = pd.read_csv(TEST_PREDS_PATH)
    df["date_time"] = pd.to_datetime(df["date_time"])
    return df


@st.cache_data
def get_manual_loss_history() -> pd.DataFrame | None:
    """Load Manual Linear Regression training loss history if available."""
    if not MANUAL_LOSS_PATH.exists():
        return None
    return pd.read_csv(MANUAL_LOSS_PATH)


def build_volume_gauge(
    predicted_volume: float,
    category: str,
    thresholds: TrafficThresholds,
) -> go.Figure:
    """Build a Plotly gauge chart illustrating predicted traffic volume and category."""
    max_axis = max(7500.0, thresholds.moderate_max + 1500.0, predicted_volume + 500.0)
    bar_color = {
        "Low Traffic": "#2ca02c",
        "Moderate Traffic": "#ff7f0e",
        "Heavy Traffic": "#d62728",
    }.get(category, "#1f77b4")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=predicted_volume,
            number={"suffix": " veh/hr", "valueformat": ",.0f"},
            title={"text": f"Predicted Traffic Level: <b>{category}</b>"},
            gauge={
                "axis": {"range": [0, max_axis]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, thresholds.low_max], "color": "#e8f5e9"},
                    {"range": [thresholds.low_max, thresholds.moderate_max], "color": "#fff3e0"},
                    {"range": [thresholds.moderate_max, max_axis], "color": "#ffebee"},
                ],
                "threshold": {
                    "line": {"color": "#263238", "width": 3},
                    "thickness": 0.75,
                    "value": predicted_volume,
                },
            },
        )
    )
    fig.update_layout(height=320, margin={"l": 25, "r": 25, "t": 60, "b": 20})
    return fig


def render_home_page(
    df: pd.DataFrame | None,
    metrics_data: dict[str, Any] | None,
) -> None:
    """Render the Home Dashboard overview page."""
    st.title("🚦 Traffic Congestion Prediction System")
    st.markdown(
        "An end-to-end machine learning web application that predicts hourly **interstate traffic volume** "
        "from historical traffic patterns, weather conditions, holidays, and calendar/time features."
    )
    st.info(VOLUME_CATEGORY_NOTE)

    if df is not None and metrics_data is not None:
        best_name = metrics_data.get("best_model", "N/A")
        models_list = metrics_data.get("models", [])
        best_row = next((m for m in models_list if m["Model"] == best_name), models_list[0] if models_list else {})

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Historical Hourly Records", f"{len(df):,}")
        col2.metric("Best Performing Model", best_name)
        col3.metric("Test R² Score", f"{best_row.get('R2', 0.0):.4f}")
        col4.metric("Test RMSE / MAE", f"{best_row.get('RMSE', 0.0):,.1f} / {best_row.get('MAE', 0.0):,.1f}")

        st.subheader("Key Historical Traffic Statistics")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Mean Volume", f"{df['traffic_volume'].mean():,.0f} veh/hr")
        s2.metric("Median Volume", f"{df['traffic_volume'].median():,.0f} veh/hr")
        s3.metric("Max Recorded Volume", f"{df['traffic_volume'].max():,.0f} veh/hr")
        s4.metric(
            "Date Span",
            f"{df['date_time'].min().strftime('%Y-%m-%d')} → {df['date_time'].max().strftime('%Y-%m-%d')}",
        )
    else:
        st.warning("Dataset or model metrics artifacts are missing. Run `python main.py` to generate them.")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Project Objectives")
        st.markdown(
            "- Clean and consolidate the **UCI Metro Interstate Traffic Volume** dataset safely.\n"
            "- Engineer leakage-free temporal, cyclical (`hour_sin`, `hour_cos`), rush-hour, and full-day holiday features.\n"
            "- Train and compare **Manual Linear Regression (NumPy GD)**, **Decision Tree**, **Random Forest**, and **XGBoost** using a strict chronological 80/20 split.\n"
            "- Serve fast, reproducible traffic volume predictions and category alerts via **Streamlit**."
        )
    with right:
        st.subheader("Dataset & Technology Stack")
        st.markdown(
            "- **Dataset:** UCI Metro Interstate Traffic Volume (Westbound I-94, Minnesota)\n"
            "- **Split:** Chronological 80/20 (`32,460` training / `8,115` test hourly records)\n"
            "- **Core Stack:** Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib, Plotly, Streamlit"
        )


def render_prediction_page(df: pd.DataFrame | None) -> None:
    """Render the interactive Traffic Prediction page using predict.py and saved best model."""
    st.title("🔮 Traffic Volume Prediction")
    st.markdown("Enter weather and calendar parameters below to forecast hourly traffic volume using the saved **XGBoost Regressor** pipeline.")

    try:
        model = get_best_model()
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
        st.error(f"Could not load trained model: {exc}")
        return

    weather_options = sorted(df["weather_main"].unique().tolist()) if df is not None else DEFAULT_WEATHER_OPTIONS
    holiday_options = (
        ["None"] + sorted([h for h in df["holiday"].unique().tolist() if h != "None"])
        if df is not None
        else DEFAULT_HOLIDAY_OPTIONS
    )

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            input_date = st.date_input("Date", value=date(2018, 9, 12))
            input_time = st.time_input("Time", value=time(8, 0), step=3600)
            holiday = st.selectbox("Holiday", options=holiday_options, index=0)
        with c2:
            temp_c = st.number_input("Temperature (°C)", min_value=-50.0, max_value=50.0, value=16.5, step=0.5)
            clouds_all = st.slider("Cloud Coverage (%)", min_value=0, max_value=100, value=40)
            weather_main = st.selectbox(
                "Weather Condition",
                options=weather_options,
                index=weather_options.index("Clouds") if "Clouds" in weather_options else 0,
            )
        with c3:
            rain_1h = st.number_input("Rainfall (mm/h)", min_value=0.0, max_value=500.0, value=0.0, step=0.5)
            snow_1h = st.number_input("Snowfall (mm/h)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)

        with st.expander("Configure Volume Category Thresholds (vehicles/hour)"):
            t1, t2 = st.columns(2)
            low_max = t1.number_input("Low Traffic Upper Limit", min_value=100.0, max_value=6000.0, value=float(DEFAULT_LOW_THRESHOLD), step=100.0)
            moderate_max = t2.number_input("Moderate Traffic Upper Limit", min_value=200.0, max_value=7000.0, value=float(DEFAULT_HIGH_THRESHOLD), step=100.0)

        submitted = st.form_submit_button("Predict Traffic Volume", type="primary", width="stretch")

    if submitted:
        try:
            thresholds = TrafficThresholds(low_max=float(low_max), moderate_max=float(moderate_max))
            combined_dt = datetime.combine(input_date, input_time)
            result = predict_traffic_volume(
                model=model,
                date_time=combined_dt,
                temp_c=float(temp_c),
                rain_1h=float(rain_1h),
                snow_1h=float(snow_1h),
                clouds_all=float(clouds_all),
                weather_main=weather_main,
                holiday=holiday,
                thresholds=thresholds,
            )
        except ValueError as exc:
            st.error(f"Invalid input: {exc}")
            return
        except (OSError, RuntimeError, TypeError, KeyError) as exc:
            st.error(f"Prediction failed: {exc}")
            return

        pred_vol = result["predicted_traffic_volume"]
        category = result["traffic_category"]

        res_left, res_right = st.columns([1.2, 1.0])
        with res_left:
            st.plotly_chart(build_volume_gauge(pred_vol, category, thresholds), width="stretch")
        with res_right:
            st.subheader("Prediction Summary")
            st.metric("Predicted Volume", f"{pred_vol:,.1f} vehicles/hour")
            if category == "Low Traffic":
                st.success(f"Category: **{category}** (< {thresholds.low_max:,.0f} veh/hr)")
            elif category == "Moderate Traffic":
                st.warning(f"Category: **{category}** ({thresholds.low_max:,.0f} – {thresholds.moderate_max:,.0f} veh/hr)")
            else:
                st.error(f"Category: **{category}** (>= {thresholds.moderate_max:,.0f} veh/hr)")

            st.caption(result["scope_note"])
            with st.expander("View Engineered Model Input Features"):
                feat_table = (
                    pd.DataFrame([result["engineered_features"]])
                    .T.rename(columns={0: "Value"})
                    .astype({"Value": str})
                )
                st.dataframe(feat_table, width="stretch")


def render_analytics_page(df: pd.DataFrame | None) -> None:
    """Render interactive historical Traffic Analytics using Plotly."""
    st.title("📊 Traffic Analytics")
    if df is None:
        st.error("Cleaned dataset not available. Run preprocessing first.")
        return

    years = sorted(df["year"].unique().tolist())
    selected_years = st.multiselect("Filter by Year", options=years, default=years)
    filtered = df[df["year"].isin(selected_years)] if selected_years else df
    if filtered.empty:
        st.warning("No records match the selected filter.")
        return

    daily_series = filtered.set_index("date_time")["traffic_volume"].resample("D").mean().dropna().reset_index()
    fig_time = px.line(
        daily_series,
        x="date_time",
        y="traffic_volume",
        title="Daily Average Traffic Volume Over Time",
        labels={"date_time": "Date", "traffic_volume": "Avg Vehicles / Hour"},
    )
    st.plotly_chart(fig_time, width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        hourly_df = (
            filtered.assign(DayType=filtered["is_weekend"].map({0: "Weekday", 1: "Weekend"}))
            .groupby(["hour", "DayType"], as_index=False)["traffic_volume"]
            .mean()
        )
        fig_hour = px.line(
            hourly_df,
            x="hour",
            y="traffic_volume",
            color="DayType",
            markers=True,
            title="Average Hourly Traffic: Weekday vs. Weekend",
            labels={"hour": "Hour of Day (0-23)", "traffic_volume": "Avg Vehicles / Hour"},
        )
        st.plotly_chart(fig_hour, width="stretch")

    with col2:
        daily_bar = (
            filtered.groupby("day_name", as_index=False)["traffic_volume"]
            .mean()
            .set_index("day_name")
            .reindex(DAY_ORDER)
            .dropna()
            .reset_index()
        )
        fig_day = px.bar(
            daily_bar,
            x="day_name",
            y="traffic_volume",
            color="traffic_volume",
            color_continuous_scale="Blues",
            title="Average Traffic Volume by Day of Week",
            labels={"day_name": "Day of Week", "traffic_volume": "Avg Vehicles / Hour"},
        )
        st.plotly_chart(fig_day, width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        monthly_bar = (
            filtered.groupby("month_name", as_index=False)["traffic_volume"]
            .mean()
            .set_index("month_name")
            .reindex(MONTH_ORDER)
            .dropna()
            .reset_index()
        )
        fig_month = px.bar(
            monthly_bar,
            x="month_name",
            y="traffic_volume",
            color="traffic_volume",
            color_continuous_scale="Viridis",
            title="Average Traffic Volume by Month",
            labels={"month_name": "Month", "traffic_volume": "Avg Vehicles / Hour"},
        )
        st.plotly_chart(fig_month, width="stretch")

    with col4:
        weather_bar = (
            filtered.groupby("weather_main", as_index=False)["traffic_volume"]
            .agg(["mean", "count"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        fig_weather = px.bar(
            weather_bar,
            x="weather_main",
            y="mean",
            hover_data=["count"],
            color="mean",
            color_continuous_scale="Teal",
            title="Average Traffic Volume by Weather Condition",
            labels={"weather_main": "Weather Condition", "mean": "Avg Vehicles / Hour"},
        )
        st.plotly_chart(fig_weather, width="stretch")

    rush_df = filtered.assign(
        Period=filtered["is_rush_hour"].map({1: "Weekday Rush Hour (7-9 AM, 4-6 PM)", 0: "Non-Rush Hour"})
    )
    fig_rush = px.box(
        rush_df,
        x="Period",
        y="traffic_volume",
        color="Period",
        title="Rush-Hour vs. Non-Rush-Hour Traffic Distribution",
        labels={"traffic_volume": "Traffic Volume (vehicles/hour)"},
    )
    st.plotly_chart(fig_rush, width="stretch")


def render_model_performance_page(
    metrics_data: dict[str, Any] | None,
    test_preds: pd.DataFrame | None,
    loss_df: pd.DataFrame | None,
) -> None:
    """Render the 4-model comparison, test predictions, and loss curve page."""
    st.title("📈 Model Performance & Comparison")
    if metrics_data is None:
        st.error("Saved model metrics not found. Run `python main.py` first.")
        return

    best_model = metrics_data.get("best_model", "N/A")
    comp_df = pd.DataFrame(metrics_data["models"])
    best_row = comp_df[comp_df["Model"] == best_model].iloc[0]

    st.success(
        f"**Best Performing Model:** {best_model} — "
        f"MAE: `{best_row['MAE']:,.2f}` | RMSE: `{best_row['RMSE']:,.2f}` | R²: `{best_row['R2']:.4f}` "
        f"(Evaluated chronologically on `{metrics_data.get('test_rows', 0):,}` test hours)"
    )

    st.subheader("Model Comparison Table")
    st.dataframe(
        comp_df.style.format({"MAE": "{:,.2f}", "MSE": "{:,.2f}", "RMSE": "{:,.2f}", "R2": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_rmse = px.bar(
            comp_df,
            x="Model",
            y="RMSE",
            color="Model",
            text_auto=".1f",
            title="RMSE Comparison (Lower is Better)",
            labels={"RMSE": "RMSE (vehicles/hour)"},
        )
        fig_rmse.update_layout(showlegend=False)
        st.plotly_chart(fig_rmse, width="stretch")
    with c2:
        fig_r2 = px.bar(
            comp_df,
            x="Model",
            y="R2",
            color="Model",
            text_auto=".4f",
            title="R² Score Comparison (Higher is Better)",
            labels={"R2": "R² Score"},
        )
        fig_r2.update_layout(showlegend=False, yaxis_range=[0, 1.05])
        st.plotly_chart(fig_r2, width="stretch")

    if test_preds is not None:
        st.subheader(f"Actual vs. Predicted Traffic Volume ({best_model})")
        p1, p2 = st.columns(2)
        with p1:
            sample_scatter = test_preds.sample(min(2500, len(test_preds)), random_state=42)
            fig_scatter = px.scatter(
                sample_scatter,
                x="actual_traffic_volume",
                y="predicted_traffic_volume",
                opacity=0.35,
                title="Actual vs. Predicted Scatter (Test Sample)",
                labels={
                    "actual_traffic_volume": "Actual Volume (veh/hr)",
                    "predicted_traffic_volume": "Predicted Volume (veh/hr)",
                },
            )
            max_v = float(max(sample_scatter["actual_traffic_volume"].max(), sample_scatter["predicted_traffic_volume"].max()))
            fig_scatter.add_shape(type="line", x0=0, y0=0, x1=max_v, y1=max_v, line={"color": "red", "dash": "dash"})
            st.plotly_chart(fig_scatter, width="stretch")
        with p2:
            window_hours = st.slider("Chronological Test Window (Hours)", min_value=48, max_value=336, value=168, step=24)
            slice_df = test_preds.iloc[:window_hours]
            fig_ts = px.line(
                slice_df,
                x="date_time",
                y=["actual_traffic_volume", "predicted_traffic_volume"],
                title=f"First {window_hours} Hours of Test Split",
                labels={"date_time": "Date / Time", "value": "Traffic Volume (veh/hr)", "variable": "Series"},
            )
            st.plotly_chart(fig_ts, width="stretch")

    if loss_df is not None:
        with st.expander("Manual Linear Regression (NumPy Gradient Descent) Training Loss Curve"):
            fig_loss = px.line(
                loss_df,
                x="iteration",
                y="mse_loss",
                title="Training MSE Loss Across Gradient Descent Iterations",
                labels={"iteration": "Iteration", "mse_loss": "MSE Loss"},
            )
            st.plotly_chart(fig_loss, width="stretch")


def render_insights_page(df: pd.DataFrame | None) -> None:
    """Render data-driven Traffic Insights derived from historical data."""
    st.title("💡 Traffic Insights & Key Observations")
    if df is None:
        st.error("Cleaned dataset not available.")
        return

    hourly_means = df.groupby("hour")["traffic_volume"].mean()
    peak_hour = int(hourly_means.idxmax())
    low_hour = int(hourly_means.idxmin())

    rush_means = df.groupby("is_rush_hour")["traffic_volume"].mean()
    holiday_means = df.groupby("is_holiday")["traffic_volume"].mean()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Peak Traffic Hour", f"{peak_hour:02d}:00", f"{hourly_means.max():,.0f} avg veh/hr")
    k2.metric("Lowest Traffic Hour", f"{low_hour:02d}:00", f"{hourly_means.min():,.0f} avg veh/hr")
    k3.metric("Weekday Rush Avg", f"{rush_means.get(1, 0):,.0f} veh/hr", f"vs {rush_means.get(0, 0):,.0f} non-rush")
    k4.metric("Holiday Full-Day Avg", f"{holiday_means.get(1, 0):,.0f} veh/hr", f"vs {holiday_means.get(0, 0):,.0f} ordinary")

    c1, c2 = st.columns(2)
    with c1:
        fig_dist = px.histogram(
            df,
            x="traffic_volume",
            nbins=40,
            title="Historical Traffic Volume Distribution",
            labels={"traffic_volume": "Traffic Volume (vehicles/hour)"},
        )
        fig_dist.add_vline(x=DEFAULT_LOW_THRESHOLD, line_dash="dash", line_color="green", annotation_text="Low/Mod")
        fig_dist.add_vline(x=DEFAULT_HIGH_THRESHOLD, line_dash="dash", line_color="red", annotation_text="Mod/Heavy")
        st.plotly_chart(fig_dist, width="stretch")

    with c2:
        weather_summary = (
            df.groupby("weather_main", as_index=False)["traffic_volume"]
            .agg(mean="mean", median="median", count="count")
            .sort_values("mean", ascending=False)
        )
        st.subheader("Weather-Related Traffic Summary")
        st.dataframe(
            weather_summary.style.format({"mean": "{:,.1f}", "median": "{:,.1f}", "count": "{:,}"}),
            width="stretch",
            hide_index=True,
        )

    st.subheader("Key Historical Observations")
    st.markdown(
        f"- **Strong Diurnal Cycle:** Hourly averages swing from a low of **{hourly_means.min():,.0f} veh/hr at {low_hour:02d}:00** "
        f"to a peak of **{hourly_means.max():,.0f} veh/hr at {peak_hour:02d}:00**.\n"
        f"- **Rush-Hour Surge:** Weekday rush hours (`07:00–09:00` and `16:00–18:00`) average **{rush_means.get(1, 0):,.0f} veh/hr**, "
        f"compared with **{rush_means.get(0, 0):,.0f} veh/hr** outside rush hours.\n"
        f"- **Full-Day Holiday Effect:** After propagating holiday labels across all 24 hours of holiday dates, holiday hours average "
        f"**{holiday_means.get(1, 0):,.0f} veh/hr** versus **{holiday_means.get(0, 0):,.0f} veh/hr** on ordinary days.\n"
        "- **Non-Linearity Explains Tree Gains:** Because time-of-day and weather effects interact non-linearly, tree ensembles "
        "(**XGBoost R² = 0.9622**, **Random Forest R² = 0.9557**) substantially outperform linear regression (**R² = 0.8033**)."
    )

    if FIGURES_DIR.exists():
        saved_figs = sorted(FIGURES_DIR.glob("*.png"))
        if saved_figs:
            with st.expander("View Saved Static Report Figures (reports/figures/)"):
                for fig_path in saved_figs:
                    st.image(str(fig_path), caption=fig_path.name, width="stretch")


def main() -> None:
    """Configure sidebar navigation and dispatch selected dashboard page."""
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        options=[
            "Home Dashboard",
            "Traffic Prediction",
            "Traffic Analytics",
            "Model Performance",
            "Traffic Insights",
        ],
    )
    st.sidebar.divider()
    st.sidebar.caption("Model Artifact: `best_traffic_model.joblib` (XGBoost)")
    st.sidebar.caption("Split: Chronological 80/20")

    df: pd.DataFrame | None = None
    metrics_data: dict[str, Any] | None = None
    test_preds: pd.DataFrame | None = None
    loss_df: pd.DataFrame | None = None

    try:
        df = get_featured_dataset()
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.sidebar.warning(f"Dataset load issue: {exc}")

    try:
        metrics_data = get_model_metrics()
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        st.sidebar.warning(f"Metrics load issue: {exc}")

    try:
        test_preds = get_test_predictions()
    except (OSError, ValueError, pd.errors.ParserError):
        test_preds = None

    loss_df = get_manual_loss_history()

    if page == "Home Dashboard":
        render_home_page(df, metrics_data)
    elif page == "Traffic Prediction":
        render_prediction_page(df)
    elif page == "Traffic Analytics":
        render_analytics_page(df)
    elif page == "Model Performance":
        render_model_performance_page(metrics_data, test_preds, loss_df)
    elif page == "Traffic Insights":
        render_insights_page(df)


if __name__ == "__main__":
    main()
