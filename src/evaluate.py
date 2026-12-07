"""Model evaluation metrics, comparison tables, and diagnostic visualizations."""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 regression metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }


def build_comparison_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert model evaluation records into a DataFrame sorted by RMSE ascending."""
    df = pd.DataFrame(results)
    if df.empty:
        return df
    return df.sort_values(by=["RMSE", "MAE"], ascending=[True, True]).reset_index(drop=True)


def save_evaluation_artifacts(
    comparison_df: pd.DataFrame,
    best_model_name: str,
    test_timestamps: pd.Series,
    y_test: pd.Series | np.ndarray,
    y_pred_best: np.ndarray,
    models_dir: str | Path,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Persist model comparison metrics (JSON) and test actual-vs-predicted data (CSV)."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_payload: dict[str, Any] = {
        "best_model": best_model_name,
        "models": comparison_df.to_dict(orient="records"),
    }
    if extra_metadata:
        metrics_payload.update(extra_metadata)

    metrics_path = out_dir / "model_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    predictions_df = pd.DataFrame(
        {
            "date_time": pd.to_datetime(test_timestamps).astype(str),
            "actual_traffic_volume": np.asarray(y_test, dtype=float),
            "predicted_traffic_volume": np.asarray(y_pred_best, dtype=float),
            "residual": np.asarray(y_test, dtype=float) - np.asarray(y_pred_best, dtype=float),
        }
    )
    preds_path = out_dir / "test_predictions.csv"
    predictions_df.to_csv(preds_path, index=False)

    return metrics_path, preds_path


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    figures_dir: str | Path,
) -> Path:
    """Save a bar-chart comparison of MAE, RMSE, and R2 across evaluated models."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model_comparison.png"

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    models = comparison_df["Model"]
    colors = ["#2b5c8f", "#31a354", "#e6550d", "#756bb1"][: len(models)]

    metrics_to_plot = [
        ("MAE", "Mean Absolute Error (Lower is Better)", "Vehicles / Hour"),
        ("RMSE", "Root Mean Squared Error (Lower is Better)", "Vehicles / Hour"),
        ("R2", "R² Score (Higher is Better)", "Score"),
    ]

    for ax, (col, title, ylabel) in zip(axes, metrics_to_plot):
        bars = ax.bar(models, comparison_df[col], color=colors)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        for bar, val in zip(bars, comparison_df[col]):
            fmt = f"{val:.3f}" if col == "R2" else f"{val:,.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                fmt,
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_actual_vs_predicted(
    y_test: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    test_timestamps: pd.Series,
    best_model_name: str,
    figures_dir: str | Path,
) -> Path:
    """Save Actual vs. Predicted scatter and chronological slice plot for the best model."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "actual_vs_predicted.png"

    y_true_arr = np.asarray(y_test, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    timestamps = pd.to_datetime(test_timestamps)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    axes[0].scatter(y_true_arr, y_pred_arr, alpha=0.2, s=12, color="#2b5c8f")
    max_val = max(float(y_true_arr.max()), float(y_pred_arr.max()))
    axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=1.8, label="Ideal (Actual = Predicted)")
    axes[0].set_title(f"Actual vs. Predicted Traffic Volume ({best_model_name})")
    axes[0].set_xlabel("Actual Traffic Volume (vehicles/hour)")
    axes[0].set_ylabel("Predicted Traffic Volume (vehicles/hour)")
    axes[0].legend()

    slice_len = min(168, len(y_true_arr))
    axes[1].plot(timestamps.iloc[:slice_len], y_true_arr[:slice_len], label="Actual", color="#1f77b4", linewidth=1.6)
    axes[1].plot(timestamps.iloc[:slice_len], y_pred_arr[:slice_len], label="Predicted", color="#e6550d", linestyle="--", linewidth=1.6)
    axes[1].set_title(f"Test Split Sample (First {slice_len} Hours) — {best_model_name}")
    axes[1].set_xlabel("Date / Time")
    axes[1].set_ylabel("Traffic Volume (vehicles/hour)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_loss_curve(
    loss_history: list[float],
    figures_dir: str | Path,
    filename: str = "manual_lr_loss_curve.png",
) -> Path:
    """Save the training MSE loss curve for Manual Linear Regression."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    fig, ax = plt.subplots(figsize=(9, 4.5))
    iterations = np.arange(1, len(loss_history) + 1)
    ax.plot(iterations, loss_history, color="#2b5c8f", linewidth=2.0)
    ax.set_title("Manual Linear Regression — Training MSE Loss Over Iterations")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
