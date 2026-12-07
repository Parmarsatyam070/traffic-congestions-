"""Model training, chronological evaluation, and best-model persistence."""

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.data_preprocessing import load_cleaned_data, run_data_cleaning
from src.evaluate import (
    build_comparison_table,
    compute_regression_metrics,
    plot_actual_vs_predicted,
    plot_loss_curve,
    plot_model_comparison,
    save_evaluation_artifacts,
)
from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    build_preprocessor,
    chronological_train_test_split,
    engineer_features,
    split_features_and_target,
)


class ManualLinearRegression:
    """Manual Linear Regression trained via Batch Gradient Descent using NumPy."""

    def __init__(self, learning_rate: float = 0.05, n_iterations: int = 1000) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if n_iterations <= 0:
            raise ValueError("n_iterations must be a positive integer.")
        self.learning_rate = float(learning_rate)
        self.n_iterations = int(n_iterations)
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.loss_history_: list[float] = []

    def initialize_parameters(self, n_features: int) -> None:
        """Initialize weights to zeros and bias to 0.0."""
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0
        self.loss_history_ = []

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Compute forward linear predictions: X @ weights + bias."""
        if self.weights is None:
            raise RuntimeError("Model parameters are not initialized. Call initialize_parameters() or fit().")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix X, got shape {X_arr.shape}.")
        if X_arr.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"Feature count mismatch: expected {self.weights.shape[0]}, got {X_arr.shape[1]}."
            )
        return X_arr @ self.weights + self.bias

    @staticmethod
    def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute Mean Squared Error between targets and predictions."""
        y_arr = np.asarray(y_true, dtype=float).reshape(-1)
        pred_arr = np.asarray(y_pred, dtype=float).reshape(-1)
        return float(np.mean((y_arr - pred_arr) ** 2))

    @staticmethod
    def compute_gradients(
        X: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Compute MSE gradients with respect to weights (dw) and bias (db)."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y_true, dtype=float).reshape(-1)
        pred_arr = np.asarray(y_pred, dtype=float).reshape(-1)
        n_samples = X_arr.shape[0]
        error = pred_arr - y_arr
        dw = (2.0 / n_samples) * (X_arr.T @ error)
        db = (2.0 / n_samples) * float(np.sum(error))
        return dw, db

    def step(self, X: np.ndarray, y: np.ndarray) -> float:
        """Execute a single Gradient Descent iteration and record MSE loss."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X must be 2D and match the number of target samples in y.")
        if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("Input arrays X and y must contain only finite values.")
        if self.weights is None:
            self.initialize_parameters(X_arr.shape[1])

        y_pred = self.predict(X_arr)
        loss = self.compute_mse(y_arr, y_pred)
        dw, db = self.compute_gradients(X_arr, y_arr, y_pred)

        assert self.weights is not None
        self.weights = self.weights - self.learning_rate * dw
        self.bias = self.bias - self.learning_rate * db
        self.loss_history_.append(loss)
        return loss

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ManualLinearRegression":
        """Fit weights and bias over n_iterations of Batch Gradient Descent."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X must be 2D and match the number of target samples in y.")
        self.initialize_parameters(X_arr.shape[1])
        for _ in range(self.n_iterations):
            self.step(X_arr, y_arr)
        return self


class ManualLinearRegressionBundle:
    """Inference wrapper pairing a train-fitted preprocessor with NumPy weights and bias."""

    def __init__(
        self,
        preprocessor: Any,
        weights: np.ndarray,
        bias: float,
        feature_names: list[str],
    ) -> None:
        self.preprocessor = preprocessor
        self.weights = np.asarray(weights, dtype=float)
        self.bias = float(bias)
        self.feature_names = list(feature_names)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Transform raw feature DataFrame and compute y_pred = X_scaled @ weights + bias."""
        X_transformed = self.preprocessor.transform(X)
        return X_transformed @ self.weights + self.bias


def train_manual_linear_regression(
    project_root: str | Path | None = None,
    train_ratio: float = 0.8,
    learning_rate: float = 0.1,
    n_iterations: int = 2000,
) -> dict[str, Any]:
    """Train Manual Linear Regression via NumPy Gradient Descent and save artifacts."""
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parent.parent
    raw_path = root / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
    cleaned_path = root / "data" / "processed" / "cleaned_traffic_data.csv"
    models_dir = root / "models"
    figures_dir = root / "reports" / "figures"

    if cleaned_path.exists():
        cleaned_df = load_cleaned_data(cleaned_path)
    else:
        cleaned_df, _ = run_data_cleaning(raw_path, processed_path=cleaned_path)

    featured_df = engineer_features(cleaned_df)
    train_df, test_df = chronological_train_test_split(featured_df, train_ratio=train_ratio)

    X_train, y_train = split_features_and_target(train_df, include_target=True)
    X_test, y_test = split_features_and_target(test_df, include_target=True)
    assert y_train is not None and y_test is not None

    # Fit imputer, StandardScaler, and OneHotEncoder strictly on X_train
    preprocessor = build_preprocessor(scale_numeric=True)
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    transformed_feature_names = list(preprocessor.get_feature_names_out())

    model = ManualLinearRegression(
        learning_rate=learning_rate,
        n_iterations=n_iterations,
    )
    model.fit(X_train_scaled, y_train.to_numpy())
    assert model.weights is not None

    # Evaluate on both train and chronological test split (non-negative traffic volume)
    y_train_pred = np.clip(model.predict(X_train_scaled), 0.0, None)
    y_test_pred = np.clip(model.predict(X_test_scaled), 0.0, None)
    train_metrics = compute_regression_metrics(y_train, y_train_pred)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)

    # Save reusable inference bundle, readable parameters JSON, loss CSV, and loss curve plot
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle = ManualLinearRegressionBundle(
        preprocessor=preprocessor,
        weights=model.weights,
        bias=model.bias,
        feature_names=transformed_feature_names,
    )
    bundle_path = models_dir / "manual_linear_regression.joblib"
    joblib.dump(bundle, bundle_path)

    params_payload = {
        "model": "Manual Linear Regression (NumPy Batch Gradient Descent)",
        "learning_rate": learning_rate,
        "n_iterations": n_iterations,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "initial_mse_loss": float(model.loss_history_[0]),
        "final_mse_loss": float(model.compute_mse(y_train.to_numpy(), model.predict(X_train_scaled))),
        "bias": float(model.bias),
        "weights": {
            name: float(val) for name, val in zip(transformed_feature_names, model.weights)
        },
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }
    params_path = models_dir / "manual_linear_regression_params.json"
    with params_path.open("w", encoding="utf-8") as f:
        json.dump(params_payload, f, indent=2)

    loss_df = pd.DataFrame(
        {
            "iteration": np.arange(1, len(model.loss_history_) + 1),
            "mse_loss": model.loss_history_,
        }
    )
    loss_path = models_dir / "manual_linear_regression_loss.csv"
    loss_df.to_csv(loss_path, index=False)

    loss_fig_path = plot_loss_curve(model.loss_history_, figures_dir)

    return {
        "model": model,
        "bundle": bundle,
        "bundle_path": bundle_path,
        "params_path": params_path,
        "loss_path": loss_path,
        "loss_fig_path": loss_fig_path,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "initial_mse_loss": params_payload["initial_mse_loss"],
        "final_mse_loss": params_payload["final_mse_loss"],
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "feature_names": transformed_feature_names,
    }


def get_candidate_models(random_state: int = 42) -> tuple[dict[str, Any], list[str]]:
    """Build tree-based candidate models (plus optional XGBoost if installed)."""
    models: dict[str, Any] = {
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=12,
            min_samples_leaf=5,
            random_state=random_state,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150,
            max_depth=18,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
        ),
    }
    skipped_notes: list[str] = []

    try:
        from xgboost import XGBRegressor

        models["XGBoost Regressor"] = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
        )
    except ImportError:
        skipped_notes.append(
            "XGBoost Regressor skipped: optional package 'xgboost' is not installed."
        )

    return models, skipped_notes


def _model_slug(model_name: str) -> str:
    """Convert a display model name into a clean lowercase filename stem."""
    return model_name.lower().replace(" ", "_")


def train_and_evaluate_models(
    project_root: str | Path | None = None,
    train_ratio: float = 0.8,
    learning_rate: float = 0.1,
    n_iterations: int = 2000,
) -> dict[str, Any]:
    """Train and compare Manual Linear Regression, Decision Tree, Random Forest, and XGBoost.

    Reuses the cleaned dataset, engineered features, and chronological 80/20 split.
    Fits preprocessing strictly on ``X_train``, saves every trained model pipeline
    to ``models/``, identifies the best model by test RMSE, and saves comparison artifacts.
    """
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parent.parent
    raw_path = root / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
    cleaned_path = root / "data" / "processed" / "cleaned_traffic_data.csv"
    models_dir = root / "models"
    figures_dir = root / "reports" / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Reuse Stage 3 cleaned dataset when available to avoid repeating preprocessing
    if cleaned_path.exists():
        cleaned_df = load_cleaned_data(cleaned_path)
    else:
        cleaned_df, _ = run_data_cleaning(raw_path, processed_path=cleaned_path)

    featured_df = engineer_features(cleaned_df)
    train_df, test_df = chronological_train_test_split(featured_df, train_ratio=train_ratio)

    X_train, y_train = split_features_and_target(train_df, include_target=True)
    X_test, y_test = split_features_and_target(test_df, include_target=True)
    assert y_train is not None and y_test is not None

    evaluation_rows: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}
    predictions_by_model: dict[str, np.ndarray] = {}
    saved_model_paths: dict[str, str] = {}

    manual_res = train_manual_linear_regression(
        project_root=root,
        train_ratio=train_ratio,
        learning_rate=learning_rate,
        n_iterations=n_iterations,
    )
    manual_name = "Manual Linear Regression"
    manual_bundle = manual_res["bundle"]
    manual_test_preds = np.clip(manual_bundle.predict(X_test), 0.0, None)
    evaluation_rows.append({"Model": manual_name, **manual_res["test_metrics"]})
    trained_models[manual_name] = manual_bundle
    predictions_by_model[manual_name] = manual_test_preds
    saved_model_paths[manual_name] = str(manual_res["bundle_path"])

    candidates, skipped_notes = get_candidate_models(random_state=42)

    for model_name, estimator in candidates.items():
        # Fresh preprocessor per pipeline, fit strictly on raw X_train
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = np.clip(pipeline.predict(X_test), 0.0, None)

        metrics = compute_regression_metrics(y_test, y_pred)
        evaluation_rows.append({"Model": model_name, **metrics})
        trained_models[model_name] = pipeline
        predictions_by_model[model_name] = y_pred

        model_path = models_dir / f"{_model_slug(model_name)}.joblib"
        joblib.dump(pipeline, model_path)
        saved_model_paths[model_name] = str(model_path)

    comparison_df = build_comparison_table(evaluation_rows)
    best_model_name = str(comparison_df.iloc[0]["Model"])
    best_model = trained_models[best_model_name]
    best_predictions = predictions_by_model[best_model_name]

    best_model_path = models_dir / "best_traffic_model.joblib"
    joblib.dump(best_model, best_model_path)

    extra_metadata = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_date_range": [
            str(train_df["date_time"].min()),
            str(train_df["date_time"].max()),
        ],
        "test_date_range": [
            str(test_df["date_time"].min()),
            str(test_df["date_time"].max()),
        ],
        "feature_columns": FEATURE_COLUMNS,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "saved_model_paths": saved_model_paths,
        "best_model_path": str(best_model_path),
        "skipped_models": skipped_notes,
    }
    metrics_path, preds_path = save_evaluation_artifacts(
        comparison_df=comparison_df,
        best_model_name=best_model_name,
        test_timestamps=test_df["date_time"],
        y_test=y_test,
        y_pred_best=best_predictions,
        models_dir=models_dir,
        extra_metadata=extra_metadata,
    )

    comp_fig_path = plot_model_comparison(comparison_df, figures_dir)
    avp_fig_path = plot_actual_vs_predicted(
        y_test=y_test,
        y_pred=best_predictions,
        test_timestamps=test_df["date_time"],
        best_model_name=best_model_name,
        figures_dir=figures_dir,
    )

    return {
        "comparison_df": comparison_df,
        "best_model_name": best_model_name,
        "best_model_path": best_model_path,
        "saved_model_paths": saved_model_paths,
        "metrics_path": metrics_path,
        "preds_path": preds_path,
        "comparison_figure_path": comp_fig_path,
        "actual_vs_predicted_figure_path": avp_fig_path,
        "loss_figure_path": manual_res["loss_fig_path"],
        "skipped_notes": skipped_notes,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Traffic Volume Regression Models.")
    parser.add_argument(
        "--mode",
        choices=["manual-lr", "all"],
        default="manual-lr",
        help="Training mode: 'manual-lr' for NumPy Gradient Descent or 'all' for full sklearn/XGBoost comparison.",
    )
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate for ManualLinearRegression.")
    parser.add_argument("--iters", type=int, default=2000, help="Iterations for ManualLinearRegression.")
    args = parser.parse_args()

    if args.mode == "manual-lr":
        res = train_manual_linear_regression(learning_rate=args.lr, n_iterations=args.iters)
        print(f"Train rows: {res['train_rows']:,} | Test rows: {res['test_rows']:,}")
        print(f"Initial MSE Loss: {res['initial_mse_loss']:,.2f}")
        print(f"Final MSE Loss  : {res['final_mse_loss']:,.2f}")
        print(f"Test Metrics    : {res['test_metrics']}")
        print(f"Saved bundle    : {res['bundle_path']}")
        print(f"Saved params    : {res['params_path']}")
        print(f"Saved loss CSV  : {res['loss_path']}")
    else:
        summary = train_and_evaluate_models()
        print(summary["comparison_df"].to_string(index=False))
        print(f"\nBest Model: {summary['best_model_name']}")
        print(f"Saved to  : {summary['best_model_path']}")
        for note in summary["skipped_notes"]:
            print(f"Note: {note}")
