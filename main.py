"""End-to-end training and evaluation entry point for Traffic Congestion Prediction."""

import argparse
from pathlib import Path

from src.predict import TrafficThresholds, load_trained_model, predict_traffic_volume
from src.train import train_and_evaluate_models, train_manual_linear_regression


def run_manual_lr_pipeline(project_root: Path, learning_rate: float, n_iterations: int) -> None:
    """Execute manual NumPy Linear Regression training, saving, and prediction check."""
    print("=== Traffic Congestion Prediction: Manual Linear Regression (Gradient Descent) ===")
    res = train_manual_linear_regression(
        project_root=project_root,
        train_ratio=0.8,
        learning_rate=learning_rate,
        n_iterations=n_iterations,
    )
    print(f"Chronological Split -> Train: {res['train_rows']:,} rows | Test: {res['test_rows']:,} rows")
    print(f"Initial Training MSE: {res['initial_mse_loss']:,.2f}")
    print(f"Final Training MSE  : {res['final_mse_loss']:,.2f}")
    print(f"Train Metrics       : {res['train_metrics']}")
    print(f"Test Metrics        : {res['test_metrics']}")
    print(f"Saved Bundle        : {res['bundle_path']}")
    print(f"Saved Parameters    : {res['params_path']}")
    print(f"Saved Loss History  : {res['loss_path']}")
    print(f"Saved Loss Curve    : {res['loss_fig_path']}")

    bundle = load_trained_model(res["bundle_path"])
    sample_result = predict_traffic_volume(
        model=bundle,
        date_time="2018-09-12 08:00:00",
        temp_c=16.5,
        rain_1h=0.0,
        snow_1h=0.0,
        clouds_all=40.0,
        weather_main="Clouds",
        holiday="None",
        thresholds=TrafficThresholds(),
    )
    print("\nSample Prediction Verification (Manual Linear Regression):")
    print(
        f"  Predicted Volume : {sample_result['predicted_traffic_volume']} vehicles/hour\n"
        f"  Traffic Category : {sample_result['traffic_category']}"
    )


def main() -> None:
    """Run model training, chronological evaluation, artifact saving, and smoke prediction."""
    parser = argparse.ArgumentParser(description="Traffic Congestion Prediction Pipeline")
    parser.add_argument(
        "--mode",
        choices=["manual-lr", "all"],
        default="all",
        help="Run 'all' (4-model comparison) or 'manual-lr' (NumPy Gradient Descent only).",
    )
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate for Manual Linear Regression.")
    parser.add_argument("--iters", type=int, default=2000, help="Iterations for Manual Linear Regression.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    if args.mode == "manual-lr":
        run_manual_lr_pipeline(project_root, learning_rate=args.lr, n_iterations=args.iters)
        return

    print("=== Traffic Congestion Prediction: Multi-Model Training & Evaluation Pipeline ===")

    summary = train_and_evaluate_models(
        project_root=project_root,
        train_ratio=0.8,
        learning_rate=args.lr,
        n_iterations=args.iters,
    )

    print(
        f"Chronological Split -> Train: {summary['train_rows']:,} rows | "
        f"Test: {summary['test_rows']:,} rows\n"
    )
    print("Model Evaluation Results (Sorted by RMSE):")
    print(summary["comparison_df"].to_string(index=False))

    if summary["skipped_notes"]:
        print()
        for note in summary["skipped_notes"]:
            print(f"[Notice] {note}")

    print(f"\nBest Performing Model : {summary['best_model_name']}")
    print(f"Best Model Saved To   : {summary['best_model_path']}")
    print("All Saved Models:")
    for name, path_str in summary["saved_model_paths"].items():
        print(f"  - {name}: {path_str}")
    print(f"Saved Metrics Path    : {summary['metrics_path']}")
    print(f"Saved Predictions Path: {summary['preds_path']}")
    print(f"Comparison Figure     : {summary['comparison_figure_path']}")
    print(f"Actual vs Pred Figure : {summary['actual_vs_predicted_figure_path']}")
    print(f"Manual LR Loss Figure : {summary['loss_figure_path']}")

    # Verify every saved model loads and predicts cleanly on the same sample input
    print("\nPrediction Verification Across All Saved Models (2018-09-12 08:00, 16.5°C, Clouds):")
    for name, path_str in summary["saved_model_paths"].items():
        loaded_model = load_trained_model(path_str)
        pred_res = predict_traffic_volume(
            model=loaded_model,
            date_time="2018-09-12 08:00:00",
            temp_c=16.5,
            rain_1h=0.0,
            snow_1h=0.0,
            clouds_all=40.0,
            weather_main="Clouds",
            holiday="None",
            thresholds=TrafficThresholds(),
        )
        print(
            f"  - {name:<25}: {pred_res['predicted_traffic_volume']:>7.1f} vehicles/hour "
            f"({pred_res['traffic_category']})"
        )

    best_loaded = load_trained_model(summary["best_model_path"])
    best_res = predict_traffic_volume(
        model=best_loaded,
        date_time="2018-09-12 08:00:00",
        temp_c=16.5,
        rain_1h=0.0,
        snow_1h=0.0,
        clouds_all=40.0,
        weather_main="Clouds",
        holiday="None",
        thresholds=TrafficThresholds(),
    )
    print(
        f"\nBest Model Reload Check ({summary['best_model_name']}): "
        f"{best_res['predicted_traffic_volume']} vehicles/hour -> {best_res['traffic_category']}"
    )
    print(f"Note: {best_res['scope_note']}")


if __name__ == "__main__":
    main()
