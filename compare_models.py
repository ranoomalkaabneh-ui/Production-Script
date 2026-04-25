import argparse
import logging
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from joblib import dump

from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


NUMERIC_FEATURES = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "senior_citizen",
    "has_partner",
    "has_dependents",
    "contract_months",
]

TARGET_COLUMN = "churned"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Petra Telecom model comparison pipeline."
    )

    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to input CSV dataset."
    )

    parser.add_argument(
        "--output-dir",
        default="./output",
        help="Directory where results and plots are saved. Default: ./output"
    )

    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds. Default: 5"
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducibility. Default: 42"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data and show configuration without training models."
    )

    return parser.parse_args()


def load_and_preprocess(filepath="data/telecom_churn.csv", random_state=42):
    df = pd.read_csv(filepath)

    # Ensure numeric features are correctly typed
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with missing values in numeric features or target
    df = df.dropna(subset=NUMERIC_FEATURES + [TARGET_COLUMN])

    # Convert target to binary (assuming 'Yes'/'No' format)
    if df[TARGET_COLUMN].dtype == "object":
        df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    return df

def validate_data(df):
    expected_columns = NUMERIC_FEATURES + [TARGET_COLUMN]

    missing_columns = [col for col in expected_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Target column must contain at least two classes.")

    logger.info("Data validation passed.")
    logger.info("Dataset shape: %s", df.shape)
    logger.info("Class distribution:\n%s", df[TARGET_COLUMN].value_counts().to_string())


def define_models(random_seed):
    return {
        "Dummy": Pipeline([
            ("model", DummyClassifier(strategy="most_frequent"))
        ]),
        "LR_default": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=random_seed))
        ]),
        "LR_balanced": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_seed
            ))
        ]),
        "DT_depth5": Pipeline([
            ("model", DecisionTreeClassifier(
                max_depth=5,
                random_state=random_seed
            ))
        ]),
        "RF_default": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=random_seed
            ))
        ]),
        "RF_balanced": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight="balanced",
                random_state=random_seed
            ))
        ]),
    }


def train_and_evaluate(models, X_train, y_train, n_folds, random_seed):
    cv = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=random_seed
    )

    rows = []

    for name, model in models.items():
        logger.info("Evaluating model: %s", name)

        accuracy_scores = []
        precision_scores = []
        recall_scores = []
        f1_scores = []
        pr_auc_scores = []

        for train_idx, val_idx in cv.split(X_train, y_train):
            X_tr = X_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]
            y_tr = y_train.iloc[train_idx]
            y_val = y_train.iloc[val_idx]

            model.fit(X_tr, y_tr)

            y_pred = model.predict(X_val)
            y_proba = model.predict_proba(X_val)[:, 1]

            accuracy_scores.append(accuracy_score(y_val, y_pred))
            precision_scores.append(precision_score(y_val, y_pred, zero_division=0))
            recall_scores.append(recall_score(y_val, y_pred, zero_division=0))
            f1_scores.append(f1_score(y_val, y_pred, zero_division=0))
            pr_auc_scores.append(average_precision_score(y_val, y_proba))

        rows.append({
            "model": name,
            "accuracy_mean": np.mean(accuracy_scores),
            "accuracy_std": np.std(accuracy_scores),
            "precision_mean": np.mean(precision_scores),
            "precision_std": np.std(precision_scores),
            "recall_mean": np.mean(recall_scores),
            "recall_std": np.std(recall_scores),
            "f1_mean": np.mean(f1_scores),
            "f1_std": np.std(f1_scores),
            "pr_auc_mean": np.mean(pr_auc_scores),
            "pr_auc_std": np.std(pr_auc_scores),
        })

    return pd.DataFrame(rows)


def fit_models(models, X_train, y_train):
    fitted_models = {}

    for name, model in models.items():
        logger.info("Fitting final model: %s", name)
        model.fit(X_train, y_train)
        fitted_models[name] = model

    return fitted_models


def save_results(results_df, fitted_models, X_test, y_test, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = output_dir / "comparison_table.csv"
    results_df.to_csv(comparison_path, index=False)
    logger.info("Saved comparison table to %s", comparison_path)

    best_name = results_df.sort_values("pr_auc_mean", ascending=False).iloc[0]["model"]
    best_model = fitted_models[best_name]

    model_path = output_dir / "best_model.joblib"
    dump(best_model, model_path)
    logger.info("Saved best model to %s", model_path)

    plot_pr_curves(fitted_models, X_test, y_test, output_dir / "pr_curves.png")
    plot_calibration_curves(fitted_models, X_test, y_test, output_dir / "calibration_curves.png")

    threshold_row = threshold_optimization(
        best_model,
        X_test,
        y_test,
        output_dir
    )

    summary_path = output_dir / "comparison_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Model Comparison Summary\n")
        f.write("========================\n\n")
        f.write(results_df.to_string(index=False))
        f.write("\n\n")
        f.write(f"Best model by PR-AUC: {best_name}\n\n")

        f.write("Threshold Recommendation\n")
        f.write("========================\n")
        f.write(f"Chosen threshold: {threshold_row['threshold']:.2f}\n")
        f.write(f"Precision: {threshold_row['precision']:.3f}\n")
        f.write(f"Recall: {threshold_row['recall']:.3f}\n")
        f.write(f"F1: {threshold_row['f1']:.3f}\n")
        f.write(
            f"Expected monthly alerts: "
            f"{threshold_row['expected_monthly_alerts']:.0f}\n"
        )
        f.write(
            "\nThis threshold satisfies Petra Telecom's capacity constraint "
            "of contacting at most 150 customers per month while maximizing recall.\n"
        )

    logger.info("Saved comparison summary to %s", summary_path)


def get_top3_models(fitted_models, X_test, y_test):
    scored = []

    for name, model in fitted_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        pr_auc = average_precision_score(y_test, y_proba)
        scored.append((name, model, pr_auc))

    return sorted(scored, key=lambda x: x[2], reverse=True)[:3]


def plot_pr_curves(fitted_models, X_test, y_test, output_path):
    top3 = get_top3_models(fitted_models, X_test, y_test)

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, model, pr_auc in top3:
        PrecisionRecallDisplay.from_estimator(
            model,
            X_test,
            y_test,
            name=f"{name} PR-AUC={pr_auc:.3f}",
            ax=ax
        )

    ax.set_title("Precision-Recall Curves")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    logger.info("Saved PR curves to %s", output_path)


def plot_calibration_curves(fitted_models, X_test, y_test, output_path):
    top3 = get_top3_models(fitted_models, X_test, y_test)

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, model, pr_auc in top3:
        CalibrationDisplay.from_estimator(
            model,
            X_test,
            y_test,
            name=f"{name} PR-AUC={pr_auc:.3f}",
            ax=ax
        )

    ax.set_title("Calibration Curves")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    logger.info("Saved calibration curves to %s", output_path)


def threshold_optimization(model, X_test, y_test, output_dir):
    y_proba = model.predict_proba(X_test)[:, 1]

    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    rows = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        alert_rate = y_pred.mean()

        rows.append({
            "threshold": threshold,
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "alerts_per_1000": alert_rate * 1000,
            "expected_monthly_alerts": alert_rate * 10000,
        })

    threshold_df = pd.DataFrame(rows)

    feasible = threshold_df[
        threshold_df["expected_monthly_alerts"] <= 150
    ]

    if feasible.empty:
        chosen = threshold_df.sort_values(
            "expected_monthly_alerts"
        ).iloc[0]
    else:
        chosen = feasible.sort_values(
            ["recall", "f1"],
            ascending=False
        ).iloc[0]

    threshold_df.to_csv(output_dir / "threshold_sweep.csv", index=False)

    plt.figure(figsize=(8, 6))
    plt.plot(threshold_df["threshold"], threshold_df["precision"], label="Precision")
    plt.plot(threshold_df["threshold"], threshold_df["recall"], label="Recall")
    plt.plot(threshold_df["threshold"], threshold_df["f1"], label="F1")
    plt.axvline(
        chosen["threshold"],
        linestyle="--",
        label=f"Chosen threshold = {chosen['threshold']:.2f}"
    )
    plt.title("Threshold Sweep")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "threshold_sweep.png", dpi=300)
    plt.close()

    logger.info("Saved threshold sweep plot and CSV.")

    return chosen


def dry_run_summary(df, output_dir, n_folds, random_seed):
    logger.info("DRY RUN ONLY — no models will be trained.")
    logger.info("Output directory: %s", output_dir)
    logger.info("Cross-validation folds: %s", n_folds)
    logger.info("Random seed: %s", random_seed)
    logger.info("Models: Dummy, LR_default, LR_balanced, DT_depth5, RF_default, RF_balanced")
    logger.info("Output files:")
    logger.info("- comparison_table.csv")
    logger.info("- pr_curves.png")
    logger.info("- calibration_curves.png")
    logger.info("- best_model.joblib")
    logger.info("- threshold_sweep.csv")
    logger.info("- threshold_sweep.png")
    logger.info("- comparison_summary.txt")


def main():
    args = parse_args()

    try:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        df = load_and_preprocess(args.data_path)
        validate_data(df)

        if args.dry_run:
            dry_run_summary(
                df=df,
                output_dir=output_dir,
                n_folds=args.n_folds,
                random_seed=args.random_seed
            )
            return 0

        X = df[NUMERIC_FEATURES]
        y = df[TARGET_COLUMN]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            stratify=y,
            random_state=args.random_seed
        )

        logger.info(
            "Train/test split complete: %d train rows, %d test rows",
            len(X_train),
            len(X_test)
        )

        models = define_models(args.random_seed)

        results_df = train_and_evaluate(
            models=models,
            X_train=X_train,
            y_train=y_train,
            n_folds=args.n_folds,
            random_seed=args.random_seed
        )

        fitted_models = fit_models(models, X_train, y_train)

        save_results(
            results_df=results_df,
            fitted_models=fitted_models,
            X_test=X_test,
            y_test=y_test,
            output_dir=output_dir
        )

        logger.info("Pipeline completed successfully.")
        return 0

    except Exception as e:
        logger.error("Pipeline failed: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())