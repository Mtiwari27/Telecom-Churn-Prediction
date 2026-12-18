"""Evaluate the saved models once on the untouched 20% test dataset.

Usage:
    python evaluate.py

Run train.py first.
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

from preprocessing import (
    TARGET_COLUMN,
    get_data_paths,
    load_dataset,
    prepare_features,
    prepare_target,
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def get_scores(model, X):
    """Return positive-class probabilities, or decision scores if unavailable."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _, test_path = get_data_paths(ROOT)

    if not (MODEL_DIR / "model_metadata.json").exists():
        raise FileNotFoundError("Run python train.py before evaluating.")

    test_data = load_dataset(test_path)
    X_test = prepare_features(test_data)
    y_test = prepare_target(test_data[TARGET_COLUMN])

    metadata = json.loads(
        (MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8")
    )
    model_files = sorted(MODEL_DIR.glob("*.joblib"))
    if not model_files:
        raise FileNotFoundError("No trained .joblib models found.")

    metric_rows = []
    roc_fig, roc_ax = plt.subplots(figsize=(8, 6))
    pr_fig, pr_ax = plt.subplots(figsize=(8, 6))

    for model_path in model_files:
        model_name = model_path.stem.replace("_", " ").title()
        model = joblib.load(model_path)

        predictions = model.predict(X_test)
        scores = get_scores(model, X_test)

        row = {
            "model": model_name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, scores) if scores is not None else None,
            "pr_auc": average_precision_score(y_test, scores) if scores is not None else None,
        }
        metric_rows.append(row)

        report = classification_report(
            y_test,
            predictions,
            target_names=["Stay", "Churn"],
            zero_division=0,
        )
        (RESULTS_DIR / f"{model_path.stem}_classification_report.txt").write_text(
            report, encoding="utf-8"
        )

        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Stay", "Churn"],
        )
        fig, ax = plt.subplots(figsize=(5, 4))
        display.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{model_name} — Test Confusion Matrix")
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / f"{model_path.stem}_confusion_matrix.png", dpi=160)
        plt.close(fig)

        if scores is not None:
            RocCurveDisplay.from_predictions(
                y_test, scores, name=model_name, ax=roc_ax
            )
            PrecisionRecallDisplay.from_predictions(
                y_test, scores, name=model_name, ax=pr_ax
            )

        print(f"\n{model_name}\n{report}")

    metrics = pd.DataFrame(metric_rows).sort_values("f1", ascending=False)
    metrics.to_csv(RESULTS_DIR / "test_model_comparison.csv", index=False)

    roc_ax.set_title("ROC Curves — Holdout Test Dataset")
    roc_ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    roc_ax.legend()
    roc_fig.tight_layout()
    roc_fig.savefig(RESULTS_DIR / "test_roc_curves.png", dpi=160)
    plt.close(roc_fig)

    pr_ax.set_title("Precision-Recall Curves — Holdout Test Dataset")
    pr_ax.legend()
    pr_fig.tight_layout()
    pr_fig.savefig(RESULTS_DIR / "test_precision_recall_curves.png", dpi=160)
    plt.close(pr_fig)

    best_name = metadata["best_model"]
    print("\nFinal holdout test comparison:")
    print(metrics.to_string(index=False))
    print(
        "\nReminder: the best model was selected using validation F1, "
        f"not test performance. Validation-selected model: {best_name}"
    )
    print(f"\nEvaluation outputs saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
