"""Train and tune four churn-classification models.

Usage:
    python train.py

Expected input:
    data/churn-bigml-80.csv

The 20% holdout dataset is deliberately not read by this script.
"""

import json
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from preprocessing import (
    TARGET_COLUMN,
    build_preprocessor,
    get_data_paths,
    load_dataset,
    prepare_features,
    prepare_target,
)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
CV_FOLDS = 5
SCORING = "f1"


def get_model_searches():
    """Return model estimators and compact hyperparameter grids."""
    searches = {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
            {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "SVM": (
            SVC(probability=True, random_state=RANDOM_STATE),
            {
                "classifier__C": [0.5, 1.0, 5.0],
                "classifier__kernel": ["rbf", "linear"],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {
                "classifier__n_estimators": [200],
                "classifier__max_depth": [None, 10],
                "classifier__min_samples_leaf": [1, 2],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
    }

    try:
        from xgboost import XGBClassifier

        searches["XGBoost"] = (
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=0,
            ),
            {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__subsample": [0.9],
                "classifier__colsample_bytree": [0.9],
            },
        )
    except ImportError:
        print("WARNING: xgboost is not installed; XGBoost will be skipped.")

    return searches


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_path, _ = get_data_paths(ROOT)
    data = load_dataset(train_path)

    X = prepare_features(data)
    y = prepare_target(data[TARGET_COLUMN])

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    validation_rows = []
    fitted_models = {}
    searches = get_model_searches()

    print(f"Training records: {len(X_train)}")
    print(f"Validation records: {len(X_valid)}")
    print(f"Features before encoding: {X.shape[1]}")
    print(f"Cross-validation: {CV_FOLDS}-fold stratified")
    print(f"Selection metric: {SCORING}\n")

    for model_name, (estimator, parameter_grid) in searches.items():
        print(f"Training {model_name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grid,
            scoring=SCORING,
            cv=cv,
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)

        validation_prediction = search.best_estimator_.predict(X_valid)
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

        row = {
            "model": model_name,
            "cv_best_f1": search.best_score_,
            "validation_accuracy": accuracy_score(y_valid, validation_prediction),
            "validation_precision": precision_score(
                y_valid, validation_prediction, zero_division=0
            ),
            "validation_recall": recall_score(
                y_valid, validation_prediction, zero_division=0
            ),
            "validation_f1": f1_score(
                y_valid, validation_prediction, zero_division=0
            ),
            "best_params": json.dumps(search.best_params_, default=str),
        }
        validation_rows.append(row)

        # Refit the selected configuration on the complete 80% training file.
        final_pipeline = clone(search.best_estimator_)
        final_pipeline.fit(X, y)

        model_filename = (
            model_name.lower().replace(" ", "_") + ".joblib"
        )
        joblib.dump(final_pipeline, MODEL_DIR / model_filename)
        fitted_models[model_name] = model_filename

        print(
            f"  CV F1: {search.best_score_:.4f} | "
            f"Validation F1: {row['validation_f1']:.4f}"
        )

    comparison = pd.DataFrame(validation_rows).sort_values(
        "validation_f1", ascending=False
    )
    comparison.to_csv(RESULTS_DIR / "validation_model_comparison.csv", index=False)

    best_model_name = comparison.iloc[0]["model"]
    metadata = {
        "best_model": best_model_name,
        "best_model_file": fitted_models[best_model_name],
        "selection_metric": "validation_f1",
        "random_state": RANDOM_STATE,
        "training_dataset": "data/churn-bigml-80.csv",
        "final_test_dataset": "data/churn-bigml-20.csv",
        "note": (
            "Models are refitted on the complete 80% training dataset after "
            "hyperparameter selection on an internal validation split."
        ),
    }
    with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nValidation comparison:")
    print(comparison[[
        "model", "cv_best_f1", "validation_accuracy",
        "validation_precision", "validation_recall", "validation_f1"
    ]].to_string(index=False))
    print(f"\nBest validation model: {best_model_name}")
    print(f"Saved models to: {MODEL_DIR}")
    print(f"Saved comparison to: {RESULTS_DIR / 'validation_model_comparison.csv'}")


if __name__ == "__main__":
    main()
