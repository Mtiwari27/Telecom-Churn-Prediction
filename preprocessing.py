"""Shared preprocessing utilities for the Telecom Churn project."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "Churn"

# Charges are deterministic transformations of usage minutes in this dataset.
# Keeping both can introduce unnecessary redundancy.
REDUNDANT_COLUMNS = [
    "Total day charge",
    "Total eve charge",
    "Total night charge",
    "Total intl charge",
]

CATEGORICAL_COLUMNS = [
    "State",
    "Area code",
    "International plan",
    "Voice mail plan",
]

NUMERICAL_COLUMNS = [
    "Account length",
    "Number vmail messages",
    "Total day minutes",
    "Total day calls",
    "Total eve minutes",
    "Total eve calls",
    "Total night minutes",
    "Total night calls",
    "Total intl minutes",
    "Total intl calls",
    "Customer service calls",
]

FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERICAL_COLUMNS
EXPECTED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


def load_dataset(path: str | Path, require_target: bool = True) -> pd.DataFrame:
    """Load a CSV and validate the columns expected by this project."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place the CSV files in the project's data/ directory."
        )

    data = pd.read_csv(path)
    required = EXPECTED_COLUMNS if require_target else FEATURE_COLUMNS
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")

    if require_target and data[TARGET_COLUMN].isna().any():
        raise ValueError(f"{path.name} contains missing target values.")

    return data


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Return model input columns in a consistent order.

    Accepts either a raw dataset (with target and charge columns) or a
    single-customer/batch input dataset (without the target).
    """
    missing = sorted(set(FEATURE_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Input data is missing required features: {missing}")

    features = data.loc[:, FEATURE_COLUMNS].copy()

    # Keep categorical fields consistently represented as strings.
    for column in CATEGORICAL_COLUMNS:
        features[column] = features[column].astype("string").fillna("Unknown")

    for column in NUMERICAL_COLUMNS:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    return features


def prepare_target(target: pd.Series) -> pd.Series:
    """Convert boolean or text churn labels into integer labels (0/1)."""
    if pd.api.types.is_bool_dtype(target):
        return target.astype(int)

    normalized = target.astype(str).str.strip().str.lower()
    mapping = {
        "true": 1, "false": 0,
        "yes": 1, "no": 0,
        "1": 1, "0": 0,
    }
    converted = normalized.map(mapping)
    if converted.isna().any():
        invalid = sorted(normalized[converted.isna()].unique().tolist())
        raise ValueError(f"Unrecognized churn labels: {invalid}")
    return converted.astype(int)


def build_preprocessor() -> ColumnTransformer:
    """Create a preprocessing transformer fitted inside each model pipeline."""
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
            ("numerical", numerical_pipeline, NUMERICAL_COLUMNS),
        ],
        remainder="drop",
    )


def get_data_paths(project_root: str | Path | None = None) -> Tuple[Path, Path]:
    """Return the standard training and test dataset paths."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent
    return (
        root / "data" / "churn-bigml-80.csv",
        root / "data" / "churn-bigml-20.csv",
    )
