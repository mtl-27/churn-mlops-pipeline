
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    PROCESSED_DATA_FILE,
    RANDOM_STATE,
    TARGET_BINARY_COLUMN,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.schema import CUSTOM_MODEL_FEATURES

TARGET_LABELS = {
    "Churned": 1,
    "Stayed": 0,
    "Joined": 0,
}


def create_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert customer status into a binary target.

    Churned = 1
    Stayed / Joined = 0
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    statuses = df[TARGET_COLUMN]
    if statuses.isna().any():
        raise ValueError("Customer Status contains missing target labels.")

    unsupported = set(statuses.unique()) - set(TARGET_LABELS)
    if unsupported:
        raise ValueError(
            f"Unsupported Customer Status labels: {sorted(unsupported)}."
        )

    df = df.copy()
    df[TARGET_BINARY_COLUMN] = statuses.map(TARGET_LABELS).astype("int8")

    return df


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill selected missing values using domain-based rules.
    """
    df = df.copy()

    categorical_fill_values = {
        "Offer": "None",
        "Multiple Lines": "No Phone Service",
        "Internet Type": "No Internet Service",
        "Online Security": "No Internet Service",
        "Online Backup": "No Internet Service",
        "Device Protection Plan": "No Internet Service",
        "Premium Tech Support": "No Internet Service",
        "Streaming TV": "No Internet Service",
        "Streaming Movies": "No Internet Service",
        "Streaming Music": "No Internet Service",
        "Unlimited Data": "No Internet Service",
    }

    for column, fill_value in categorical_fill_values.items():
        if column in df.columns:
            df[column] = df[column].fillna(fill_value)

    return df


def drop_unnecessary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only verified custom model features and the binary target."""
    required = list(CUSTOM_MODEL_FEATURES) + [TARGET_BINARY_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"Missing custom model columns after preprocessing: {missing}"
        )

    return df.loc[:, required].copy()


def prepare_churn_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the target, clean missing values,
    and remove excluded features.
    """
    df = create_binary_target(df)
    df = clean_missing_values(df)
    df = drop_unnecessary_columns(df)

    return df


def split_features_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate input features (X) and target (y).
    """
    X = df.drop(columns=[TARGET_BINARY_COLUMN])
    y = df[TARGET_BINARY_COLUMN]

    return X, y


def train_test_split_data(
    X: pd.DataFrame,
    y: pd.Series,
):
    """
    Split data while preserving class proportions.
    """
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def save_processed_data(
    df: pd.DataFrame,
    file_path=PROCESSED_DATA_FILE,
) -> None:
    """
    Save the processed dataset to CSV.
    """
    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(file_path, index=False)

    print(f"Processed data saved to: {file_path}")
