from typing import Tuple

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CUSTOM_MODEL_FILE, RANDOM_STATE
from src.evaluation import evaluate_classifier
from src.schema import (
    CUSTOM_MODEL_FEATURES,
    MODEL_CATEGORICAL_OPTIONS,
    NUMERIC_FEATURES,
    validate_custom_feature_columns,
)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    if tuple(X.columns) == CUSTOM_MODEL_FEATURES:
        numeric_features = list(NUMERIC_FEATURES)
        categorical_features = list(MODEL_CATEGORICAL_OPTIONS)
    else:
        numeric_features = X.select_dtypes(
            include=["int64", "float64"]
        ).columns.tolist()

        categorical_features = X.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def build_model_pipeline(X: pd.DataFrame) -> Pipeline:
    preprocessor = build_preprocessor(X)

    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    return pipeline


def train_churn_model(
    X_train,
    y_train,
    X_test,
    y_test,
) -> Tuple[Pipeline, dict]:
    validate_custom_feature_columns(X_train.columns)
    validate_custom_feature_columns(X_test.columns)

    model_pipeline = build_model_pipeline(X_train)

    print("Training Gradient Boosting churn model...")
    model_pipeline.fit(X_train, y_train)
    print("Training finished.")

    metrics = evaluate_classifier(model_pipeline, X_test, y_test)

    return model_pipeline, metrics


def save_custom_model(model_pipeline: Pipeline) -> None:
    validate_custom_feature_columns(model_pipeline.feature_names_in_)
    CUSTOM_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_pipeline, CUSTOM_MODEL_FILE)
    print(f"Custom model saved to: {CUSTOM_MODEL_FILE}")


def load_custom_model() -> Pipeline:
    if not CUSTOM_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Custom model not found: {CUSTOM_MODEL_FILE}. "
            "Run python main.py to train it."
        )

    model = joblib.load(CUSTOM_MODEL_FILE)
    validate_custom_feature_columns(
        getattr(model, "feature_names_in_", ())
    )
    return model