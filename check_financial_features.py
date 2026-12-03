
"""Financial feature ablation using training-only cross-validation."""

import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
)

from src.config import (
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    LOCATION_COLUMNS_TO_DROP,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.data_loader import load_raw_data
from src.preprocessing import (
    create_binary_target,
    clean_missing_values,
    split_features_target,
    train_test_split_data,
)
from src.train import build_model_pipeline


FINANCIAL_FEATURES = [
    "Total Revenue",
    "Total Charges",
    "Total Refunds",
    "Total Extra Data Charges",
    "Total Long Distance Charges",
]


def prepare_ablation_data():
    """Preserve candidate features while removing leakage columns."""

    raw_df = load_raw_data()

    df = create_binary_target(raw_df)
    df = clean_missing_values(df)

    excluded_columns = (
        ID_COLUMNS
        + LEAKAGE_COLUMNS
        + LOCATION_COLUMNS_TO_DROP
        + [TARGET_COLUMN]
    )

    df = df.drop(
        columns=excluded_columns,
        errors="ignore",
    )

    X, y = split_features_target(df)

    missing_features = [
        col for col in FINANCIAL_FEATURES
        if col not in X.columns
    ]

    if missing_features:
        raise NotImplementedError(
            "This financial ablation is unsupported for the downloaded "
            "dataset because required columns are unavailable: "
            f"{missing_features}. The experiment methodology was not "
            "changed to substitute other fields."
        )

    # ZIP codes are categories, not continuous numbers.
    if "Zip Code" in X.columns:
        X = X.copy()
        X["Zip Code"] = (
            X["Zip Code"]
            .astype("string")
            .fillna("Unknown")
            .astype(object)
        )

    return X, y


def evaluate_variant(name, X_train, y_train, cv):
    """Evaluate one feature configuration using training CV."""

    print(f"\nEvaluating: {name}")
    print(f"Number of features: {X_train.shape[1]}")

    pipeline = build_model_pipeline(X_train)

    scores = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring={
            "roc_auc": "roc_auc",
            "recall": "recall",
            "f1": "f1",
        },
        n_jobs=1,
        error_score="raise",
    )

    return {
        "Model": name,
        "Features": X_train.shape[1],
        "ROC-AUC Mean": scores["test_roc_auc"].mean(),
        "ROC-AUC Std": scores["test_roc_auc"].std(),
        "Recall Mean": scores["test_recall"].mean(),
        "F1 Mean": scores["test_f1"].mean(),
    }


def main():
    print("=" * 65)
    print("Financial Feature Ablation - Training CV")
    print("=" * 65)

    X, y = prepare_ablation_data()

    # Keep the held-out test set untouched.
    X_train, _, y_train, _ = train_test_split_data(X, y)

    print("\nTraining samples:", len(X_train))
    print("Candidate features:", X_train.shape[1])

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    variants = {
        "All Features": X_train,
        "Without Financial": X_train.drop(
            columns=FINANCIAL_FEATURES
        ),
    }

    results = []

    for name, features in variants.items():
        result = evaluate_variant(
            name,
            features,
            y_train,
            cv,
        )
        results.append(result)

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 65)

    print(results_df.round(4).to_string(index=False))

    baseline = results_df.iloc[0]
    reduced = results_df.iloc[1]

    print("\nChanges after removing financial features:")

    for metric in [
        "ROC-AUC Mean",
        "Recall Mean",
        "F1 Mean",
    ]:
        difference = reduced[metric] - baseline[metric]
        print(f"{metric}: {difference:+.4f}")

    print("\nExperiment completed.")
    print("Only training data was used for cross-validation.")
    print("No model artifacts or metrics files were modified.")


if __name__ == "__main__":
    main()
