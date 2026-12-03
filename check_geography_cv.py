
"""Geography and financial feature ablation using training CV."""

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

GEOGRAPHY_FEATURES = [
    "City",
    "Zip Code",
]


def prepare_ablation_data():
    """Prepare data without prematurely dropping ablation features."""

    raw_df = load_raw_data()

    df = create_binary_target(raw_df)
    df = clean_missing_values(df)

    # Remove identifiers and potentially leaking columns.
    # Preserve candidate geography and financial features.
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

    required_features = (
        GEOGRAPHY_FEATURES + FINANCIAL_FEATURES
    )

    missing_features = [
        col for col in required_features
        if col not in X.columns
    ]

    if missing_features:
        raise NotImplementedError(
            "This geography/financial ablation is unsupported for the "
            "downloaded dataset because required columns are unavailable: "
            f"{missing_features}. The experiment methodology was not "
            "changed to substitute other fields."
        )

    # ZIP codes represent categories, not numeric magnitudes.
    X = X.copy()
    X["Zip Code"] = (
        X["Zip Code"]
        .astype("string")
        .fillna("Unknown")
        .astype(object)
    )

    return X, y


def evaluate_variant(name, features, y_train, cv):
    """Run CV with a fresh preprocessing and modeling pipeline."""

    print(f"\nEvaluating: {name}")
    print(f"Number of features: {features.shape[1]}")

    pipeline = build_model_pipeline(features)

    scores = cross_validate(
        estimator=pipeline,
        X=features,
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
        "Features": features.shape[1],
        "ROC-AUC Mean": scores["test_roc_auc"].mean(),
        "ROC-AUC Std": scores["test_roc_auc"].std(),
        "Recall Mean": scores["test_recall"].mean(),
        "F1 Mean": scores["test_f1"].mean(),
    }


def main():
    print("=" * 65)
    print("Churn Feature Ablation - Training Cross-Validation")
    print("=" * 65)

    X, y = prepare_ablation_data()

    # Held-out test data is never used in feature selection.
    X_train, _, y_train, _ = train_test_split_data(X, y)

    print("\nTraining samples:", len(X_train))
    print("Original candidate features:", X_train.shape[1])

    variants = {
        "All Features": X_train,

        "Without Geography": X_train.drop(
            columns=GEOGRAPHY_FEATURES
        ),

        "Without Financial": X_train.drop(
            columns=FINANCIAL_FEATURES
        ),

        "Without Both": X_train.drop(
            columns=GEOGRAPHY_FEATURES + FINANCIAL_FEATURES
        ),
    }

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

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

    print("\n" + "=" * 65)
    print("CHANGES COMPARED WITH ALL FEATURES")
    print("=" * 65)

    for _, row in results_df.iloc[1:].iterrows():
        print(f"\n{row['Model']}:")

        for metric in [
            "ROC-AUC Mean",
            "Recall Mean",
            "F1 Mean",
        ]:
            difference = row[metric] - baseline[metric]
            print(f"{metric}: {difference:+.4f}")

    print("\nExperiment completed.")
    print("Only training data was used for feature comparison.")
    print("No model artifacts or metrics files were modified.")


if __name__ == "__main__":
    main()
