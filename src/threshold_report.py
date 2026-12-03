
"""Evaluate the saved custom churn model at fixed thresholds."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import RESULTS_DIR
from src.data_loader import load_raw_data
from src.preprocessing import (
    prepare_churn_dataset,
    split_features_target,
    train_test_split_data,
)
from src.train import load_custom_model


def main():
    raw_df = load_raw_data()
    processed_df = prepare_churn_dataset(raw_df)
    X, y = split_features_target(processed_df)

    _, X_test, _, y_test = train_test_split_data(X, y)

    model = load_custom_model()
    probabilities = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, probabilities)
    ap = average_precision_score(y_test, probabilities)

    rows = []

    for threshold in (0.50, 0.30):
        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        rows.append({
            "threshold": threshold,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "roc_auc": roc_auc,
            "average_precision": ap,
        })

    report = pd.DataFrame(rows)

    output = RESULTS_DIR / "threshold_comparison_custom.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output, index=False)

    print(report.round(4).to_string(index=False))
    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()
