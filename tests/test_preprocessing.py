import pandas as pd
import pytest

from src.data_loader import EXPECTED_SOURCE_COLUMNS
from src.preprocessing import (
    create_binary_target,
    prepare_churn_dataset,
)
from src.schema import (
    CUSTOM_MODEL_FEATURES,
    MODEL_CATEGORICAL_OPTIONS,
    NUMERIC_FEATURES,
)


def _source_frame(customer):
    rows = []
    for index, status in enumerate(
        ["Churned", "Stayed", "Joined", "Churned"]
    ):
        row = {
            "Customer ID": f"test-{index}",
            "City": "Test City",
            "Zip Code": "00000",
            "Total Charges": 100.0,
            "Total Refunds": 0.0,
            "Total Extra Data Charges": 0.0,
            "Total Revenue": 100.0,
            "Customer Status": status,
            "Churn Category": None,
            "Churn Reason": None,
        }
        row.update(customer)
        row["Offer"] = None
        row["Age"] = 30 + index
        row["Multiple Lines"] = None
        row["Internet Type"] = None
        row["Online Security"] = None
        rows.append(row)

    return pd.DataFrame(rows, columns=EXPECTED_SOURCE_COLUMNS)


def test_target_mapping_rejects_unknown_and_missing_labels():
    with pytest.raises(ValueError, match="Unsupported Customer Status"):
        create_binary_target(
            pd.DataFrame({"Customer Status": ["Churned", "Unknown"]})
        )

    with pytest.raises(ValueError, match="missing target labels"):
        create_binary_target(
            pd.DataFrame({"Customer Status": ["Churned", None]})
        )


def test_custom_preprocessing_returns_only_verified_features(valid_model_customer):
    prepared = prepare_churn_dataset(_source_frame(valid_model_customer))

    assert tuple(prepared.columns) == (
        *CUSTOM_MODEL_FEATURES,
        "Churn",
    )
    assert prepared["Churn"].tolist() == [1, 0, 0, 1]
    assert prepared["Offer"].eq("None").all()
    assert prepared["Multiple Lines"].eq("No Phone Service").all()
    assert prepared["Internet Type"].eq("No Internet Service").all()
    assert not {
        "Customer ID",
        "Churn Category",
        "Churn Reason",
        "City",
        "Zip Code",
        "Total Revenue",
    }.intersection(prepared.columns)


def test_custom_feature_contract_rejects_missing_features():
    from src.schema import validate_custom_feature_columns

    with pytest.raises(ValueError, match="custom model schema"):
        validate_custom_feature_columns(["Age", "Contract"])


def test_numeric_and_categorical_features_partition_model_schema():
    numeric = set(NUMERIC_FEATURES)
    categorical = set(MODEL_CATEGORICAL_OPTIONS)

    assert numeric.isdisjoint(categorical)
    assert numeric | categorical == set(CUSTOM_MODEL_FEATURES)
