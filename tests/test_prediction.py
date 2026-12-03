import numpy as np
import pytest

import src.predict as predict_module
from src.schema import CUSTOM_MODEL_FEATURES


def test_predict_churn_output_and_feature_order(
    monkeypatch,
    valid_model_customer,
):
    class FakeModel:
        def predict_proba(self, frame):
            assert tuple(frame.columns) == CUSTOM_MODEL_FEATURES
            return np.array([[0.6, 0.4]])

    monkeypatch.setattr(
        predict_module,
        "load_custom_model",
        lambda: FakeModel(),
    )

    result = predict_module.predict_churn(valid_model_customer)

    assert result == {
        "churn_probability": 0.4,
        "churn_probability_percent": 40.0,
        "prediction": 1,
        "risk_label": "High Risk",
    }


def test_predict_rejects_incomplete_or_extra_features(
    monkeypatch,
    valid_model_customer,
):
    monkeypatch.setattr(
        predict_module,
        "load_custom_model",
        lambda: pytest.fail("Model should not be loaded for invalid input"),
    )

    incomplete = valid_model_customer.copy()
    incomplete.pop("Monthly Charge")
    with pytest.raises(ValueError, match="do not match"):
        predict_module.predict_churn(incomplete)

    extra = valid_model_customer | {"Customer ID": "test-id"}
    with pytest.raises(ValueError, match="do not match"):
        predict_module.predict_churn(extra)


def test_predict_rejects_unsupported_category(
    monkeypatch,
    valid_model_customer,
):
    monkeypatch.setattr(
        predict_module,
        "load_custom_model",
        lambda: pytest.fail("Model should not be loaded for invalid input"),
    )
    valid_model_customer["Offer"] = "No Offer"

    with pytest.raises(ValueError, match="Unsupported value for Offer"):
        predict_module.predict_churn(valid_model_customer)


def test_predict_rejects_inconsistent_service_values(
    monkeypatch,
    valid_model_customer,
):
    monkeypatch.setattr(
        predict_module,
        "load_custom_model",
        lambda: pytest.fail("Model should not be loaded for invalid input"),
    )
    valid_model_customer["Internet Service"] = "No"

    with pytest.raises(ValueError, match="must use 'No Internet Service'"):
        predict_module.predict_churn(valid_model_customer)


def test_predict_accepts_source_monthly_charge_minimum(
    monkeypatch,
    valid_model_customer,
):
    class FakeModel:
        def predict_proba(self, frame):
            assert frame.loc[0, "Monthly Charge"] == -10.0
            return np.array([[0.7, 0.3]])

    monkeypatch.setattr(
        predict_module,
        "load_custom_model",
        lambda: FakeModel(),
    )
    valid_model_customer["Monthly Charge"] = -10.0

    result = predict_module.predict_churn(valid_model_customer)

    assert result["churn_probability"] == 0.3
