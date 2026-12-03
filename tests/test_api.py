import pytest
from pydantic import ValidationError

import api.main as api_module
from api.main import CustomerInput
from src.schema import API_TO_MODEL_FIELDS, CUSTOM_MODEL_FEATURES


def test_customer_input_rejects_missing_required_fields():
    with pytest.raises(ValidationError) as error:
        CustomerInput.model_validate({})

    missing_fields = {
        item["loc"][-1]
        for item in error.value.errors()
    }
    assert "age" in missing_fields
    assert "contract" in missing_fields


def test_customer_input_rejects_partial_data():
    with pytest.raises(ValidationError):
        CustomerInput.model_validate(
            {"age": 45, "contract": "Month-to-Month"}
        )


def test_api_prediction_uses_exact_custom_feature_contract(
    monkeypatch,
    valid_api_customer,
):
    result = {
        "churn_probability": 0.4,
        "churn_probability_percent": 40.0,
        "prediction": 1,
        "risk_label": "High Risk",
    }
    received = {}

    def fake_predict(customer_data):
        received.update(customer_data)
        return result

    monkeypatch.setattr(api_module, "predict_churn", fake_predict)

    validated = CustomerInput.model_validate(valid_api_customer)
    response = api_module.predict(validated)

    assert response == result
    assert tuple(CustomerInput.model_fields) == tuple(API_TO_MODEL_FIELDS)
    assert tuple(API_TO_MODEL_FIELDS.values()) == CUSTOM_MODEL_FEATURES
    assert tuple(received) == CUSTOM_MODEL_FEATURES
    assert received["Offer"] == "None"


def test_customer_input_rejects_unsupported_categories(
    valid_api_customer,
):
    valid_api_customer["offer"] = "No Offer"

    with pytest.raises(ValidationError):
        CustomerInput.model_validate(valid_api_customer)


def test_customer_input_enforces_observed_numeric_bounds(
    valid_api_customer,
):
    valid_api_customer["age"] = 18

    with pytest.raises(ValidationError):
        CustomerInput.model_validate(valid_api_customer)

    valid_api_customer["age"] = 45
    valid_api_customer["monthly_charge"] = -10.0
    validated = CustomerInput.model_validate(valid_api_customer)
    assert validated.monthly_charge == -10.0


def test_customer_input_rejects_inconsistent_service_values(
    valid_api_customer,
):
    valid_api_customer["phone_service"] = "No"

    with pytest.raises(ValidationError):
        CustomerInput.model_validate(valid_api_customer)


def test_customer_input_rejects_extra_features(valid_api_customer):
    valid_api_customer["total_revenue"] = 1200.0

    with pytest.raises(ValidationError) as error:
        CustomerInput.model_validate(valid_api_customer)

    assert any(
        item["type"] == "extra_forbidden"
        and item["loc"] == ("total_revenue",)
        for item in error.value.errors()
    )


def test_health_report_uses_custom_feature_count():
    health = api_module.health_check()

    assert health["feature_count"] == len(CUSTOM_MODEL_FEATURES)
