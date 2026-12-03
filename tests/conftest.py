import pytest

from src.schema import API_TO_MODEL_FIELDS


@pytest.fixture
def valid_model_customer():
    return {
        "Gender": "Female",
        "Age": 45,
        "Married": "No",
        "Number of Dependents": 0,
        "Number of Referrals": 0,
        "Offer": "None",
        "Phone Service": "Yes",
        "Multiple Lines": "No",
        "Internet Service": "Yes",
        "Internet Type": "Fiber Optic",
        "Online Security": "No",
        "Online Backup": "No",
        "Device Protection Plan": "No",
        "Premium Tech Support": "No",
        "Streaming TV": "No",
        "Streaming Movies": "No",
        "Streaming Music": "No",
        "Unlimited Data": "Yes",
        "Contract": "Month-to-Month",
        "Paperless Billing": "Yes",
        "Payment Method": "Credit Card",
        "Monthly Charge": 85.0,
    }


@pytest.fixture
def valid_api_customer(valid_model_customer):
    return {
        api_field: valid_model_customer[model_field]
        for api_field, model_field in API_TO_MODEL_FIELDS.items()
    }
