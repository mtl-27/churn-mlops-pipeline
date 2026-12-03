
import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict, model_validator


# --------------------------------------------------
# Project Path
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_churn
from src.schema import (
    API_TO_MODEL_FIELDS,
    Contract,
    Gender,
    InternetServiceOption,
    InternetType,
    MultipleLines,
    NUMERIC_FEATURE_BOUNDS,
    Offer,
    PaymentMethod,
    YesNo,
    validate_customer_features,
)


# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "A FastAPI service for predicting telecom "
        "customer churn risk using a dataset-compatible "
        "22-feature model."
    ),
    version="2.0.0",
)


# --------------------------------------------------
# Customer Input Schema - 22 Required Features
# --------------------------------------------------

class CustomerInput(BaseModel):

    # Reject unknown or extra input fields
    model_config = ConfigDict(extra="forbid")

    # Demographic features
    gender: Gender
    age: int = Field(
        ...,
        ge=NUMERIC_FEATURE_BOUNDS["Age"][0],
        le=NUMERIC_FEATURE_BOUNDS["Age"][1],
    )
    married: YesNo
    number_of_dependents: int = Field(
        ...,
        ge=NUMERIC_FEATURE_BOUNDS["Number of Dependents"][0],
        le=NUMERIC_FEATURE_BOUNDS["Number of Dependents"][1],
    )

    # Customer relationship features
    number_of_referrals: int = Field(
        ...,
        ge=NUMERIC_FEATURE_BOUNDS["Number of Referrals"][0],
        le=NUMERIC_FEATURE_BOUNDS["Number of Referrals"][1],
    )
    offer: Offer

    # Phone services
    phone_service: YesNo
    multiple_lines: MultipleLines

    # Internet services
    internet_service: YesNo
    internet_type: InternetType

    # Additional services
    online_security: InternetServiceOption
    online_backup: InternetServiceOption
    device_protection_plan: InternetServiceOption
    premium_tech_support: InternetServiceOption

    # Streaming services
    streaming_tv: InternetServiceOption
    streaming_movies: InternetServiceOption
    streaming_music: InternetServiceOption
    unlimited_data: InternetServiceOption

    # Contract and billing
    contract: Contract
    paperless_billing: YesNo
    payment_method: PaymentMethod
    monthly_charge: float = Field(
        ...,
        ge=NUMERIC_FEATURE_BOUNDS["Monthly Charge"][0],
        le=NUMERIC_FEATURE_BOUNDS["Monthly Charge"][1],
    )

    @model_validator(mode="after")
    def validate_custom_feature_combinations(self):
        api_values = self.model_dump(mode="json")
        model_values = {
            model_field: api_values[api_field]
            for api_field, model_field in API_TO_MODEL_FIELDS.items()
        }
        validate_customer_features(model_values)
        return self


# --------------------------------------------------
# Convert API Input to Model Input
# --------------------------------------------------

def convert_api_input_to_model_input(
    customer: CustomerInput,
) -> dict[str, object]:
    """
    Convert API field names to the canonical dataset
    column names expected by the custom model.
    """
    api_values = customer.model_dump(mode="json")
    return {
        model_field: api_values[api_field]
        for api_field, model_field in API_TO_MODEL_FIELDS.items()
    }


# --------------------------------------------------
# Root Endpoint
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Customer Churn Prediction API is running.",
        "docs": "/docs",
    }


# --------------------------------------------------
# Health Check Endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "Gradient Boosting custom churn model",
        "feature_count": len(API_TO_MODEL_FIELDS),
    }


# --------------------------------------------------
# Prediction Endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(customer: CustomerInput):
    """
    Validate customer input, convert field names,
    and return churn prediction results.
    """

    customer_data = convert_api_input_to_model_input(
        customer
    )

    prediction_result = predict_churn(customer_data)

    return prediction_result
