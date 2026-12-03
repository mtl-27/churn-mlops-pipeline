
import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from pydantic import ValidationError


# --------------------------------------------------
# Project imports
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.main import (
    CustomerInput,
    convert_api_input_to_model_input,
)
from src.config import (
    CUSTOM_METRICS_FILE,
    CUSTOM_MODEL_FILE,
    DECISION_THRESHOLD,
)
from src.predict import predict_churn
from src.schema import (
    API_CATEGORY_OPTIONS,
    CUSTOM_MODEL_FEATURES,
    NUMERIC_FEATURE_BOUNDS,
)

MODEL_METRIC_LABELS = (
    ("Accuracy", "accuracy"),
    ("Precision", "precision"),
    ("Recall", "recall"),
    ("F1-score", "f1"),
    ("ROC-AUC", "roc_auc"),
)


def load_custom_metrics(
    metrics_path: Path = CUSTOM_METRICS_FILE,
) -> dict[str, float] | None:
    """Load and validate metrics for the custom model, if present."""
    if not metrics_path.exists():
        return None

    metrics_df = pd.read_csv(metrics_path)
    if metrics_df.empty:
        raise ValueError("Custom metrics file contains no metric rows.")

    required_columns = [column for _, column in MODEL_METRIC_LABELS]
    missing_columns = sorted(set(required_columns) - set(metrics_df.columns))
    if missing_columns:
        raise ValueError(
            "Custom metrics file is missing required columns: "
            f"{missing_columns}."
        )

    metrics = {}
    for column in required_columns:
        try:
            value = float(metrics_df.iloc[0][column])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Custom metric {column!r} is not numeric."
            ) from error
        if not math.isfinite(value):
            raise ValueError(
                f"Custom metric {column!r} must be finite."
            )
        metrics[column] = value

    return metrics


# --------------------------------------------------
# Streamlit configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Churn MLOps Prediction App",
    page_icon="📊",
    layout="wide",
)


# --------------------------------------------------
# Customer input form
# --------------------------------------------------

def build_customer_input():
    """Collect the 22 required custom model inputs."""

    st.subheader("Customer Information")

    st.info(
        "The form contains example values. "
        "Review and replace them with actual customer "
        "information before requesting a prediction."
    )

    with st.form("churn_prediction_form"):

        left, right = st.columns(2, gap="medium")

        # LEFT COLUMN
        with left:

            st.subheader("Customer Profile")

            gender = st.selectbox(
                "Gender",
                API_CATEGORY_OPTIONS["gender"],
            )

            age = st.slider(
                "Age",
                min_value=NUMERIC_FEATURE_BOUNDS["Age"][0],
                max_value=NUMERIC_FEATURE_BOUNDS["Age"][1],
                value=45,
            )

            married = st.selectbox(
                "Married",
                API_CATEGORY_OPTIONS["married"],
            )

            number_of_dependents = st.number_input(
                "Number of Dependents",
                min_value=NUMERIC_FEATURE_BOUNDS[
                    "Number of Dependents"
                ][0],
                max_value=NUMERIC_FEATURE_BOUNDS[
                    "Number of Dependents"
                ][1],
                value=0,
                step=1,
            )

            number_of_referrals = st.number_input(
                "Number of Referrals",
                min_value=NUMERIC_FEATURE_BOUNDS[
                    "Number of Referrals"
                ][0],
                max_value=NUMERIC_FEATURE_BOUNDS[
                    "Number of Referrals"
                ][1],
                value=0,
                step=1,
            )

            offer = st.selectbox(
                "Offer",
                API_CATEGORY_OPTIONS["offer"],
            )

            st.subheader("Phone Services")

            phone_service = st.selectbox(
                "Phone Service",
                API_CATEGORY_OPTIONS["phone_service"],
                index=1,
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                API_CATEGORY_OPTIONS["multiple_lines"],
            )

            st.subheader("Billing and Contract")

            contract = st.selectbox(
                "Contract",
                API_CATEGORY_OPTIONS["contract"],
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                API_CATEGORY_OPTIONS["paperless_billing"],
            )

            payment_method = st.selectbox(
                "Payment Method",
                API_CATEGORY_OPTIONS["payment_method"],
            )

        # RIGHT COLUMN
        with right:

            st.subheader("Internet Services")

            internet_service = st.selectbox(
                "Internet Service",
                API_CATEGORY_OPTIONS["internet_service"],
                index=1,
            )

            internet_type = st.selectbox(
                "Internet Type",
                API_CATEGORY_OPTIONS["internet_type"],
            )

            service_options = API_CATEGORY_OPTIONS["online_security"]

            online_security = st.selectbox(
                "Online Security",
                service_options,
            )

            online_backup = st.selectbox(
                "Online Backup",
                service_options,
            )

            device_protection_plan = st.selectbox(
                "Device Protection Plan",
                service_options,
            )

            premium_tech_support = st.selectbox(
                "Premium Tech Support",
                service_options,
            )

            st.subheader("Streaming Services")

            streaming_tv = st.selectbox(
                "Streaming TV",
                service_options,
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                service_options,
            )

            streaming_music = st.selectbox(
                "Streaming Music",
                service_options,
            )

            unlimited_data = st.selectbox(
                "Unlimited Data",
                service_options,
            )

            st.subheader("Monthly Charges")

            monthly_charge = st.number_input(
                "Monthly Charge",
                min_value=NUMERIC_FEATURE_BOUNDS[
                    "Monthly Charge"
                ][0],
                max_value=NUMERIC_FEATURE_BOUNDS[
                    "Monthly Charge"
                ][1],
                value=85.0,
                step=1.0,
                format="%.2f",
            )

        submitted = st.form_submit_button(
            "Predict Churn Risk",
            type="primary",
        )

    # Match the 22 required API fields
    customer_data = {
        "gender": gender,
        "age": age,
        "married": married,
        "number_of_dependents": number_of_dependents,
        "number_of_referrals": number_of_referrals,
        "offer": offer,
        "phone_service": phone_service,
        "multiple_lines": multiple_lines,
        "internet_service": internet_service,
        "internet_type": internet_type,
        "online_security": online_security,
        "online_backup": online_backup,
        "device_protection_plan":
            device_protection_plan,
        "premium_tech_support":
            premium_tech_support,
        "streaming_tv": streaming_tv,
        "streaming_movies": streaming_movies,
        "streaming_music": streaming_music,
        "unlimited_data": unlimited_data,
        "contract": contract,
        "paperless_billing": paperless_billing,
        "payment_method": payment_method,
        "monthly_charge": monthly_charge,
    }

    return submitted, customer_data


# --------------------------------------------------
# Prediction result display
# --------------------------------------------------

def show_risk_result(result: dict) -> None:
    """Display prediction results and risk classification."""

    st.divider()
    st.subheader("Prediction Result")

    churn_probability = float(
        result["churn_probability"]
    )

    # Display percentage with % symbol
    st.metric(
        "Estimated Churn Probability",
        f"{float(result['churn_probability_percent']):.2f}%",
    )

    # Display threshold-based classification
    if result["prediction"] == 1:
        st.warning(
            "The model predicts that this customer "
            "belongs to the churn class."
        )
    else:
        st.success(
            "The model predicts that this customer "
            "belongs to the non-churn class."
        )

    # Probability progress bar
    st.progress(
        min(1.0, max(0.0, churn_probability))
    )

    # Show actual configured threshold
    st.caption(
        f"Risk classification uses the configured "
        f"{DECISION_THRESHOLD:.0%} decision threshold. "
        "The estimated probability has not yet been "
        "independently calibrated."
    )

    st.subheader("Raw Prediction Output")
    st.json(result)


# --------------------------------------------------
# Main application
# --------------------------------------------------

def main() -> None:

    st.title("Customer Churn Prediction")

    st.write(
        "An interactive application for estimating "
        "telecom customer churn risk using a trained "
        "Gradient Boosting model."
    )

    st.divider()

    # Model summary
    st.subheader("Model Summary")

    model_col, features_col, artifact_col = st.columns(3)

    model_col.metric(
        "Model",
        "Gradient Boosting",
    )

    features_col.metric(
        "Input Features",
        str(len(CUSTOM_MODEL_FEATURES)),
    )

    artifact_col.metric(
        "Model Artifact",
        "Available" if CUSTOM_MODEL_FILE.exists() else "Missing",
    )

    with st.expander("View the 22 custom model input features"):
        st.write(", ".join(CUSTOM_MODEL_FEATURES))

    try:
        custom_metrics = load_custom_metrics()
    except (ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not load custom evaluation metrics: {error}")
    else:
        if custom_metrics is None:
            st.info(
                "Custom evaluation metrics are unavailable because "
                f"{CUSTOM_METRICS_FILE.name} was not found."
            )
        else:
            metric_columns = st.columns(len(MODEL_METRIC_LABELS))
            for column, (label, metric_key) in zip(
                metric_columns,
                MODEL_METRIC_LABELS,
            ):
                column.metric(
                    label,
                    f"{custom_metrics[metric_key]:.4f}",
                )

    st.divider()

    # Customer form
    submitted, customer_data = build_customer_input()

    if not submitted:
        return

    try:
        # Validate using the FastAPI/Pydantic schema
        validated_input = CustomerInput.model_validate(
            customer_data
        )

        # Convert API fields into model feature names
        model_input = convert_api_input_to_model_input(
            validated_input
        )

        if tuple(model_input) != CUSTOM_MODEL_FEATURES:
            raise ValueError(
                "Customer input does not match the custom "
                "model feature contract."
            )

        # Run model inference
        result = predict_churn(model_input)

        # Display prediction
        show_risk_result(result)

    except ValidationError as exc:
        st.error(
            f"Invalid customer information: {exc}"
        )

    except FileNotFoundError:
        st.error(
            "The trained model artifact could not be found. "
            "Check src/config.py."
        )

    except Exception as exc:
        st.error(
            f"Prediction failed: {exc}"
        )


if __name__ == "__main__":
    main()
