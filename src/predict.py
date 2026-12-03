
import pandas as pd

from src.config import DECISION_THRESHOLD
from src.schema import validate_customer_features
from src.train import load_custom_model


def predict_churn(customer_data: dict[str, object]) -> dict:
    """
    Predict customer churn using the trained model
    and the configured business decision threshold.
    """

    ordered_customer_data = validate_customer_features(customer_data)
    model = load_custom_model()

    input_df = pd.DataFrame([ordered_customer_data])

    # Predict probability of churn (class 1)
    churn_probability = float(
        model.predict_proba(input_df)[0, 1]
    )

    # Apply configurable decision threshold
    prediction = int(
        churn_probability >= DECISION_THRESHOLD
    )

    # Assign risk label
    risk_label = (
        "High Risk"
        if prediction == 1
        else "Low Risk"
    )

    # Return prediction results
    return {
        "churn_probability": churn_probability,
        "churn_probability_percent": round(
            churn_probability * 100, 2
        ),
        "prediction": prediction,
        "risk_label": risk_label,
    }
