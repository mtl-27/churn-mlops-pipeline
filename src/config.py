from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RAW_DATA_FILE = RAW_DATA_DIR / "telecom_customer_churn.csv"
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "processed_churn_data.csv"
CUSTOM_PROCESSED_DATA_FILE = (
    PROCESSED_DATA_DIR / "processed_churn_data_custom.csv"
)

CUSTOM_MODEL_FILE = MODELS_DIR / "churn_model_custom.joblib"
CUSTOM_METRICS_FILE = RESULTS_DIR / "metrics_custom.csv"

TARGET_COLUMN = "Customer Status"
TARGET_BINARY_COLUMN = "Churn"

RANDOM_STATE = 42
TEST_SIZE = 0.2

ID_COLUMNS = [
    "Customer ID",
]

LEAKAGE_COLUMNS = [
    "Churn Category",
    "Churn Reason",
]

LOCATION_COLUMNS_TO_DROP = [
    "Latitude",
    "Longitude",
]

# Historical feature-ablation candidates
MODEL_FEATURES_TO_DROP = [
    "City",
    "Zip Code",
    "Total Revenue",
    "Total Charges",
    "Total Refunds",
    "Total Extra Data Charges",
    "Total Long Distance Charges",
]

# Historical feature-ablation candidates
REDUCED_MODEL_DROP_COLUMNS = [
    "City",
    "Zip Code",
    "Total Revenue",
    "Total Charges",
    "Total Refunds",
    "Total Extra Data Charges",
    "Total Long Distance Charges",
]

# Illustrative business threshold selected from training CV
DECISION_THRESHOLD = 0.30