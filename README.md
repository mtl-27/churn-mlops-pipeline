# Telecom Churn Prediction Pipeline

An end-to-end machine-learning project that validates telecom customer data, trains a churn classifier, evaluates it on a held-out split, and serves predictions through FastAPI or Streamlit.

## Project overview

The project uses the Maven Analytics [Telecom Customer Churn dataset](https://mavenanalytics.io/data-playground). It classifies the churn status recorded in the dataset; it does not forecast churn over a defined future time horizon.

The source dataset contains 7,043 customer records. It is not included in this repository. For training, place the downloaded CSV at `data/raw/telecom_customer_churn.csv`. Local raw and processed datasets are excluded from Git and Docker build contexts.

## Problem statement

Customer churn is a classification problem: given a customer's available demographic, service, contract, and billing attributes, estimate whether the dataset records them as churned. The project provides a reproducible preprocessing and training workflow, evaluation metrics, and two local prediction interfaces.

## Technologies

- Python 3.12
- pandas and NumPy for tabular data
- scikit-learn for preprocessing, splitting, Gradient Boosting, and evaluation
- FastAPI, Pydantic, and Uvicorn for the HTTP API
- Streamlit for the interactive form
- joblib for model artifact persistence
- pytest and GitHub Actions for automated tests
- Docker for local API containerization

## Architecture

```mermaid
flowchart LR
    CSV["Local telecom CSV"] --> LOAD["Normalize and validate headers"]
    LOAD --> TARGET["Validate status and map target"]
    TARGET --> FEATURES["Select 22 verified features"]
    FEATURES --> SPLIT["Stratified 80/20 split"]
    SPLIT --> PIPE["Train-only imputation, scaling, encoding"]
    PIPE --> MODEL["GradientBoostingClassifier"]
    MODEL --> ARTIFACT["models/churn_model_custom.joblib"]
    MODEL --> METRICS["results/metrics_custom.csv"]
    ARTIFACT --> PRED["Shared prediction and validation"]
    PRED --> API["FastAPI"]
    PRED --> UI["Streamlit"]
```

FastAPI and Streamlit use the same custom model artifact and prediction function. Streamlit invokes the Python prediction function directly; it does not make HTTP requests to FastAPI. The project has no database or cloud deployment.

## Dataset and preprocessing

The loader normalizes underscore-separated headers, explicitly maps `Cust_ID` to `Customer ID`, and removes the dataset's unnamed column at source position 8 without interpreting it as a feature. It rejects duplicate, missing, or unexpected columns. Missing target labels and unsupported target values are rejected.

The target mapping is:

| `Customer_Status` | `Churn` |
|---|---:|
| `Churned` | 1 |
| `Stayed` | 0 |
| `Joined` | 0 |

The model uses these 22 features:

```text
Gender, Age, Married, Number of Dependents, Number of Referrals,
Offer, Phone Service, Multiple Lines, Internet Service, Internet Type,
Online Security, Online Backup, Device Protection Plan,
Premium Tech Support, Streaming TV, Streaming Movies, Streaming Music,
Unlimited Data, Contract, Paperless Billing, Payment Method,
Monthly Charge
```

Customer identifiers, status/target fields, churn reason/category, geographic fields, financial totals, and the unnamed column are excluded. The code applies domain-specific fills for missing service/offer values. Remaining numeric features use median imputation and scaling; categorical features use most-frequent imputation and one-hot encoding with unknown categories ignored. These transformations are fitted inside the model pipeline using training data only.

## Model training and evaluation

The canonical training command is `main.py`. It uses a stratified 80/20 train/test split with `random_state=42` and a `GradientBoostingClassifier` configured with 200 estimators, learning rate 0.05, maximum depth 3, and random state 42.

The saved held-out evaluation in `results/metrics_custom.csv` is:

| Metric | Score |
|---|---:|
| Accuracy | 0.8332 |
| Precision | 0.6958 |
| Recall | 0.6604 |
| F1-score | 0.6776 |
| ROC-AUC | 0.9019 |

These are results from a stratified random holdout, not a time-separated or external evaluation. Evaluation uses the estimator's default 0.50 classification threshold; inference currently uses a 0.30 decision threshold. The threshold and probability calibration have not been independently validated for production use.

## Installation

Use Python 3.12, matching the CI workflow. From the repository root on Windows:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For training, download the dataset from the source above and save it as `data/raw/telecom_customer_churn.csv`. The dataset is intentionally not bundled.

## Run the project

### Train and evaluate

```cmd
.venv\Scripts\python.exe main.py
```

This writes the custom model to `models/churn_model_custom.joblib`, metrics to `results/metrics_custom.csv`, and processed data to `data/processed/processed_churn_data_custom.csv`. Training replaces these custom outputs. The saved model artifact is required by both prediction interfaces; include the trusted artifact in a repository release or train the model before starting an interface.

### FastAPI

```cmd
.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

- API root: `http://127.0.0.1:8000/`
- Health: `http://127.0.0.1:8000/health`
- Interactive API documentation: `http://127.0.0.1:8000/docs`
- Prediction: `POST http://127.0.0.1:8000/predict`

The request uses exactly 22 snake_case fields corresponding to the model feature list. The endpoint validates required fields, categories, numeric bounds, and service combinations. Example request:

```json
{
  "gender": "Female",
  "age": 40,
  "married": "Yes",
  "number_of_dependents": 0,
  "number_of_referrals": 2,
  "offer": "None",
  "phone_service": "Yes",
  "multiple_lines": "No",
  "internet_service": "Yes",
  "internet_type": "Fiber Optic",
  "online_security": "No",
  "online_backup": "No",
  "device_protection_plan": "No",
  "premium_tech_support": "No",
  "streaming_tv": "No",
  "streaming_movies": "No",
  "streaming_music": "No",
  "unlimited_data": "Yes",
  "contract": "Month-to-Month",
  "paperless_billing": "Yes",
  "payment_method": "Bank Withdrawal",
  "monthly_charge": 70.0
}
```

The response contains the predicted class, churn probability, percentage, and risk label. The API does not provide authentication or authorization and is intended for local demonstration.

### Streamlit

Run in a separate terminal:

```cmd
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

The interface displays metrics from `results/metrics_custom.csv`, indicates whether the model artifact is available, validates the customer form, and shows the prediction and probability.

### Docker

Build and run the local API container after ensuring `models/churn_model_custom.joblib` exists:

```cmd
docker build -t telecom-churn .
docker run --rm -p 8000:8000 telecom-churn
```

The API is then available at `http://127.0.0.1:8000/`. This documents local container use only; no cloud deployment is claimed.

## Tests

Run the complete test suite:

```cmd
.venv\Scripts\python.exe -m pytest -q
```

Tests cover CSV header normalization, target validation, the feature contract, preprocessing, API input validation, prediction, Streamlit behavior, and threshold reporting. GitHub Actions runs tests on Python 3.12.

## Limitations and future improvements

- The target represents recorded dataset status, not future churn within a defined period.
- Evaluation uses a random holdout from one dataset; temporal, external, and prospective validation are not included.
- The inference threshold is not calibrated or selected through a documented business-cost analysis.
- The API has no authentication, rate limiting, or persistent prediction logging.
- There is no database, monitoring service, or cloud deployment.
- The training dataset is not included; users must obtain it from the dataset source.

Possible future work includes temporal validation, threshold selection based on business costs, probability calibration, drift monitoring, and security controls before any public deployment.

## Attribution and license

The dataset source is credited above. The dataset itself is not redistributed here; review the source's terms before using or redistributing it. No repository license file is currently present, so this repository does not declare an open-source license.

## Project structure

```text
.
├── .github/workflows/ci.yml
├── .dockerignore
├── .gitignore
├── api/main.py
├── app/streamlit_app.py
├── data/                         # Local input and generated data; ignored
├── models/churn_model_custom.joblib
├── results/metrics_custom.csv
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── schema.py
│   ├── threshold_report.py
│   ├── train.py
│   └── utils.py
├── tests/
├── check_financial_features.py   # Experimental; requires unavailable fields
├── check_geography_cv.py         # Experimental; requires unavailable fields
├── check_threshold_cv.py         # Threshold-analysis experiment
├── main.py                       # Canonical training entry point
├── train_reduced_model.py        # Alternate training entry point
├── Dockerfile
├── README.md
└── requirements.txt
```
