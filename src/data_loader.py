import csv
from pathlib import Path
import re

import pandas as pd

from src.config import RAW_DATA_FILE

EXPECTED_SOURCE_COLUMNS = (
    "Customer ID",
    "Gender",
    "Age",
    "Married",
    "Number of Dependents",
    "City",
    "Zip Code",
    "Number of Referrals",
    "Offer",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Internet Type",
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
    "Unlimited Data",
    "Contract",
    "Paperless Billing",
    "Payment Method",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Extra Data Charges",
    "Total Revenue",
    "Customer Status",
    "Churn Category",
    "Churn Reason",
)


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize source headers and discard its one unnamed column."""
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate CSV columns: {duplicates}")

    unnamed_indices = [
        index
        for index, column in enumerate(df.columns)
        if not str(column).strip()
        or re.fullmatch(r"Unnamed:\s*\d+", str(column).strip())
    ]
    if unnamed_indices and unnamed_indices != [8]:
        raise ValueError(
            "Unexpected unnamed CSV column(s) at positions "
            f"{unnamed_indices}; only the dataset's unnamed column "
            "at position 8 is supported."
        )

    if unnamed_indices:
        df = df.iloc[
            :, [index for index in range(len(df.columns)) if index != 8]
        ].copy()
    else:
        df = df.copy()

    normalized_columns = []
    for column in df.columns:
        source_name = str(column).strip().lstrip("\ufeff")
        if source_name == "Cust_ID":
            normalized_columns.append("Customer ID")
        else:
            normalized_columns.append(
                " ".join(source_name.replace("_", " ").split())
            )

    if len(set(normalized_columns)) != len(normalized_columns):
        duplicates = sorted({
            name for name in normalized_columns
            if normalized_columns.count(name) > 1
        })
        raise ValueError(
            f"Column normalization produced duplicate names: {duplicates}"
        )

    df.columns = normalized_columns
    return df


def validate_source_columns(df: pd.DataFrame) -> None:
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate CSV columns: {duplicates}")

    expected = set(EXPECTED_SOURCE_COLUMNS)
    actual = set(df.columns)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)

    if missing or unexpected:
        raise ValueError(
            "CSV columns do not match the verified dataset schema. "
            f"Missing: {missing}; unexpected: {unexpected}."
        )


def load_csv_file(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    encodings_to_try = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]

    last_error = None

    for encoding in encodings_to_try:
        try:
            with file_path.open(
                "r",
                newline="",
                encoding=encoding,
            ) as source_file:
                raw_header = next(csv.reader(source_file), None)

            if raw_header is None:
                raise ValueError(f"CSV file has no header: {file_path}")

            normalize_column_names(pd.DataFrame(columns=raw_header))
            df = pd.read_csv(file_path, encoding=encoding)
            df = normalize_column_names(df)
            validate_source_columns(df)
            return df
        except UnicodeDecodeError as error:
            last_error = error

    if last_error is None:
        raise ValueError(f"Could not read CSV file: {file_path}")

    raise UnicodeDecodeError(
        last_error.encoding,
        last_error.object,
        last_error.start,
        last_error.end,
        f"Could not read {file_path} with tried encodings: {encodings_to_try}",
    )


def load_raw_data() -> pd.DataFrame:
    return load_csv_file(RAW_DATA_FILE)