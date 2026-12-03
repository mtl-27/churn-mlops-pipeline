import pandas as pd
import pytest

from src.data_loader import (
    EXPECTED_SOURCE_COLUMNS,
    normalize_column_names,
    validate_source_columns,
)


def _raw_headers_with_unnamed_column():
    headers = [
        "Cust_ID" if column == "Customer ID"
        else column.replace(" ", "_")
        for column in EXPECTED_SOURCE_COLUMNS
    ]
    headers[17] = "Streaming_TV"
    headers[18] = "Streaming_Movies"
    headers[19] = "Streaming Music"
    headers.insert(8, "Unnamed: 8")
    return headers


def test_normalizes_source_headers_and_excludes_unnamed_column():
    raw_headers = _raw_headers_with_unnamed_column()
    frame = pd.DataFrame(
        [[f"value-{index}" for index in range(len(raw_headers))]],
        columns=raw_headers,
    )

    normalized = normalize_column_names(frame)

    assert tuple(normalized.columns) == EXPECTED_SOURCE_COLUMNS
    assert "Customer ID" in normalized.columns
    assert "Unnamed: 8" not in normalized.columns
    validate_source_columns(normalized)


def test_rejects_unexpected_unnamed_column_position():
    frame = pd.DataFrame(
        [["value", "value"]],
        columns=["Unnamed: 2", "Gender"],
    )

    with pytest.raises(ValueError, match="Unexpected unnamed"):
        normalize_column_names(frame)


def test_rejects_missing_and_unexpected_source_columns():
    frame = pd.DataFrame(columns=["Gender", "Unexpected"])

    with pytest.raises(ValueError, match="Missing:.*unexpected"):
        validate_source_columns(frame)


def test_rejects_duplicates_created_by_customer_id_alias():
    frame = pd.DataFrame(
        [["first", "second"]],
        columns=["Cust_ID", "Customer ID"],
    )

    with pytest.raises(ValueError, match="duplicate names"):
        normalize_column_names(frame)


def test_csv_loader_rejects_duplicate_raw_headers(tmp_path):
    from src.data_loader import load_csv_file

    headers = _raw_headers_with_unnamed_column()
    headers[2] = headers[1]
    csv_path = tmp_path / "duplicate_headers.csv"
    csv_path.write_text(",".join(headers), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate CSV columns"):
        load_csv_file(csv_path)
