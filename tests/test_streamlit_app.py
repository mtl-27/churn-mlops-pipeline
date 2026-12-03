import pandas as pd
import pytest

from app.streamlit_app import load_custom_metrics


def test_load_custom_metrics_reads_all_custom_metrics(tmp_path):
    metrics_path = tmp_path / "metrics_custom.csv"
    expected = {
        "accuracy": 0.81,
        "precision": 0.72,
        "recall": 0.63,
        "f1": 0.67,
        "roc_auc": 0.90,
    }
    pd.DataFrame([expected]).to_csv(metrics_path, index=False)

    assert load_custom_metrics(metrics_path) == expected


def test_load_custom_metrics_returns_none_when_file_is_missing(tmp_path):
    assert load_custom_metrics(tmp_path / "missing_metrics.csv") is None


def test_load_custom_metrics_rejects_missing_metric_columns(tmp_path):
    metrics_path = tmp_path / "metrics_custom.csv"
    pd.DataFrame([{"accuracy": 0.81}]).to_csv(metrics_path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_custom_metrics(metrics_path)
