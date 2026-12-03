
"""Unit tests for the churn threshold comparison report."""

import numpy as np
import pandas as pd
import pytest

from src import threshold_report


@pytest.fixture
def generated_report(tmp_path, monkeypatch):
    X = pd.DataFrame({"feature": [0, 1, 2, 3]})
    y = pd.Series([0, 1, 1, 0])

    probabilities = np.array([0.20, 0.40, 0.90, 0.35])

    class FakeModel:
        def predict_proba(self, data):
            assert len(data) == 4
            return np.column_stack(
                [1 - probabilities, probabilities]
            )

    monkeypatch.setattr(
        threshold_report, "load_raw_data", lambda: X
    )
    monkeypatch.setattr(
        threshold_report,
        "prepare_churn_dataset",
        lambda data: data,
    )
    monkeypatch.setattr(
        threshold_report,
        "split_features_target",
        lambda data: (X, y),
    )
    monkeypatch.setattr(
        threshold_report,
        "train_test_split_data",
        lambda features, target: (None, X, None, y),
    )
    monkeypatch.setattr(
        threshold_report, "load_custom_model", lambda: FakeModel()
    )
    monkeypatch.setattr(
        threshold_report, "RESULTS_DIR", tmp_path
    )

    old_metrics = tmp_path / "metrics.csv"
    old_metrics.write_text(
        "original metrics", encoding="utf-8"
    )

    threshold_report.main()

    return tmp_path


def test_threshold_confusion_matrices(generated_report):
    path = (
        generated_report
        / "threshold_comparison_custom.csv"
    )
    results = pd.read_csv(path)

    assert results["threshold"].tolist() == [0.5, 0.3]

    standard = results.iloc[0]
    operational = results.iloc[1]

    assert (
        standard["tn"],
        standard["fp"],
        standard["fn"],
        standard["tp"],
    ) == (2, 0, 1, 1)

    assert (
        operational["tn"],
        operational["fp"],
        operational["fn"],
        operational["tp"],
    ) == (1, 1, 0, 2)

    assert standard["roc_auc"] == pytest.approx(1.0)
    assert operational["roc_auc"] == pytest.approx(1.0)
    assert standard["average_precision"] == pytest.approx(1.0)


def test_existing_metrics_are_preserved(generated_report):
    old_metrics = generated_report / "metrics.csv"

    assert old_metrics.read_text(
        encoding="utf-8"
    ) == "original metrics"
