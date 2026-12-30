"""Tests for the monthly run with made-up sales."""

import pandas as pd
import pytest

import monthly_run
from clv import io, segment, train

from test_features import tables

cutoff = pd.Timestamp("2023-01-01")

past = pd.DataFrame({
    "orders_12m": [30, 8, 1, 1],
    "days_since_last_order": [10, 40, 30, 300],
    "spend_12m": [80000.0, 15000.0, 800.0, 700.0],
    "target": [70000.0, 12000.0, 500.0, 0.0],
})
model = train.train_model(past, ["orders_12m", "spend_12m"])
segment_model = segment.fit_segments(past)


def test_cutoff_is_the_first_day_after_the_last_complete_month():
    def cutoff_for(last_date):
        return monthly_run.latest_cutoff(pd.DataFrame({"date": [pd.Timestamp(last_date)]}))

    assert cutoff_for("2025-12-31 23:55") == pd.Timestamp("2026-01-01")
    assert cutoff_for("2026-08-15") == pd.Timestamp("2026-08-01")


def test_one_prediction_for_each_recent_customer():
    data, result = monthly_run.predict_month(tables, cutoff, model, segment_model)

    assert list(data["customer_id"]) == list(result["customer_id"])
    assert result["model_version"].nunique() == 1
    assert list(result["customer_id"]) == ["C1", "C2"]
    assert result["segment"].notna().all()
    assert (result["predicted_spend"] >= 0).all()


def test_running_a_month_again_makes_no_duplicates(tmp_path):
    data, result = monthly_run.predict_month(tables, cutoff, model, segment_model)
    store = io.FileStore(tmp_path, tmp_path)

    store.save_month(data, result, cutoff)
    store.save_month(data, result, cutoff)

    assert len(list(tmp_path.iterdir())) == 1
    assert len(store.load_predictions(cutoff)) == 2
    assert store.load_predictions(pd.Timestamp("2022-01-01")) is None


def test_month_without_complete_data_is_refused():
    with pytest.raises(ValueError):
        monthly_run.predict_month(tables, pd.Timestamp("2030-01-01"), model, segment_model)


def test_a_failed_run_is_logged():
    log = []

    class BrokenStore:
        def load_raw_tables(self):
            raise ValueError("new values in city")

        def log_run(self, cutoff, status, customers=None, message=None):
            log.append((status, message))

    with pytest.raises(ValueError):
        monthly_run.run(BrokenStore(), model, segment_model)

    assert log == [("failed", "new values in city")]


def test_churn_risk_for_each_recent_customer(monkeypatch):
    monkeypatch.setattr(monthly_run.churn, "model_version", lambda saved: "v1")
    monkeypatch.setattr(monthly_run.churn, "predict_churn", lambda saved, data: [0.5] * len(data))

    result = monthly_run.predict_churn_month(tables, cutoff, object())

    assert list(result.columns) == ["customer_id", "cutoff", "model_version", "churn_risk"]
    assert list(result["customer_id"]) == ["C1", "C2"]


def test_run_goes_on_without_a_churn_model():
    class EmptyStore:
        def load_model(self, name):
            raise ValueError(f"no model named {name}")

    assert monthly_run.load_churn_model(EmptyStore()) is None
