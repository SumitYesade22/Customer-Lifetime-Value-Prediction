"""Run the whole dashboard with made-up rows instead of the database."""

from contextlib import nullcontext
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import psycopg
import streamlit as st
from streamlit.testing.v1 import AppTest

from clv import io

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")

ROWS = {
    "SELECT DISTINCT cutoff FROM predictions": {"cutoff": [date(2026, 1, 1)]},
    "SELECT customer_id, model_version": {
        "customer_id": ["C1", "C2"], "model_version": ["v1", "v1"],
        "segment": ["Champions", "Lapsed"], "predicted_spend": [900.0, 100.0],
    },
    "SELECT customer_id, spend_12m": {
        "customer_id": ["C1", "C2"], "spend_12m": [700.0, 400.0], "spend_last_90d": [200.0, 0.0],
        "orders_12m": [5, 1], "days_since_last_order": [10, 300],
    },
    "SELECT cohort": {
        "cohort": ["2025Q1", "2025Q1"], "month_number": [0, 1], "share": [1.0, 0.25],
        "cutoff": [date(2026, 1, 1), date(2026, 1, 1)],
    },
    "SELECT customer_id, churn_risk": {"customer_id": ["C1", "C2"], "churn_risk": [0.2, 0.8]},
    "SELECT current_version": {"current_version": ["v1"], "new_version": [None]},
    "SELECT * FROM model_metrics": {
        "model_version": ["v1"], "cutoff": [date(2025, 1, 1)], "months": [12],
        "spearman": [0.5], "top10_share": [0.5], "mae": [100.0], "total_ratio": [1.0],
    },
    "SELECT model_version, trained_until": {
        "model_version": ["v1"], "trained_until": [date(2024, 1, 1)], "saved_at": [datetime(2026, 1, 3)],
    },
    "SELECT * FROM churn_metrics": {
        "model_version": ["c1"], "cutoff": [date(2025, 7, 1)], "customers": [2], "auc": [0.75],
        "precision_score": [0.7], "recall_score": [0.8], "actual_churn": [0.5], "predicted_churn": [0.55],
    },
    "SELECT kind": {"kind": ["drift"], "measure": ["spend_12m"], "change": [0.3], "warning": [True]},
    "SELECT run_at": {
        "run_at": [datetime(2026, 1, 5)], "decision": ["kept"], "current_mae": [1.0], "challenger_mae": [2.0],
    },
    "SELECT started_at": {
        "started_at": [datetime(2026, 1, 3)], "cutoff": [date(2026, 1, 1)], "status": ["success"], "customers": [2],
    },
}


def fake_query(connection, query, values=None):
    for start, columns in ROWS.items():
        if query.startswith(start):
            return pd.DataFrame(columns)
    raise AssertionError(f"unexpected query: {query}")


def test_dashboard_shows_predictions_and_warnings(monkeypatch):
    monkeypatch.setattr(io, "connect", lambda autocommit=False: nullcontext())
    monkeypatch.setattr(io, "load_query", fake_query)

    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert app.metric[0].value == "2"
    assert app.metric[1].value == "₹1,000"
    assert "changed more than 20%" in app.warning[0].value

    app.text_input[0].input("nobody").run()

    assert not app.exception
    assert app.info[0].value == "No customer matches these filters."


def test_upload_needs_the_right_password(monkeypatch):
    monkeypatch.setattr(io, "connect", lambda autocommit=False: nullcontext())
    monkeypatch.setattr(io, "load_query", fake_query)
    monkeypatch.setattr(io, "secret", lambda name: "correct")

    app = AppTest.from_file(APP, default_timeout=60).run()
    password = next(box for box in app.text_input if box.label == "Password")
    password.input("wrong").run()

    assert app.error[0].value == "Wrong password."
    assert "Add to database" not in [button.label for button in app.button]

    next(box for box in app.text_input if box.label == "Password").input("correct").run()

    assert not app.error
    assert "Add to database" in [button.label for button in app.button]


def test_dashboard_shows_retention(monkeypatch):
    monkeypatch.setattr(io, "connect", lambda autocommit=False: nullcontext())
    monkeypatch.setattr(io, "load_query", fake_query)

    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert [metric.value for metric in app.metric if metric.label == "Bought 1 month later"] == ["25%"]


def test_model_health_shows_both_models(monkeypatch):
    monkeypatch.setattr(io, "connect", lambda autocommit=False: nullcontext())
    monkeypatch.setattr(io, "load_query", fake_query)
    st.cache_data.clear()

    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert [metric.value for metric in app.metric if metric.label == "Recall"] == ["80%"]
    assert any("Learned from data up to 31 Dec 2024" in caption.value for caption in app.caption)
    assert any("Learned from data up to 30 Jun 2024" in caption.value for caption in app.caption)


def test_retention_tab_has_no_month_picker(monkeypatch):
    monkeypatch.setattr(io, "connect", lambda autocommit=False: nullcontext())
    monkeypatch.setattr(io, "load_query", fake_query)
    st.cache_data.clear()

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert [box.label for box in app.sidebar.selectbox] == ["Prediction month"]

    app.session_state["tab"] = "Retention"
    app.run()

    assert not app.exception
    assert not app.sidebar.selectbox
    assert not any("Expected spend" in caption.value for caption in app.caption)


def test_dashboard_still_works_without_the_retention_table(monkeypatch):
    def query_without_retention(connection, query, values=None):
        if query.startswith("SELECT cohort"):
            raise psycopg.errors.UndefinedTable("no retention table")
        return fake_query(connection, query, values)

    monkeypatch.setattr(io, "connect", lambda autocommit=False: nullcontext())
    monkeypatch.setattr(io, "load_query", query_without_retention)
    st.cache_data.clear()

    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert any("No retention numbers" in info.value for info in app.info)


def test_dashboard_shows_customers_at_risk(monkeypatch):
    monkeypatch.setattr(io, "connect", lambda autocommit=False: nullcontext())
    monkeypatch.setattr(io, "load_query", fake_query)

    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert [metric.value for metric in app.metric if metric.label == "Customers at risk"] == ["1"]


def test_dashboard_still_works_without_the_churn_table(monkeypatch):
    def query_without_churn(connection, query, values=None):
        if query.startswith("SELECT customer_id, churn_risk"):
            raise psycopg.errors.UndefinedTable("no churn table")
        return fake_query(connection, query, values)

    monkeypatch.setattr(io, "connect", lambda autocommit=False: nullcontext())
    monkeypatch.setattr(io, "load_query", query_without_churn)
    st.cache_data.clear()

    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert any("No churn risk" in info.value for info in app.info)
