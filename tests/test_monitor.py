"""Tests for clv.monitor with made-up sales."""

import pandas as pd
import pytest

from clv import monitor

from test_features import make_row, tables

cutoff = pd.Timestamp("2023-01-01")

two_years = dict(tables, sales=pd.DataFrame([
    make_row("C1", "O1", "2021-01-01", 100.0),
    make_row("C2", "O2", "2021-06-01", 100.0),
    make_row("C1", "O3", "2022-01-01", 500.0),
    make_row("C2", "O4", "2022-06-01", 500.0),
]))

predictions = pd.DataFrame({"customer_id": ["C1", "C2", "C3"], "predicted_spend": [900.0, 500.0, 100.0]})
sales = pd.DataFrame([
    make_row("C1", "O1", "2023-02-01", 800.0),
    make_row("C2", "O2", "2023-03-01", 200.0),
    make_row("C3", "O3", "2023-12-31", 5000.0),
])


def test_bigger_spend_than_last_year_raises_a_warning():
    table = monitor.drift(two_years, cutoff)

    assert table.loc["spend_12m", "change"] == 4.0
    assert table.loc["spend_12m", "warning"]
    assert not table.loc["orders_12m", "warning"]


def test_no_drift_check_without_two_years_of_data():
    assert monitor.drift(tables, cutoff) is None


def test_monthly_drift_compares_the_same_month_of_both_years():
    sales = pd.DataFrame([
        make_row("C1", "O1", "2021-01-01", 100.0),
        make_row("C1", "O2", "2021-12-05", 1000.0),
        make_row("C2", "O3", "2021-12-20", 1000.0),
        make_row("C1", "O4", "2022-11-30", 9000.0),
        make_row("C1", "O5", "2022-12-05", 1000.0),
    ])

    table = monitor.monthly_drift(sales, cutoff)

    assert table.loc["revenue", "change"] == pytest.approx(-0.5)
    assert table.loc["orders", "warning"]


def test_three_month_check_ignores_later_sales():
    result = monitor.check_3_months(predictions, sales, cutoff)

    assert result["spearman"] == pytest.approx(1.0)
    assert result["top10_share"] == 0.8


def test_churn_check_compares_risk_with_later_orders():
    sales = pd.DataFrame({
        "customer_id": ["C1", "C3"], "row_type": ["sale", "sale"],
        "date": [pd.Timestamp("2025-02-10"), pd.Timestamp("2025-07-15")],
    })
    predictions = pd.DataFrame({"customer_id": ["C1", "C2", "C3"], "churn_risk": [0.2, 0.9, 0.6]})

    scores = monitor.check_churn(predictions, sales, pd.Timestamp("2025-01-01"))

    assert scores["customers"] == 3
    assert scores["auc"] == 1.0
    assert scores["precision_score"] == 1.0
    assert scores["recall_score"] == 1.0
    assert round(scores["actual_churn"], 2) == 0.67
    with pytest.raises(ValueError):
        monitor.check_churn(predictions, sales, pd.Timestamp("2025-02-01"))


def test_year_check_uses_all_12_months():
    result = monitor.check_year(predictions, sales, cutoff)

    assert result["total_ratio"] == pytest.approx(1500 / 6000)


def test_checks_wait_for_complete_data():
    with pytest.raises(ValueError):
        monitor.check_year(predictions, sales, pd.Timestamp("2024-01-01"))
