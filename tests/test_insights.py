"""Tests for the numbers shown on the dashboard."""

import pandas as pd
import pytest

from clv import insights

predictions = pd.DataFrame({
    "customer_id": ["C1", "C2", "C3"],
    "segment": ["Lapsed", "Champions", "Champions"],
    "predicted_spend": [100.0, 600.0, 300.0],
})
history = pd.DataFrame({"customer_id": ["C1", "C2", "C3"], "spend_12m": [400.0, 500.0, 300.0]})


def test_customers_are_sorted_and_show_the_change():
    table = insights.customer_table(predictions, history)

    assert list(table["customer_id"]) == ["C2", "C3", "C1"]
    assert list(table["change"]) == [100.0, 0.0, -300.0]


def test_segment_summary_adds_up():
    summary = insights.segment_summary(insights.customer_table(predictions, history))

    assert list(summary["segment"]) == ["Champions", "Lapsed"]
    assert list(summary["customers"]) == [2, 1]
    assert list(summary["per_customer"]) == [450.0, 100.0]
    assert summary["share"].sum() == pytest.approx(1)


def test_revenue_curve_starts_with_the_biggest_customer():
    curve = insights.revenue_curve(predictions["predicted_spend"])

    assert list(curve["revenue"]) == pytest.approx([0, 0.6, 0.9, 1.0])
    assert insights.top_share(predictions["predicted_spend"]) == pytest.approx(0.6)


def test_rupees_uses_indian_units():
    assert insights.rupees(89_058_587) == "₹8.91 Cr"
    assert insights.rupees(250_000) == "₹2.50 L"
    assert insights.rupees(-8684) == "-₹8,684"
