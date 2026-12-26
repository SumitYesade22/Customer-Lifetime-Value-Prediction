"""Tests for clv.evaluate with numbers that can be checked by hand."""

import pandas as pd
from pytest import approx

from clv import evaluate

actual = [0, 100, 200, 300, 400, 500, 600, 700, 800, 1400]


def test_perfect_prediction():
    result = evaluate.score(actual, actual)

    assert result == approx({"spearman": 1.0, "top10_share": 0.28, "MAE": 0.0, "total_ratio": 1.0})


def test_right_order_but_double_amount():
    result = evaluate.score(actual, [value * 2 for value in actual])

    assert result["spearman"] == approx(1.0)
    assert result["MAE"] == 500
    assert result["total_ratio"] == 2.0


def test_model_is_compared_with_last_year_spend():
    data = pd.DataFrame({"spend_12m": [-50, 100], "target": [50, 200], "segment": ["A", "B"]})

    table = evaluate.compare(data, [50, 200])
    groups = evaluate.compare_by(data, [50, 200], "segment")

    assert table.loc["baseline", "MAE"] == 75
    assert table.loc["model", "MAE"] == 0
    assert groups.loc[("B", "baseline"), "MAE"] == 100
