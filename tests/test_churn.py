"""Tests for churn features and target with a few made-up rows."""

import pandas as pd
import pytest

from clv import churn, io

from test_features import cutoff, tables


def test_features_of_one_customer():
    row = churn.churn_features(tables, cutoff).set_index("customer_id").loc["C1"]

    assert row["orders_12m"] == 2
    assert row["orders_last_90d"] == 1
    assert pd.isna(row["gap_trend"])


def test_features_do_not_see_the_future():
    past_only = dict(tables, sales=tables["sales"][tables["sales"]["date"] < cutoff])

    pd.testing.assert_frame_equal(churn.churn_features(tables, cutoff), churn.churn_features(past_only, cutoff))


def test_churn_is_1_only_without_an_order_in_the_next_6_months():
    customers = pd.Series(["C1", "C2", "C3"])

    assert list(churn.churn_target(tables["sales"], customers, cutoff)) == [0, 1, 1]


def test_training_uses_only_windows_that_have_finished():
    data = churn.training_rows(tables, pd.Timestamp("2023-09-01"))

    assert data["cutoff"].max() == pd.Timestamp("2023-03-01")


def test_training_is_refused_without_complete_data():
    with pytest.raises(ValueError):
        churn.training_rows(tables, pd.Timestamp("2025-01-01"))


def test_model_is_given_the_month():
    data = pd.DataFrame({name: [1.0, 2.0] for name in churn.FEATURES})
    data["cutoff"] = pd.to_datetime(["2023-01-01", "2023-03-01"])

    inputs = churn.model_inputs(data)

    assert inputs.filter(like="month_").sum(axis=1).tolist() == [0, 1]
    assert inputs["month_3"].tolist() == [0, 1]


def test_saved_model_gives_a_risk_between_0_and_1(tmp_path):
    data = pd.DataFrame({name: [float(i % 7 + 1) for i in range(40)] for name in churn.FEATURES})
    data["customer_id"] = [f"C{i % 10}" for i in range(40)]
    data["cutoff"] = pd.to_datetime(["2023-01-01", "2023-02-01"] * 20)
    data["churn"] = (data["orders_12m"] < 4).astype(int)

    saved = churn.train_churn(data)
    risk = churn.predict_churn(saved, data)

    assert saved["trained_until"] == pd.Timestamp("2023-02-01")
    assert churn.model_version(saved).startswith("logit-")
    assert ((risk >= 0) & (risk <= 1)).all()

    result = data[["customer_id", "cutoff"]].assign(model_version=churn.model_version(saved), churn_risk=risk)
    store = io.FileStore(tmp_path, tmp_path)
    store.save_churn(result, pd.Timestamp("2023-02-01"))
    store.save_churn(result, pd.Timestamp("2023-02-01"))

    assert len(list(tmp_path.iterdir())) == 1
