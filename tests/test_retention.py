"""Tests for cohort retention with a few made-up orders."""

import pandas as pd

from clv import retention

customers = pd.DataFrame({
    "customer_id": ["A", "B", "C", "OLD"],
    "signup_date": pd.to_datetime(["2021-01-01", "2021-01-01", "2021-02-01", "2019-06-01"]),
})

sales = pd.DataFrame(
    [
        ("A", "2021-01-10", "sale"),
        ("A", "2021-02-10", "sale"),
        ("B", "2021-01-15", "sale"),
        ("B", "2021-03-15", "sale"),
        ("C", "2021-02-20", "sale"),
        ("C", "2021-03-20", "refund"),
        ("OLD", "2021-01-05", "sale"),
    ],
    columns=["customer_id", "date", "row_type"],
).astype({"date": "datetime64[ns]"})


def table_at(cutoff, rows=sales):
    return retention.retention_table(rows, customers, pd.Timestamp(cutoff))


def test_share_of_the_cohort_by_month():
    table = table_at("2021-06-01")

    assert list(table["cohort"].unique()) == ["2021Q1"]
    assert list(table["month_number"]) == [0, 1, 2]
    assert list(table["customers"]) == [3, 1, 1]
    assert list(table["share"].round(2)) == [1.0, 0.33, 0.33]


def test_customers_from_before_the_data_start_are_left_out():
    assert set(table_at("2021-06-01")["cohort_size"]) == {3}


def test_orders_from_the_cutoff_onwards_change_nothing():
    later = pd.DataFrame({"customer_id": ["C"], "date": pd.to_datetime(["2021-06-01"]), "row_type": ["sale"]})

    pd.testing.assert_frame_equal(table_at("2021-06-01", pd.concat([sales, later])), table_at("2021-06-01"))


def test_months_not_yet_seen_by_the_whole_cohort_have_no_row():
    assert list(table_at("2021-05-01")["month_number"]) == [0, 1]


def test_no_more_than_twelve_months():
    assert table_at("2024-01-01")["month_number"].max() == retention.MONTHS
