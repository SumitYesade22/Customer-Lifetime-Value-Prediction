"""Tests for clv.features with a few made-up rows."""

import pandas as pd
import pytest

from clv import features

cutoff = pd.Timestamp("2023-01-01")


def make_row(customer, order, date, amount, row_type="sale"):
    return {
        "row_type": row_type, "date": pd.Timestamp(date), "order_id": order, "customer_id": customer,
        "category": "Home", "quantity": 1, "mrp": 100.0, "selling_price": 100.0, "price_estimated": False,
        "net_amount": amount, "payment_method": "UPI", "coupon_code": None,
    }


tables = {
    "sales": pd.DataFrame([
        make_row("C1", "O1", "2022-10-01", 500.0),
        make_row("C1", "O2", "2022-12-01", 300.0),
        make_row("C1", "O2", "2022-12-10", -100.0, "refund"),
        make_row("C1", "O3", "2023-01-01", 700.0),
        make_row("C2", "O4", "2022-06-01", 200.0),
        make_row("C3", "O5", "2023-12-31", 900.0),
    ]),
    "customers": pd.DataFrame({
        "customer_id": ["C1", "C2", "C3"], "signup_date": pd.to_datetime(["2021-01-01"] * 3),
        "has_gst_number": False, "acquisition_channel": "Ad", "city_tier": 1,
    }),
    "calendar_events": pd.DataFrame({
        "event_type": ["store_sale"], "start_date": pd.to_datetime(["2022-10-01"]),
        "end_date": pd.to_datetime(["2022-10-02"]),
    }),
    "support_tickets": pd.DataFrame({"customer_id": ["C1"], "opened_ts": pd.to_datetime(["2023-02-01"])}),
}


def test_features_of_one_customer():
    row = features.build_features(tables, cutoff).set_index("customer_id").loc["C1"]

    assert row["orders_12m"] == 2
    assert row["spend_12m"] == 700
    assert row["days_since_last_order"] == 31
    assert row["sale_day_share"] == 0.5
    assert row["tickets_per_order"] == 0


def test_features_do_not_see_the_future():
    past_only = dict(tables, sales=tables["sales"][tables["sales"]["date"] < cutoff])

    pd.testing.assert_frame_equal(features.build_features(tables, cutoff), features.build_features(past_only, cutoff))


def test_target_is_next_12_months_and_zero_if_no_return():
    data = features.build_dataset(tables, [cutoff]).set_index("customer_id")

    assert list(data.index) == ["C1", "C2"]
    assert data["target"].to_dict() == {"C1": 700, "C2": 0}


def test_target_is_refused_when_the_year_is_not_complete():
    with pytest.raises(ValueError):
        features.build_dataset(tables, [pd.Timestamp("2024-01-01")])
