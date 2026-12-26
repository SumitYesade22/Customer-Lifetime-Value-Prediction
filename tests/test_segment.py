"""Tests for clv.segment with four clearly different kinds of customer."""

import pandas as pd

from clv import segment


def make_customers(days, orders, spend):
    return pd.DataFrame({
        "days_since_last_order": [days, days + 2, days + 4],
        "orders_12m": [orders, orders, orders],
        "spend_12m": [spend, spend * 1.05, spend * 1.1],
    })


train = pd.concat([
    make_customers(10, 30, 80000),
    make_customers(40, 8, 15000),
    make_customers(30, 1, 800),
    make_customers(300, 1, 800),
], ignore_index=True)


def test_each_kind_of_customer_gets_its_own_name():
    model = segment.fit_segments(train)

    names = segment.assign_segments(model, train)

    assert list(names) == ["Champions"] * 3 + ["Regulars"] * 3 + ["New or occasional"] * 3 + ["Lapsed"] * 3


def test_assigning_new_customers_does_not_change_the_model():
    model = segment.fit_segments(train)
    mean_before = model["scaler"].mean_.copy()

    names = segment.assign_segments(model, make_customers(12, 28, 90000))

    assert list(names) == ["Champions"] * 3
    assert (model["scaler"].mean_ == mean_before).all()


def test_refunded_spend_counts_as_100():
    prepared = segment.prepare_rfm(make_customers(10, 1, -500))

    assert prepared["spend_12m"].nunique() == 1
