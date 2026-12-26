"""Tests for clv.clean with a few made-up rows."""

import pandas as pd
import pytest

from clv import clean


def make_orders(dates, status="Delivered", coupon=0.0):
    return pd.DataFrame({
        "order_id": [f"O{i}" for i in range(len(dates))],
        "customer_id": "C1",
        "order_ts": dates,
        "payment_method": "upi",
        "coupon_code": None,
        "coupon_discount": coupon,
        "order_status": status,
        "sales_channel": "App",
    })


no_tickets = pd.DataFrame({"order_id": [], "customer_id": []})


def test_both_date_formats_are_read_correctly():
    orders = clean.clean_orders(make_orders(["2021-02-03 10:00:00", "04/02/2021 11:00"]), no_tickets)

    assert list(orders["order_date"].dt.strftime("%d %b")) == ["03 Feb", "04 Feb"]


def test_unknown_value_stops_the_run():
    with pytest.raises(ValueError):
        clean.check_values(pd.Series(["Mumbai", "Blr"], name="city"), clean.VALID_CITIES)


def test_zero_price_with_coupon_comes_back_from_the_refund():
    orders = clean.clean_orders(make_orders(["2021-02-03 10:00:00"], coupon=100.0), no_tickets)
    items = pd.DataFrame({"order_id": ["O0"], "product_id": ["P1"], "quantity": [1], "mrp": [600.0], "selling_price": [0.0]})
    returns = pd.DataFrame({"order_id": ["O0"], "product_id": ["P1"], "quantity": [1], "refund_amount": [400.0]})
    items.loc[1] = ["O0", "P2", 0, 100.0, 100.0]
    products = pd.DataFrame({"product_id": ["P1", "P2"], "launch_mrp": [600.0, 100.0]})

    cleaned = clean.clean_items(items, orders, returns, products)

    assert cleaned.loc[0, "selling_price"] == 500


def test_sales_shares_the_coupon_and_keeps_refunds_separate():
    orders = clean.clean_orders(make_orders(["2021-02-03 10:00:00"], coupon=100.0), no_tickets)
    cancelled = clean.clean_orders(make_orders(["2021-02-04 10:00:00"], status="Cancelled"), no_tickets)
    cancelled["order_id"] = "O9"
    items = pd.DataFrame({
        "order_id": ["O0", "O0", "O9"], "product_id": ["P1", "P2", "P1"], "quantity": [1, 1, 1],
        "mrp": [300.0, 100.0, 300.0], "selling_price": [300.0, 100.0, 300.0], "price_estimated": False,
    })
    returns = pd.DataFrame({
        "order_id": ["O0"], "product_id": ["P2"], "return_date": [pd.Timestamp("2021-03-01")],
        "quantity": [1], "refund_amount": [75.0], "reason": ["Damaged"],
    })
    products = pd.DataFrame({"product_id": ["P1"], "category": "Home", "sub_category": "Decor", "brand": "A"})

    sales = clean.build_sales({"orders": pd.concat([orders, cancelled]), "order_items": items,
                               "products": products, "returns": returns})

    assert list(sales["net_amount"]) == [225, 75, -75]
    assert list(sales["row_type"]) == ["sale", "sale", "refund"]
    assert list(sales["category"]) == ["Home", "Unknown", "Unknown"]
