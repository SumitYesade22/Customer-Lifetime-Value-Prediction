"""Tests for adding uploaded files, with a few made-up rows."""

from io import StringIO

import pandas as pd
import pytest

from clv import io, upload

FILES = {
    "customers": "customer_id,signup_date,birth_year,gender,city,acquisition_channel,marketing_opt_in,has_gst_number\n"
                 "C1,2021-01-01,1990,F,Mumbai,Referral,Y,N\n",
    "products": "product_id,category,sub_category,brand,launch_mrp,launch_date\nP1,Home,Decor,A,100,2020-12-01\n",
    "orders": "order_id,customer_id,order_ts,sales_channel,payment_method,coupon_code,coupon_discount,order_status\n"
              "O1,C1,2025-12-01 10:00:00,App,UPI,,0,Delivered\n",
    "order_items": "order_id,product_id,quantity,mrp,selling_price\nO1,P1,1,100,90\n",
    "returns": "return_id,order_id,product_id,return_ts,quantity,refund_amount,reason\n"
               "R1,O1,P1,2025-12-05 10:00:00,1,90,Damaged\n",
    "support_tickets": "ticket_id,order_id,customer_id,opened_ts\nT1,O1,C1,2025-12-02 10:00:00\n",
    "calendar_events": "event_name,start_date,end_date,announced_date,region\nSale,2025-01-01,2025-01-02,,All India\n",
}
today = pd.Timestamp("2026-02-01")

new_order = (
    "order_id,customer_id,order_ts,sales_channel,payment_method,coupon_code,coupon_discount,order_status\n"
    "O2,C1,2026-01-10 10:00:00,App,UPI,,0,Delivered\n"
)
new_item = "order_id,product_id,quantity,mrp,selling_price\nO2,P1,2,100,80\n"


def existing():
    return {name: pd.read_csv(StringIO(text)) for name, text in FILES.items()}


def uploaded(**files):
    return upload.read_files([(f"{name}.csv", StringIO(text)) for name, text in files.items()])


def test_file_names_decide_the_table():
    assert upload.table_name("orders_2026_01.csv") == "orders"
    assert upload.table_name("Order_Items.csv") == "order_items"
    with pytest.raises(ValueError):
        upload.table_name("sales.csv")


def test_only_new_rows_are_kept():
    files = uploaded(orders=new_order + "O1,C1,2025-12-01 10:00:00,App,UPI,,0,Delivered\n", order_items=new_item)

    fresh = upload.find_new_rows(existing(), files, today)

    assert list(fresh["orders"]["order_id"]) == ["O2"]
    assert len(fresh["order_items"]) == 1


def test_the_same_file_again_adds_nothing():
    fresh = upload.find_new_rows(existing(), uploaded(orders=FILES["orders"]), today)

    assert fresh["orders"].empty


@pytest.mark.parametrize("files, message", [
    ({"order_items": new_item}, "item without an order"),
    ({"orders": "order_id,customer_id\nO2,C1\n"}, "columns must be"),
    ({"orders": new_order.replace("UPI", "Barter"), "order_items": new_item}, "new values"),
    ({"orders": new_order, "order_items": new_item.replace(",2,", ",-2,")}, "above 0"),
    ({"orders": new_order, "order_items": new_item.replace("P1", "P9")}, "unknown products"),
    ({"orders": new_order.replace("2026-01-10", "2027-01-10"), "order_items": new_item}, "future"),
])
def test_a_bad_file_is_refused(files, message):
    with pytest.raises(ValueError, match=message):
        upload.find_new_rows(existing(), uploaded(**files), today)


def test_text_is_kept_as_written():
    table = io.read_text_csv(StringIO("birth_year,coupon_discount\n1990,0\n,5\n"))

    assert io.to_csv_text(table) == "1990,0\n,5\n"
