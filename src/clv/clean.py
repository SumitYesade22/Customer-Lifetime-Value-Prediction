"""Clean the raw tables and join them into one sales table.

Same rules as notebooks 02 and 03, where the reason for each rule is explained.
Nothing here reads or writes files.
"""

import pandas as pd

EXPECTED_COLUMNS = {
    "customers": ["customer_id", "signup_date", "birth_year", "gender", "city", "acquisition_channel"],
    "orders": ["order_id", "customer_id", "order_ts", "payment_method", "coupon_discount", "order_status"],
    "order_items": ["order_id", "product_id", "quantity", "mrp", "selling_price"],
    "returns": ["order_id", "product_id", "return_ts", "quantity", "refund_amount"],
}

CITY_NAMES = {
    "Bombay": "Mumbai", "New Delhi": "Delhi", "Bangalore": "Bengaluru", "Hydrabad": "Hyderabad",
    "Madras": "Chennai", "Poona": "Pune", "Calcutta": "Kolkata", "Ahemdabad": "Ahmedabad",
    "Cochin": "Kochi", "Kovai": "Coimbatore", "Baroda": "Vadodara", "Nasik": "Nashik",
    "Trichur": "Thrissur", "Hubli": "Hubballi",
}
VALID_CITIES = {
    "Ahmedabad", "Bengaluru", "Chennai", "Coimbatore", "Delhi", "Gaya", "Hubballi", "Hyderabad", "Indore",
    "Jaipur", "Kochi", "Kolkata", "Kota", "Lucknow", "Mumbai", "Nagpur", "Nashik", "Patna", "Pune",
    "Thrissur", "Vadodara",
}
PAYMENT_NAMES = {
    "upi": "UPI", "COD": "Cash on Delivery", "credit card": "Credit Card",
    "DebitCard": "Debit Card", "NetBanking": "Net Banking",
}

SALES_COLUMNS = [
    "row_type", "date", "order_id", "order_date", "customer_id", "product_id", "category", "sub_category", "brand",
    "quantity", "mrp", "selling_price", "price_estimated", "gross_amount", "coupon_share", "net_amount",
    "sales_channel", "payment_method", "coupon_code", "reason",
]


def check(passed, message):
    """Stop the run when something is wrong with the data."""
    if not passed:
        raise ValueError(message)


def check_values(column, allowed):
    unknown = set(column.dropna()) - allowed
    check(not unknown, f"new values in {column.name}: {unknown}")


def check_columns(raw):
    for name, columns in EXPECTED_COLUMNS.items():
        missing = set(columns) - set(raw[name].columns)
        check(not missing, f"{name} is missing columns: {missing}")


def clean_customers(customers):
    customers = customers.drop_duplicates().copy()

    customers["gender"] = customers["gender"].replace({"F": "Female", "M": "Male", "other": "Other"}).fillna("Unknown")
    customers["city"] = customers["city"].str.strip().str.title().replace(CITY_NAMES)
    customers["acquisition_channel"] = customers["acquisition_channel"].fillna("Unknown")
    customers["signup_date"] = pd.to_datetime(customers["signup_date"])

    age = customers["signup_date"].dt.year - customers["birth_year"]
    customers.loc[(customers["birth_year"] < 1930) | (age < 14), "birth_year"] = None

    check_values(customers["city"], VALID_CITIES)
    check_values(customers["gender"], {"Female", "Male", "Other", "Unknown"})
    for column in ["marketing_opt_in", "has_gst_number"]:
        check_values(customers[column], {"Y", "N"})
        customers[column] = customers[column].map({"Y": True, "N": False})

    return customers


def clean_products(products):
    products = products.copy()
    products["launch_date"] = pd.to_datetime(products["launch_date"])
    return products


def clean_orders(orders, tickets):
    orders = orders[~orders["order_id"].str.startswith("TEST")].copy()

    slash = orders["order_ts"].str.contains("/")
    orders.loc[~slash, "order_date"] = pd.to_datetime(orders.loc[~slash, "order_ts"], format="%Y-%m-%d %H:%M:%S")
    orders.loc[slash, "order_date"] = pd.to_datetime(orders.loc[slash, "order_ts"], format="%d/%m/%Y %H:%M")
    orders = orders.drop(columns="order_ts")

    orders["payment_method"] = orders["payment_method"].replace(PAYMENT_NAMES)
    check_values(orders["payment_method"], {"UPI", "Cash on Delivery", "Credit Card", "Debit Card", "Net Banking"})
    check_values(orders["order_status"], {"Delivered", "Cancelled", "Refused at Door"})
    check_values(orders["sales_channel"], {"App", "Website"})

    id_from_ticket = orders["order_id"].map(tickets.set_index("order_id")["customer_id"])
    orders["customer_id"] = orders["customer_id"].fillna(id_from_ticket)
    check(orders["customer_id"].isna().mean() < 0.10, "too many orders without customer_id")

    return orders


def clean_items(items, orders, returns, products):
    """orders must already be cleaned. returns can be raw or cleaned."""
    items = items[~items["order_id"].str.startswith("TEST")].drop_duplicates().copy()

    price = items["selling_price"].astype(str).str.replace("Rs. ", "", regex=False)
    items["selling_price"] = price.str.replace(",", "", regex=False).astype(float)

    too_high = items["selling_price"] > items["mrp"]
    items.loc[too_high, "selling_price"] = items.loc[too_high, "selling_price"] / 100

    items = fill_zero_prices(items, orders, returns)

    launch_price = items["product_id"].map(products.set_index("product_id")["launch_mrp"])
    items["selling_price"] = items["selling_price"].fillna(launch_price)

    items = estimate_from_past_months(items, orders, returns)
    items = remove_coupon_effect(items, orders, returns)

    above = items["selling_price"] > items["mrp"]
    items.loc[above, "selling_price"] = items.loc[above, "mrp"]

    return items


def price_from_refunds(items, returns):
    """Refund amount per unit, lined up with the rows of items."""
    paid = returns.set_index(["order_id", "product_id"])
    paid = paid["refund_amount"] / paid["quantity"]
    keys = pd.MultiIndex.from_frame(items[["order_id", "product_id"]])
    return pd.Series(paid.reindex(keys).to_numpy(), index=items.index)


def fill_zero_prices(items, orders, returns):
    """A price of 0 means it was not saved. Use the refund, else MRP x usual ratio."""
    is_zero = items["selling_price"] == 0
    normal = items[(items["selling_price"] > 0) & items["mrp"].notna()]
    ratio = (normal["selling_price"] / normal["mrp"]).mean()

    guess = price_from_refunds(items, returns).fillna(items["mrp"] * ratio)

    items["price_estimated"] = is_zero
    items.loc[is_zero, "selling_price"] = guess[is_zero].round(0)
    return items


def estimate_from_past_months(items, orders, returns):
    """Redo the MRP estimates using only the ratio of earlier months."""
    month = items["order_id"].map(orders.set_index("order_id")["order_date"]).dt.to_period("M")
    real = ~items["price_estimated"] & items["mrp"].notna()
    monthly = (items.loc[real, "selling_price"] / items.loc[real, "mrp"]).groupby(month[real]).agg(["sum", "count"])

    past = monthly.cumsum().shift(1)
    past_ratio = (past["sum"] / past["count"]).fillna(monthly["sum"] / monthly["count"])

    redo = items["price_estimated"] & price_from_refunds(items, returns).isna() & items["mrp"].notna()
    items.loc[redo, "selling_price"] = (items.loc[redo, "mrp"] * month[redo].map(past_ratio)).round(0)
    return items


def remove_coupon_effect(items, orders, returns):
    """A refund is the amount after the coupon, so work back to the price before it.

    refund = returned_qty x price x (1 - coupon / order_total), and order_total
    contains the price too, so it is a quadratic equation in price.
    """
    order_total = (items["selling_price"] * items["quantity"]).groupby(items["order_id"]).sum()
    fix = items.loc[items["price_estimated"], ["order_id", "product_id", "quantity", "selling_price"]]
    fix = fix.merge(
        returns[["order_id", "product_id", "quantity", "refund_amount"]],
        on=["order_id", "product_id"], suffixes=("", "_ret"),
    ).merge(orders[["order_id", "coupon_discount"]], on="order_id")
    fix = fix[fix["coupon_discount"] > 0]
    if fix.empty:
        return items

    other = fix["order_id"].map(order_total) - fix["selling_price"] * fix["quantity"]
    a = fix["quantity_ret"] * fix["quantity"]
    b = fix["quantity_ret"] * (other - fix["coupon_discount"]) - fix["refund_amount"] * fix["quantity"]
    c = -fix["refund_amount"] * other
    new_price = ((-b + (b**2 - 4 * a * c) ** 0.5) / (2 * a)).round(0)
    new_price.index = pd.MultiIndex.from_frame(fix[["order_id", "product_id"]])

    keys = pd.MultiIndex.from_frame(items[["order_id", "product_id"]])
    corrected = pd.Series(new_price.reindex(keys).to_numpy(), index=items.index)
    items["selling_price"] = corrected.fillna(items["selling_price"])
    return items


def clean_returns(returns, orders):
    returns = returns.copy()
    returns["return_date"] = pd.to_datetime(returns["return_ts"], format="%Y-%m-%d %H:%M:%S")

    order_date = returns["order_id"].map(orders.set_index("order_id")["order_date"])
    early = returns["return_date"] < order_date
    returns.loc[early, "return_date"] = returns.loc[early, "return_date"] + pd.DateOffset(years=1)

    returns["reason"] = returns["reason"].fillna("Unknown")
    return returns.drop(columns="return_ts")


def clean_tickets(tickets):
    tickets = tickets.copy()
    tickets["opened_ts"] = pd.to_datetime(tickets["opened_ts"])
    return tickets


def clean_events(events):
    events = events.copy()
    for column in ["start_date", "end_date", "announced_date"]:
        events[column] = pd.to_datetime(events[column])
    return events


def clean_all(raw):
    """Take a dict of raw tables and return a dict of cleaned tables."""
    check_columns(raw)

    customers = clean_customers(raw["customers"])
    orders = clean_orders(raw["orders"], raw["support_tickets"])
    items = clean_items(raw["order_items"], orders, raw["returns"], raw["products"])

    check(customers["customer_id"].is_unique, "repeated customer_id")
    check(orders["order_id"].is_unique, "repeated order_id")
    check(not items.duplicated(["order_id", "product_id"]).any(), "repeated order line")
    check(orders["customer_id"].dropna().isin(customers["customer_id"]).all(), "order from unknown customer")
    check(items["order_id"].isin(orders["order_id"]).all(), "item without an order")
    check((items["selling_price"] > 0).all(), "price missing or not above 0")

    return {
        "customers": customers,
        "products": clean_products(raw["products"]),
        "orders": orders,
        "order_items": items,
        "returns": clean_returns(raw["returns"], orders),
        "support_tickets": clean_tickets(raw["support_tickets"]),
        "calendar_events": clean_events(raw["calendar_events"]),
    }


def build_sales(tables):
    """One row per item sold or refunded, with net revenue. Takes cleaned tables."""
    orders, items = tables["orders"], tables["order_items"]
    products, returns = tables["products"], tables["returns"]
    product_columns = ["product_id", "category", "sub_category", "brand"]

    delivered = orders[orders["order_status"] == "Delivered"]
    order_columns = ["order_id", "customer_id", "order_date", "sales_channel", "payment_method", "coupon_code"]

    sales = items.merge(delivered[order_columns + ["coupon_discount"]], on="order_id", how="inner", validate="many_to_one")
    sales = sales.merge(products[product_columns], on="product_id", how="left", validate="many_to_one")

    sales["gross_amount"] = sales["selling_price"] * sales["quantity"]
    order_total = sales.groupby("order_id")["gross_amount"].transform("sum")
    sales["coupon_share"] = sales["coupon_discount"] * sales["gross_amount"] / order_total
    sales["net_amount"] = sales["gross_amount"] - sales["coupon_share"]
    sales["date"] = sales["order_date"]
    sales["row_type"] = "sale"

    refunds = returns.merge(delivered[order_columns], on="order_id", how="left", validate="many_to_one")
    refunds = refunds.merge(products[product_columns], on="product_id", how="left", validate="many_to_one")
    refunds["date"] = refunds["return_date"]
    refunds["row_type"] = "refund"
    refunds["quantity"] = -refunds["quantity"]
    refunds["gross_amount"] = 0.0
    refunds["coupon_share"] = 0.0
    refunds["net_amount"] = -refunds["refund_amount"]

    final = pd.concat([sales.reindex(columns=SALES_COLUMNS), refunds.reindex(columns=SALES_COLUMNS)], ignore_index=True)
    final["price_estimated"] = final["price_estimated"].astype("boolean").fillna(False).astype(bool)
    final[["category", "sub_category", "brand"]] = final[["category", "sub_category", "brand"]].fillna("Unknown")

    delivered_items = items[items["order_id"].isin(delivered["order_id"])]
    expected = (
        (delivered_items["selling_price"] * delivered_items["quantity"]).sum()
        - delivered["coupon_discount"].sum()
        - returns["refund_amount"].sum()
    )
    check(abs(final["net_amount"].sum() - expected) < 1, "sales total does not match the source tables")
    check(final[["date", "order_id", "net_amount"]].notna().all().all(), "missing date, order or amount")
    check((final["date"] >= final["order_date"]).all(), "refund dated before its order")

    return final.sort_values(["date", "order_id"]).reset_index(drop=True)
