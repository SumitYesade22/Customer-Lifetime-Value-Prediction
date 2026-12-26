"""Features and target, one row per customer per cutoff date.

Features use only the 12 months before the cutoff.
The target is the net spend in the 12 months from the cutoff.
"""

import pandas as pd

YEAR = pd.DateOffset(years=1)

TRAIN_CUTOFFS = pd.to_datetime(["2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01", "2023-01-01"])
VALIDATION_CUTOFF = pd.Timestamp("2024-01-01")
TEST_CUTOFF = pd.Timestamp("2025-01-01")


def past_rows(table, date_column, cutoff):
    """Rows from the 12 months before the cutoff."""
    return table[(table[date_column] >= cutoff - YEAR) & (table[date_column] < cutoff)]


def main_features(sales, customers, cutoff):
    past = past_rows(sales, "date", cutoff)
    sold = past[past["row_type"] == "sale"]
    last_90 = past[past["date"] >= cutoff - pd.Timedelta(days=90)]
    g = sold.groupby("customer_id")

    df = pd.DataFrame({
        "orders_12m": g["order_id"].nunique(),
        "active_months": sold["date"].dt.month.groupby(sold["customer_id"]).nunique(),
        "avg_order_value": g["net_amount"].sum() / g["order_id"].nunique(),
        "days_since_last_order": (cutoff - g["date"].max()).dt.days,
        "categories_bought": g["category"].nunique(),
    })
    df["spend_12m"] = past.groupby("customer_id")["net_amount"].sum()
    df["spend_last_90d"] = last_90.groupby("customer_id")["net_amount"].sum()
    df["spend_last_90d"] = df["spend_last_90d"].fillna(0)

    df["has_gst_number"] = customers.set_index("customer_id")["has_gst_number"].astype(int)
    return df


def extra_features(sales, customers, events, tickets, cutoff):
    past = past_rows(sales, "date", cutoff)
    sold = past[past["row_type"] == "sale"].copy()
    refunds = past[past["row_type"] == "refund"]
    past_tickets = past_rows(tickets, "opened_ts", cutoff)

    sold["discount"] = ((1 - sold["selling_price"] / sold["mrp"]) * 100).where(~sold["price_estimated"])

    sale_events = events[(events["event_type"] == "store_sale") & (events["start_date"] < cutoff)]
    sale_days = [day for s in sale_events.itertuples() for day in pd.date_range(s.start_date, s.end_date)]

    orders = sold.groupby("order_id").agg(customer_id=("customer_id", "first"), date=("date", "first"),
                                          payment=("payment_method", "first"), coupon=("coupon_code", "first"))
    orders["on_sale_day"] = orders["date"].dt.normalize().isin(sale_days)
    orders["used_coupon"] = orders["coupon"].notna()
    orders["returned"] = orders.index.isin(refunds["order_id"])
    g = orders.groupby("customer_id")
    n = g.size()

    df = pd.DataFrame(index=n.index)

    days_since_last = (cutoff - g["date"].max()).dt.days
    avg_gap = (g["date"].max() - g["date"].min()).dt.days / (n - 1).where(n > 1)
    df["late_ratio"] = days_since_last / avg_gap.clip(lower=1)

    last_90 = past[past["date"] >= cutoff - pd.Timedelta(days=90)].groupby("customer_id")["net_amount"].sum()
    before_90 = past[(past["date"] >= cutoff - pd.Timedelta(days=180)) & (past["date"] < cutoff - pd.Timedelta(days=90))]
    before_90 = before_90.groupby("customer_id")["net_amount"].sum()
    df["spend_change_90d"] = last_90.reindex(df.index).fillna(0) - before_90.reindex(df.index).fillna(0)

    df["avg_discount"] = sold.groupby("customer_id")["discount"].mean()
    df["coupon_share"] = g["used_coupon"].mean()
    df["sale_day_share"] = g["on_sale_day"].mean()

    df["return_rate"] = g["returned"].mean()
    df["tickets_per_order"] = past_tickets.groupby("customer_id").size().reindex(df.index).fillna(0) / n
    df["avg_units_per_order"] = sold.groupby("customer_id")["quantity"].sum() / n

    category_spend = sold.groupby(["customer_id", "category"])["net_amount"].sum()
    df["favourite_category"] = category_spend.groupby("customer_id").idxmax().str[1]
    df["payment_method"] = orders.groupby(["customer_id", "payment"]).size().groupby("customer_id").idxmax().str[1]
    info = customers.set_index("customer_id")
    df["tenure_days"] = (cutoff - info["signup_date"]).dt.days
    df["acquisition_channel"] = info["acquisition_channel"]
    df["city_tier"] = info["city_tier"]
    return df


def make_target(sales, ids, cutoff):
    """Net spend in the next 12 months. Did not come back or only refunds = 0."""
    future = sales[(sales["date"] >= cutoff) & (sales["date"] < cutoff + YEAR)]
    spend = future.groupby("customer_id")["net_amount"].sum()
    return spend.reindex(ids).fillna(0).clip(lower=0)


def build_features(tables, cutoff):
    """Features for every customer who bought in the 12 months before the cutoff."""
    sales = tables["sales"][tables["sales"]["customer_id"].notna()]
    customers = tables["customers"]

    df = main_features(sales, customers, cutoff).join(
        extra_features(sales, customers, tables["calendar_events"], tables["support_tickets"], cutoff)
    )
    df = df.reset_index()
    df.insert(1, "cutoff", cutoff)
    return df


def add_target(features, sales, cutoff):
    """Add the target. Only allowed when the next 12 months are complete."""
    last_day = cutoff + YEAR - pd.Timedelta(days=1)
    if sales["date"].max() < last_day:
        raise ValueError(f"data ends before {last_day.date()}, so the target for {cutoff.date()} is not complete")

    features = features.copy()
    features["target"] = make_target(sales, features["customer_id"], cutoff).to_numpy()
    return features


def build_dataset(tables, cutoffs):
    """Features and target for several cutoffs, stacked in one table."""
    parts = [add_target(build_features(tables, cutoff), tables["sales"], cutoff) for cutoff in cutoffs]
    return pd.concat(parts, ignore_index=True)
