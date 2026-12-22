"""Check that the synthetic data is consistent and behaves like a real store.

Run:  python scripts/check_synthetic.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthetic"


def load_clean():
    """A quick clean, only good enough for these checks."""
    customers = pd.read_csv(DATA / "customers.csv").drop_duplicates()
    orders = pd.read_csv(DATA / "orders.csv")
    items = pd.read_csv(DATA / "order_items.csv", low_memory=False).drop_duplicates()
    returns = pd.read_csv(DATA / "returns.csv", parse_dates=["return_ts"])
    products = pd.read_csv(DATA / "products.csv", parse_dates=["launch_date"])
    orders = orders[~orders.order_id.str.startswith("TEST")].copy()
    slash = orders.order_ts.str.contains("/")
    orders["ts"] = pd.to_datetime(orders.order_ts.where(~slash), format="%Y-%m-%d %H:%M:%S").fillna(
        pd.to_datetime(orders.order_ts.where(slash), format="%d/%m/%Y %H:%M"))
    items["price"] = items.selling_price.astype(str).str.replace("Rs. ", "").str.replace(",", "").astype(float)
    items.loc[items.price > items.mrp * 1.5, "price"] /= 100
    items["amount"] = items.price * items.quantity
    return customers, orders, items, returns, products


def yearly_spend_check(orders, cutoff):
    """Spend in the year before the cutoff against spend in the year after it."""
    year = pd.DateOffset(years=1)
    before = orders[(orders.ts < cutoff) & (orders.ts >= cutoff - year)].groupby("customer_id").value.sum()
    after = orders[(orders.ts >= cutoff) & (orders.ts < cutoff + year)].groupby("customer_id").value.sum()
    after = after.reindex(before.index).fillna(0)
    return len(before), (after <= 0).mean(), before.corr(after, method="spearman")


def main():
    customers, orders, items, returns, products = load_clean()
    problems = []

    def must(condition, text):
        print("PASS" if condition else "FAIL", text)
        if not condition:
            problems.append(text)

    must(orders.order_id.is_unique, "order_id is unique")
    must(customers.customer_id.is_unique, "customer_id is unique after removing duplicates")
    must(orders.customer_id.dropna().isin(customers.customer_id).all(), "every order customer exists")
    must(returns.order_id.isin(orders.order_id).all(), "every return belongs to an order")
    must(orders.order_id.isin(items.order_id).all(), "every order has items")
    must(orders.ts.min() >= pd.Timestamp("2021-01-01") and orders.ts.max() < pd.Timestamp("2026-01-01"), "dates are in 2021-2025")
    signup = orders.customer_id.map(customers.set_index("customer_id").signup_date)
    must((orders.ts >= pd.to_datetime(signup))[orders.customer_id.notna()].all(), "no order before signup")
    sold = items.merge(orders[["order_id", "ts"]], on="order_id").merge(products, on="product_id")
    must((sold.ts >= sold.launch_date).all(), "no product sold before launch")
    refund = returns.groupby("order_id").refund_amount.sum()
    must(((items.price <= items.mrp) | items.mrp.isna()).all(), "price is never above MRP after fixing errors")

    value = items.groupby("order_id").amount.sum()
    orders["gross"] = orders.order_id.map(value) - orders.coupon_discount
    orders["value"] = orders.gross - orders.order_id.map(refund).fillna(0)
    good = orders[orders.order_status == "Delivered"]
    known = good[good.customer_id.notna()].sort_values(["customer_id", "ts"])
    per = known.groupby("customer_id").value.agg(["size", "sum"])
    gap = known.groupby("customer_id").ts.diff().dt.days.dropna()

    print("\n                                 synthetic   UCI (real)")
    print(f"one-time customers               {(per['size'] == 1).mean():9.2f}   0.28")
    print(f"revenue from top 10% customers   {per['sum'].nlargest(len(per) // 10).sum() / per['sum'].sum():9.2f}   0.64")
    print(f"refunds / sales                  {good.order_id.map(refund).sum() / good.gross.sum():9.3f}   0.073")
    print(f"median days between orders       {gap.median():9.0f}   24")
    for year in (2022, 2023, 2024, 2025):
        n, zero, rank = yearly_spend_check(known, pd.Timestamp(f"{year}-01-01"))
        print(f"cutoff Jan {year}: {n:6,} customers, no spend next year {zero:.2f} (UCI 0.36), rank correlation {rank:.2f} (UCI 0.62)")
    print("\norders:", len(orders), " median order value:", good.gross.median(), " 99%:", good.gross.quantile(.99))
    print("\nDelivered sales by month (lakh INR)")
    month = good.groupby([good.ts.dt.year, good.ts.dt.month]).gross.sum().unstack() / 1e5
    print(month.round(0).astype(int).to_string())

    truth = pd.read_csv(DATA / "_ground_truth" / "hidden_customer_habits.csv").set_index("customer_id")
    known = known.assign(persona=known.customer_id.map(truth.persona))
    summary = known.groupby("persona").agg(customers=("customer_id", "nunique"), orders=("ts", "size"), sales=("value", "sum"))
    summary["sales_share"] = (summary.sales / summary.sales.sum()).round(2)
    print("\n", summary.drop(columns="sales").to_string())
    if problems:
        raise SystemExit(f"{len(problems)} checks failed")


if __name__ == "__main__":
    main()
