"""Turn predictions into the numbers shown on the dashboard."""

import numpy as np
import pandas as pd


def customer_table(predictions, history):
    """One row per customer: last 12 months, next 12 months and the change."""
    table = predictions.merge(history, on="customer_id", how="left")
    table["change"] = table["predicted_spend"] - table["spend_12m"]
    return table.sort_values("predicted_spend", ascending=False).reset_index(drop=True)


def segment_summary(table):
    summary = table.groupby("segment").agg(
        customers=("customer_id", "size"),
        last_12m=("spend_12m", "sum"),
        next_12m=("predicted_spend", "sum"),
    )
    summary["per_customer"] = summary["next_12m"] / summary["customers"]
    summary["share"] = summary["next_12m"] / summary["next_12m"].sum()
    return summary.sort_values("next_12m", ascending=False).reset_index()


def revenue_curve(predicted):
    """Share of customers, biggest first, against the share of predicted revenue they bring."""
    values = np.sort(np.asarray(predicted, dtype=float))[::-1]
    return pd.DataFrame({
        "customers": np.arange(len(values) + 1) / len(values),
        "revenue": np.concatenate([[0], values.cumsum() / values.sum()]),
    })


def top_share(predicted, part=0.10):
    top = predicted.nlargest(max(1, int(len(predicted) * part)))
    return top.sum() / predicted.sum()


def rupees(value):
    """Short Indian format: crore, lakh or a plain number."""
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1e7:
        return f"{sign}₹{value / 1e7:.2f} Cr"
    if value >= 1e5:
        return f"{sign}₹{value / 1e5:.2f} L"
    return f"{sign}₹{value:,.0f}"
