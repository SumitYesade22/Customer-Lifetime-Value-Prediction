import pandas as pd

from clv import evaluate, features

DRIFT_COLUMNS = [
    "orders_12m", "days_since_last_order", "spend_12m", "spend_last_90d",
    "late_ratio", "avg_units_per_order", "has_gst_number",
]
DRIFT_LIMIT = 0.20


def drift(tables, cutoff):
    """Feature averages now and in the same month last year. None without enough history."""
    if tables["sales"]["date"].min() >= cutoff - 2 * features.YEAR + pd.Timedelta(days=1):
        return None

    now = features.build_features(tables, cutoff)
    before = features.build_features(tables, cutoff - features.YEAR)

    table = pd.DataFrame({"last_year": before[DRIFT_COLUMNS].mean(), "this_year": now[DRIFT_COLUMNS].mean()})
    table.loc["customers"] = [len(before), len(now)]
    table["change"] = table["this_year"] / table["last_year"] - 1
    table["warning"] = table["change"].abs() > DRIFT_LIMIT
    return table


def month_totals(sales, end):
    """Store totals for the one month that ends before this date."""
    month = sales[(sales["date"] >= end - pd.DateOffset(months=1)) & (sales["date"] < end)]
    sold = month[month["row_type"] == "sale"]
    return pd.Series({
        "orders": sold["order_id"].nunique(),
        "active_customers": sold["customer_id"].nunique(),
        "revenue": month["net_amount"].sum(),
    })


def monthly_drift(sales, cutoff):
    """Last month against the same month one year before. None without enough history."""
    start = cutoff - features.YEAR - pd.DateOffset(months=1)
    if sales["date"].min() >= start + pd.Timedelta(days=1):
        return None

    table = pd.DataFrame({
        "last_year": month_totals(sales, cutoff - features.YEAR),
        "this_year": month_totals(sales, cutoff),
    })
    table["change"] = table["this_year"] / table["last_year"] - 1
    table["warning"] = table["change"].abs() > DRIFT_LIMIT
    return table


def check_3_months(predictions, sales, cutoff):
    """Do customers ranked higher spend more in the first 3 months?"""
    end = cutoff + pd.DateOffset(months=3)
    if sales["date"].max() < end - pd.Timedelta(days=1):
        raise ValueError(f"data ends before 3 months after {cutoff.date()}")

    first = sales[(sales["date"] >= cutoff) & (sales["date"] < end)]
    spend = first.groupby("customer_id")["net_amount"].sum()
    spend = spend.reindex(predictions["customer_id"]).fillna(0).clip(lower=0)

    result = evaluate.score(spend, predictions["predicted_spend"])
    return {"spearman": result["spearman"], "top10_share": result["top10_share"]}


def check_year(predictions, sales, cutoff):
    """All four scores, once the next 12 months are complete."""
    data = features.add_target(predictions, sales, cutoff)
    return evaluate.score(data["target"], data["predicted_spend"])
