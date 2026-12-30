"""Cohort retention: how many customers buy again in the months after their first order.

A cohort is the group of customers whose first delivered order was in the same quarter.
Only orders before the cutoff are used.
"""

import pandas as pd

DATA_START = pd.Timestamp("2021-01-01")
MONTHS = 12


def retention_table(sales, customers, cutoff):
    """One row per cohort and month number, with the share of the cohort that bought."""
    orders = sales[(sales["row_type"] == "sale") & sales["customer_id"].notna() & (sales["date"] < cutoff)]
    signup = customers.set_index("customer_id")["signup_date"]
    orders = orders[orders["customer_id"].map(signup) >= DATA_START]

    month = orders["date"].dt.to_period("M")
    first = month.groupby(orders["customer_id"]).transform("min")
    orders = orders.assign(cohort=first.dt.asfreq("Q"), month_number=(month - first).apply(lambda gap: gap.n))

    counts = orders.pivot_table(index="cohort", columns="month_number", values="customer_id", aggfunc="nunique")
    counts = counts.reindex(columns=range(MONTHS + 1)).fillna(0)

    last_month = cutoff.to_period("M") - 1
    rows = []
    for cohort, row in counts.iterrows():
        months_seen = (last_month - cohort.asfreq("M", how="end")).n
        for month_number in range(min(months_seen, MONTHS) + 1):
            rows.append({"cutoff": cutoff.date(), "cohort": str(cohort), "month_number": month_number,
                         "customers": int(row[month_number]), "cohort_size": int(row[0]),
                         "share": row[month_number] / row[0]})
    return pd.DataFrame(rows)
