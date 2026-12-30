"""Churn risk: the chance that a recent customer places no order in the next 6 months.

Features use only rows before the cutoff. The model learns from every month, with the month as an input.
The choice of features and model is in notebooks 12 and 14.
"""

import hashlib

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from clv import features

WINDOW = pd.DateOffset(months=6)
FIRST_CUTOFF = pd.Timestamp("2022-01-01")
FEATURES = ["orders_12m", "days_since_last_order", "late_ratio", "tenure_days", "orders_last_90d", "gap_trend"]
LOG_FEATURES = ["orders_12m", "late_ratio", "orders_last_90d", "gap_trend"]
ALPHAS = [30000, 10000, 3000, 1000, 100, 10, 1]
RISK_LIMIT = 0.45


def churn_features(tables, cutoff):
    """The 6 features for every customer who bought in the 12 months before the cutoff."""
    data = features.build_features(tables, cutoff)
    past = features.past_rows(tables["sales"], "date", cutoff)
    orders = past[(past["row_type"] == "sale") & past["customer_id"].notna()]
    orders = orders.drop_duplicates("order_id").sort_values(["customer_id", "date"])

    recent = orders[orders["date"] >= cutoff - pd.Timedelta(days=90)]
    gap = orders.groupby("customer_id")["date"].diff().dt.total_seconds() / 86400
    gaps = gap.groupby(orders["customer_id"])
    trend = (gaps.last() / gaps.mean().clip(lower=1)).where(gaps.count() >= 2)

    data["orders_last_90d"] = data["customer_id"].map(recent.groupby("customer_id").size()).fillna(0)
    data["gap_trend"] = data["customer_id"].map(trend)
    return data[["customer_id", "cutoff", *FEATURES]]


def churn_target(sales, customer_ids, cutoff):
    """1 if the customer places no delivered order in the 6 months from the cutoff."""
    window = sales[(sales["row_type"] == "sale") & (sales["date"] >= cutoff) & (sales["date"] < cutoff + WINDOW)]
    return (~customer_ids.isin(window["customer_id"])).astype(int)


def training_rows(tables, end):
    """Features and target for every month whose 6 month window finishes before the end date."""
    if tables["sales"]["date"].max() < end - pd.Timedelta(days=1):
        raise ValueError(f"data is not complete up to {end.date()}")

    cutoffs = [c for c in pd.date_range(FIRST_CUTOFF, end, freq="MS") if c + WINDOW <= end]
    if not cutoffs:
        raise ValueError(f"no 6 month window finishes before {end.date()}")

    parts = []
    for cutoff in cutoffs:
        data = churn_features(tables, cutoff)
        data["churn"] = churn_target(tables["sales"], data["customer_id"], cutoff)
        parts.append(data)
    return pd.concat(parts, ignore_index=True)


def model_inputs(data):
    """The 6 features, with counts on a log scale, and one column for each month from February."""
    inputs = data[FEATURES].copy()
    inputs[LOG_FEATURES] = np.log1p(inputs[LOG_FEATURES])
    for month in range(2, 13):
        inputs[f"month_{month}"] = (data["cutoff"].dt.month == month).astype(int)
    return inputs


def train_churn(data):
    """Logistic regression. All rows of one customer stay in the same fold.

    Returns the model and the last cutoff it learned from.
    """
    folds = list(GroupKFold(n_splits=5).split(data, groups=data["customer_id"]))
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(max_iter=2000)
    )
    search = GridSearchCV(model, {"logisticregression__alpha": ALPHAS}, cv=folds, scoring="roc_auc")
    search.fit(model_inputs(data), data["churn"])
    return {"model": search.best_estimator_, "trained_until": data["cutoff"].max()}


def model_version(saved):
    """A short name that changes when the model changes."""
    logistic = saved["model"][-1]
    weights = logistic.coef_.tobytes() + logistic.intercept_.tobytes()
    return "logit-" + hashlib.sha256(weights).hexdigest()[:8]


def predict_churn(saved, data):
    """Churn risk between 0 and 1 for each row."""
    return saved["model"].predict_proba(model_inputs(data))[:, 1]
