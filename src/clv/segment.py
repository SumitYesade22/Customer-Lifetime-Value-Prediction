"""RFM customer segments with K-Means. Same steps as notebook 07."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

RFM_COLUMNS = ["days_since_last_order", "orders_12m", "spend_12m"]


def prepare_rfm(data):
    """Log of orders and spend. Spend below 100 rupees counts as 100."""
    rfm = data[RFM_COLUMNS].copy()
    rfm["spend_12m"] = np.log1p(rfm["spend_12m"].clip(lower=100))
    rfm["orders_12m"] = np.log1p(rfm["orders_12m"])
    return rfm


def fit_segments(train):
    """Make four groups from training rows. Returns the scaler, the groups and their names."""
    scaler = StandardScaler().fit(prepare_rfm(train))
    kmeans = KMeans(n_clusters=4, n_init=10, random_state=0).fit(scaler.transform(prepare_rfm(train)))

    centres = pd.DataFrame(kmeans.cluster_centers_, columns=RFM_COLUMNS)
    by_orders = centres["orders_12m"].sort_values(ascending=False).index
    low = centres.loc[by_orders[2:], "days_since_last_order"]
    names = {by_orders[0]: "Champions", by_orders[1]: "Regulars",
             low.idxmin(): "New or occasional", low.idxmax(): "Lapsed"}

    return {"scaler": scaler, "kmeans": kmeans, "names": names}


def assign_segments(model, data):
    """Put customers into the existing groups. Nothing is fitted here."""
    groups = model["kmeans"].predict(model["scaler"].transform(prepare_rfm(data)))
    return pd.Series(groups, index=data.index).map(model["names"])
