
import numpy as np
import pandas as pd


def score(actual, pred):
    """Ranking, top 10% revenue share, average error and total predicted / actual."""
    actual = pd.Series(np.asarray(actual))
    pred = pd.Series(np.asarray(pred)).clip(lower=0)
    top = pred.nlargest(max(1, len(pred) // 10)).index
    return {
        "spearman": pred.corr(actual, method="spearman"),
        "top10_share": actual[top].sum() / actual.sum(),
        "MAE": (pred - actual).abs().mean(),
        "total_ratio": pred.sum() / actual.sum(),
    }


def baseline(data):
    """The simple guess: next 12 months are the same as the last 12."""
    return data["spend_12m"].clip(lower=0)


def compare(data, pred):
    """Model and baseline side by side, on rows that have a target."""
    return pd.DataFrame({
        "baseline": score(data["target"], baseline(data)),
        "model": score(data["target"], pred),
    }).T


def compare_by(data, pred, column):
    """The same comparison for every group, for example every segment."""
    data = data.assign(pred=np.asarray(pred))
    return pd.concat({name: compare(group, group["pred"]) for name, group in data.groupby(column)})
