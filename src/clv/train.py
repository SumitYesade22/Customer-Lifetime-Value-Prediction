
import hashlib

from lightgbm import LGBMRegressor

SETTINGS = {
    "objective": "tweedie",
    "n_estimators": 150,
    "num_leaves": 31,
    "learning_rate": 0.03,
    "min_child_samples": 50,
    "random_state": 0,
    "verbose": -1,
}


def train_model(data, features):
    """Fit on rows with a complete target. Returns the model and the features it needs."""
    if data["target"].isna().any():
        raise ValueError("some rows have no target")

    model = LGBMRegressor(**SETTINGS).fit(data[features], data["target"])
    saved = {"model": model, "features": list(features)}
    if "cutoff" in data:
        saved["trained_until"] = data["cutoff"].max()
    return saved


def model_version(saved):
    """A short name that changes when the model changes."""
    text = saved["model"].booster_.model_to_string()
    return "lgbm-" + hashlib.sha256(text.encode()).hexdigest()[:8]


def predict(saved, data):
    """Predicted spend for the next 12 months, never below 0."""
    return saved["model"].predict(data[saved["features"]]).clip(min=0)
