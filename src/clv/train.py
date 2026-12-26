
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
    return {"model": model, "features": list(features)}


def predict(saved, data):
    """Predicted spend for the next 12 months, never below 0."""
    return saved["model"].predict(data[saved["features"]]).clip(min=0)
