"""Tests for clv.train with made-up customers."""

import numpy as np
import pandas as pd
import pytest

from clv import train

features = ["orders_12m", "spend_12m"]
rng = np.random.default_rng(0)
data = pd.DataFrame({"orders_12m": rng.integers(1, 20, 500), "spend_12m": rng.uniform(100, 50000, 500)})
data["target"] = data["spend_12m"] * 0.8


def test_bigger_past_spend_gives_bigger_prediction():
    saved = train.train_model(data, features)

    low, high = train.predict(saved, pd.DataFrame({"spend_12m": [1000, 40000], "orders_12m": [5, 5]}))

    assert 0 <= low < high


def test_same_data_gives_same_predictions():
    first = train.predict(train.train_model(data, features), data)
    second = train.predict(train.train_model(data, features), data)

    assert (first == second).all()


def test_missing_target_is_refused():
    broken = data.copy()
    broken.loc[0, "target"] = np.nan

    with pytest.raises(ValueError):
        train.train_model(broken, features)
