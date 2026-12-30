"""Tests for models saved in the database, using a small stand-in connection."""

import sys
from pathlib import Path

import pytest

from clv import io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import upload_models


class Connection:
    def __init__(self):
        self.models = {}

    def execute(self, query, values):
        if query.startswith("INSERT"):
            name, data = values
            self.models[name] = data
        else:
            self.name = values[0]
        return self

    def fetchone(self):
        return (self.models[self.name],) if self.name in self.models else None


def test_model_comes_back_the_same_from_the_database():
    store = io.DbStore(Connection())

    store.save_model({"features": ["orders_12m"]}, "clv_model")

    assert store.load_model("clv_model") == {"features": ["orders_12m"]}


def test_missing_model_is_explained():
    with pytest.raises(ValueError, match="clv_model"):
        io.DbStore(Connection()).load_model("clv_model")


def test_upload_does_not_overwrite_a_deployed_model(monkeypatch):
    monkeypatch.setattr(io, "load_model", lambda name: f"local {name}")
    store = io.DbStore(Connection())
    store.save_model("deployed", "clv_model")

    assert upload_models.upload(store) == ["segment_model", "churn_model"]
    assert store.load_model("clv_model") == "deployed"

    assert upload_models.upload(store, replace=True) == ["clv_model", "segment_model", "churn_model"]
    assert store.load_model("clv_model") == "local clv_model"
