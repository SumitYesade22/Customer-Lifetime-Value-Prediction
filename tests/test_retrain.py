"""Tests for pipelines/retrain.py with made-up numbers."""

import pandas as pd
import pytest

import retrain
from clv import io


def test_training_cutoffs_are_quarter_starts_with_full_history():
    sales = pd.DataFrame({"date": [pd.Timestamp("2021-01-05")]})

    cutoffs = retrain.training_cutoffs(sales, pd.Timestamp("2022-09-01"))

    assert list(cutoffs.strftime("%Y-%m")) == ["2022-01", "2022-04", "2022-07"]


def test_challenger_must_keep_ranking_and_lower_the_error():
    current = {"spearman": 0.50, "MAE": 1000}

    assert retrain.is_better(current, {"spearman": 0.50, "MAE": 970})
    assert not retrain.is_better(current, {"spearman": 0.50, "MAE": 990})
    assert not retrain.is_better(current, {"spearman": 0.49, "MAE": 900})


def test_no_comparison_when_the_current_model_saw_the_judging_year():
    current = {"trained_until": pd.Timestamp("2025-01-01")}

    with pytest.raises(ValueError, match="too early"):
        retrain.compare_models({}, current, pd.Timestamp("2026-04-01"))


def test_deploy_keeps_a_backup_that_rollback_restores(tmp_path):
    store = io.FileStore(models=tmp_path)

    retrain.deploy(store, "new", "old")
    assert store.load_model("clv_model") == "new"

    retrain.rollback(store)
    assert store.load_model("clv_model") == "old"


class MemoryStore:
    def __init__(self, **models):
        self.models = models
        self.rows = []

    def load_model(self, name):
        return self.models[name]

    def save_model(self, model, name):
        self.models[name] = model

    def load_raw_tables(self):
        return {}

    def log_retrain(self, row):
        self.rows.append(row)


def test_rollback_is_recorded(monkeypatch):
    store = MemoryStore(clv_model="new", clv_model_backup="old")
    monkeypatch.setattr(retrain.train, "model_version", lambda saved: saved)

    retrain.run(store, rollback_asked=True)

    assert store.rows == [{"new_version": "old", "decision": "rollback"}]


def test_a_run_that_is_too_early_is_recorded_and_does_not_fail(monkeypatch):
    current = {"trained_until": pd.Timestamp("2025-01-01")}
    store = MemoryStore(clv_model=current)
    monkeypatch.setattr(retrain, "prepare_tables", lambda raw: {"sales": None})
    monkeypatch.setattr(retrain, "latest_cutoff", lambda sales: pd.Timestamp("2026-04-01"))
    monkeypatch.setattr(retrain.train, "model_version", lambda saved: "v1")

    retrain.run(store, deploy_asked=True)

    assert [row["decision"] for row in store.rows] == ["too early"]
    assert store.models == {"clv_model": current}
