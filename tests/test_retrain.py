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
    retrain.deploy("new", "old", tmp_path)
    assert io.load_model("clv_model", tmp_path) == "new"

    retrain.rollback(tmp_path)
    assert io.load_model("clv_model", tmp_path) == "old"


def test_rollback_is_recorded(tmp_path, monkeypatch):
    rows = []

    class Log:
        def log_retrain(self, row):
            rows.append(row)

    monkeypatch.setattr(retrain.train, "model_version", lambda saved: saved)
    retrain.deploy("new", "old", tmp_path)

    retrain.run(Log(), rollback_asked=True, folder=tmp_path)

    assert rows == [{"new_version": "old", "decision": "rollback"}]
