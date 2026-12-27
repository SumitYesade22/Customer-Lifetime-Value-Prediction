"""Train a challenger, compare it with the current model and deploy it only when asked.

python pipelines/retrain.py              compare only, nothing changes
python pipelines/retrain.py --deploy     replace the model if the challenger is better
python pipelines/retrain.py --rollback   go back to the previous model
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clv import evaluate, features, io, train
from monthly_run import latest_cutoff, prepare_tables

MAE_GAIN_NEEDED = 0.02


def training_cutoffs(sales, last):
    """Every quarter start that has 12 months of history, up to the last one allowed."""
    first = sales["date"].min().to_period("M").to_timestamp() + features.YEAR
    return pd.date_range(first, last, freq="QS-JAN")


def is_better(current, challenger):
    ranking_kept = challenger["spearman"] >= current["spearman"]
    error_lower = challenger["MAE"] <= current["MAE"] * (1 - MAE_GAIN_NEEDED)
    return bool(ranking_kept and error_lower)


def compare_models(tables, current, today):
    """Score both models on the newest year with known answers. Neither may have seen it."""
    judge = today - features.YEAR
    last_cutoff = current.get("trained_until", features.VALIDATION_CUTOFF)
    answers_seen_until = last_cutoff + features.YEAR
    if answers_seen_until > judge:
        raise ValueError(f"the current model has already seen the year from {judge.date()}, too early to compare")

    cutoffs = training_cutoffs(tables["sales"], judge - features.YEAR)
    if cutoffs.empty:
        raise ValueError("not enough history to train a challenger")

    challenger = train.train_model(features.build_dataset(tables, cutoffs), current["features"])
    data = features.build_dataset(tables, [judge])
    return {
        "current": evaluate.score(data["target"], train.predict(current, data)),
        "challenger": evaluate.score(data["target"], train.predict(challenger, data)),
    }


def final_model(tables, current, today):
    """The winning recipe, trained again on every cutoff with known answers."""
    cutoffs = training_cutoffs(tables["sales"], today - features.YEAR)
    return train.train_model(features.build_dataset(tables, cutoffs), current["features"])


def deploy(new, current, folder=io.PROCESSED):
    io.save_model(current, "clv_model_backup", folder)
    io.save_model(new, "clv_model", folder)


def rollback(folder=io.PROCESSED):
    io.save_model(io.load_model("clv_model_backup", folder), "clv_model", folder)


def run(store, deploy_asked=False, rollback_asked=False, folder=io.PROCESSED):
    """Compare or roll back, and record what was decided."""
    if rollback_asked:
        rollback(folder)
        restored = io.load_model("clv_model", folder)
        store.log_retrain({"new_version": train.model_version(restored), "decision": "rollback"})
        print("The previous model is back.")
        return

    tables = prepare_tables(store.load_raw_tables())
    current = io.load_model("clv_model", folder)
    today = latest_cutoff(tables["sales"])
    scores = compare_models(tables, current, today)
    judged = today - features.YEAR
    print(f"Judged on the 12 months from {judged.date()}")
    print(pd.DataFrame(scores).T.round(3).to_string())

    new_version = None
    if not is_better(scores["current"], scores["challenger"]):
        decision = "kept"
        print("The challenger is not clearly better. The current model stays.")
    elif not deploy_asked:
        decision = "better, not deployed"
        print("The challenger is better. Run again with --deploy to use it.")
    else:
        new = final_model(tables, current, today)
        deploy(new, current, folder)
        decision = "deployed"
        new_version = train.model_version(new)
        print("New model deployed. The old one is saved as clv_model_backup.")

    store.log_retrain({
        "judged_cutoff": judged.date(),
        "current_version": train.model_version(current),
        "new_version": new_version,
        "current_mae": scores["current"]["MAE"],
        "challenger_mae": scores["challenger"]["MAE"],
        "current_spearman": scores["current"]["spearman"],
        "challenger_spearman": scores["challenger"]["spearman"],
        "decision": decision,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["files", "db"], default="files")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--deploy", action="store_true")
    choice.add_argument("--rollback", action="store_true")
    args = parser.parse_args()

    if args.source == "files":
        run(io.FileStore(), args.deploy, args.rollback)
        return

    with io.connect(autocommit=True) as connection:
        io.create_tables(connection)
        run(io.DbStore(connection), args.deploy, args.rollback)


if __name__ == "__main__":
    main()
