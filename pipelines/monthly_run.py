"""Predict the next 12 months of spend for every recent customer.

python pipelines/monthly_run.py                      newest month in the data
python pipelines/monthly_run.py --cutoff 2025-03-01  one chosen month
python pipelines/monthly_run.py --replay 2025        every month of one year
python pipelines/monthly_run.py --source db          read and write the database
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clv import churn, clean, features, io, monitor, retention, segment, train


def prepare_tables(raw):
    """Clean the raw tables and build the sales table."""
    tables = clean.clean_all(raw)
    tables["sales"] = clean.build_sales(tables)
    return tables


def latest_cutoff(sales):
    """First day of the month after the last complete month of data."""
    next_day = sales["date"].max().normalize() + pd.Timedelta(days=1)
    return next_day.to_period("M").to_timestamp()


def predict_month(tables, cutoff, model, segment_model):
    """Features, and one row per customer with segment and predicted spend."""
    if cutoff > latest_cutoff(tables["sales"]):
        raise ValueError(f"data is not complete up to {cutoff.date()}")

    data = features.build_features(tables, cutoff)
    if data.empty:
        raise ValueError(f"no customer bought in the 12 months before {cutoff.date()}")

    result = data[["customer_id", "cutoff"]].copy()
    result["model_version"] = train.model_version(model)
    result["segment"] = segment.assign_segments(segment_model, data)
    result["predicted_spend"] = train.predict(model, data)
    return data, result


def predict_churn_month(tables, cutoff, churn_model):
    """One row per recent customer with the chance of no order in the next 6 months."""
    data = churn.churn_features(tables, cutoff)
    result = data[["customer_id", "cutoff"]].copy()
    result["model_version"] = churn.model_version(churn_model)
    result["churn_risk"] = churn.predict_churn(churn_model, data)
    return result


def report(store, tables, cutoff):
    """Save drift checks, and score older predictions that now have answers."""
    checks = {
        "drift": monitor.drift(tables, cutoff),
        "monthly_drift": monitor.monthly_drift(tables["sales"], cutoff),
    }
    for kind, table in checks.items():
        if table is None:
            continue
        store.save_drift(table.reset_index(names="measure"), kind, cutoff)
        for name, row in table[table["warning"]].iterrows():
            print(f"  WARNING {kind}: {name} changed {row['change']:+.0%} from last year")

    for months, check in [(3, monitor.check_3_months), (12, monitor.check_year)]:
        old = cutoff - pd.DateOffset(months=months)
        predictions = store.load_predictions(old)
        if predictions is None:
            continue
        for version, group in predictions.groupby("model_version"):
            scores = check(group, tables["sales"], old)
            store.save_scores(scores, version, old, months)
            text = ", ".join(f"{key} {value:.3f}" for key, value in scores.items())
            print(f"  after {months} months, predictions of {old.date()} ({version}): {text}")

    old = cutoff - churn.WINDOW
    risks = store.load_churn(old)
    if risks is None:
        return
    for version, group in risks.groupby("model_version"):
        scores = monitor.check_churn(group, tables["sales"], old)
        store.save_churn_scores(scores, version, old)
        text = ", ".join(f"{key} {value:.3f}" for key, value in scores.items() if key != "customers")
        print(f"  after 6 months, churn risk of {old.date()} ({version}): {text}")


def run(store, model, segment_model, cutoff=None, replay=None, churn_model=None):
    """Run one month, or every month of a year. A failed run is logged and raised again."""
    try:
        tables = prepare_tables(store.load_raw_tables())
        if replay:
            cutoffs = pd.date_range(f"{replay}-01-01", periods=12, freq="MS")
        else:
            cutoffs = [cutoff or latest_cutoff(tables["sales"])]

        trained_until = model.get("trained_until", features.VALIDATION_CUTOFF)
        store.save_model_info("clv_model", train.model_version(model), trained_until)
        if churn_model is not None:
            store.save_model_info("churn_model", churn.model_version(churn_model), churn_model["trained_until"])

        for cutoff in cutoffs:
            data, result = predict_month(tables, cutoff, model, segment_model)
            store.save_month(data, result, cutoff)
            store.save_retention(retention.retention_table(tables["sales"], tables["customers"], cutoff), cutoff)
            print(f"{cutoff.date()}: {len(result):,} customers, predicted total Rs. {result['predicted_spend'].sum():,.0f}")
            if churn_model is not None:
                store.save_churn(predict_churn_month(tables, cutoff, churn_model), cutoff)
            report(store, tables, cutoff)
            store.log_run(cutoff, "success", len(result))
    except Exception as error:
        store.log_run(cutoff, "failed", message=str(error)[:500])
        raise


def load_churn_model(store):
    """The saved churn model, or None when it has not been uploaded yet."""
    try:
        return store.load_model("churn_model")
    except (FileNotFoundError, ValueError):
        print("No churn model saved, so churn risk is skipped.")
        return None


def run_with_saved_models(store, cutoff=None, replay=None):
    run(store, store.load_model("clv_model"), store.load_model("segment_model"), cutoff, replay,
        load_churn_model(store))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["files", "db"], default="files")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--cutoff", type=pd.Timestamp)
    choice.add_argument("--replay", type=int, metavar="YEAR")
    args = parser.parse_args()

    if args.source == "files":
        run_with_saved_models(io.FileStore(), args.cutoff, args.replay)
        return

    with io.connect(autocommit=True) as connection:
        io.create_tables(connection)
        run_with_saved_models(io.DbStore(connection), args.cutoff, args.replay)


if __name__ == "__main__":
    main()
