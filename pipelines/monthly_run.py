"""Predict the next 12 months of spend for every recent customer.

python pipelines/monthly_run.py                      newest month in the data
python pipelines/monthly_run.py --cutoff 2025-03-01  one chosen month
python pipelines/monthly_run.py --replay 2025        every month of one year
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clv import clean, features, io, monitor, segment, train

RAW_TABLES = ["customers", "products", "orders", "order_items", "returns", "support_tickets", "calendar_events"]


def load_tables():
    """Read the raw tables, clean them and build the sales table."""
    tables = clean.clean_all({name: io.load_raw(name) for name in RAW_TABLES})
    tables["sales"] = clean.build_sales(tables)
    return tables


def latest_cutoff(sales):
    """First day of the month after the last complete month of data."""
    next_day = sales["date"].max().normalize() + pd.Timedelta(days=1)
    return next_day.to_period("M").to_timestamp()


def predict_month(tables, cutoff, model, segment_model):
    """One row per customer: segment and predicted spend."""
    if cutoff > latest_cutoff(tables["sales"]):
        raise ValueError(f"data is not complete up to {cutoff.date()}")

    data = features.build_features(tables, cutoff)
    if data.empty:
        raise ValueError(f"no customer bought in the 12 months before {cutoff.date()}")

    result = data[["customer_id", "cutoff"]].copy()
    result["segment"] = segment.assign_segments(segment_model, data)
    result["predicted_spend"] = train.predict(model, data)
    return result


def save_predictions(result, cutoff, folder=io.PREDICTIONS):
    """One file per cutoff, so running a month again replaces it."""
    io.save_table(result, f"predictions_{cutoff:%Y_%m_%d}", folder)


def report(tables, cutoff):
    """Print drift warnings and check older predictions that now have answers."""
    checks = {
        "drift": monitor.drift(tables, cutoff),
        "monthly_drift": monitor.monthly_drift(tables["sales"], cutoff),
    }
    for kind, table in checks.items():
        if table is None:
            continue
        io.save_table(table.reset_index(names="measure"), f"{kind}_{cutoff:%Y_%m_%d}", io.MONITORING)
        for name, row in table[table["warning"]].iterrows():
            print(f"  WARNING {kind}: {name} changed {row['change']:+.0%} from last year")

    for months, check in [(3, monitor.check_3_months), (12, monitor.check_year)]:
        old = cutoff - pd.DateOffset(months=months)
        name = f"predictions_{old:%Y_%m_%d}"
        if (io.PREDICTIONS / f"{name}.parquet").exists():
            scores = check(io.load_table(name, io.PREDICTIONS), tables["sales"], old)
            text = ", ".join(f"{key} {value:.3f}" for key, value in scores.items())
            print(f"  after {months} months, predictions of {old.date()}: {text}")


def main():
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--cutoff", type=pd.Timestamp)
    choice.add_argument("--replay", type=int, metavar="YEAR")
    args = parser.parse_args()

    tables = load_tables()
    model = io.load_model("clv_model")
    segment_model = io.load_model("segment_model")

    if args.replay:
        cutoffs = pd.date_range(f"{args.replay}-01-01", periods=12, freq="MS")
    else:
        cutoffs = [args.cutoff or latest_cutoff(tables["sales"])]

    for cutoff in cutoffs:
        result = predict_month(tables, cutoff, model, segment_model)
        save_predictions(result, cutoff)
        print(f"{cutoff.date()}: {len(result):,} customers, predicted total Rs. {result['predicted_spend'].sum():,.0f}")
        report(tables, cutoff)


if __name__ == "__main__":
    main()
