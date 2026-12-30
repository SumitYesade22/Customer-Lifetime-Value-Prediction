import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clv import churn, clean, features, io

MODELS = ["clv_model", "segment_model", "churn_model"]


def train_churn_model():
    """Train the churn model on the local data and save it. The test year is not used."""
    tables = clean.clean_all(io.FileStore().load_raw_tables())
    tables["sales"] = clean.build_sales(tables)
    io.save_model(churn.train_churn(churn.training_rows(tables, features.TEST_CUTOFF)), "churn_model")


def upload(store, replace=False):
    """Copy the local models to the store. Returns the names that were uploaded."""
    uploaded = []
    for name in MODELS:
        if not replace:
            try:
                store.load_model(name)
                continue
            except ValueError:
                pass
        store.save_model(io.load_model(name), name)
        uploaded.append(name)
    return uploaded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--train-churn", action="store_true")
    args = parser.parse_args()

    if args.train_churn or not (io.PROCESSED / "churn_model.joblib").exists():
        print("Training the churn model on the local data...")
        train_churn_model()

    with io.connect(autocommit=True) as connection:
        io.create_tables(connection)
        uploaded = upload(io.DbStore(connection), args.replace)

    if uploaded:
        print("Uploaded:", ", ".join(uploaded))
    else:
        print("The models are already in the database. Use --replace to overwrite them.")


if __name__ == "__main__":
    main()
