"""Load and save data. Only this file reads or writes data files."""

import json
import os
from io import BytesIO, StringIO
from pathlib import Path

import joblib
import pandas as pd
import psycopg
from dotenv import load_dotenv
from psycopg import sql

DATA = Path(__file__).resolve().parents[2] / "data"
RAW = DATA / "synthetic"
PROCESSED = DATA / "processed"
PREDICTIONS = PROCESSED / "predictions"
MONITORING = PROCESSED / "monitoring"
SCHEMA = DATA.parent / "sql" / "schema.sql"

RAW_TABLES = ["customers", "products", "orders", "order_items", "returns", "support_tickets", "calendar_events"]


def load_raw(name, folder=RAW):
    """Read a raw CSV table, for example load_raw("orders")."""
    return pd.read_csv(folder / f"{name}.csv", low_memory=False)


def read_text_csv(file):
    """Read an uploaded CSV with every value kept as text, exactly as written."""
    return pd.read_csv(file, dtype=str)


def parse_types(table):
    """Give a text table the same column types that reading a CSV file would give."""
    return pd.read_csv(StringIO(table.to_csv(index=False)), low_memory=False)


def secret(name):
    """A setting from .env or the environment. None when it is not set."""
    load_dotenv(DATA.parent / ".env")
    return os.environ.get(name)


def load_table(name, folder=PROCESSED):
    """Read a processed table, for example load_table("sales")."""
    return pd.read_parquet(folder / f"{name}.parquet")


def save_table(table, name, folder=PROCESSED):
    """Save a table. Saving again replaces the file, so no duplicate rows."""
    folder.mkdir(parents=True, exist_ok=True)
    table.to_parquet(folder / f"{name}.parquet", index=False)


def load_json(name, folder=PROCESSED):
    with open(folder / f"{name}.json") as f:
        return json.load(f)


def save_json(value, name, folder=PROCESSED):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}.json", "w") as f:
        json.dump(value, f, indent=2)


def load_model(name, folder=PROCESSED):
    """Read a saved model. Only load files that this project created."""
    return joblib.load(folder / f"{name}.joblib")


def save_model(model, name, folder=PROCESSED):
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / f"{name}.joblib")


def connect(autocommit=False):
    """Open the database named in DATABASE_URL. Use it in a "with" block."""
    load_dotenv(DATA.parent / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise ValueError("DATABASE_URL is not set, add it to .env")
    return psycopg.connect(url, autocommit=autocommit)


def create_tables(connection):
    connection.execute(SCHEMA.read_text())


def count_rows(connection, name):
    query = sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier(name))
    return connection.execute(query).fetchone()[0]


def empty_table(connection, name):
    connection.execute(sql.SQL("TRUNCATE TABLE {}").format(sql.Identifier(name)))


def to_csv_text(table):
    return table.to_csv(index=False, header=False, lineterminator="\n")


def add_rows(connection, table, name):
    """Add all rows of a DataFrame to a database table."""
    columns = sql.SQL(", ").join(map(sql.Identifier, table.columns))
    query = sql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT csv)").format(sql.Identifier(name), columns)
    with connection.cursor() as cursor, cursor.copy(query) as copy:
        copy.write(to_csv_text(table))


def load_db_table(connection, name):
    """Read a whole database table. It gets the same column types as the CSV file."""
    query = sql.SQL("COPY {} TO STDOUT WITH (FORMAT csv, HEADER)").format(sql.Identifier(name))
    with connection.cursor() as cursor, cursor.copy(query) as copy:
        text = b"".join(bytes(part) for part in copy).decode()
    table = pd.read_csv(StringIO(text), low_memory=False)

    decimals = connection.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = %s AND data_type = 'double precision'", [name]
    ).fetchall()
    return table.astype({column: "float64" for (column,) in decimals})


def lock_uploads(connection):
    """Only one upload at a time. The lock ends with the transaction."""
    connection.execute("SELECT pg_advisory_xact_lock(1)")


def load_query(connection, query, values=None):
    """Run a SELECT and return the result as a DataFrame."""
    cursor = connection.execute(query, values)
    return pd.DataFrame(cursor.fetchall(), columns=[column.name for column in cursor.description])


def replace_rows(connection, table, name, keys):
    """Delete the rows that match the keys, then add the new ones, in one transaction."""
    where = sql.SQL(" AND ").join(sql.SQL("{} = %s").format(sql.Identifier(key)) for key in keys)
    with connection.transaction():
        connection.execute(sql.SQL("DELETE FROM {} WHERE {}").format(sql.Identifier(name), where), list(keys.values()))
        add_rows(connection, table, name)


def save_db_model(connection, model, name):
    """Save a model in the database. A model with the same name is replaced."""
    buffer = BytesIO()
    joblib.dump(model, buffer)
    connection.execute(
        "INSERT INTO saved_models (name, model) VALUES (%s, %s) "
        "ON CONFLICT (name) DO UPDATE SET model = EXCLUDED.model, saved_at = CURRENT_TIMESTAMP",
        [name, buffer.getvalue()],
    )


def load_db_model(connection, name):
    """Read a model from the database. Only use a database that this project writes to."""
    row = connection.execute("SELECT model FROM saved_models WHERE name = %s", [name]).fetchone()
    if row is None:
        raise ValueError(f"no model named {name} in the database")
    return joblib.load(BytesIO(row[0]))


class FileStore:
    """The monthly run reads CSV files and writes parquet files on this computer."""

    def __init__(self, predictions=PREDICTIONS, monitoring=MONITORING, models=PROCESSED):
        self.predictions = predictions
        self.monitoring = monitoring
        self.models = models

    def load_model(self, name):
        return load_model(name, self.models)

    def save_model(self, model, name):
        save_model(model, name, self.models)

    def load_raw_tables(self):
        return {name: load_raw(name) for name in RAW_TABLES}

    def save_month(self, data, result, cutoff):
        save_table(result, f"predictions_{cutoff:%Y_%m_%d}", self.predictions)

    def load_predictions(self, cutoff):
        name = f"predictions_{cutoff:%Y_%m_%d}"
        if not (self.predictions / f"{name}.parquet").exists():
            return None
        return load_table(name, self.predictions)

    def save_drift(self, table, kind, cutoff):
        save_table(table, f"{kind}_{cutoff:%Y_%m_%d}", self.monitoring)

    def save_retention(self, table, cutoff):
        save_table(table, f"retention_{cutoff:%Y_%m_%d}", self.monitoring)

    def save_churn(self, result, cutoff):
        save_table(result, f"churn_{cutoff:%Y_%m_%d}", self.predictions)

    def load_churn(self, cutoff):
        name = f"churn_{cutoff:%Y_%m_%d}"
        if not (self.predictions / f"{name}.parquet").exists():
            return None
        return load_table(name, self.predictions)

    def save_churn_scores(self, scores, model_version, cutoff):
        row = {"model_version": model_version, "cutoff": cutoff.date(), **scores}
        save_table(pd.DataFrame([row]), f"churn_scores_{cutoff:%Y_%m_%d}", self.monitoring)

    def save_model_info(self, name, model_version, trained_until):
        pass

    def save_scores(self, scores, model_version, cutoff, months):
        pass

    def log_run(self, cutoff, status, customers=None, message=None):
        pass

    def log_retrain(self, row):
        pass


class DbStore:
    """The monthly run reads from and writes to the database. Needs an autocommit connection."""

    def __init__(self, connection):
        self.connection = connection

    def load_model(self, name):
        return load_db_model(self.connection, name)

    def save_model(self, model, name):
        save_db_model(self.connection, model, name)

    def load_raw_tables(self):
        return {name: load_db_table(self.connection, name) for name in RAW_TABLES}

    def save_month(self, data, result, cutoff):
        version = result["model_version"].iloc[0]
        with self.connection.transaction():
            replace_rows(self.connection, data, "customer_features", {"cutoff": cutoff.date()})
            replace_rows(self.connection, result, "predictions", {"cutoff": cutoff.date(), "model_version": version})

    def load_predictions(self, cutoff):
        rows = self.connection.execute(
            "SELECT customer_id, model_version, predicted_spend FROM predictions WHERE cutoff = %s", [cutoff.date()]
        ).fetchall()
        if not rows:
            return None
        return pd.DataFrame(rows, columns=["customer_id", "model_version", "predicted_spend"])

    def save_drift(self, table, kind, cutoff):
        table = table.assign(cutoff=cutoff.date(), kind=kind)
        replace_rows(self.connection, table, "drift_checks", {"cutoff": cutoff.date(), "kind": kind})

    def save_retention(self, table, cutoff):
        replace_rows(self.connection, table, "retention", {"cutoff": cutoff.date()})

    def save_churn(self, result, cutoff):
        replace_rows(self.connection, result, "churn_predictions", {"cutoff": cutoff.date()})

    def load_churn(self, cutoff):
        rows = self.connection.execute(
            "SELECT customer_id, model_version, churn_risk FROM churn_predictions WHERE cutoff = %s", [cutoff.date()]
        ).fetchall()
        if not rows:
            return None
        return pd.DataFrame(rows, columns=["customer_id", "model_version", "churn_risk"])

    def save_churn_scores(self, scores, model_version, cutoff):
        keys = {"model_version": model_version, "cutoff": cutoff.date()}
        replace_rows(self.connection, pd.DataFrame([{**keys, **scores}]), "churn_metrics", keys)

    def save_model_info(self, name, model_version, trained_until):
        """Keep the version and training date of a saved model, so the dashboard can show them."""
        self.connection.execute(
            "INSERT INTO model_info (name, model_version, trained_until, saved_at) "
            "SELECT name, %s, %s, saved_at FROM saved_models WHERE name = %s "
            "ON CONFLICT (name) DO UPDATE SET model_version = EXCLUDED.model_version, "
            "trained_until = EXCLUDED.trained_until, saved_at = EXCLUDED.saved_at",
            [model_version, trained_until.date(), name],
        )

    def save_scores(self, scores, model_version, cutoff, months):
        row = {key.lower(): value for key, value in scores.items()}
        keys = {"model_version": model_version, "cutoff": cutoff.date(), "months": months}
        replace_rows(self.connection, pd.DataFrame([{**keys, **row}]), "model_metrics", keys)

    def log_retrain(self, row):
        add_rows(self.connection, pd.DataFrame([row]), "retrain_runs")

    def log_run(self, cutoff, status, customers=None, message=None):
        self.connection.execute(
            "INSERT INTO pipeline_runs (cutoff, status, customers, message) VALUES (%s, %s, %s, %s)",
            [None if cutoff is None else cutoff.date(), status, customers, message],
        )
