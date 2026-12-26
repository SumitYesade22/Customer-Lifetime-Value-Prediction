"""Tests for sql/schema.sql, run on SQLite so no server is needed."""

import sqlite3
from pathlib import Path

from clv import clean

schema = (Path(__file__).resolve().parents[1] / "sql" / "schema.sql").read_text()


def make_database():
    database = sqlite3.connect(":memory:")
    database.executescript(schema)
    return database


def columns_of(database, table):
    return {row[1] for row in database.execute(f"PRAGMA table_info({table})")}


def test_schema_can_run_twice():
    make_database().executescript(schema)


def test_tables_have_the_columns_cleaning_needs():
    database = make_database()

    for table, columns in clean.EXPECTED_COLUMNS.items():
        assert set(columns) <= columns_of(database, table), table
