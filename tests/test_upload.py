"""Tests for the upload script. The database is replaced by a small stand-in."""

import sys
from pathlib import Path

import pandas as pd
import pytest

from clv import io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import upload_to_db

table = pd.DataFrame({"order_id": ["O1", "O2"], "coupon_code": ["SAVE,10", None]})


@pytest.fixture
def database(monkeypatch):
    rows = {name: 0 for name in io.RAW_TABLES}
    monkeypatch.setattr(io, "create_tables", lambda connection: None)
    monkeypatch.setattr(io, "count_rows", lambda connection, name: rows[name])
    monkeypatch.setattr(io, "empty_table", lambda connection, name: rows.update({name: 0}))
    monkeypatch.setattr(io, "add_rows", lambda connection, data, name: rows.update({name: rows[name] + len(data)}))
    monkeypatch.setattr(io, "load_raw", lambda name: table)
    return rows


def test_uploading_twice_makes_no_duplicates(database):
    assert upload_to_db.upload(None)
    assert not upload_to_db.upload(None)
    assert upload_to_db.upload(None, replace=True)
    assert set(database.values()) == {2}


def test_commas_and_missing_values_survive_the_csv_text():
    assert io.to_csv_text(table) == 'O1,"SAVE,10"\nO2,\n'


def test_missing_database_url_is_explained(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(io, "load_dotenv", lambda path: None)

    with pytest.raises(ValueError, match="DATABASE_URL"):
        io.connect()
