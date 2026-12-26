
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clv import io


def upload(connection, replace=False):
    """Returns False, and changes nothing, when the tables already have data."""
    io.create_tables(connection)
    if not replace and any(io.count_rows(connection, name) for name in io.RAW_TABLES):
        return False

    for name in io.RAW_TABLES:
        table = io.load_raw(name)
        io.empty_table(connection, name)
        io.add_rows(connection, table, name)
        if io.count_rows(connection, name) != len(table):
            raise ValueError(f"{name}: row count in the database does not match the file")
        print(f"{name}: {len(table):,} rows")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()

    with io.connect() as connection:
        if not upload(connection, args.replace):
            print("The tables already have data, nothing was changed. Use --replace to upload again.")


if __name__ == "__main__":
    main()
