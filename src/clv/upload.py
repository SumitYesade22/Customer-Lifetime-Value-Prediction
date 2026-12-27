"""Check uploaded CSV files and add only the new rows to the database."""

import pandas as pd

from clv import clean, io

KEYS = {
    "customers": ["customer_id"],
    "products": ["product_id"],
    "orders": ["order_id"],
    "order_items": ["order_id"],
    "returns": ["return_id"],
    "support_tickets": ["ticket_id"],
    "calendar_events": ["event_name", "start_date", "region"],
}


def table_name(filename):
    """orders.csv and orders_2026_01.csv both belong to the orders table."""
    stem = filename.lower().removesuffix(".csv")
    for name in sorted(KEYS, key=len, reverse=True):
        if stem == name or stem.startswith(f"{name}_"):
            return name
    raise ValueError(f"{filename}: the file name must start with one of {', '.join(KEYS)}")


def new_rows(existing, uploaded, keys):
    """Rows whose ID is not in the database yet. Order lines are matched by order."""
    known = pd.MultiIndex.from_frame(existing[keys].astype(str))
    found = pd.MultiIndex.from_frame(uploaded[keys].astype(str))
    return uploaded[~found.isin(known)]


def read_files(files):
    """Turn (file name, file) pairs into one text table for each database table."""
    tables = {}
    for filename, content in files:
        name = table_name(filename)
        table = io.read_text_csv(content)
        tables[name] = pd.concat([tables[name], table]) if name in tables else table
    return tables


def find_new_rows(existing, uploaded, today):
    """The rows to add. Raises ValueError, so that nothing is added, when a check fails."""
    fresh = {}
    for name, table in uploaded.items():
        columns = list(existing[name].columns)
        clean.check(set(table.columns) == set(columns), f"{name}: the columns must be {', '.join(columns)}")
        clean.check(table[KEYS[name]].notna().all().all() or name == "calendar_events", f"{name}: a row has no ID")
        fresh[name] = new_rows(existing[name], table[columns], KEYS[name])

    combined = dict(existing)
    for name, rows in fresh.items():
        if len(rows):
            combined[name] = pd.concat([existing[name], io.parse_types(rows)], ignore_index=True)

    check_values(fresh, combined["products"], today)
    try:
        cleaned = clean.clean_all(combined)
        sales = clean.build_sales(cleaned)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"the files could not be read: {error}") from error
    clean.check(sales["date"].max() < today + pd.Timedelta(days=1), "a date is in the future")
    return fresh


def check_values(fresh, products, today):
    """Problems that cleaning would accept without saying anything."""
    for name, column in [("order_items", "quantity"), ("returns", "quantity")]:
        if name in fresh:
            values = pd.to_numeric(fresh[name][column], errors="coerce")
            clean.check((values > 0).all(), f"{name}: {column} must be above 0")
    for name, column in [("orders", "coupon_discount"), ("returns", "refund_amount")]:
        if name in fresh:
            values = pd.to_numeric(fresh[name][column], errors="coerce")
            clean.check((values >= 0).all(), f"{name}: {column} must be 0 or more")
    if "order_items" in fresh:
        unknown = set(fresh["order_items"]["product_id"]) - set(products["product_id"])
        clean.check(not unknown, f"order_items: unknown products {sorted(map(str, unknown))[:5]}")


def add_files(connection, files, today, save=True):
    """Check the files and, when asked, add the new rows. All of them are added or none."""
    uploaded = read_files(files)
    with connection.transaction():
        io.lock_uploads(connection)
        existing = {name: io.load_db_table(connection, name) for name in io.RAW_TABLES}
        fresh = find_new_rows(existing, uploaded, today)
        if save:
            for name, rows in fresh.items():
                if len(rows):
                    io.add_rows(connection, rows, name)

    return pd.DataFrame([
        {"table": name, "rows_in_files": len(uploaded[name]), "new_rows": len(rows)}
        for name, rows in fresh.items()
    ])
