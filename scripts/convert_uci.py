"""Convert the UCI Excel file to CSV without changing any values.

Excel is slow to read, so we do this once. Each sheet is read in its own process.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import openpyxl
import pandas as pd

UCI_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "uci"
EXCEL_FILE = UCI_DIR / "online_retail_II.xlsx"
SHEETS = ["Year 2009-2010", "Year 2010-2011"]


def read_sheet(sheet_name):
    workbook = openpyxl.load_workbook(EXCEL_FILE, read_only=True)
    rows = workbook[sheet_name].iter_rows(values_only=True)
    header = next(rows)
    table = pd.DataFrame(rows, columns=header)
    table["source_sheet"] = sheet_name
    return table


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        tables = list(pool.map(read_sheet, SHEETS))
    data = pd.concat(tables, ignore_index=True)
    data["Customer ID"] = data["Customer ID"].astype("Int64")
    data.to_csv(UCI_DIR / "online_retail_II.csv", index=False)
    print(f"Saved {len(data):,} rows")
