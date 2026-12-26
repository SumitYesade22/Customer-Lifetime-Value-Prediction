"""Tests for clv.io. They use a temporary folder, not the real data."""

import pandas as pd

from clv import io

table = pd.DataFrame({"customer_id": ["C1", "C2"], "spend": [100.5, 200.0]})


def test_raw_csv_is_read(tmp_path):
    table.to_csv(tmp_path / "orders.csv", index=False)

    pd.testing.assert_frame_equal(io.load_raw("orders", tmp_path), table)


def test_table_comes_back_the_same(tmp_path):
    io.save_table(table, "sales", tmp_path)

    pd.testing.assert_frame_equal(io.load_table("sales", tmp_path), table)


def test_saving_twice_makes_no_duplicates(tmp_path):
    io.save_table(table, "sales", tmp_path)
    io.save_table(table, "sales", tmp_path)

    assert len(io.load_table("sales", tmp_path)) == 2


def test_json_and_model_come_back_the_same(tmp_path):
    features = ["orders_12m", "spend_12m"]
    io.save_json(features, "features", tmp_path)
    io.save_model({"features": features}, "model", tmp_path)

    assert io.load_json("features", tmp_path) == features
    assert io.load_model("model", tmp_path) == {"features": features}
