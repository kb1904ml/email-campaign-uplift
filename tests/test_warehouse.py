import duckdb

import warehouse
from make_sample import make


def test_sample_builds_and_passes_tests(tmp_path):
    make(2000).to_csv(tmp_path / "hillstrom.csv", index=False)
    con = duckdb.connect()
    warehouse.build(con, tmp_path)
    assert warehouse.failing_tests(con) == {}
    areas = {r[0] for r in con.execute("SELECT DISTINCT area FROM hillstrom_customers").fetchall()}
    assert "Suburban" in areas and "Surburban" not in areas  # typo fixed


def test_tests_catch_bad_rows(tmp_path):
    d = make(500)
    d.loc[0, "spend"] = 50.0  # spend without a conversion
    d.loc[0, "conversion"] = 0
    d.to_csv(tmp_path / "hillstrom.csv", index=False)
    con = duckdb.connect()
    warehouse.build(con, tmp_path)
    assert "spend_matches_conversion" in warehouse.failing_tests(con)
