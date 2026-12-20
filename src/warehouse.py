"""Load the raw CSVs into DuckDB, build the SQL models and run the data tests.

    python src/warehouse.py              # Hillstrom only (seconds)
    python src/warehouse.py --criteo     # also the 14M-row Criteo table (about a minute)
"""
import argparse
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "campaign.duckdb"
RAW = {"raw_hillstrom": "hillstrom.csv", "raw_criteo": "criteo-uplift-v2.1.csv.gz"}


def build(con: duckdb.DuckDBPyConnection, data_dir: Path, criteo: bool = False) -> None:
    tables = {t: f for t, f in RAW.items() if criteo or t != "raw_criteo"}
    missing = [f for f in tables.values() if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing from {data_dir}: {', '.join(missing)}")
    for table, file in tables.items():
        con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_csv(?, header = true)",
                    [str(data_dir / file)])
    for model in sorted((ROOT / "sql/models").glob("*.sql")):
        if criteo or "criteo" not in model.stem:
            con.execute(model.read_text(encoding="utf-8"))


def failing_tests(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Return {test name: failing rows} for tests whose tables exist and fail."""
    existing = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    failures = {}
    for test in sorted((ROOT / "sql/tests").glob("*.sql")):
        if test.stem.startswith("criteo") and "criteo" not in existing:
            continue
        n = len(con.execute(test.read_text(encoding="utf-8")).fetchall())
        if n:
            failures[test.stem] = n
    return failures


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--db", type=Path, default=DB)
    p.add_argument("--criteo", action="store_true")
    a = p.parse_args()
    con = duckdb.connect(str(a.db))
    build(con, a.data, a.criteo)
    failures = failing_tests(con)
    print("data tests:", "all passed" if not failures else failures)
    raise SystemExit(1 if failures else 0)
