"""Cut a small copy of the raw tables for testing intake changes quickly.

Keeps every Nth customer (about 400 by default) in every table, so the fixture
has the same 12 tables, the same columns and the same shapes as the real data,
and an intake run on it takes seconds instead of minutes. Used by
scripts/check_intake_identity.py to prove a code change leaves the output
byte-identical.

  * every table keeps 5 files (like data/raw), and the two big tables are
    written in several small row groups, so chunking across files and row
    groups is exercised;
  * child tables (fraud/collections snapshots) keep the rows whose parent is
    kept, plus a few orphans whose parent does not exist (dropped as "no
    matching parent");
  * merchant is a dimension table, so it is kept whole;
  * --edge also writes a zero-row file and a file missing a column into
    txn_event, and rows with no customer id, to cover the awkward cases.

The output folder is under data/, which git ignores: it holds real rows.

Run from the repo root:
    .venv/Scripts/python scripts/make_intake_fixture.py                 # -> data/fixture/raw
    .venv/Scripts/python scripts/make_intake_fixture.py --edge --out data/fixture_edge/raw
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
FILES_PER_TABLE = 5
SMALL_ROW_GROUP = 5_000          # rows per row group for the big tables
BIG_TABLES = ("txn_event", "interaction_event")
CHILDREN = {"fraud_case_snapshot": ("fraud_case", "alert_id"),
            "collections_case_snapshot": ("collections_case", "collection_case_id")}


def write_split(df: pl.DataFrame, folder: Path, row_group: int | None) -> None:
    """Write ``df`` as FILES_PER_TABLE contiguous parquet files."""
    folder.mkdir(parents=True, exist_ok=True)
    n = df.height
    for i in range(FILES_PER_TABLE):
        a, b = i * n // FILES_PER_TABLE, (i + 1) * n // FILES_PER_TABLE
        part = df.slice(a, b - a)
        pq.write_table(part.to_arrow(), folder / f"part-{i:02d}.parquet",
                       row_group_size=row_group or max(part.height, 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "fixture" / "raw")
    ap.add_argument("--every", type=int, default=25, help="keep every Nth customer")
    ap.add_argument("--edge", action="store_true", help="add awkward files and rows")
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    scan = lambda t: pl.scan_parquet(str(args.raw / t / "*.parquet"))   # noqa: E731

    ids = scan("customer_profile").select("customer_id").collect()["customer_id"].sort()
    keep = ids.gather_every(args.every)
    print(f"keeping {keep.len()} of {ids.len()} customers (every {args.every}th)")

    tables = sorted(p.name for p in args.raw.iterdir() if p.is_dir())
    kept: dict[str, pl.DataFrame] = {}
    for t in tables:
        if t == "merchant" or t in CHILDREN:
            continue
        kept[t] = scan(t).filter(pl.col("customer_id").is_in(keep.implode())).collect()

    for child, (parent, key) in CHILDREN.items():
        lf = scan(child)
        mine = lf.filter(pl.col(key).is_in(kept[parent][key].implode())).collect()
        parents = scan(parent).select(key).collect()[key]
        orphans = lf.filter(~pl.col(key).is_in(parents.implode())).head(3).collect()
        if orphans.height == 0:   # none in the data: make three
            orphans = mine.head(3).with_columns(pl.lit("ORPHAN-KEY").alias(key))
        kept[child] = pl.concat([mine, orphans])
    kept["merchant"] = scan("merchant").collect()

    if args.edge:
        txn = kept["txn_event"]
        kept["txn_event"] = pl.concat(
            [txn, txn.head(4).with_columns(pl.lit(None, dtype=pl.String).alias("customer_id"))])

    for t, df in kept.items():
        rg = SMALL_ROW_GROUP if t in BIG_TABLES else None
        if t == "merchant":
            args.out.joinpath(t).mkdir(parents=True)
            pq.write_table(df.to_arrow(), args.out / t / "part-00.parquet")
        else:
            write_split(df, args.out / t, rg)
        print(f"  {t:28} {df.height:>9,} rows")

    if args.edge:
        folder = args.out / "txn_event"
        txn = kept["txn_event"]
        pq.write_table(txn.head(0).to_arrow(), folder / "part-05-empty.parquet")
        pq.write_table(txn.tail(50).drop("decline_category").to_arrow(),
                       folder / "part-06-missing-column.parquet")
        print("  edge: empty file, file missing decline_category, 4 rows with no customer id")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
