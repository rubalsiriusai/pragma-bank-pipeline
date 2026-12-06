"""Step 1 - What is in the raw data, column by column?

For every one of the 12 raw tables in data/raw/ this prints, per column:

  role      what configs/intake_mapping.yaml does with it:
              ENTITY    the customer id (becomes user_id)
              TIME      the event time (becomes ts)
              LIFELONG  a profile milestone date (profiles.lifelong)
              PROFILE   a profile attribute (profiles.attributes)
              FIELD     an event field the model reads (events.fields)
              FIELD#    same, but treated as a number (bucketed)
              KEY       used only to join tables, not shown to the model
              dropped   thrown away
  null%     share of rows where the column is empty
  distinct  how many different values it has
  top       the most common values and their share

It also writes the same table to experiments/output/raw_columns.csv so you can
open it in Excel.

Run from the repo root:
    .venv/Scripts/python experiments/01_raw_columns.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MAPPING = ROOT / "configs" / "intake_mapping.yaml"
OUT = Path(__file__).resolve().parent / "output"

# the big tables are sampled so the script runs in about a minute;
# set to None to read every row
SAMPLE_ROWS = 2_000_000


def role_of(col: str, t: dict) -> str:
    """What the mapping does with one column of one table."""
    fields = t.get("fields", {}) or {}
    if t["shape"] == "dimension":
        if col == t.get("enrich_on"):
            return "KEY"
        return "FIELD" if col in fields.get("include", []) else "dropped"
    if col == t.get("entity"):
        return "ENTITY"
    if col == t.get("time"):
        return "TIME"
    if col in (t.get("lifelong") or []):
        return "LIFELONG"
    via = t.get("resolve_entity_via") or {}
    if col in (via.get("key"), t.get("snapshot_of")):
        return "KEY"
    if col in fields.get("drop", []):
        return "dropped"
    if t["shape"] == "entity_master":
        return "PROFILE"
    return "FIELD#" if col in fields.get("numeric", []) else "FIELD"


def profile_table(name: str, t: dict) -> pl.DataFrame:
    lf = pl.scan_parquet(str(RAW / name / "*.parquet"))
    n_total = lf.select(pl.len()).collect().item()
    df = lf.head(SAMPLE_ROWS).collect() if SAMPLE_ROWS else lf.collect()
    rows = []
    for col in df.columns:
        s = df.get_column(col)
        n = s.len()
        top = (s.drop_nulls().cast(pl.String).value_counts(sort=True).head(4))
        top_txt = ", ".join(f"{v}={c / n:.0%}" for v, c in top.iter_rows())
        rows.append({
            "table": name,
            "source": t.get("source_name") or ("profile" if t["shape"] == "entity_master"
                                               else "-"),
            "column": col,
            "dtype": str(s.dtype),
            "role": role_of(col, t),
            "null_pct": round(100 * s.null_count() / n, 1),
            "distinct": s.n_unique(),
            "top_values": top_txt[:120],
            "table_rows": n_total,
        })
    return pl.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")   # Windows console: polars draws tables in UTF-8
    mapping = yaml.safe_load(MAPPING.read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_fmt_str_lengths(70)
    pl.Config.set_tbl_width_chars(220)

    frames = []
    for name, t in mapping["tables"].items():
        prof = profile_table(name, t)
        frames.append(prof)
        print(f"\n=== {name}  ({prof['table_rows'][0]:,} rows, shape={t['shape']}, "
              f"source={prof['source'][0]})")
        print(prof.select("column", "role", "dtype", "null_pct", "distinct", "top_values"))

    allcols = pl.concat(frames)
    allcols.write_csv(OUT / "raw_columns.csv")
    print("\nrole counts:")
    print(allcols.group_by("role").len().sort("len", descending=True))
    print(f"\nwritten: {OUT / 'raw_columns.csv'}")


if __name__ == "__main__":
    main()
