"""Build the default-in-12-months label table (same definition as 04_downstream_tasks.ipynb).

One row per customer:
    user_id   the customer (the same id the events/profiles files use)
    eval_ts   the cut date: the model only sees events BEFORE it
    label     1 if any product reaches >= 90 days past due in the `horizon` months after
              the cut date, else 0

The label is read from the raw `product_snapshot` table (customer_id, snapshot_date,
days_delinquent). Two filters make the task honest:
  * customers with no event before the cut date are dropped (the model has nothing to read);
  * customers who were already >= 90 days past due before the cut are dropped, because
    their history already shows the answer (use --keep-prior-defaulters to keep them, which
    is what a plain "any snapshot in the window" label does).

Run from Data_Pipeline/:
    uv run python build_labels.py                       # defaults: cut 2026-06-01, 12 months
    uv run python build_labels.py --sweep               # also print positives for other cut dates
    uv run python build_labels.py --horizon-months 24   # more positives, longer wait
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from common import HERE, REPO


def newest_intake_output() -> Path | None:
    root = Path(os.environ.get("PIPELINE_RUNS_ROOT", HERE / "pipeline_runs"))
    candidates = [p for p in root.glob("*/intake/output/profiles.parquet") if (p.parent / "events.parquet").exists()]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=REPO / "10k_data 1", help="folder with the raw tables")
    p.add_argument("--profiles", type=Path, default=None,
                   help="profiles.parquet of the intake output (default: newest pipeline run)")
    p.add_argument("--cut-date", default="2026-06-01", help="eval_ts; history is cut here (YYYY-MM-DD)")
    p.add_argument("--horizon-months", type=int, default=12, help="how long after the cut a default counts")
    p.add_argument("--dpd-threshold", type=int, default=90, help="days past due that count as default")
    p.add_argument("--keep-prior-defaulters", action="store_true",
                   help="keep customers who were already >= threshold days past due before the cut")
    p.add_argument("--out", type=Path, default=None, help="output parquet (default: labels/default_<h>m_<cut>.parquet)")
    p.add_argument("--sweep", action="store_true", help="print positives for a few other cut dates, then continue")
    args = p.parse_args()

    profiles = args.profiles or newest_intake_output()
    if profiles is None or not profiles.exists():
        raise SystemExit("no profiles.parquet found; pass --profiles <intake output>/profiles.parquet")
    events = profiles.parent / "events.parquet"
    cut = pd.Timestamp(args.cut_date)
    out = args.out or HERE / "labels" / f"default_{args.horizon_months}m_{cut:%Y%m%d}.parquet"

    print(f"profiles : {profiles}\nraw tables: {args.source}")
    first = (pq.read_table(events, columns=["user_id", "ts"]).group_by("user_id").aggregate([("ts", "min")])
             .to_pandas().set_index("user_id")["ts_min"])
    all_users = pq.read_table(profiles, columns=["user_id"]).column("user_id").to_pylist()

    snap = (pds.dataset(str(args.source / "product_snapshot"), format="parquet")
            .to_table(columns=["customer_id", "snapshot_date", "days_delinquent"]).to_pandas())
    snap["snapshot_date"] = pd.to_datetime(snap["snapshot_date"])
    bad = snap[snap["days_delinquent"] >= args.dpd_threshold]

    def positives(cut_ts: pd.Timestamp, months: int) -> tuple[set[str], set[str]]:
        window = bad[(bad.snapshot_date >= cut_ts) & (bad.snapshot_date < cut_ts + pd.DateOffset(months=months))]
        return set(window.customer_id), set(bad[bad.snapshot_date < cut_ts].customer_id)

    if args.sweep:
        print("\ncut date    users w/ history  horizon  new defaulters  already defaulted")
        for c in ("2025-12-01", "2026-03-01", "2026-06-01", "2026-08-01", "2026-10-01"):
            ts = pd.Timestamp(c)
            have = {u for u, t in first.items() if t < ts}
            for months in (12, 24):
                pos, prior = positives(ts, months)
                print(f"{c}  {len(have):>16,}  {months:>5} m  {len((pos - prior) & have):>14}  {len(prior & have):>17}")
        print()

    pos, prior = positives(cut, args.horizon_months)
    has_history = {u for u in all_users if u in first.index and first[u] < cut}
    users = sorted(has_history if args.keep_prior_defaulters else has_history - prior)
    labels = [int(u in pos) for u in users]

    table = pa.table({
        "user_id": pa.array(users, pa.string()),
        "label": pa.array(labels, pa.int64()),
        "eval_ts": pa.array([cut.to_pydatetime()] * len(users), pa.timestamp("us")),
    })
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)

    n_pos = sum(labels)
    print(f"cut date {cut:%Y-%m-%d}, horizon {args.horizon_months} months, default = {args.dpd_threshold}+ days past due")
    print(f"  profiles                          : {len(all_users):,}")
    print(f"  dropped, no event before the cut  : {len(all_users) - len(has_history):,}")
    if not args.keep_prior_defaulters:
        print(f"  dropped, already defaulted before : {len(has_history & prior):,}")
    print(f"  label rows written                : {len(users):,}  ({n_pos} defaulters, {n_pos / max(1, len(users)):.2%})")
    print(f"  -> {out}")
    if n_pos < 60:
        print(f"\nWARNING: only {n_pos} positives. A 15% test split will hold about {round(n_pos * 0.15)}, so test "
              "metrics will be very noisy. A longer --horizon-months gives more positives.")


if __name__ == "__main__":
    main()
