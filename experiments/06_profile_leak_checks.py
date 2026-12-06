"""Step 6 - Do kyc_status and is_cust_stat_clr_y_n leak the labels?

Both columns are profile attributes. The profile is ONE snapshot taken at the end
of the data (2028-10-13), it has no date per value, and pragmatiq never cuts profile
attributes at the label date (2027-10-01). So the model sees the 2028 value while
predicting what happens after 2027-10-01. The question for each column: was its
value already known on 2027-10-01, or was it written by what happened afterwards?

The column has no date, so each test checks it against tables that DO have dates:

  T1  label lift      how much more often the flagged group hits each label,
                      and how many positives that rests on
  T2  closing         does closing an account turn the column to its flagged value?
                      (if yes, the column records the churn outcome itself)
  T3  before / after  lift on dated events BEFORE vs AFTER the label date. A trait
                      that already existed predicts both about equally; a value
                      written by later events predicts "after" much more strongly
  T4  honest copy     is there a dated column that carries the honest part?
  T5  removal cost    how many label positives are in the flagged group at all

Flagged group: kyc_status = EXPIRED, and is_cust_stat_clr_y_n = N.
Fisher's exact test gives p (chance of a lift this large with no real link).

Run from the repo root (~10 s):
    .venv/Scripts/python experiments/06_profile_leak_checks.py > experiments/output/06_profile_leak_checks.txt
Explained in FEATURE_SELECTION.md.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import polars as pl
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LABELS = ROOT / "data" / "processed" / "labels"
EVAL = datetime(2027, 10, 1)
EVAL_D = EVAL.date()
TASKS = ["churn_6m", "default_12m", "fraud_12m"]

COLUMNS = {   # column -> (flagged value, short name)
    "kyc_status": ("EXPIRED", "EXPIRED"),
    "is_cust_stat_clr_y_n": ("N", "N"),
}


def header(code: str, title: str) -> None:
    print("\n" + "=" * 118)
    print(f"{code}  {title}")
    print("=" * 118)


def scan(table: str) -> pl.LazyFrame:
    return pl.scan_parquet(str(RAW / table / "*.parquet"))


def compare(title: str, df: pl.DataFrame, hit: str, name: str) -> None:
    """Print the rate of `hit` for the flagged group vs the rest, the lift and Fisher p."""
    g = df.group_by("F").agg(pl.len().alias("n"), pl.col(hit).sum().alias("k"))
    f = g.filter(pl.col("F")).row(0, named=True)
    r = g.filter(~pl.col("F")).row(0, named=True)
    rf, rr = 100 * f["k"] / f["n"], 100 * r["k"] / r["n"]
    _, p = fisher_exact([[f["k"], f["n"] - f["k"]], [r["k"], r["n"] - r["k"]]])
    lift = rf / rr if rr else float("inf")
    print(f"  {title:44} {name:>7} {f['k']:>4}/{f['n']:<5}={rf:6.2f}%   rest {r['k']:>4}/{r['n']:<5}"
          f"={rr:6.2f}%   lift {lift:5.1f}x   p={p:.2g}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pl.Config.set_tbl_width_chars(200)
    pl.Config.set_tbl_hide_dataframe_shape(True)

    prof = scan("customer_profile").select(
        pl.col("customer_id").alias("user_id"), "kyc_status", "is_cust_stat_clr_y_n",
        "kyc_risk_rating", "kyc_last_review_date", "relationship_close_date").collect()
    labels = {t: pl.read_parquet(LABELS / f"{t}.parquet") for t in TASKS}

    coll = scan("collections_case").select(pl.col("customer_id").alias("user_id"),
                                           pl.col("case_open_timestamp").alias("t")).collect()
    fraud = scan("fraud_case").select(pl.col("customer_id").alias("user_id"),
                                      pl.col("alert_timestamp").alias("t")).collect()

    def had(events: pl.DataFrame, before: bool, name: str) -> pl.DataFrame:
        cond = pl.col("t") < EVAL if before else pl.col("t") >= EVAL
        return events.filter(cond).select("user_id").unique().with_columns(pl.lit(True).alias(name))

    dated = (prof.select("user_id", "relationship_close_date")
             .join(had(coll, True, "coll_before"), on="user_id", how="left")
             .join(had(coll, False, "coll_after"), on="user_id", how="left")
             .join(had(fraud, True, "fraud_before"), on="user_id", how="left")
             .join(had(fraud, False, "fraud_after"), on="user_id", how="left")
             .with_columns(pl.col("coll_before", "coll_after", "fraud_before", "fraud_after")
                           .fill_null(False),
                           (pl.col("relationship_close_date") < EVAL_D).fill_null(False)
                           .alias("closed_before"),
                           (pl.col("relationship_close_date") >= EVAL_D).fill_null(False)
                           .alias("closed_after")))

    print(f"customers: {prof.height:,}   label date (eval_ts): {EVAL_D}   "
          "profile snapshot (as_of): 2028-10-13")
    print("\nvalue counts:")
    for col in COLUMNS:
        print(f"  {col}: " + ", ".join(f"{v}={c:,}" for v, c in
                                       prof[col].value_counts(sort=True).iter_rows()))

    for col, (val, name) in COLUMNS.items():
        flag = prof.select("user_id", (pl.col(col) == val).alias("F"))
        d = dated.join(flag, on="user_id")

        header(f"{col} = {val}", "")
        print("T1  label lift (customers in each label table)")
        for t in TASKS:
            compare(t, labels[t].join(flag, on="user_id"), "label", name)

        print("\nT2  does closing an account turn the column to its flagged value?")
        print(d.with_columns(pl.col("relationship_close_date").is_not_null().alias("closed"))
              .group_by("closed").agg(pl.len().alias("customers"),
                                      pl.col("F").sum().alias(f"n_{name}"),
                                      (100 * pl.col("F").mean()).round(1).alias(f"pct_{name}"))
              .sort("closed"))

        print("\nT3  lift on dated events BEFORE vs AFTER the label date")
        compare("account closed BEFORE", d, "closed_before", name)
        compare("account closed AFTER (open on the label date)",
                d.filter(~pl.col("closed_before")), "closed_after", name)
        compare("collections case BEFORE", d, "coll_before", name)
        compare("collections case AFTER (none before)",
                d.filter(~pl.col("coll_before")), "coll_after", name)
        compare("fraud alert BEFORE", d, "fraud_before", name)
        compare("fraud alert AFTER", d, "fraud_after", name)

        print("\nT5  label positives inside the flagged group (what dropping the column can cost)")
        for t in TASKS:
            lab = labels[t].join(flag, on="user_id")
            pos = int(lab["label"].sum())
            in_f = int(lab.filter(pl.col("F"))["label"].sum())
            print(f"  {t:12} {in_f:>4} of {pos:>4} positives ({100 * in_f / pos:4.1f}%)")

    header("T4", "the honest, dated copies")
    p = prof.with_columns((pl.col("kyc_status") == "EXPIRED").alias("EXPIRED"),
                          (pl.col("is_cust_stat_clr_y_n") == "N").alias("N"))
    late = (p.filter(pl.col("EXPIRED") & (pl.col("relationship_close_date") >= EVAL_D))
            .with_columns(((pl.col("relationship_close_date") - pl.col("kyc_last_review_date"))
                           .dt.total_days() / 365.25).alias("years_since_review")))
    print("kyc_status = EXPIRED, account closed AFTER the label date:")
    print(f"  customers: {late.height}   last KYC review > 3 years before closing: "
          f"{late.filter(pl.col('years_since_review') > 3).height}   "
          f"median years since review: {late['years_since_review'].median():.1f}")
    print("  -> kyc_last_review_date (a dated milestone, cut at the label date) carries this honestly.")

    print("\nis_cust_stat_clr_y_n = N, what it is made of (both of these are also undated):")
    print(p.group_by("N").agg(
        pl.len().alias("customers"),
        (100 * (pl.col("kyc_status") == "UNDER_REVIEW").mean()).round(1).alias("pct_kyc_under_review"),
        (100 * pl.col("kyc_risk_rating").is_in(["MEDIUM", "HIGH"]).mean()).round(1)
        .alias("pct_risk_medium_high"),
        (100 * (pl.col("kyc_last_review_date") >= EVAL_D).mean()).round(1)
        .alias("pct_last_review_after_eval"),
    ).sort("N"))
    n = p.filter(pl.col("N"))
    expl = n.filter((pl.col("kyc_status") == "UNDER_REVIEW")
                    | pl.col("kyc_risk_rating").is_in(["MEDIUM", "HIGH"]))
    print(f"  N customers who are KYC under review or risk MEDIUM/HIGH: {expl.height}/{n.height}")
    print(f"  UNDER_REVIEW customers who are N: "
          f"{p.filter((pl.col('kyc_status') == 'UNDER_REVIEW') & pl.col('N')).height}/"
          f"{p.filter(pl.col('kyc_status') == 'UNDER_REVIEW').height}")


if __name__ == "__main__":
    main()
