"""Step 2 - Is any business logic making events / profiles less useful?

Each check below tests ONE suspicion and prints a number, so you can judge it
yourself. The checks, in the order they run:

  C1  token budget     every event is cut to 24 tokens (max_event_tokens). Fields
                       are written in ALPHABETICAL order, so the last fields of a
                       wide event are silently thrown away. Which ones?
  C2  constant fields  fields that have the same value ~always still cost one
                       token per event. How many tokens per event say nothing?
  C3  numbers as codes the mapping says "numeric", but pragmatiq decides on its own
                       (fewer than 256 distinct values -> category). Which amounts
                       end up as categories, losing "bigger/smaller"?
  C4  source labels    snapshot tables are given the source "transaction" or "app".
                       How many "transaction" events are not transactions?
  C5  profile leakage  profile attributes are the customer's state at the END of
                       the data (2028), but are kept when history is cut at the
                       label date (2027-10-01). Do any of them give away the label?
  C6  repeated txns    one card purchase arrives as an AUTHORIZATION and later a
                       POSTING. How often is the same transaction there twice?
  C7  app clicks       how much of the event stream is app clicks?
  C8  shared names     the same field name used by two tables with different meaning.

Run from the repo root (takes a few minutes, reads events.parquet in part):
    .venv/Scripts/python experiments/02_relevance_checks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MAPPING = ROOT / "configs" / "intake_mapping.yaml"
TOK_CONFIG = ROOT / "configs" / "pragmatiq_tokenizer.yaml"
TOKENIZER_JSON = ROOT / "outputs" / "pragmatiq" / "tok" / "tokenizer" / "tokenizer.json"

EVAL_TS = "2027-10-01"
ROW_GROUPS_TO_READ = 12       # of events.parquet (~1.5M events); enough for stable percentages


def header(code: str, title: str) -> None:
    print("\n" + "=" * 100)
    print(f"{code}  {title}")
    print("=" * 100)


def scan(table: str) -> pl.LazyFrame:
    return pl.scan_parquet(str(RAW / table / "*.parquet"))


def sample_events() -> tuple[pl.DataFrame, pl.DataFrame]:
    """A spread-out sample of events.parquet.

    Returns (events, long): one row per event (event, source), and one row per
    field (event, source, key, value) with fields in the order the tokenizer
    reads them.
    """
    f = pq.ParquetFile(str(PROCESSED / "events.parquet"))
    n = f.num_row_groups
    picks = sorted(set(np.linspace(0, n - 1, min(ROW_GROUPS_TO_READ, n)).astype(int)))
    t = f.read_row_groups(picks, columns=["source", "fields"]).combine_chunks()
    fields = t.column("fields").chunk(0)          # an Arrow MapArray
    offsets = fields.offsets.to_numpy()
    n_ev = len(offsets) - 1
    sources = pl.Series("source", t.column("source").chunk(0)).cast(pl.Categorical)
    events = pl.DataFrame({"event": np.arange(n_ev), "source": sources})
    event_of_value = np.repeat(np.arange(n_ev), np.diff(offsets))
    long = pl.DataFrame({
        "event": event_of_value,
        "key": pl.Series(fields.keys).cast(pl.Categorical),
        "value": pl.Series(fields.items),
    }).with_columns(pl.Series("source", sources.gather(event_of_value)))
    return events, long


# ---------------------------------------------------------------- C1 + C2

def check_token_budget(long: pl.DataFrame, cap: int) -> None:
    header("C1", f"token budget: events longer than {cap} tokens lose their LAST fields")
    # token 0 is the source; field i (counting from 1) is token i. Fields are
    # already in key (alphabetical) order in the file, as the tokenizer reads them.
    long = long.with_columns(pl.int_range(1, pl.len() + 1).over("event").alias("pos"))
    per_event = long.group_by("event", "source").agg(pl.len().alias("n_fields"))
    per_event = per_event.with_columns((pl.col("n_fields") + 1).alias("tokens"))

    print("tokens per event (source + fields), by source:")
    print(per_event.group_by("source").agg(
        pl.len().alias("events"),
        pl.col("tokens").mean().round(1).alias("mean_tokens"),
        pl.col("tokens").max().alias("max_tokens"),
        (pl.col("tokens") > cap).mean().mul(100).round(1).alias(f"pct_over_{cap}"),
    ).sort("source"))

    cut = long.filter(pl.col("pos") >= cap)      # pos >= cap means token index >= cap
    print(f"\nfields thrown away by the cap, and how often (share of that field's values):")
    seen = long.group_by("key").agg(pl.len().alias("values"))
    lost = cut.group_by("key").agg(pl.len().alias("lost")).join(seen, on="key")
    print(lost.with_columns((100 * pl.col("lost") / pl.col("values")).round(1)
                            .alias("pct_lost")).sort("pct_lost", descending=True))


def check_constant_fields(ev: pl.DataFrame, long: pl.DataFrame) -> None:
    header("C2", "constant fields: one token per event spent on a value that never changes")
    n_events = ev.group_by("source").agg(pl.len().alias("events"))
    top = (long.group_by("source", "key", "value").agg(pl.len().alias("n"))
               .sort("n", descending=True)
               .group_by("source", "key").agg(pl.col("value").first().alias("top_value"),
                                              pl.col("n").first().alias("top_n"),
                                              pl.col("n").sum().alias("values")))
    top = top.with_columns((100 * pl.col("top_n") / pl.col("values")).round(2)
                           .alias("pct_top_value"))
    const = top.filter(pl.col("pct_top_value") >= 99).join(n_events, on="source")
    const = const.with_columns((pl.col("values") / pl.col("events")).round(2)
                               .alias("tokens_per_event"))
    print(const.select("source", "key", "top_value", "pct_top_value", "tokens_per_event")
               .sort("source", "tokens_per_event", descending=[False, True]))
    print("\ntokens per event spent on these near-constant fields, by source:")
    print(const.group_by("source").agg(pl.col("tokens_per_event").sum().round(2)))


# ---------------------------------------------------------------- C3

def check_numbers_as_codes(mapping: dict) -> None:
    header("C3", "numbers as codes: the mapping says numeric, pragmatiq made it a category")
    if not TOKENIZER_JSON.exists():
        print(f"(skipped: no fitted tokenizer at {TOKENIZER_JSON})")
        return
    kind = json.loads(TOKENIZER_JSON.read_text(encoding="utf-8"))["field_kind"]
    declared = sorted({c for t in mapping["tables"].values()
                       for c in ((t.get("fields") or {}).get("numeric") or [])})
    print(f"{'field':30} {'mapping':10} pragmatiq")
    for c in declared:
        flag = "   <-- treated as a category" if kind.get(c) != "numeric" else ""
        print(f"{c:30} {'numeric':10} {kind.get(c, '(not seen)')}{flag}")
    # fields NOT declared numeric that are numbers by meaning
    print("\nnot declared numeric, but they are numbers (count of days, money, ...):")
    for c in ["days_delinquent", "dpd_at_action", "case_open_dpd", "instalments_missed_count",
              "number_of_instalments", "tenor_days", "interest_rate_pct"]:
        print(f"  {c:30} pragmatiq: {kind.get(c)}")


# ---------------------------------------------------------------- C4

def check_source_labels(mapping: dict) -> None:
    header("C4", "source labels: which tables hide behind each source name")
    rep = json.loads((PROCESSED / "output_report.json").read_text(encoding="utf-8"))
    rows = []
    for name, t in mapping["tables"].items():
        if t.get("source_name"):
            rows.append({"source": t["source_name"], "table": name, "shape": t["shape"],
                         "events": rep["reconciliation"][name]["events"]})
    df = pl.DataFrame(rows).sort("source", "events", descending=[False, True])
    df = df.with_columns((100 * pl.col("events") / pl.col("events").sum().over("source"))
                         .round(2).alias("pct_of_source"))
    print(df)


# ---------------------------------------------------------------- C5

def check_profile_leakage() -> None:
    header("C5", "profile leakage: do end-of-data profile attributes give away the label?")
    labels_dir = PROCESSED / "labels"
    prof = scan("customer_profile").collect()
    attrs = ["cust_segment", "is_cust_stat_clr_y_n", "kyc_status", "kyc_risk_rating",
             "employment_status", "income_band", "preferred_contact_channel",
             "marketing_consent", "home_currency", "residence_country"]

    # first: the two columns the mapping already drops, as a reference point
    print("reference - is_cust_stat_clr_y_n vs customer_is_active (dropped as churn leakage):")
    print(prof.group_by("is_cust_stat_clr_y_n", "customer_is_active").len()
              .sort("is_cust_stat_clr_y_n", "customer_is_active"))
    print("\nkyc_last_review_date after the label date (2027-10-01): "
          f"{prof.filter(pl.col('kyc_last_review_date') >= pl.lit(EVAL_TS).str.to_date()).height:,}"
          f" of {prof.height:,} customers (cut by pragmatiq, since it is a lifelong milestone)")

    for task in ["churn_6m", "default_12m", "fraud_12m"]:
        path = labels_dir / f"{task}.parquet"
        if not path.exists():
            continue
        lab = pl.read_parquet(path).join(prof, left_on="user_id", right_on="customer_id")
        base = lab["label"].mean()
        print(f"\n--- {task}: {lab.height:,} customers, base positive rate {base:.2%}")
        print("    values whose positive rate is >= 3x the base (and >= 20 customers):")
        for a in attrs:
            g = (lab.group_by(pl.col(a).cast(pl.String)).agg(pl.len().alias("n"),
                                                             pl.col("label").mean().alias("rate"))
                    .filter((pl.col("n") >= 20) & (pl.col("rate") >= 3 * base)))
            for v, n, r in g.iter_rows():
                print(f"    {a}={str(v):<20} n={n:<6} rate={r:.1%}  ({r / base:.1f}x base)")

    # is kyc_status a CAUSE of closing, or written AFTER the close? Compare it
    # for customers who were still open at the end vs. those who closed.
    print("\nkyc_status vs whether the relationship closed (any time in the data):")
    print(prof.with_columns(pl.col("relationship_close_date").is_not_null().alias("closed"))
              .group_by("kyc_status").agg(pl.len().alias("n"),
                                          pl.col("closed").mean().mul(100).round(1)
                                          .alias("pct_closed"))
              .sort("pct_closed", descending=True))
    closed = prof.filter(pl.col("relationship_close_date").is_not_null())
    print("for closed customers: was the last KYC review before or after the close date?")
    print(closed.with_columns(
        pl.when(pl.col("kyc_last_review_date").is_null()).then(pl.lit("no review date"))
          .when(pl.col("kyc_last_review_date") > pl.col("relationship_close_date"))
          .then(pl.lit("review AFTER close")).otherwise(pl.lit("review before close"))
          .alias("when")).group_by("kyc_status", "when").len().sort("kyc_status", "when"))


# ---------------------------------------------------------------- C6

def check_repeated_transactions() -> None:
    header("C6", "repeated transactions: the same purchase as several events")
    txn = scan("txn_event").select("record_type", "link_reference", "amount",
                                   "transaction_type").collect()
    per_ref = txn.group_by("link_reference").agg(pl.len().alias("rows"),
                                                 pl.col("record_type").sort().str.join("+")
                                                 .alias("types"),
                                                 pl.col("amount").n_unique().alias("amounts"))
    print(f"txn_event rows: {txn.height:,}   distinct link_reference: {per_ref.height:,}")
    print("how many rows share one link_reference (one real-world transaction?):")
    print(per_ref.group_by("rows").len().sort("rows"))
    print("most common record_type combinations:")
    print(per_ref.group_by("types").agg(pl.len().alias("n"),
                                        (pl.col("amounts") == 1).mean().round(3)
                                        .alias("same_amount_share"))
                 .sort("n", descending=True).head(8))
    dup_rows = per_ref.filter(pl.col("rows") > 1)["rows"].sum() - per_ref.filter(
        pl.col("rows") > 1).height
    print(f"extra events caused by repeats: {dup_rows:,} ({dup_rows / txn.height:.1%} of txn rows)")


# ---------------------------------------------------------------- C7

def check_app_clicks(ev: pl.DataFrame) -> None:
    header("C7", "app clicks: how much of each customer's history is clicks")
    rep = json.loads((PROCESSED / "output_report.json").read_text(encoding="utf-8"))
    total = rep["events_out"]
    for name, r in sorted(rep["reconciliation"].items(), key=lambda x: -x[1]["events"]):
        if r["events"]:
            print(f"  {name:28} {r['events']:>12,} events  {100 * r['events'] / total:5.1f}%")
    inter = scan("interaction_event").group_by("event_type").len().sort("len", descending=True) \
        .collect()
    inter = inter.with_columns((100 * pl.col("len") / pl.col("len").sum()).round(1).alias("pct"))
    print("\ninteraction_event by event_type (what the clicks are):")
    print(inter.head(12))
    n_sessions = scan("session").select(pl.len()).collect().item()
    logins = inter.filter(pl.col("event_type").is_in(["LOGIN_ATTEMPT", "LOGIN_SUCCESS", "LOGOUT"]))
    print(f"\nlogins: session table has {n_sessions:,} rows (one event per login), and the click "
          f"table repeats each login as {logins['len'].sum():,} more events:")
    print(logins)
    print("\nmax_events_per_user is 6,500 and keeps the MOST RECENT events; events per customer:")
    print(rep["events_per_customer"])


# ---------------------------------------------------------------- C8

def check_shared_names(mapping: dict) -> None:
    header("C8", "shared names: one field name, two tables, two meanings")
    owners: dict[str, list[str]] = {}
    for name in mapping["tables"]:
        cols = scan(name).collect_schema().names()
        for c in cols:
            owners.setdefault(c, []).append(name)
    raw_cols = pl.read_csv(Path(__file__).parent / "output" / "raw_columns.csv") \
        if (Path(__file__).parent / "output" / "raw_columns.csv").exists() else None
    for c, tabs in sorted(owners.items()):
        if len(tabs) < 2 or c.endswith("_id") or c in ("snapshot_date",):
            continue
        if raw_cols is not None:
            fieldy = raw_cols.filter((pl.col("column") == c)
                                     & pl.col("role").str.starts_with("FIELD"))
            if fieldy.height < 2:
                continue
            tops = " | ".join(f"{t}: {v[:45]}" for t, v in
                              fieldy.select("table", "top_values").iter_rows())
            print(f"  {c:20} {tops}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pl.Config.set_tbl_rows(60)
    pl.Config.set_fmt_str_lengths(60)
    pl.Config.set_tbl_width_chars(200)
    mapping = yaml.safe_load(MAPPING.read_text(encoding="utf-8"))
    cap = yaml.safe_load(TOK_CONFIG.read_text(encoding="utf-8"))["max_event_tokens"]

    ev, long = sample_events()
    print(f"events.parquet sample: {ev.height:,} events from {ROW_GROUPS_TO_READ} row groups")
    check_token_budget(long, cap)
    check_constant_fields(ev, long)
    del long
    check_numbers_as_codes(mapping)
    check_source_labels(mapping)
    check_profile_leakage()
    check_repeated_transactions()
    check_app_clicks(ev)
    check_shared_names(mapping)


if __name__ == "__main__":
    main()
