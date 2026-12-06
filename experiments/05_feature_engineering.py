"""Step 5 - Data leaks, and features worth engineering.

Part 0 - LOOK AT THE DATA: one real customer followed through all 12 raw tables
(5 rows each, every column, with what the mapping does to each column), then the
same customer's profile and events after intake.

Part A - LEAKS: information from AFTER the label date (2027-10-01) that reaches
the model. Each check prints the raw table behind the decision.
  A1  kyc_status            the profile value, and how it lines up with closing
  A2  is_cust_stat_clr_y_n  the same for the "customer status clear" flag
  A3  EXPIRED, honest or not   was the KYC already expired on the label date?
  A4  every profile value   scan all profile attributes against all 3 labels
  A5  pretraining           how much of the "future" the pretrained model reads

Part B - FEATURE ENGINEERING: things the model cannot see well today, each with
a number saying how much it is worth.
  B1  credit utilization    balance / limit: a classic default signal, but the two
                            values are almost never in the same event
  B2  product age           open_date is dropped; how old a product is matters
  B3  repeated events       authorisation + posting, login clicks + session
  B4  near-constant fields  tokens spent on values that never change
  B5  numbers as codes      amounts the tokenizer turns into unordered categories

The rule every engineered feature must follow: it is computed only from the
event's own row, or from the same customer's EARLIER rows. Never from later ones,
and never from the label.

Run from the repo root (~3 min):
    .venv/Scripts/python experiments/05_feature_engineering.py > experiments/output/05_feature_engineering.txt
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import yaml

warnings.filterwarnings("ignore", category=DeprecationWarning)   # polars cut/qcut renames

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MAPPING = ROOT / "configs" / "intake_mapping.yaml"
TOKENIZER_JSON = ROOT / "outputs" / "pragmatiq" / "tok" / "tokenizer" / "tokenizer.json"

EVAL = dt.datetime(2027, 10, 1)          # the label date (eval_ts in data/processed/labels)
TASKS = ["churn_6m", "default_12m", "fraud_12m"]


def header(code: str, title: str) -> None:
    print("\n" + "=" * 100)
    print(f"{code}  {title}")
    print("=" * 100)


def raw(table: str) -> pl.LazyFrame:
    return pl.scan_parquet(str(RAW / table / "*.parquet"))


def labels() -> dict[str, pl.DataFrame]:
    return {t: pl.read_parquet(PROCESSED / "labels" / f"{t}.parquet")
               .rename({"user_id": "customer_id"}) for t in TASKS}


def lift(lab: pl.DataFrame, feature: pl.DataFrame, by: str) -> pl.DataFrame:
    """Positive rate of the label for each value of `by`, and how many times the
    normal rate that is (x_normal). 1.0 = no signal; 3+ = strong."""
    j = lab.join(feature, on="customer_id")
    base = j["label"].mean()
    return (j.group_by(by).agg(pl.len().alias("customers"),
                               pl.col("label").sum().alias("positives"),
                               pl.col("label").mean().mul(100).round(2).alias("rate_pct"))
             .with_columns((pl.col("rate_pct") / (100 * base)).round(1).alias("x_normal"))
             .sort(by))


# =============================================================== PART 0 - LOOK

ROLE_HELP = """role = what configs/intake_mapping.yaml does with the column:
  ENTITY   the customer id -> user_id          TIME     the event time -> ts
  PROFILE  a profile attribute                 LIFELONG a dated profile milestone
  FIELD    an event field the model reads      FIELD#   same, read as a number
  KEY      only used to join tables            dropped  thrown away"""


def role_of(col: str, t: dict) -> str:
    """What the mapping does with one column of one table (same as 01_raw_columns.py)."""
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


def sideways(df: pl.DataFrame, t: dict | None = None, width: int = 26) -> pl.DataFrame:
    """Turn rows into columns: one line per column name, one column per row.
    Tables with 38 columns are unreadable the normal way; this way every column fits."""
    if df.height == 0:
        return pl.DataFrame({"column": ["(no rows for this customer)"]})
    s = df.select(pl.all().cast(pl.String).fill_null("·").str.slice(0, width))
    out = s.transpose(include_header=True, header_name="column",
                      column_names=[f"row {i + 1}" for i in range(s.height)])
    if t is not None:
        out = out.insert_column(1, pl.Series("role", [role_of(c, t) for c in df.columns]))
    return out


def as_dict(m) -> dict:
    """A parquet map value as a dict (polars versions hand it back as a dict or as
    a list of {key, value} structs)."""
    if isinstance(m, dict):
        return m
    return {kv["key"]: kv["value"] for kv in m}


def pick_customer(lab: dict) -> str:
    """A customer who appears in as many tables as possible (has a fraud case, a
    collections case and a credit card), so every table has rows to show."""
    fraud = raw("fraud_case").select("customer_id").unique().collect()
    coll = raw("collections_case").select("customer_id").unique().collect()
    cards = (raw("product_snapshot").filter(pl.col("product_type") == "CREDIT_CARD")
             .select("customer_id").unique().collect())
    both = fraud.join(coll, on="customer_id").join(cards, on="customer_id")
    return sorted(both["customer_id"].to_list())[0]


def part0_look(mapping: dict, lab: dict) -> None:
    cid = pick_customer(lab)
    header("P0", f"look at the data: one customer ({cid}) through every table")
    print(f"""Every table is printed SIDEWAYS: each line is one column, each 'row N' is one
row of the table (first 5 rows of this customer, by time). '·' = empty.
{ROLE_HELP}""")
    tables = mapping["tables"]
    rows_of: dict[str, pl.DataFrame] = {}
    order = ["customer_profile", "txn_event", "merchant", "product_snapshot", "product_event",
             "session", "interaction_event", "customer_snapshot", "fraud_case",
             "fraud_case_snapshot", "collections_case", "collections_case_snapshot"]
    for name in order:
        t = tables[name]
        lf = raw(name)
        if t["shape"] == "dimension":                       # merchant: the ones this customer used
            ids = rows_of["txn_event"]["merchant_id"].drop_nulls().unique()
            df = lf.filter(pl.col(t["enrich_on"]).is_in(ids.to_list())).head(5).collect()
            how = f"merchants this customer's transactions point to (joined on {t['enrich_on']})"
        elif t["shape"] == "child_of_event":                # no customer_id: reach it via the parent
            via = t["resolve_entity_via"]
            keys = raw(via["parent"]).filter(pl.col("customer_id") == cid) \
                .select(via["key"]).collect()[via["key"]]
            df = (lf.filter(pl.col(via["key"]).is_in(keys.to_list()))
                    .sort(t["time"]).head(5).collect())
            how = f"no customer_id column: found through {via['parent']}.{via['key']}"
        else:
            q = lf.filter(pl.col("customer_id") == cid)
            if t.get("time"):
                q = q.sort(t["time"])
            df = q.head(5).collect()
            how = {"entity_master": "one row per customer -> the profile",
                   "event_stream": "every row -> one event",
                   "periodic_snapshot": "one row per snapshot -> an event with only the "
                                        "changed fields"}[t["shape"]]
        rows_of[name] = df
        n_all = lf.select(pl.len()).collect().item()
        print(f"\n--- {name}   [{t['shape']}, source={t.get('source_name', '-')}]  "
              f"{n_all:,} rows in total.  {how}")
        print(sideways(df, t))

    # ---- what intake made of it
    print(f"\n--- profiles.parquet: the same customer AFTER intake")
    prof = pl.read_parquet(PROCESSED / "profiles.parquet").filter(pl.col("user_id") == cid)
    if prof.height:
        r = prof.row(0, named=True)
        print(f"  user_id {r['user_id']}   as_of {r['as_of']}")
        print("  attributes (profile columns, no date, NOT cut at the label date):")
        for k, v in as_dict(r["attributes"]).items():
            print(f"    {k:28} {v}")
        print("  lifelong (dated milestones, cut at the label date):")
        for item in r["lifelong"]:
            print(f"    {item['key']:28} {item['ts']}")

    print(f"\n--- events.parquet: the same customer AFTER intake, first 5 events of each source")
    print("    (sideways: each line is one key of the `fields` map; '·' = not in that event)")
    ev = (pl.scan_parquet(str(PROCESSED / "events.parquet"))
            .filter(pl.col("user_id") == cid).collect())
    print(f"    this customer has {ev.height:,} events: "
          + ", ".join(f"{s} {n:,}" for s, n in ev.group_by("source").len().sort("source").iter_rows()))
    for src in sorted(ev["source"].unique()):
        sub = ev.filter(pl.col("source") == src).sort("ts").head(5)
        recs = [as_dict(f) for f in sub["fields"].to_list()]
        keys = sorted({k for rec in recs for k in rec})
        table = {"key": ["ts", *keys]}
        for i, (ts, rec) in enumerate(zip(sub["ts"], recs)):
            table[f"event {i + 1}"] = [str(ts)[:19]] + [str(rec.get(k, "·"))[:24] for k in keys]
        print(f"\n  source = {src}")
        print(pl.DataFrame(table))


# =============================================================== PART A - LEAKS

def a1_kyc_status(prof: pl.DataFrame, lab: dict) -> None:
    header("A1", "kyc_status - is the customer's identity check (KYC) up to date?")
    print("""The profile has NO date: every value is the bank's state at the END of the data
(2028-09). Events are cut at 2027-10-01, profile attributes are not.""")
    print("\nraw rows (a few customers):")
    print(prof.select("customer_id", "kyc_status", "is_cust_stat_clr_y_n", "customer_is_active",
                      "relationship_close_date", "kyc_last_review_date")
              .filter(pl.col("kyc_status").is_in(["EXPIRED", "UNDER_REVIEW"])).head(6))
    print("\nkyc_status against closing (any time in the data):")
    print(prof.group_by("kyc_status").agg(
        pl.len().alias("customers"),
        pl.col("relationship_close_date").is_not_null().mean().mul(100).round(1)
          .alias("pct_closed"),
        (~pl.col("customer_is_active")).sum().alias("now_inactive"))
        .sort("customers", descending=True))
    print("\nkyc_status against the churn_6m label (closes within 6 months of 2027-10-01):")
    print(lift(lab["churn_6m"], prof, "kyc_status"))


def a2_status_clear(prof: pl.DataFrame, lab: dict) -> None:
    header("A2", "is_cust_stat_clr_y_n - is the customer's status 'clear' (Y) or not (N)?")
    print("""What N means, read from the data: it goes with KYC UNDER_REVIEW (52 of the 60
under-review customers are N), a higher KYC risk rating, and more collections
cases. So N is "the bank has an open problem with this customer" - and like
kyc_status it is the END-of-data value, so the problem may have started AFTER
2027-10-01, i.e. inside the window we are trying to predict.""")
    coll = raw("collections_case").group_by("customer_id").agg(
        pl.col("case_open_timestamp").min().alias("first_coll")).collect()
    p = prof.join(coll, on="customer_id", how="left")
    print("\nN vs Y side by side:")
    print(p.group_by("is_cust_stat_clr_y_n").agg(
        pl.len().alias("customers"),
        (pl.col("kyc_status") == "UNDER_REVIEW").mean().mul(100).round(1).alias("pct_kyc_review"),
        (pl.col("kyc_risk_rating") != "LOW").mean().mul(100).round(1).alias("pct_risk_not_low"),
        pl.col("first_coll").is_not_null().mean().mul(100).round(1).alias("pct_collections"),
        pl.col("relationship_close_date").is_not_null().mean().mul(100).round(1)
          .alias("pct_closed")).sort("is_cust_stat_clr_y_n"))
    print("\ncross-table with kyc_status:")
    print(prof.group_by("kyc_status", "is_cust_stat_clr_y_n").len()
              .sort("kyc_status", "is_cust_stat_clr_y_n"))
    for t in TASKS:
        print(f"\nagainst {t}:")
        print(lift(lab[t], prof, "is_cust_stat_clr_y_n"))


def a3_expired_honest(prof: pl.DataFrame) -> None:
    header("A3", "EXPIRED: was the KYC already expired on 2027-10-01 (honest) or did it expire later?")
    print("""We cannot know for sure: the column has no date. A hint is the last KYC review:
reviews are typically renewed every 1-3 years, so a review more than 3 years
before the label date suggests the KYC was already stale then.""")
    e = prof.filter(pl.col("kyc_status") == "EXPIRED").with_columns(
        pl.when(pl.col("relationship_close_date").is_null()).then(pl.lit("3 never closed"))
          .when(pl.col("relationship_close_date") < EVAL.date()).then(pl.lit("1 closed BEFORE label date"))
          .otherwise(pl.lit("2 closed AFTER label date")).alias("closing"),
        ((pl.lit(EVAL.date()) - pl.col("kyc_last_review_date")).dt.total_days() / 365)
          .alias("years_since_review"))
    print(e.group_by("closing").agg(
        pl.len().alias("customers"),
        (pl.col("years_since_review") > 3).sum().alias("review_3y_plus_before_label"),
        pl.col("years_since_review").median().round(1).alias("median_years_since_review"))
        .sort("closing"))
    print("""Read it as: customers who closed BEFORE the label date are not in the churn label
population at all (they were already gone). For those who closed AFTER, the
review date is the honest version of the same signal - and kyc_last_review_date
is a dated milestone, which pragmatiq DOES cut at the label date.""")


def a4_profile_scan(prof: pl.DataFrame, lab: dict) -> None:
    header("A4", "scan: every profile attribute value with >= 3x the normal rate (>= 20 customers)")
    attrs = [c for c in prof.columns if c not in (
        "customer_id", "relationship_open_date", "acc_cre_ts", "kyc_last_review_date",
        "customer_is_active", "relationship_close_date")]
    rows = []
    for t in TASKS:
        j = lab[t].join(prof, on="customer_id")
        base = j["label"].mean()
        for a in attrs:
            g = (j.group_by(pl.col(a).cast(pl.String).alias("value"))
                  .agg(pl.len().alias("n"), pl.col("label").mean().alias("rate"))
                  .filter((pl.col("n") >= 20) & (pl.col("rate") >= 3 * base)))
            for v, n, r in g.iter_rows():
                rows.append({"label": t, "attribute": a, "value": v, "customers": n,
                             "rate_pct": round(100 * r, 2), "x_normal": round(r / base, 1)})
    print(pl.DataFrame(rows).sort("label", "x_normal", descending=[False, True])
          if rows else "none")
    print("(the two dropped columns, customer_is_active and relationship_close_date, are left "
          "out: they ARE the churn answer)")


def a5_pretraining(lab: dict) -> None:
    header("A5", "pretraining reads the whole history - including the label window")
    print("""The probe cuts each customer's history at 2027-10-01 before embedding. But
pretraining (pragmatiq pretrain) has no cut: it learns from every event up to
2028-09-30, for the SAME customers the probe then scores. No labels are used, so
it is not direct cheating, but the model has already seen how these customers'
stories end. Numbers:""")
    ev = pl.scan_parquet(str(PROCESSED / "events.parquet")).select("user_id", "ts", "source")
    tot = ev.select(pl.len().alias("events"),
                    (pl.col("ts") >= EVAL).sum().alias("after_label_date")).collect()
    n, after = tot.row(0)
    print(f"\n  events in events.parquet:         {n:>12,}")
    print(f"  dated on/after 2027-10-01:        {after:>12,}  ({after / n:.1%})  "
          "<- pretraining reads these; the probe never does")
    late = (ev.filter(pl.col("ts") >= EVAL).group_by("user_id", "source").len()
              .collect().rename({"user_id": "customer_id"}))
    print("\n  positive customers whose label-window behaviour is in the pretraining data:")
    for t in TASKS:
        pos = lab[t].filter(pl.col("label") == 1).select("customer_id")
        comm = late.filter(pl.col("source") == "communication").select("customer_id").unique()
        anyl = late.select("customer_id").unique()
        print(f"    {t:12} positives {pos.height:>4}   with ANY event after the date: "
              f"{pos.join(anyl, on='customer_id').height:>4}   with a fraud/collections "
              f"event after it: {pos.join(comm, on='customer_id').height:>4}")
    print("""
  For default and fraud this is the worst case: the label IS "a collections /
  fraud case opens in the window", and that very case is an event pretraining
  reads. The model learned from the answer's own event, then is asked to predict it.

  Fix (later): pretrain on history cut at 2027-10-01, or keep the probe customers
  out of pretraining. Then the probe AUC measures real forecasting.""")


# =============================================================== PART B - FEATURES

def b1_utilization(lab: dict) -> None:
    header("B1", "credit utilization = current_balance / credit_limit (credit cards)")
    print("""Banks' strongest single default signal. In our data the model can only build it
if the balance AND the limit are in the same event - check how often that is:""")
    f = pq.ParquetFile(str(PROCESSED / "events.parquet"))
    picks = sorted(set(np.linspace(0, f.num_row_groups - 1, 12).astype(int)))
    t = f.read_row_groups(picks, columns=["fields"]).combine_chunks()
    m = t.column("fields").chunk(0)
    off = m.offsets.to_numpy()
    long = pl.DataFrame({"event": np.repeat(np.arange(len(off) - 1), np.diff(off)),
                         "key": pl.Series(m.keys)})
    g = (long.group_by("event").agg((pl.col("key") == "current_balance").any().alias("bal"),
                                    (pl.col("key") == "credit_limit").any().alias("lim"),
                                    (pl.col("key") == "product_type").any().alias("ptype"))
             .filter(pl.col("bal")))
    print(g.select(pl.len().alias("sampled_balance_events"),
                   pl.col("lim").mean().mul(100).round(1).alias("pct_with_credit_limit"),
                   pl.col("ptype").mean().mul(100).round(1).alias("pct_with_product_type")))
    print("""Why so low: product_snapshot is emitted "changes_only" - a field is written only
when it changed. The limit rarely changes, so it is missing from ~94% of balance
events; even product_type (which product the balance belongs to) is missing.""")

    ps = (raw("product_snapshot")
          .filter((pl.col("product_type") == "CREDIT_CARD") & (pl.col("snapshot_date") < EVAL.date()))
          .sort("snapshot_date").group_by("product_id").agg(pl.all().last()).collect()
          .with_columns((pl.col("current_balance").cast(pl.Float64)
                         / pl.col("credit_limit").cast(pl.Float64)).alias("util")))
    cust = ps.group_by("customer_id").agg(pl.col("util").max()).with_columns(
        pl.col("util").cut([0.1, 0.3, 0.5, 0.7, 0.9, 1.0]).alias("utilization"))
    print("\nhighest card utilization on the last snapshot BEFORE 2027-10-01 (leak-free):")
    for t in ["default_12m", "churn_6m"]:
        print(f"against {t}:")
        print(lift(lab[t], cust, "utilization"))
    print("""-> Engineer: write `utilization` (and keep product_type + credit_limit) on every
product_snapshot event, i.e. "carry the context" fields even when unchanged.""")


def b2_product_age(lab: dict) -> None:
    header("B2", "product age = snapshot_date - open_date (open_date is dropped today)")
    ps = (raw("product_snapshot").filter(pl.col("snapshot_date") < EVAL.date())
          .sort("snapshot_date").group_by("product_id").agg(pl.all().last()).collect()
          .with_columns(((pl.lit(EVAL.date()) - pl.col("open_date")).dt.total_days() / 365)
                        .alias("age_years")))
    cust = ps.group_by("customer_id").agg(pl.col("age_years").min().alias("newest")).with_columns(
        pl.col("newest").cut([0.5, 1, 2, 3, 5]).alias("newest_product_age_years"))
    for t in ["default_12m", "churn_6m"]:
        print(f"against {t}:")
        print(lift(lab[t], cust, "newest_product_age_years"))
    print("""-> Engineer: `product_age_days` on product_snapshot events. It is known at the
snapshot date, so it is leak-free (unlike close_date, which must stay dropped).""")


def b3_repeats() -> None:
    header("B3", "repeated events: the same real-world thing written several times")
    txn = raw("txn_event").select("link_reference", "record_type", "amount", "decision").collect()
    pairs = (txn.group_by("link_reference").agg(
        (pl.col("record_type") == "AUTHORIZATION").sum().alias("auth"),
        (pl.col("record_type") == "POSTING").sum().alias("post"),
        pl.col("amount").n_unique().alias("amounts"),
        (pl.col("decision") == "DECLINED").any().alias("declined")))
    redundant = pairs.filter((pl.col("auth") >= 1) & (pl.col("post") >= 1)
                             & (pl.col("amounts") == 1) & ~pl.col("declined"))
    print(f"txn_event rows {txn.height:,}; approved authorisations followed by a posting of the "
          f"same amount: {redundant['auth'].sum():,}  <- droppable, the posting says it all")
    print(f"declined authorisations (never post; KEEP them, they signal stress/fraud): "
          f"{(txn['decision'] == 'DECLINED').sum():,}")
    clicks = (raw("interaction_event")
              .filter(pl.col("event_type").is_in(["LOGIN_ATTEMPT", "LOGIN_SUCCESS", "LOGOUT"]))
              .select(pl.len()).collect().item())
    sessions = raw("session").select(pl.len()).collect().item()
    print(f"login clicks in interaction_event: {clicks:,}  (session table already has one event "
          f"per login: {sessions:,})  <- droppable")
    total = json.loads((PROCESSED / "output_report.json").read_text(encoding="utf-8"))["events_out"]
    saved = redundant["auth"].sum() + clicks
    print(f"\nevents saved: {saved:,} of {total:,} ({saved / total:.1%})")


def b4_constant_fields() -> None:
    header("B4", "near-constant fields in txn_event: one token per event, almost no information")
    txn = raw("txn_event")
    rows = []
    for c in ["currency", "fx_rate", "customer_country_code", "posting_status",
              "is_fraud_flagged", "merchant_country", "pin_verified_flag", "threeds_flag"]:
        g = (txn.filter(pl.col(c).is_not_null()).group_by(c).len()
                .sort("len", descending=True)
                .with_columns((pl.col("len") / pl.col("len").sum()).alias("share"))
                .head(1).collect())
        if g.height:
            rows.append({"field": c, "top_value": str(g[c][0]),
                         "pct_of_filled_rows": round(100 * g["share"][0], 2)})
    print(pl.DataFrame(rows).sort("pct_of_filled_rows", descending=True))
    print("""-> Drop currency, fx_rate, customer_country_code (or write them only when NOT the
usual value). Keep is_fraud_flagged: its rare `true` is exactly the signal.""")


def b5_numbers_as_codes(mapping: dict) -> None:
    header("B5", "numbers as codes: amounts/counts the tokenizer made into categories")
    if not TOKENIZER_JSON.exists():
        print(f"(skipped: no fitted tokenizer at {TOKENIZER_JSON})")
        return
    kind = json.loads(TOKENIZER_JSON.read_text(encoding="utf-8"))["field_kind"]
    declared = {c for t in mapping["tables"].values()
                for c in ((t.get("fields") or {}).get("numeric") or [])}
    extra = {"days_delinquent", "dpd_at_action", "case_open_dpd", "instalments_missed_count",
             "number_of_instalments", "tenor_days", "interest_rate_pct"}
    bad = sorted(c for c in declared | extra if c in kind and kind[c] != "numeric")
    print("treated as a category (the model cannot tell 3000 > 2500):")
    for c in bad:
        print(f"  {c}")
    print("-> Add these to force_numeric in configs/pragmatiq_tokenizer.yaml.")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    pl.Config.set_tbl_hide_column_data_types(True)
    pl.Config.set_tbl_width_chars(200)
    pl.Config.set_fmt_str_lengths(40)
    mapping = yaml.safe_load(MAPPING.read_text(encoding="utf-8"))
    prof = raw("customer_profile").collect()
    lab = labels()

    print("PART 0 - LOOK AT THE DATA")
    part0_look(mapping, lab)

    print("\n\nPART A - LEAKS")
    a1_kyc_status(prof, lab)
    a2_status_clear(prof, lab)
    a3_expired_honest(prof)
    a4_profile_scan(prof, lab)
    a5_pretraining(lab)

    print("\n\nPART B - FEATURE ENGINEERING")
    b1_utilization(lab)
    b2_product_age(lab)
    b3_repeats()
    b4_constant_fields()
    b5_numbers_as_codes(mapping)


if __name__ == "__main__":
    main()
