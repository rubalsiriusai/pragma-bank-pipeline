"""Step 4 - What do the PROCESSED tables hold, and can their values be stored better?

01-03 look at the raw bank tables. This script looks at what comes out of the
pipeline - the files the model is actually built from - and then at every field's
VALUES, to find ones that cost tokens or vocabulary without telling the model much.

PART A - what each table holds
  A1  events.parquet     one row per event: user_id, ts, source, fields {key: value}
  A2  event fields       every key in `fields`: which source uses it, how often,
                         how the tokenizer stores it, its most common values
  A3  profiles.parquet   one row per customer: attributes {key: value} + lifelong
                         milestones [(key, ts)]
  A4  labels/*.parquet   one row per (customer, task): eval_ts + label 0/1
  A5  tokenizer.json     how the vocabulary of ids is split up
  A6  shards             the tokenized form: one row per customer, lists of ids.
                         One customer is decoded back to text, then cut at their
                         label's eval_ts the way probes / fine-tunes do it.

PART B - can the values be stored better?
  The tokenizer turns every field into ONE token, chosen in one of two ways:
    categorical  one id per distinct value       (cat_vocab in tokenizer.json)
    numeric      one of up to 64 percentile buckets, plus a bucket for exactly 0
  B1  categorical fields  near-constant values, numbers stored as categories,
                          long tails of rare ids
  B2  numeric fields      buckets that collapse, one bucket holding most values,
                          mostly-zero fields
  B3  duplicate fields    two keys that carry the same value in the same event
                          (two tokens saying one thing)
  B4  suggestions         the flags above turned into config changes to try.
                          Nothing is changed by this script.

Everything in Part B is measured on a sample of events (ROW_GROUPS_TO_READ row
groups spread across the file) and on all profiles.

Run from the repo root (about 2-3 minutes):
    .venv/Scripts/python experiments/04_processed_tables.py > experiments/output/04_processed_tables.txt
Also writes output/04_event_fields.csv and output/04_value_report.csv (open in Excel).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from pragmatiq.core.schema import SOURCES
from pragmatiq.data.sharding import record_from_row
from pragmatiq.data.tokenizer import SPECIAL_TOKENS, PragmaTokenizer, truncate_record

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
EVENTS = PROCESSED / "events.parquet"
PROFILES = PROCESSED / "profiles.parquet"
LABELS = PROCESSED / "labels"
TOK = ROOT / "outputs" / "pragmatiq" / "tok"
OUT = Path(__file__).resolve().parent / "output"

ROW_GROUPS_TO_READ = 12   # of 228 in events.parquet (~1.5M events), spread evenly
EXAMPLE_USER: str | None = None   # a user_id to decode in A6; None = pick one automatically

# thresholds for the Part B flags (all shares are 0..1)
NEAR_CONSTANT = 0.99      # top value covers at least this share of uses
NUMBER_LIKE = 0.95        # share of a categorical key's values that parse as numbers
MIN_VOCAB_NUMBER = 20     # ...and it must have at least this many values to matter
LONG_TAIL_MIN_VOCAB = 50  # a long tail needs at least this many ids
LONG_TAIL_SHARE = 0.5     # ...and this share of them outside the values covering 99%
MOSTLY_ZERO = 0.8         # numeric: share of exact zeros
LUMPY_BUCKET = 0.2        # numeric: one non-zero bucket holds this share of non-zero values
DUPLICATE = 0.99          # two keys hold the same value in this share of shared events
SMALL_SAMPLE = 1000       # fewer uses than this in the sample -> numbers are rough
# numbers that are identifiers, not amounts: never suggest force_numeric for these
CODE_HINTS = ("mcc", "code", "zip", "postal", "version", "_id", "bin")


def header(code: str, title: str) -> None:
    print("\n" + "=" * 100)
    print(f"{code}  {title}")
    print("=" * 100)


def us_to_dt(us: int) -> str:
    return datetime.fromtimestamp(us / 1e6, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def entropy_bits(counts: np.ndarray) -> float:
    """How much one token of this field tells you, in bits (0 = always the same)."""
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def top_values(vc: pl.DataFrame, n: int = 4) -> dict[str, str]:
    """key -> "value=share, ..." for the n most common values of each key."""
    total = vc.group_by("key").agg(pl.col("len").sum().alias("tot"))
    top = (vc.join(total, on="key").sort("len", descending=True)
           .group_by("key", maintain_order=True).head(n))
    out: dict[str, list[str]] = {}
    for k, v, c, t in top.select("key", "value", "len", "tot").iter_rows():
        out.setdefault(k, []).append(f"{str(v)[:22]}={c / t:.0%}")
    return {k: ", ".join(v) for k, v in out.items()}


# --------------------------------------------------------------------------- loading
def load_labels() -> dict[str, pl.DataFrame]:
    return {p.stem: pl.read_parquet(p) for p in sorted(LABELS.glob("*.parquet"))}


def sample_event_fields() -> tuple[pl.DataFrame, dict[str, int]]:
    """Flatten the `fields` map of a sample of events to one row per (source, key, value)."""
    f = pq.ParquetFile(str(EVENTS))
    groups = np.unique(np.linspace(0, f.num_row_groups - 1, ROW_GROUPS_TO_READ).astype(int))
    parts, n_by_source, first_event = [], {}, 0
    for g in groups:
        t = f.read_row_group(int(g), columns=["source", "fields"])
        m = t.column("fields").combine_chunks()          # MapArray
        n_fields = np.diff(m.offsets.to_numpy())
        src = t.column("source").to_numpy(zero_copy_only=False)
        for s, c in zip(*np.unique(src, return_counts=True)):
            n_by_source[s] = n_by_source.get(s, 0) + int(c)
        event = np.arange(first_event, first_event + len(src), dtype=np.int64)
        first_event += len(src)
        parts.append(pl.from_arrow(pa.table({
            "event": np.repeat(event, n_fields),
            "source": pa.array(np.repeat(src, n_fields)).dictionary_encode(),
            "key": m.keys.dictionary_encode(),
            "value": m.items,
        })))
    df = pl.concat(parts).with_columns(pl.col("source", "key").cast(pl.String))
    return df, n_by_source


# --------------------------------------------------------------------------- PART A
def a1_events(eval_dt: datetime) -> None:
    header("A1", "events.parquet - one row per event")
    print("columns: user_id (customer), ts (when, µs UTC), source (which kind of event),\n"
          "         fields (map of key -> value, all values stored as text)\n")
    lf = pl.scan_parquet(str(EVENTS))
    tot = lf.select(pl.len().alias("events"), pl.col("user_id").n_unique().alias("users"),
                    pl.col("ts").min().alias("first_ts"), pl.col("ts").max().alias("last_ts")
                    ).collect()
    print(tot)
    by = (lf.group_by("source").agg(
        pl.len().alias("events"),
        pl.col("user_id").n_unique().alias("users"),
        pl.col("fields").map.len().mean().round(1).alias("fields_per_event"),
        pl.col("ts").min().alias("first_ts"),
        pl.col("ts").max().alias("last_ts"),
        (pl.col("ts") >= eval_dt).mean().mul(100).round(1).alias("pct_at_or_after_eval"),
    ).sort("events", descending=True).collect())
    print(by)
    print(f"\npct_at_or_after_eval = share of events on/after the label eval_ts ({eval_dt:%Y-%m-%d}).\n"
          "They stay in the shards, but truncate_record hides them from probes and fine-tunes.")


def a2_event_fields(df: pl.DataFrame, n_by_source: dict[str, int], vc: pl.DataFrame,
                    tok: PragmaTokenizer) -> pl.DataFrame:
    header("A2", f"event fields - every key inside `fields` (sample of "
                 f"{sum(n_by_source.values()):,} events)")
    n_events = sum(n_by_source.values())
    tops = top_values(vc)
    stats = (df.group_by("key").agg(
        pl.len().alias("uses"),
        pl.col("source").unique().sort().str.join(",").alias("sources"),
        pl.col("value").n_unique().alias("distinct_in_sample"),
        pl.col("value").is_null().mean().alias("null_share"),
    ))
    rows = []
    for key, uses, sources, distinct, nulls in stats.iter_rows():
        in_src = sum(n_by_source[s] for s in sources.split(","))
        kind = tok.field_kind.get(key, "UNSEEN")
        ids = (len(tok.cat_vocab.get(key, {})) if kind == "categorical"
               else tok.binners[key].n_bins if kind == "numeric" else 0)
        rows.append({
            "key": key, "sources": sources, "kind": kind, "vocab_ids": ids,
            "pct_of_all_events": round(100 * uses / n_events, 1),
            "pct_of_its_source": round(100 * uses / in_src, 1),
            "distinct_in_sample": distinct,
            "null_pct": round(100 * nulls, 2),
            "top_values": tops.get(key, ""),
        })
    out = pl.DataFrame(rows).sort(["sources", "pct_of_its_source"], descending=[False, True])
    print(out)
    print("\nkind: categorical = one id per value; numeric = percentile bucket; "
          "UNSEEN = not in the tokenizer -> [UNK]")
    print("pct_of_all_events is also the average tokens per event this key costs.")
    return out


def a3_profiles(eval_dt: datetime, tok: PragmaTokenizer) -> pl.DataFrame:
    header("A3", "profiles.parquet - one row per customer")
    p = pl.read_parquet(PROFILES)
    print("columns: user_id, as_of (the moment the profile describes),\n"
          "         attributes (map key -> value), lifelong (list of milestone key + ts)\n")
    print(f"customers: {p.height:,}   as_of from {p['as_of'].min()} to {p['as_of'].max()}")
    print(f"NOTE: as_of is after the label eval_ts ({eval_dt:%Y-%m-%d}). Attributes are the "
          "END state and are never cut (FINDINGS.md, P1).\n")

    attrs = (p.select("user_id", pl.col("attributes").map.entries())
             .explode("attributes").unnest("attributes")
             .drop_nulls("key"))
    vc = attrs.group_by("key", "value").len()
    tops = top_values(vc)
    a = (attrs.group_by("key").agg(pl.len().alias("customers"),
                                   pl.col("value").n_unique().alias("distinct"))
         .with_columns(pl.col("key").map_elements(lambda k: tops.get(k, ""),
                                                  return_dtype=pl.String).alias("top_values"))
         .sort("key"))
    print("attributes (one token each, kept whatever the eval_ts):")
    print(a)

    life = p.select("lifelong").explode("lifelong").unnest("lifelong").drop_nulls("key")
    lf = (life.group_by("key").agg(
        pl.len().alias("customers"), pl.col("ts").min().alias("earliest"),
        pl.col("ts").max().alias("latest"),
        (pl.col("ts") >= eval_dt).sum().alias("at_or_after_eval"))
        .sort("key"))
    print("\nlifelong milestones (a presence token + a recency; cut at eval_ts like events):")
    print(lf)
    return vc


def a4_labels(labels: dict[str, pl.DataFrame]) -> None:
    header("A4", "labels/*.parquet - one row per (customer, task)")
    print("columns: user_id, eval_ts (the prediction moment = the history cutoff), "
          "label (1 = it happened)\n")
    profiles = set(pl.read_parquet(PROFILES, columns=["user_id"])["user_id"])
    manifest = json.loads((TOK / "shard_manifest.json").read_text(encoding="utf-8"))
    rows = []
    for task, df in labels.items():
        users = set(df["user_id"])
        rows.append({
            "task": task, "rows": df.height, "positives": int(df["label"].sum()),
            "rate_pct": round(100 * df["label"].mean(), 2),
            "eval_ts_values": ", ".join(str(t) for t in df["eval_ts"].unique().sort()[:3]),
            "users_without_profile": len(users - profiles),
        })
    print(pl.DataFrame(rows))
    print(f"\nprofiles: {len(profiles):,}   users in shards: {manifest['n_users']:,}   "
          "(a user with no events is not in the shards)")


def a5_vocab(tok: PragmaTokenizer, lifelong_keys: set[str]) -> None:
    header("A5", "tokenizer.json - how the vocabulary is split")
    cat_event = sum(len(v) for k, v in tok.cat_vocab.items() if k not in lifelong_keys)
    cat_life = sum(len(v) for k, v in tok.cat_vocab.items() if k in lifelong_keys)
    buckets = sum(b.n_bins for b in tok.binners.values())
    bpe = tok.bpe.get_vocab_size() if tok.bpe else 0
    rows = [
        ("special tokens", len(SPECIAL_TOKENS), " ".join(SPECIAL_TOKENS)),
        ("field keys", len(tok.key_vocab), "one id per key name (the 'which field' token)"),
        ("categorical values", cat_event, "one id per distinct value of a categorical key"),
        ("milestone presence", cat_life, "one id per lifelong key"),
        ("numeric buckets", buckets, f"{len(tok.binners)} numeric keys x up to "
                                     f"{tok.config.n_buckets + 1} buckets"),
        ("BPE pieces", bpe, "sub-word pieces for text fields"),
    ]
    for name, n, what in rows:
        print(f"  {name:20} {n:>6,}   {what}")
    print(f"  {'TOTAL':20} {tok.vocab_size:>6,}   (target_vocab in config: "
          f"{tok.config.target_vocab:,} - only text fields would use the rest)")
    kinds = pl.Series(list(tok.field_kind.values())).value_counts(sort=True)
    print("\nkeys by kind:", ", ".join(f"{k}={c}" for k, c in kinds.iter_rows()))
    print(f"rule: a key that parses as a number AND has more than "
          f"{tok.config.numeric_min_cardinality or 4 * tok.config.n_buckets} distinct values -> "
          f"numeric; otherwise categorical (up to {tok.config.categorical_threshold} values), "
          "otherwise text.")


def a6_shards(tok: PragmaTokenizer, labels: dict[str, pl.DataFrame]) -> None:
    header("A6", "shards - the tokenized form the model reads")
    manifest = json.loads((TOK / "shard_manifest.json").read_text(encoding="utf-8"))
    print("one row per customer. Each column is a LIST: token-level (key_ids, value_ids,\n"
          "positions), event-level (event_offsets, event_ts, time_log, hour, dow, dom,\n"
          "source_ids) and profile-level (prof_*). Users are grouped into bands by event\n"
          "count so a batch holds customers of similar length.\n")
    bands = manifest["bands"]
    rows = []
    for path in sorted((TOK / "shards").glob("*.parquet")):
        b = int(path.name.split("_")[0][4:])
        lens = pq.read_table(path, columns=["event_ts"]).column("event_ts").combine_chunks()
        n_ev = np.diff(lens.offsets.to_numpy())
        rows.append({"file": path.name,
                     "band_events": f"{bands[b - 1] if b else 0}-{bands[b]}",
                     "users": len(n_ev), "events": int(n_ev.sum()),
                     "mean_events_per_user": round(float(n_ev.mean()), 1)})
    print(pl.DataFrame(rows))
    print(f"total tokens: {manifest['total_tokens']:,}   "
          f"max_events_per_user (applied at batch time): {manifest['max_events_per_user']}")

    # ---- decode one customer
    rec = None
    for path in sorted((TOK / "shards").glob("band2*.parquet")) + sorted((TOK / "shards").glob("*.parquet")):
        t = pq.read_table(path)
        ids = t.column("user_id").to_pylist()
        i = ids.index(EXAMPLE_USER) if EXAMPLE_USER in ids else (0 if EXAMPLE_USER is None else -1)
        if i >= 0:
            rec = record_from_row(t.slice(i, 1).to_pylist()[0])
            break
    if rec is None:
        print(f"\nEXAMPLE_USER {EXAMPLE_USER!r} not found in the shards")
        return
    print(f"\nexample customer {rec.user_id}: {rec.n_events} events, {rec.n_tokens} event "
          f"tokens, {len(rec.prof_offsets) - 1} profile items")
    print(f"history {us_to_dt(rec.event_ts[0])} -> {us_to_dt(rec.event_ts[-1])}\n")

    def show(r, i: int) -> None:
        lo, hi = int(r.event_offsets[i]), int(r.event_offsets[i + 1])
        pairs = tok.decode_event(r, i)
        print(f"  event {i}: ts={us_to_dt(r.event_ts[i])}  source={SOURCES[r.source_ids[i]]}  "
              f"time_log={r.time_log[i]:.2f}  hour={r.hour[i]} dow={r.dow[i]} dom={r.dom[i]}")
        for j, (k, v) in zip(range(lo, hi), pairs):
            print(f"      key_id {r.key_ids[j]:>4}  value_id {r.value_ids[j]:>5}   {k} = {v}")

    print("first two events, ids and what they decode to (numeric values come back as "
          "their bucket):")
    show(rec, 0)
    show(rec, 1)

    task, lab = next(iter(labels.items()))
    row = lab.filter(pl.col("user_id") == rec.user_id)
    if row.height:
        cut_dt = row["eval_ts"][0].replace(tzinfo=timezone.utc)
        cut_us = int(cut_dt.timestamp() * 1e6)
        tr = truncate_record(rec, cut_us)
        print(f"\ncut at this customer's {task} eval_ts ({cut_dt:%Y-%m-%d}), as probes do:")
        print(f"  events {rec.n_events} -> {tr.n_events}   tokens {rec.n_tokens} -> {tr.n_tokens}"
              f"   profile items {len(rec.prof_offsets) - 1} -> {len(tr.prof_offsets) - 1}")
        if tr.n_events:
            print(f"  event 0 time_log {rec.time_log[0]:.2f} -> {tr.time_log[0]:.2f} "
                  "(re-measured from the new last event)")


# --------------------------------------------------------------------------- PART B
def b1_categorical(vc_events: pl.DataFrame, vc_profile: pl.DataFrame, n_events: int,
                   tok: PragmaTokenizer) -> list[dict]:
    header("B1", "categorical fields - is one id per value a good fit?")
    rows = []
    for scope, vc in (("event", vc_events), ("profile", vc_profile)):
        for key in vc["key"].unique().sort().to_list():
            if tok.field_kind.get(key) != "categorical":
                continue
            sub = vc.filter(pl.col("key") == key).sort("len", descending=True)
            counts = sub["len"].to_numpy()
            share = counts / counts.sum()
            vocab = tok.cat_vocab[key]
            n99 = int(np.searchsorted(np.cumsum(share), 0.99) + 1)
            num_like = (pl.Series(list(vocab)).cast(pl.Float64, strict=False)
                        .is_not_null().mean())
            flags = []
            if share[0] >= NEAR_CONSTANT:
                flags.append("near-constant")
            if num_like >= NUMBER_LIKE and len(vocab) >= MIN_VOCAB_NUMBER:
                flags.append("number-code" if any(h in key.lower() for h in CODE_HINTS)
                             else "number-as-category")
            elif len(vocab) >= LONG_TAIL_MIN_VOCAB and (len(vocab) - n99) / len(vocab) >= LONG_TAIL_SHARE:
                flags.append("long-tail")   # amounts are covered by force_numeric instead
            if counts.sum() < SMALL_SAMPLE:
                flags.append("small-sample")
            rows.append({
                "scope": scope, "key": key, "kind": "categorical",
                "uses_in_sample": int(counts.sum()),
                "vocab_ids": len(vocab), "seen_in_sample": len(counts),
                "ids_for_99pct": n99, "top_share": round(float(share[0]), 4),
                "top_value": str(sub["value"][0])[:24], "bits": round(entropy_bits(counts), 2),
                "tok_per_event": round(counts.sum() / n_events, 3) if scope == "event" else None,
                "number_like": round(float(num_like), 2), "flags": ",".join(flags),
            })
    df = pl.DataFrame(rows).sort(["scope", "bits"])
    print(df.drop("kind"))
    print("\nbits          = how much one token of this field says (0 = always the same value;"
          " log2(vocab) = all values equally common)")
    print("ids_for_99pct = how many distinct values cover 99% of uses; the rest of vocab_ids is "
          "the rare tail")
    print("number_like   = share of the field's values that parse as numbers")
    print(f"small-sample  = fewer than {SMALL_SAMPLE} uses in the sample (mostly communication "
          "fields); vocab_ids is exact, the shares are rough")
    return rows


def b2_numeric(vc_events: pl.DataFrame, n_events: int, tok: PragmaTokenizer) -> list[dict]:
    header("B2", "numeric fields - do the percentile buckets work?")
    nb = tok.config.n_buckets
    rows = []
    for key, binner in sorted(tok.binners.items()):
        sub = vc_events.filter(pl.col("key") == key)
        if sub.height == 0:
            continue
        x = sub["value"].cast(pl.Float64, strict=False).to_numpy()
        w = sub["len"].to_numpy()
        ok = np.isfinite(x)
        x, w = x[ok], w[ok]
        buckets = binner.transform(x)
        per_bucket = np.bincount(buckets, weights=w, minlength=binner.n_bins)
        total = per_bucket.sum()
        zero = per_bucket[0] / total
        nz = per_bucket[1:]
        top_nz = nz.max() / nz.sum() if nz.sum() else 0.0
        order = np.argsort(x)
        cum = np.cumsum(w[order]) / w.sum()
        top_value_share = w.max() / w.sum()      # one exact value (not bucket)
        flags = []
        if top_value_share >= NEAR_CONSTANT:
            flags.append("near-constant")
        elif zero >= MOSTLY_ZERO:
            flags.append("mostly-zero")
        if len(binner.edges) < 0.75 * (nb - 1):
            flags.append("few-buckets")
        if top_nz >= LUMPY_BUCKET:
            flags.append("lumpy")
        if (x < 0).any():
            flags.append("has-negatives")
        if w.sum() < SMALL_SAMPLE:
            flags.append("small-sample")
        rows.append({
            "scope": "event", "key": key, "kind": "numeric",
            "uses_in_sample": int(w.sum()),
            "tok_per_event": round(w.sum() / n_events, 3),
            "top_value": str(sub.sort("len", descending=True)["value"][0])[:24],
            "top_share": round(float(top_value_share), 4),
            "buckets_used": binner.n_bins, "of_possible": nb + 1,
            "distinct_in_sample": len(x),
            "zero_share": round(float(zero), 3), "top_bucket_share": round(float(top_nz), 3),
            "empty_buckets": int((per_bucket == 0).sum()),
            "min": float(x.min()), "median": float(x[order][np.searchsorted(cum, 0.5)]),
            "max": float(x.max()), "bits": round(entropy_bits(per_bucket), 2),
            "flags": ",".join(flags),
        })
    df = pl.DataFrame(rows)
    print(df.drop("scope", "kind", "tok_per_event", "top_value"))
    print("\nbuckets_used     = zero bucket + percentile buckets (repeated percentile edges merge, so"
          " fewer than of_possible)")
    print("top_bucket_share = share of NON-zero values that fall into the single busiest bucket")
    print("empty_buckets    = buckets no value in the sample falls into")
    print("top_share        = share of the single most common exact value")
    return rows


def b3_duplicates(df: pl.DataFrame) -> list[dict]:
    """Pairs of keys that appear in the same events with the same value."""
    header("B3", "duplicate fields - two keys, one piece of information")
    uses = df.group_by("key").len()
    # only keys used about equally often can be copies of each other
    keys = uses.sort("len")["key"].to_list()
    n = dict(uses.iter_rows())
    rows = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if n[b] > 1.05 * n[a]:
                break
            pair = (df.filter(pl.col("key") == a).select("event", pl.col("value").alias("va"))
                    .join(df.filter(pl.col("key") == b).select("event", pl.col("value").alias("vb")),
                          on="event"))
            if pair.height < 0.95 * n[a]:
                continue
            same = (pair["va"] == pair["vb"]).mean()
            if same >= DUPLICATE:
                rows.append({"key_a": a, "key_b": b, "shared_events": pair.height,
                             "same_value_share": round(float(same), 4)})
    if rows:
        print(pl.DataFrame(rows))
        print("\nthese keys sit in the same events and hold the same value: one of each pair "
              "is a wasted token.")
    else:
        print("no pair of keys found that always holds the same value.")
    return rows


def b4_suggestions(cat: list[dict], num: list[dict], dups: list[dict],
                   tok: PragmaTokenizer) -> None:
    header("B4", "suggestions - things to try (this script changes nothing)")

    def keys(rows: list[dict], flag: str, scope: str | None = None) -> list[dict]:
        return [r for r in rows if flag in r["flags"].split(",")
                and (scope is None or r["scope"] == scope)]

    step = iter(range(1, 20))   # numbers only the sections that have something to say

    as_num = keys(cat, "number-as-category")
    codes = keys(cat, "number-code")
    if as_num:
        print(f"{next(step)}. Numbers stored as categories - the model cannot tell 3000 > 2500, and each")
        print("   amount gets its own rarely-seen id. They have fewer distinct values than the")
        print(f"   numeric rule needs ({tok.config.numeric_min_cardinality or 4 * tok.config.n_buckets}). "
              "Add to configs/pragmatiq_tokenizer.yaml, then re-tokenize:")
        print("   force_numeric:")
        for r in as_num:
            print(f"     - {r['key']:30} # {r['vocab_ids']} values, {r['scope']}")
        if codes:
            print("   Left out on purpose - numbers that are codes, keep them categorical: "
                  + ", ".join(r["key"] for r in codes))
        print()

    const = keys(cat + num, "near-constant", "event")
    if const:
        saved = sum(r["tok_per_event"] or 0 for r in const)
        print(f"{next(step)}. Near-constant event fields - together ~{saved:.1f} tokens per event that are "
              "almost always the same value:")
        for r in sorted(const, key=lambda r: -(r["tok_per_event"] or 0)):
            print(f"     {r['key']:30} {r['top_value']!s:>12} {r['top_share']:.2%}   "
                  f"{r['tok_per_event']:.2f} tok/event")
        print("   Drop them in configs/intake_mapping.yaml (fields.drop) unless the RARE value "
              "matters (e.g. is_fraud_flagged = true).\n")

    if dups:
        print(f"{next(step)}. Duplicate fields - keep one key of each pair (fields.drop the other):")
        for r in dups:
            print(f"     {r['key_a']} = {r['key_b']}   ({r['same_value_share']:.1%} of "
                  f"{r['shared_events']:,} shared events)")
        print("   Check the raw tables first: equal today does not mean equal by definition.\n")

    tail = keys(cat, "long-tail")
    if tail:
        print(f"{next(step)}. Long tails - many ids that are each almost never seen. Each id gets an embedding")
        print("   that barely trains. Grouping rare values into one 'OTHER' value at intake gives")
        print("   the model fewer, better-trained ids:")
        for r in tail:
            print(f"     {r['key']:30} {r['vocab_ids']:>4} ids, {r['ids_for_99pct']:>4} cover 99%  "
                  f"({r['scope']})")
        print()

    other_num = [r for r in num if "near-constant" not in r["flags"]]
    few = [r for r in other_num if "few-buckets" in r["flags"]]
    if few:
        print(f"{next(step)}. Numeric keys with few real buckets - the values repeat so much that percentile")
        print("   edges merge. If buckets_used is close to the number of distinct values, "
              "force_categorical keeps exact values; otherwise it is fine as is:")
        for r in few:
            print(f"     {r['key']:30} {r['buckets_used']:>3} buckets of {r['of_possible']}")
        print()

    lumpy = [r for r in other_num if "lumpy" in r["flags"]]
    if lumpy:
        print(f"{next(step)}. Lumpy numeric keys - one bucket holds a big share of the non-zero values (often")
        print("   one repeated amount). Fine for the model, but that one bucket says little:")
        for r in lumpy:
            print(f"     {r['key']:30} busiest bucket {r['top_bucket_share']:.0%} of non-zero values")
        print()

    mz = [r for r in num if "mostly-zero" in r["flags"]]
    if mz:
        print(f"{next(step)}. Mostly-zero numeric keys - handled well already: 0 has its own bucket and the "
              "64 buckets are\n   fitted on the non-zero values only. Listed for information:")
        print("     " + ", ".join(f"{r['key']} ({r['zero_share']:.0%})" for r in mz))


# --------------------------------------------------------------------------- main
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    pl.Config.set_tbl_rows(200)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_fmt_str_lengths(60)
    pl.Config.set_tbl_width_chars(240)
    pl.Config.set_tbl_hide_dataframe_shape(True)

    tok = PragmaTokenizer.load(TOK / "tokenizer")
    labels = load_labels()
    eval_dt = min(df["eval_ts"].min() for df in labels.values())
    lifelong_keys = set(pl.read_parquet(PROFILES, columns=["lifelong"])
                        .explode("lifelong").unnest("lifelong")["key"].drop_nulls())

    print("PART A - WHAT EACH TABLE HOLDS")
    a1_events(eval_dt)
    df, n_by_source = sample_event_fields()
    vc_events = df.group_by("key", "value").len()
    fields = a2_event_fields(df, n_by_source, vc_events, tok)
    fields.write_csv(OUT / "04_event_fields.csv")
    vc_profile = a3_profiles(eval_dt, tok)
    a4_labels(labels)
    a5_vocab(tok, lifelong_keys)
    a6_shards(tok, labels)

    print("\n\nPART B - CAN THE VALUES BE STORED BETTER?")
    n_events = sum(n_by_source.values())
    cat = b1_categorical(vc_events, vc_profile, n_events, tok)
    num = b2_numeric(vc_events, n_events, tok)
    dups = b3_duplicates(df)
    b4_suggestions(cat, num, dups, tok)

    report = pl.concat([pl.DataFrame(cat), pl.DataFrame(num)], how="diagonal_relaxed")
    report.write_csv(OUT / "04_value_report.csv")
    if dups:
        pl.DataFrame(dups).write_csv(OUT / "04_duplicate_fields.csv")
    print(f"\nwritten: {OUT / '04_event_fields.csv'}")
    print(f"written: {OUT / '04_value_report.csv'}")


if __name__ == "__main__":
    main()
