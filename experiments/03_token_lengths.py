"""Step 3 - How long are events and profiles with NO token caps?

The tokenizer cuts each event to max_event_tokens (24) and each profile to
max_profile_tokens (200). This measures the true length of every event and
every profile before any cut, over the WHOLE files (no sampling).

How tokens are counted (pragmatiq/pragmatiq/data/tokenizer.py, encode):
  event   = 1 token for the source + 1 token per field
  profile = 1 token per attribute + 1 token per lifelong milestone
A field costs exactly one token here because the fitted tokenizer has no
"text" fields (those would be split into several BPE pieces). The script
checks that, and stops if it is no longer true.

Run from the repo root:
    .venv/Scripts/python experiments/03_token_lengths.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data" / "processed" / "events.parquet"
PROFILES = ROOT / "data" / "processed" / "profiles.parquet"
TOK_CONFIG = ROOT / "configs" / "pragmatiq_tokenizer.yaml"
TOKENIZER_JSON = ROOT / "outputs" / "pragmatiq" / "tok" / "tokenizer" / "tokenizer.json"


def histogram(lengths: np.ndarray, cap: int) -> None:
    values, counts = np.unique(lengths, return_counts=True)
    total = counts.sum()
    print(f"  {'tokens':>6}  {'count':>12}  {'share':>7}")
    for v, c in zip(values, counts):
        mark = "   <-- over the cap" if v > cap else ""
        print(f"  {v:>6}  {c:>12,}  {c / total:>7.2%}{mark}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load(TOK_CONFIG.read_text(encoding="utf-8"))
    ev_cap, prof_cap = cfg["max_event_tokens"], cfg["max_profile_tokens"]

    kinds = json.loads(TOKENIZER_JSON.read_text(encoding="utf-8"))["field_kind"]
    text = sorted(k for k, v in kinds.items() if v == "text")
    if text:
        raise SystemExit(f"text fields {text} take several tokens each; this count would be "
                         "too low - encode records with the real tokenizer instead")

    # ---- events: read only the map offsets, one row group at a time
    f = pq.ParquetFile(str(EVENTS))
    lengths, sources = [], []
    widest = (0, None, None)               # (tokens, source, fields)
    for g in range(f.num_row_groups):
        t = f.read_row_group(g, columns=["source", "fields"])
        fields = t.column("fields").combine_chunks()
        n_fields = np.diff(fields.offsets.to_numpy())
        tok = n_fields + 1                 # + the source token
        lengths.append(tok)
        sources.append(t.column("source").to_numpy(zero_copy_only=False))
        i = int(tok.argmax())
        if tok[i] > widest[0]:
            widest = (int(tok[i]), t.column("source")[i].as_py(), fields[i].as_py())
    lengths = np.concatenate(lengths)
    sources = np.concatenate(sources)

    print("=" * 80)
    print(f"EVENTS  ({len(lengths):,} events, cap max_event_tokens = {ev_cap})")
    print("=" * 80)
    print(f"  max {lengths.max()}   mean {lengths.mean():.1f}   "
          f"p50 {np.percentile(lengths, 50):.0f}   p99 {np.percentile(lengths, 99):.0f}")
    print(f"  events over the cap: {(lengths > ev_cap).sum():,}\n")
    print("  by source:")
    for s in sorted(set(sources)):
        m = lengths[sources == s]
        print(f"    {s:14} events {len(m):>11,}   max {m.max():>3}   mean {m.mean():5.1f}")
    print("\n  distribution:")
    histogram(lengths, ev_cap)
    print(f"\n  the widest event ({widest[0]} tokens = source '{widest[1]}' "
          f"+ {widest[0] - 1} fields):")
    for k, v in widest[2]:
        print(f"    {k:28} {v}")

    # ---- profiles
    p = pq.read_table(str(PROFILES), columns=["attributes", "lifelong"])
    n_attr = np.diff(p.column("attributes").combine_chunks().offsets.to_numpy())
    n_life = np.diff(p.column("lifelong").combine_chunks().offsets.to_numpy())
    plen = n_attr + n_life
    print("\n" + "=" * 80)
    print(f"PROFILES  ({len(plen):,} profiles, cap max_profile_tokens = {prof_cap})")
    print("=" * 80)
    print(f"  max {plen.max()}   mean {plen.mean():.1f}   min {plen.min()}")
    print(f"  attributes per profile: max {n_attr.max()}, min {n_attr.min()}")
    print(f"  milestones per profile: max {n_life.max()}, min {n_life.min()}")
    print(f"  profiles over the cap: {(plen > prof_cap).sum():,}\n")
    print("  distribution:")
    histogram(plen, prof_cap)


if __name__ == "__main__":
    main()
