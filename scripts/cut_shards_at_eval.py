"""Cut tokenized shards at the label eval point, keeping the same trained tokenizer.

    python scripts/cut_shards_at_eval.py --src outputs/tok --out outputs/tok_eval_cut \
        --eval-ts 2027-10-01

Pretraining must not read events from the label outcome window, or the encoder has
seen the period the probe labels are about. pragmatiq's `probe` truncates histories
at each label's eval_ts, but `pretrain` reads whole shards. This writes a copy of the
shards in which every user keeps only history strictly before --eval-ts, using
pragmatiq's own `truncate_record` (the same cut probe applies: events and lifelong
profile milestones with ts >= cutoff dropped, time encodings re-derived). Users are
re-banded by their new event count; users with no events before the cutoff are
dropped. The tokenizer (vocabulary) is copied unchanged.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from pragmatiq.data.sharding import ShardWriter, UserIndex, record_from_row
from pragmatiq.data.tokenizer import truncate_record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="outputs/tok")
    ap.add_argument("--out", default="outputs/tok_eval_cut")
    ap.add_argument("--eval-ts", default="2027-10-01", help="UTC date; history strictly before it is kept")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if (out / "shard_manifest.json").exists():
        raise SystemExit(f"{out} already has shards; delete it to rebuild")
    cutoff_us = int(datetime.fromisoformat(a.eval_ts).replace(tzinfo=timezone.utc).timestamp() * 1_000_000)

    manifest = json.loads((src / "shard_manifest.json").read_text())
    index = UserIndex(src)
    writer = ShardWriter(out, tokenizer_hash=manifest["tokenizer_hash"], bands=tuple(manifest["bands"]),
                         max_events_per_user=manifest.get("max_events_per_user"))
    kept = dropped = ev_before = ev_after = 0
    for shard in sorted((src / "shards").glob("*.parquet")):
        pf = pq.ParquetFile(shard)
        for rg in range(pf.num_row_groups):
            for row in pf.read_row_group(rg).to_pylist():
                rec = record_from_row(row)
                ev_before += rec.n_events
                cut = truncate_record(rec, cutoff_us)
                if cut.n_events == 0:
                    dropped += 1
                    continue
                ev_after += cut.n_events
                writer.add(cut, index.profile(rec.user_id))
                kept += 1
    index.close()
    new_manifest = writer.close()
    shutil.copytree(src / "tokenizer", out / "tokenizer", dirs_exist_ok=True)
    new_manifest.update({"eval_cut_ts": a.eval_ts, "source": str(src)})
    (out / "shard_manifest.json").write_text(json.dumps(new_manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"cutoff": a.eval_ts, "users_kept": kept, "users_dropped_no_history": dropped,
                      "events_before": ev_before, "events_after": ev_after,
                      "tokens_after": new_manifest["total_tokens"]}, indent=2))


if __name__ == "__main__":
    main()
