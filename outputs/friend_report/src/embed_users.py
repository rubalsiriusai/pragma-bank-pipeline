"""Make one embedding per labelled customer with a trained model.

Each customer's history is cut at their label date (eval_ts) before it is encoded, so an
embedding never contains an event from the period the label is about. (pragmatiq's own
`embed` command embeds the full history, which would leak the outcome here, because the events
run past the label date.)

    python embed_users.py --model-name fm_A --labels labels\\default_12m_20260601.parquet

Writes <work>/embeddings/<model-name>_<labels-name>.parquet with columns user_id and embedding,
the same layout as pragmatiq's own embeddings file, and a small .json next to it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common import ensure_utf8

ensure_utf8()   # must run before pragmatiq is imported (Windows code page vs the tokenizer files)

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pragmatiq.data.dataset import ShardDataset
from pragmatiq.data.tokenizer import PragmaTokenizer
from pragmatiq.models.pragmatiq import PragmaModel
from pragmatiq.training.probe import cutoffs_from_labels, embed_users

from common import DEFAULT_WORK, read_label_table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-name", required=True, help="model trained by train_pragma.py")
    p.add_argument("--labels", type=Path, required=True, help="label parquet (user_id, label, eval_ts)")
    p.add_argument("--work", type=Path, default=DEFAULT_WORK)
    p.add_argument("--shards", type=Path, default=None,
                   help="tokenized shards (default: the ones the model was trained on)")
    p.add_argument("--checkpoint", default=None, help="checkpoint file in the run (default: best.pt, else last.pt)")
    p.add_argument("--token-budget", type=int, default=8192)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--max-users", type=int, default=None, help="embed only the first N labelled customers (quick test)")
    args = p.parse_args()

    run_dir = args.work / "runs" / args.model_name
    if not run_dir.exists():
        raise SystemExit(f"no model at {run_dir}; train it with train_pragma.py first")
    summary_path = run_dir / "pretrain_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    shard_dir = args.shards or Path(summary.get("shards", args.work / "tok"))
    checkpoint = args.checkpoint or ("best.pt" if (run_dir / "checkpoints" / "best.pt").exists() else "last.pt")
    if not (run_dir / "checkpoints" / checkpoint).exists():
        raise SystemExit(f"{run_dir / 'checkpoints' / checkpoint} does not exist")

    run_hash = PragmaTokenizer.load(run_dir / "tokenizer").content_hash
    shard_hash = PragmaTokenizer.load(shard_dir / "tokenizer").content_hash
    if run_hash != shard_hash:
        raise SystemExit("the shards were made with a different tokenizer than this model; embeddings would be nonsense")

    uids, _, eval_us = read_label_table(args.labels)
    if eval_us is None:
        raise SystemExit("the label table has no eval_ts column, so histories cannot be cut at the label date")
    ds = ShardDataset(shard_dir)
    present = set(ds.user_ids)
    keep = [i for i, u in enumerate(uids) if u in present][:args.max_users]
    users = [uids[i] for i in keep]
    cutoffs = cutoffs_from_labels(users, eval_us[keep])
    print(f"model {args.model_name} ({checkpoint}) | {len(users):,} of {len(uids):,} labelled customers are in the shards")

    model = PragmaModel.from_pretrained(run_dir, device=args.device, checkpoint=checkpoint)
    t0 = time.time()
    emb = embed_users(model, ds, token_budget=args.token_budget, device=args.device, user_ids=users, cutoffs=cutoffs)
    ds.close()
    if not emb:
        raise SystemExit("no embeddings were produced")

    out = args.out or args.work / "embeddings" / f"{args.model_name}_{args.labels.stem}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = list(emb)
    mat = np.stack([emb[u] for u in ids])
    pq.write_table(pa.table({"user_id": ids, "embedding": [row.tolist() for row in mat]}), out)
    out.with_suffix(".json").write_text(json.dumps({
        "model_name": args.model_name, "checkpoint": checkpoint, "labels": str(args.labels), "shards": str(shard_dir),
        "n_users": len(ids), "dim": int(mat.shape[1]), "histories_cut_at_eval_ts": True,
        "minutes": round((time.time() - t0) / 60, 2)}, indent=2))
    print(f"embedded {len(ids):,} customers, dim {mat.shape[1]}, in {(time.time() - t0) / 60:.1f} min\n-> {out}")
    print(f"Next: python train_mlp_head.py --model-name {args.model_name} --labels {args.labels}")


if __name__ == "__main__":
    main()
