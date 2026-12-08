"""Train a pragmatiq (PRAGMA) model with a held-out split, early stopping and an LR schedule.

Pipeline: validate -> tokenize -> validate shards -> split users -> pretrain -> plots.
(Embeddings are made afterwards by embed_users.py, so they can be cut at the label date.)

What this adds on top of the plain pragmatiq pretrainer, without changing pragmatiq:
  * --model-name   names the model; everything is written under <work>/runs/<model-name>/.
  * Split          customers (never rows) are split into train / validation / test. The test
                   share is --test-frac (default 15%); --val-frac of the rest is used for early
                   stopping. The split is stratified by label and saved to <work>/split_*.json,
                   so every model in the same work dir is trained and tested on the same
                   customers. The model never sees validation or test customers while training.
  * Early stopping every --eval-every steps the masked-token loss is measured on validation
                   users; training stops after --patience evaluations without improvement.
                   The best checkpoint is kept as checkpoints/best.pt.
  * Scheduling     pragmatiq's linear warm-up + cosine decay (horizon = --max-steps).
  * Curves         train / validation / test loss, accuracy, perplexity, generalisation gap,
                   loss by mask type, learning rate, gradient norm -> <run>/plots/.
  * No future      histories are cut at the label date (eval_ts) for training and evaluation,
                   so the model only ever reads events from before the prediction date.

Run from Data_Pipeline/ (uv run python ...):
    # labels first:  python build_labels.py
    python train_pragma.py --model-name fm_A --labels labels\\default_12m_20260601.parquet \\
        --shards pipeline_runs\\exp2_full_20261201-000202\\tokenized
    python train_pragma.py --model-name fm_B --labels ... --shards ... --set dropout=0.2 --set p_token=0.2
    python train_pragma.py --model-name fm_A --labels ... --shards ... --resume       # continue
    python train_pragma.py --model-name fm_A --plot-only                              # redraw plots
Smoke test: add --max-steps 40 --eval-every 20 --eval-users 20 --patience 2
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import time
from pathlib import Path

from common import ensure_utf8

ensure_utf8()   # must run before pragmatiq is imported (Windows code page vs the tokenizer files)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pragmatiq import api
from pragmatiq.data.collate import TruncatingCollator
from pragmatiq.data.dataset import DynamicBatchSampler, ShardDataLoader, ShardDataset
from pragmatiq.data.tokenizer import PragmaTokenizer
from pragmatiq.models.heads import LABEL_SMOOTHING
from pragmatiq.models.pragmatiq import ModelConfig, PragmaModel
from pragmatiq.runs.run import Run
from pragmatiq.runs.tracking import MetricLogger
from pragmatiq.training.masking import TYPE_NAMES
from pragmatiq.training.pretrainer import PreTrainer, TrainConfig, seed_everything

from common import DEFAULT_WORK, describe_split, get_or_create_split, read_label_table, split_path
from plotting import plot_pretraining
from validate_tokenized import run_validation

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "Data_intake" / "Data_intake" / "out" / "demo10k"

# Continuous money/score fields from output_report.json. The intake report
# suggests BPE/drop for these, but pragmatiq bins numbers into percentile
# buckets, which is what we want; pinning them avoids the cardinality heuristic.
NUMERIC_KEYS = (
    "amount", "amt_txn", "balance_before", "current_balance", "fx_rate",
    "minimum_due", "total_aum", "overdue_amount", "overdue_principal_amt",
    "credit_score_internal",
)

TOKENIZER_CONFIG = {
    "target_vocab": 28_000,
    "n_buckets": 64,
    "categorical_threshold": 1000,
    "force_numeric": list(NUMERIC_KEYS),
    "max_events_per_user": 6500,   # p99 in your data is ~5.4k events/user
    "max_event_tokens": 24,
    "calendar_tz": "UTC",
    "seed": 0,
}


def parse_overrides(items: list[str] | None) -> dict[str, object]:
    """`--set dropout=0.2 --set p_token=0.2` -> {"dropout": 0.2, "p_token": 0.2}."""
    out: dict[str, object] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        try:
            out[key.strip()] = json.loads(value)
        except json.JSONDecodeError:
            out[key.strip()] = value
    return out


# --------------------------------------------------------------------------- held-out evaluation
@torch.no_grad()
def evaluate(trainer: PreTrainer, loader: ShardDataLoader, seed: int) -> dict[str, float]:
    """Masked-token loss and accuracy on a fixed set of users.

    The masking stream is re-seeded on every call, so each evaluation masks the same tokens
    and the numbers are comparable across steps. Dropout is off. Loss uses the same label
    smoothing as training; `ce` is the plain cross-entropy (for perplexity).
    """
    model, head, device = trainer.model, trainer.head, trainer.fabric.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n_codes = max(TYPE_NAMES) + 1
    n_tok, loss_sum, ce_sum, correct = 0, 0.0, 0.0, 0
    type_sum = torch.zeros(n_codes, dtype=torch.float64)
    type_n = torch.zeros(n_codes, dtype=torch.float64)
    model.eval()
    head.eval()
    try:
        for batch in loader:
            batch = batch.to(device)
            masked = trainer.masker(batch, gen)
            masked_batch = dataclasses.replace(batch, value_ids=masked.input_value_ids, feed_text=masked.feed_text)
            out = model(masked_batch)
            sel = masked.selected_idx
            if sel.numel() == 0:
                continue
            logits = head(out, model.embedding_weight, sel).float()
            targets = masked.labels[sel]
            keep = targets != -100
            if not bool(keep.any()):
                continue
            logits, targets = logits[keep], targets[keep]
            per_tok = F.cross_entropy(logits, targets, label_smoothing=LABEL_SMOOTHING, reduction="none")
            n_tok += int(targets.numel())
            loss_sum += float(per_tok.sum())
            ce_sum += float(F.cross_entropy(logits, targets, reduction="sum"))
            correct += int((logits.argmax(-1) == targets).sum())
            mtype = masked.mask_type[sel][keep].long()
            type_sum.index_add_(0, mtype.cpu(), per_tok.double().cpu())
            type_n += torch.bincount(mtype.cpu(), minlength=n_codes).double()
    finally:
        model.train()
        head.train()
    if n_tok == 0:
        raise RuntimeError("evaluation selected no masked tokens; raise --eval-users")
    result = {"loss": loss_sum / n_tok, "ce": ce_sum / n_tok, "acc": correct / n_tok, "n_masked": float(n_tok)}
    for code, name in TYPE_NAMES.items():
        if type_n[code] > 0:
            result[f"loss_{name}"] = float(type_sum[code] / type_n[code])
    return result


def windows_safe_truncate(logger: MetricLogger):
    """A replacement for `logger.truncate_after` that works on Windows.

    pragmatiq's version swaps metrics.jsonl while the logger still holds it open, which
    Windows refuses (PermissionError) every time a checkpoint is loaded. This closes the file
    first. It is attached to the logger object only; pragmatiq itself is not modified.
    """
    def truncate_after(step: int) -> None:
        path = logger.dir / "metrics.jsonl"
        logger._fh.flush()
        logger._fh.close()
        kept = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    if line.strip() and int(json.loads(line).get("step", -1)) <= step:
                        kept.append(line)
                except (ValueError, json.JSONDecodeError):
                    continue
            path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        logger._fh = open(path, "a")
    return truncate_after


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def best_so_far(rows: list[dict], min_delta: float) -> tuple[float, int | None, int]:
    """(best validation loss, its step, evaluations since the best) from the eval history."""
    best, best_step, bad = math.inf, None, 0
    for r in rows:
        if r["val_loss"] < best - min_delta:
            best, best_step, bad = r["val_loss"], r["step"], 0
        else:
            bad += 1
    return best, best_step, bad


# --------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-name", "--run-name", dest="model_name", required=True,
                   help="name of this model; outputs go to <work>/runs/<model-name>/")
    p.add_argument("--labels", type=Path, default=None,
                   help="label parquet from build_labels.py (needed to stratify the split and to cut histories)")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="dir with events.parquet + profiles.parquet")
    p.add_argument("--shards", type=Path, default=None,
                   help="use these tokenized shards (e.g. a pipeline run's tokenized/ folder) and skip steps 1-3")
    p.add_argument("--work", type=Path, default=DEFAULT_WORK, help="output dir for shards, runs, split")
    p.add_argument("--model-size", default="nano", choices=["nano", "small", "medium", "large"],
                   help="nano is the only practical size on CPU")
    p.add_argument("--max-steps", type=int, default=2000, help="upper bound; early stopping usually ends sooner")
    p.add_argument("--token-budget", type=int, default=8192, help="tokens per batch")
    p.add_argument("--seed", type=int, default=0, help="training seed (init, masking, batch order)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override any pragmatiq training/model field, e.g. --set dropout=0.2 --set p_token=0.2 (repeatable)")
    p.add_argument("--auto-config", action="store_true",
                   help="let pragmatiq size batch/schedule from data+device instead of the flags above")
    g = p.add_argument_group("split and early stopping")
    g.add_argument("--test-frac", type=float, default=0.15, help="share of customers held out for testing")
    g.add_argument("--val-frac", type=float, default=0.10, help="share of the remaining customers used for early stopping")
    g.add_argument("--split-seed", type=int, default=0)
    g.add_argument("--split", type=Path, default=None, help="split file (default: <work>/split_seed*_test*_val*.json)")
    g.add_argument("--eval-every", type=int, default=100, help="steps between held-out evaluations")
    g.add_argument("--patience", type=int, default=5, help="evaluations without improvement before stopping")
    g.add_argument("--min-delta", type=float, default=1e-3, help="smallest validation-loss drop that counts")
    g.add_argument("--eval-users", type=int, default=150,
                   help="customers per part (train / validation / test) used for each evaluation; more is slower")
    g.add_argument("--no-truncate", action="store_true", help="do not cut histories at the label date (not advised)")
    p.add_argument("--n-workers", type=int, default=4, help="tokenizer worker processes")
    p.add_argument("--retokenize", action="store_true", help="rebuild shards even if they exist")
    p.add_argument("--resume", action="store_true", help="continue runs/<model-name> from its last checkpoint")
    p.add_argument("--plot-only", action="store_true", help="only redraw the plots of an existing model")
    p.add_argument("--validation-dir", type=Path, default=None,
                   help="root for validation reports (default: <work>/validation_reports)")
    p.add_argument("--skip-validation", action="store_true", help="skip the tokenized-shard validation step")
    p.add_argument("--strict-validation", action="store_true",
                   help="stop before pretraining when the shard validation has FAIL or ERROR checks")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    work = args.work
    runs_root = work / "runs"
    run_dir = runs_root / args.model_name

    if args.plot_only:
        if not run_dir.exists():
            raise SystemExit(f"no model at {run_dir}")
        print("plots:", plot_pretraining(run_dir, run_dir / "plots", args.model_name))
        return
    if args.labels is None:
        raise SystemExit("--labels is required (run build_labels.py first)")
    if run_dir.exists() and not args.resume:
        raise SystemExit(f"{run_dir} already exists. Pick another --model-name, or pass --resume to continue it.")
    if args.resume and not run_dir.exists():
        raise SystemExit(f"--resume given but {run_dir} does not exist")
    work.mkdir(parents=True, exist_ok=True)

    # ---- steps 1-3: validate raw files, tokenize, validate shards (skipped when shards are given)
    if args.shards:
        shard_dir = args.shards
        print(f"[1-3] using tokenized shards in {shard_dir}")
    else:
        shard_dir = work / "tok"
        print(f"[1/5] validating {args.data}")
        report = api.validate(args.data)
        for w in report["warnings"]:
            print("  warning:", w)
        if not report["ok"]:
            for e in report["errors"]:
                print("  ERROR:", e)
            raise SystemExit("dataset failed validation; fix the errors above")
        shards_reused = not (args.retokenize or not (shard_dir / "shard_manifest.json").exists())
        if not shards_reused:
            print(f"[2/5] tokenizing -> {shard_dir}")
            manifest = api.tokenize(args.data, shard_dir, config=TOKENIZER_CONFIG, n_workers=args.n_workers)
            print(f"  vocab={manifest.get('vocab_size')} users={manifest.get('n_users')}")
        else:
            print(f"[2/5] reusing shards in {shard_dir} (pass --retokenize to rebuild)")
        if args.skip_validation:
            print("[3/5] skipping tokenized-shard validation (--skip-validation)")
        else:
            print(f"[3/5] validating tokenized shards in {shard_dir}")
            validation = run_validation(
                shard_dir, args.validation_dir or work / "validation_reports", run_name=args.model_name,
                vocab_file=shard_dir / "tokenizer" / "tokenizer.json",
                extra_meta={"events_profiles_dir": str(args.data), "shards_reused": shards_reused,
                            "tokenizer_config": TOKENIZER_CONFIG})
            if not validation["ok"]:
                msg = f"shard validation found problems; see {validation['report_dir']}"
                if args.strict_validation:
                    raise SystemExit(msg)
                print(f"  WARNING: {msg}\n  continuing (pass --strict-validation to stop here instead)")

    # ---- step 4: split customers into train / validation / test
    uids, lab, eval_us = read_label_table(args.labels)
    label_map = dict(zip(uids, lab.tolist()))
    ds = ShardDataset(shard_dir)
    universe = [u for u in ds.user_ids if u in label_map]   # customers with both a history and a label
    print(f"[4/5] split: {len(universe):,} customers have shards and a label "
          f"({len(ds.user_ids) - len(universe):,} shard users without a label are left out)")
    split_file = args.split or split_path(work, args.split_seed, args.test_frac, args.val_frac)
    split = get_or_create_split(split_file, universe, label_map, args.test_frac, args.val_frac, args.split_seed)
    print(f"  split file: {split_file}\n{describe_split(split, label_map)}")
    if min(len(split[k]) for k in split) == 0:
        raise SystemExit("one part of the split is empty; use more users")

    position = {u: i for i, u in enumerate(ds.user_ids)}
    cutoffs = None
    if eval_us is not None and not args.no_truncate:
        cutoffs = {u: int(t) for u, t in zip(uids, eval_us) if u in position}
        print(f"  histories are cut at eval_ts ({len(cutoffs):,} users): the model never reads later events")
    collator = TruncatingCollator(cutoffs, max_events=ds.max_events) if cutoffs else None

    # ---- step 5: pretrain with periodic held-out evaluation and early stopping
    print(f"[5/5] pretraining '{args.model_name}' ({args.model_size})")
    overrides = parse_overrides(args.set)
    if args.auto_config:
        config: str | dict = "auto"
        overrides = {"max_steps": args.max_steps, **overrides}
    else:
        config = {
            "max_steps": args.max_steps,
            "token_budget": args.token_budget,
            "warmup_steps": max(10, args.max_steps // 10),
            "checkpoint_every_min": 10.0,
            "log_every": 20,
            "devices": 1,
            "seed": args.seed,
        }
    resuming = args.resume
    plan = api.pretrain_plan(shard_dir, model_size=args.model_size, config=config, run_name=args.model_name,
                             runs_root=runs_root, resume="auto" if resuming else None, **overrides)
    print("  device:", plan["device"], "| dim:", plan["dim"], "| max steps:", plan["max_steps"],
          "| token_budget:", plan["token_budget"], "| dropout:", plan["dropout"], "| weight_decay:", plan["weight_decay"])

    tok = PragmaTokenizer.load(shard_dir / "tokenizer")
    tcfg = TrainConfig(**{k: plan[k] for k in TrainConfig.__dataclass_fields__ if k in plan})
    arch = {k: plan[k] for k in ModelConfig.__dataclass_fields__ if k != "vocab_size" and k in plan}
    mcfg = ModelConfig.preset(plan["model_size"], tok.vocab_size, overrides=arch)
    resolved = {k: v for k, v in plan.items() if k not in ("device", "tokenizer_hash", "resuming")}

    seed_everything(tcfg.seed, tcfg.deterministic)
    model = PragmaModel(mcfg)
    run = Run.open(args.model_name, runs_root) if resuming else Run.create(
        args.model_name, resolved, tcfg.seed, tok.content_hash, runs_root, tokenizer_src=shard_dir / "tokenizer")
    logger = MetricLogger(run.dir, wandb=tcfg.wandb, wandb_project=tcfg.wandb_project,
                          run_name=args.model_name, config=resolved)
    logger.truncate_after = windows_safe_truncate(logger)
    trainer = PreTrainer(model, run, tcfg, tok.content_hash, logger=logger)

    train_sampler = DynamicBatchSampler(ds.index, token_budget=tcfg.token_budget, seed=tcfg.seed,
                                        subset=[position[u] for u in split["train"]])
    loader = ShardDataLoader(ds, train_sampler, collator=collator, prefetch=tcfg.prefetch_batches,
                             pin_memory=str(trainer.fabric.device).startswith("cuda"))

    rng = np.random.default_rng(args.split_seed)
    eval_loaders: dict[str, ShardDataLoader] = {}
    for part in ("train", "val", "test"):
        users = split[part]
        chosen = [users[i] for i in sorted(rng.choice(len(users), size=min(args.eval_users, len(users)), replace=False))]
        sampler = DynamicBatchSampler(ds.index, token_budget=tcfg.token_budget, shuffle=False,
                                      subset=[position[u] for u in chosen])
        eval_loaders[part] = ShardDataLoader(ds, sampler, collator=collator, prefetch=0)

    eval_path = run.dir / "eval_metrics.jsonl"
    history: list[dict] = []
    if resuming:
        trainer.fit(loader, resume="auto", max_steps=0)        # restores weights, optimiser, schedule, sampler
        history = [r for r in read_rows(eval_path) if r["step"] <= trainer.step]
        write_rows(eval_path, history)
    best_val, best_step, bad = best_so_far(history, args.min_delta)
    print(f"  early stopping: evaluate every {args.eval_every} steps on up to {args.eval_users} users per part, "
          f"patience {args.patience}")

    started = resuming
    t_start = time.time()
    while trainer.step < tcfg.max_steps and bad < args.patience:
        target = min((trainer.step // args.eval_every + 1) * args.eval_every, tcfg.max_steps)
        trainer.fit(loader, resume="auto" if started else None, max_steps=target)
        started = True

        row: dict = {"step": trainer.step, "minutes": round((time.time() - t_start) / 60, 2)}
        for part, ld in eval_loaders.items():
            m = evaluate(trainer, ld, seed=args.seed)
            row[f"{part}_loss"], row[f"{part}_ce"], row[f"{part}_acc"] = m["loss"], m["ce"], m["acc"]
            if part == "val":
                row.update({f"val_{k}": v for k, v in m.items() if k.startswith("loss_")})
        history.append(row)
        with eval_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

        if row["val_loss"] < best_val - args.min_delta:
            best_val, best_step, bad = row["val_loss"], trainer.step, 0
            trainer.save_checkpoint(loader, "best.pt")
            mark = "  <- new best, saved best.pt"
        else:
            bad += 1
            mark = f"  (no improvement {bad}/{args.patience})"
        print(f"  eval @ step {trainer.step}: loss train {row['train_loss']:.4f} | val {row['val_loss']:.4f} | "
              f"test {row['test_loss']:.4f}   acc val {row['val_acc']:.3f}{mark}", flush=True)
        try:
            plot_pretraining(run.dir, run.dir / "plots", args.model_name)
        except Exception as exc:  # a plotting problem must never stop training
            print("  (plotting skipped:", exc, ")")

    stopped_early = bad >= args.patience and trainer.step < tcfg.max_steps
    logger.close()
    ds.close()

    at_best = next((r for r in history if r["step"] == best_step), {})
    summary = {
        "model_name": args.model_name, "model_size": args.model_size, "steps_trained": trainer.step,
        "max_steps": tcfg.max_steps, "stopped_early": stopped_early, "best_step": best_step,
        "best_val_loss": best_val if best_step is not None else None, "test_loss_at_best": at_best.get("test_loss"),
        "test_acc_at_best": at_best.get("test_acc"), "split_file": str(split_file),
        "split_sizes": {k: len(v) for k, v in split.items()}, "histories_cut_at_eval_ts": bool(cutoffs),
        "labels": str(args.labels), "shards": str(shard_dir), "config": resolved,
    }
    (run.dir / "pretrain_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nDone. {'Early stopping at' if stopped_early else 'Reached'} step {trainer.step}; "
          f"best validation loss {best_val:.4f} at step {best_step}.")
    print(f"Model     : {run.dir}  (use checkpoints/best.pt)\nCurves    : {run.dir / 'plots' / 'pretrain_curves.png'}")
    print(f"Next      : python embed_users.py --model-name {args.model_name} --labels {args.labels}")


if __name__ == "__main__":  # required on Windows for the tokenizer's worker processes
    main()
