"""Helpers shared by train_pragma.py, embed_users.py, train_mlp_head.py and plotting.py.

Nothing here touches the pragmatiq package, so the submodule stays untouched.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_WORK = HERE / "pragma_runs"


def ensure_utf8() -> None:
    """Restart the script in UTF-8 mode on Windows (same trick run_pipeline.py uses).

    pragmatiq reads its tokenizer files with the default encoding, which is cp1252 on Windows
    and cannot decode the BPE vocabulary. Call this before importing pragmatiq. Worker
    processes inherit UTF-8 mode, so they do not restart again.
    """
    if os.name == "nt" and not sys.flags.utf8_mode:
        import subprocess
        raise SystemExit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))


# --------------------------------------------------------------------------- labels
def read_label_table(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray | None]:
    """Read a label parquet -> (user_ids, int labels, eval_ts in microseconds or None)."""
    table = pq.read_table(path)
    missing = {"user_id", "label"} - set(table.column_names)
    if missing:
        raise SystemExit(f"label table {path} is missing column(s) {sorted(missing)}")
    uids = table.column("user_id").to_pylist()
    labels = np.asarray(table.column("label").to_numpy(), dtype=np.int64)
    eval_us = None
    if "eval_ts" in table.column_names:
        eval_us = table.column("eval_ts").cast(pa.int64()).to_numpy()
    return uids, labels, eval_us


# --------------------------------------------------------------------------- split
def make_split(user_ids: Iterable[str], labels: dict[str, int] | None = None, test_frac: float = 0.15,
               val_frac: float = 0.10, seed: int = 0) -> dict[str, list[str]]:
    """User-level train / val / test split, stratified by label when labels are given.

    ``test_frac`` is taken from all users; ``val_frac`` is then taken from what is left
    (so the default 0.15 / 0.10 gives roughly 76.5% train, 8.5% val, 15% test). Users are
    split, never rows, so no customer appears in two parts. Stratifying keeps the rare
    positives in every part. Users without a label form their own stratum.
    """
    rng = np.random.default_rng(seed)
    strata: dict[int, list[str]] = {}
    for uid in sorted(set(user_ids)):
        strata.setdefault(int(labels.get(uid, -1)) if labels else -1, []).append(uid)
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for key in sorted(strata):
        members = strata[key]
        members = [members[i] for i in rng.permutation(len(members))]
        n = len(members)
        n_test = int(round(n * test_frac))
        if n >= 3:
            n_test = max(1, n_test)
        n_val = int(round((n - n_test) * val_frac))
        if n - n_test >= 2:
            n_val = max(1, n_val)
        out["test"] += members[:n_test]
        out["val"] += members[n_test:n_test + n_val]
        out["train"] += members[n_test + n_val:]
    for part in out.values():
        part.sort()
    return out


def split_path(work: Path, seed: int, test_frac: float, val_frac: float) -> Path:
    """Default split file for a work dir. Every model in the same work dir shares it."""
    return work / f"split_seed{seed}_test{round(test_frac * 100)}_val{round(val_frac * 100)}.json"


def get_or_create_split(path: Path, user_ids: Iterable[str], labels: dict[str, int] | None,
                        test_frac: float, val_frac: float, seed: int) -> dict[str, list[str]]:
    """Load the split file if it exists, otherwise create it.

    Reusing one file is what makes two models comparable: they train and are tested on
    exactly the same customers. An existing file must have been made with the same
    fractions and seed, and must cover every user in ``user_ids``.
    """
    user_ids = sorted(set(user_ids))
    if path.exists():
        data = json.loads(path.read_text())
        meta = data["meta"]
        for key, want in (("test_frac", test_frac), ("val_frac", val_frac), ("seed", seed)):
            if abs(float(meta[key]) - float(want)) > 1e-9:
                raise SystemExit(f"{path} was made with {key}={meta[key]}, but {key}={want} was requested. "
                                 "Delete the file to build a new split, or pass --split with another path.")
        known = set(data["train"]) | set(data["val"]) | set(data["test"])
        missing = set(user_ids) - known
        if missing:
            raise SystemExit(f"{path} does not cover {len(missing):,} of the {len(user_ids):,} users in the "
                             "shards. Delete the file to rebuild it (models trained with it must be retrained).")
        keep = set(user_ids)
        return {part: [u for u in data[part] if u in keep] for part in ("train", "val", "test")}
    split = make_split(user_ids, labels, test_frac, val_frac, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"test_frac": test_frac, "val_frac": val_frac, "seed": seed, "n_users": len(user_ids),
            "stratified_by_label": labels is not None}
    path.write_text(json.dumps({"meta": meta, **split}))
    return split


def describe_split(split: dict[str, list[str]], labels: dict[str, int] | None) -> str:
    """One line per part: user count and, when labels are known, the positives."""
    lines = []
    for part in ("train", "val", "test"):
        users = split[part]
        line = f"  {part:5}: {len(users):6,} users"
        if labels:
            pos = sum(1 for u in users if labels.get(u, 0) == 1)
            line += f", {pos} positives ({pos / max(1, len(users)):.2%})"
        lines.append(line)
    return "\n".join(lines)
