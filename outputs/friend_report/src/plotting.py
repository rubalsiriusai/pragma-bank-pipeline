"""Training-curve and performance plots for the pretraining run and the downstream heads.

Colour follows the data split, in the same order in every chart:
train = blue, validation = orange, test = aqua (the first three slots of the validated
categorical palette, which stay distinguishable for colour-blind readers). Every chart with
two or more lines has a legend, so colour is never the only cue, and the numbers behind each
chart are also saved as CSV next to the PNG.

Nothing here needs a GPU or the pragmatiq package.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
LABELS = {"train": "train", "val": "validation", "test": "test"}
SPLITS = ("train", "val", "test")
EXTRA = ["#6a4ce2", "#ee7fac", "#f2a600", "#008a17"]  # categorical slots 7, 5, 4, 6 (mask types)

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2.0,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


# --------------------------------------------------------------------------- helpers
def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _xy(rows: Sequence[dict[str, Any]], xkey: str, ykey: str) -> tuple[np.ndarray, np.ndarray]:
    pts = [(r[xkey], r[ykey]) for r in rows
           if ykey in r and r[ykey] is not None and isinstance(r[ykey], (int, float)) and math.isfinite(r[ykey])]
    if not pts:
        return np.array([]), np.array([])
    x, y = zip(*pts)
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def _smooth(y: np.ndarray, window: int = 5) -> np.ndarray:
    if len(y) < window:
        return y
    kernel = np.ones(window) / window
    padded = np.concatenate([np.full(window - 1, y[0]), y])
    return np.convolve(padded, kernel, mode="valid")


def _line(ax, x, y, split: str, label: str | None = None, **kw) -> None:
    if len(x) == 0:
        return
    marker = "o" if len(x) <= 40 else None
    ax.plot(x, y, color=COLORS[split], label=label or LABELS[split], marker=marker, markersize=4,
            markeredgecolor="white", markeredgewidth=0.8, **kw)


def _empty(ax, text: str = "no data yet") -> None:
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=INK_2)


def _finish(ax, title: str, xlabel: str, ylabel: str = "") -> None:
    ax.set_title(title)
    if xlabel in ("step", "epoch"):
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    handles, _ = ax.get_legend_handles_labels()
    if len(handles) >= 2:
        ax.legend(loc="best")


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- pretraining
def plot_pretraining(run_dir: str | Path, out_dir: str | Path | None = None,
                     model_name: str | None = None) -> Path | None:
    """Pretraining curves from `metrics.jsonl` (train, logged by pragmatiq) and
    `eval_metrics.jsonl` (written by train_pragma.py: train / validation / test, fixed users,
    fixed masks, dropout off).

    "train (running)" is the loss the trainer logs while learning (dropout on, a different
    batch every time, so it is noisy). The "train" line is the same fixed set of training
    users scored in eval mode like validation and test, so the three are directly comparable.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    logged = _read_jsonl(run_dir / "metrics.jsonl")
    ev = _read_jsonl(run_dir / "eval_metrics.jsonl")
    if not logged and not ev:
        return None
    name = model_name or run_dir.name

    val_x, val_y = _xy(ev, "step", "val_loss")
    best_step = float(val_x[int(np.argmin(val_y))]) if len(val_y) else None

    fig, axes = plt.subplots(2, 4, figsize=(20, 8.6))
    ax = axes.ravel()

    # 0 · loss
    lx, ly = _xy(logged, "step", "loss")
    if len(lx):
        ax[0].plot(lx, ly, color=COLORS["train"], alpha=0.35, linewidth=1.2, label="train (running, noisy)")
    for split in SPLITS:
        _line(ax[0], *_xy(ev, "step", f"{split}_loss"), split)
    if not len(lx) and not len(val_x):
        _empty(ax[0])
    if best_step is not None:
        ax[0].axvline(best_step, color=INK_2, linestyle=":", linewidth=1.2, label=f"best validation (step {int(best_step)})")
    _finish(ax[0], "Masked-token loss (lower is better)", "step", "cross-entropy, label smoothing 0.1")

    # 1 · accuracy
    ax_x, ax_y = _xy(logged, "step", "mlm_acc")
    if len(ax_x):
        ax[1].plot(ax_x, ax_y, color=COLORS["train"], alpha=0.35, linewidth=1.2, label="train (running, noisy)")
    for split in SPLITS:
        _line(ax[1], *_xy(ev, "step", f"{split}_acc"), split)
    if not len(ax_x) and not len(val_x):
        _empty(ax[1])
    if best_step is not None:
        ax[1].axvline(best_step, color=INK_2, linestyle=":", linewidth=1.2)
    _finish(ax[1], "Masked-token accuracy (higher is better)", "step", "share of masked tokens predicted")

    # 2 · perplexity
    for split in SPLITS:
        x, y = _xy(ev, "step", f"{split}_ce")
        _line(ax[2], x, np.exp(y), split)
    if not len(val_x):
        _empty(ax[2])
    _finish(ax[2], "Perplexity (exp of plain cross-entropy)", "step", "perplexity")

    # 3 · generalisation gap
    tx, ty = _xy(ev, "step", "train_loss")
    for split in ("val", "test"):
        x, y = _xy(ev, "step", f"{split}_loss")
        common = [i for i, s in enumerate(x) if s in set(tx)]
        if common:
            gap = np.array([y[i] - ty[list(tx).index(x[i])] for i in common])
            _line(ax[3], x[common], gap, split, label=f"{LABELS[split]} − train")
    ax[3].axhline(0, color=AXIS, linewidth=1.0)
    if not len(val_x):
        _empty(ax[3])
    _finish(ax[3], "Generalisation gap (loss, held-out − train)", "step", "gap (above 0 = overfitting)")

    # 4 · validation loss by mask type
    types = sorted({k[len("val_loss_"):] for r in ev for k in r if k.startswith("val_loss_")})
    for color, kind in zip(EXTRA, types):
        x, y = _xy(ev, "step", f"val_loss_{kind}")
        if len(x):
            ax[4].plot(x, y, color=color, label=f"{kind} masking", marker="o" if len(x) <= 40 else None,
                       markersize=4, markeredgecolor="white", markeredgewidth=0.8)
    if not types:
        _empty(ax[4])
    _finish(ax[4], "Validation loss by masking type", "step", "cross-entropy")

    # 5-7 · optimisation diagnostics (single series each: the title names the series)
    for a, key, title, ylabel in ((ax[5], "lr_factor", "Learning-rate schedule (warm-up, then cosine)", "× base learning rate"),
                                  (ax[6], "grad_norm", "Gradient norm before clipping", "norm"),
                                  (ax[7], "tokens_per_sec_window", "Training throughput", "tokens per second")):
        x, y = _xy(logged, "step", key)
        if len(x):
            a.plot(x, y if key != "grad_norm" else _smooth(y), color=COLORS["train"])
        else:
            _empty(a)
        if best_step is not None:
            a.axvline(best_step, color=INK_2, linestyle=":", linewidth=1.2)
        _finish(a, title, "step", ylabel)

    fig.suptitle(f"Pretraining · {name}", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = _save(fig, out_dir / "pretrain_curves.png")

    if ev:
        pd.DataFrame(ev).to_csv(out_dir / "pretrain_eval_history.csv", index=False)
    return path


# --------------------------------------------------------------------------- MLP head
def _roc_pr_gains(y: np.ndarray, p: np.ndarray):
    from sklearn.metrics import precision_recall_curve, roc_curve

    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(y[order]) / max(1, y.sum())
    frac = np.arange(1, len(y) + 1) / len(y)
    return (fpr, tpr), (rec, prec), (frac, cum)


def plot_mlp(history: Sequence[dict[str, Any]], preds: pd.DataFrame | None, out_dir: str | Path,
             model_name: str = "", best_epoch: int | None = None) -> list[Path]:
    """Per-epoch curves (loss, accuracy, balanced accuracy, ROC-AUC, PR-AUC, learning rate) and
    the final ROC / precision-recall / cumulative-gains curves for train, validation and test.

    ``preds`` has columns split, label, prob for the restored best model.
    Accuracy and balanced accuracy use a 0.5 threshold; because the loss is weighted toward the
    rare class, plain accuracy is expected to sit well below 99%. Rely on the AUC panels.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(history)
    paths: list[Path] = []
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "history.csv", index=False)

        fig, axes = plt.subplots(2, 3, figsize=(16, 8.4))
        ax = axes.ravel()
        panels = (("loss", "Loss (weighted BCE, lower is better)", "loss"),
                  ("acc", "Accuracy at 0.5 (see note)", "accuracy"),
                  ("bacc", "Balanced accuracy at 0.5", "mean of recall on each class"),
                  ("roc_auc", "ROC-AUC (higher is better)", "ROC-AUC"),
                  ("pr_auc", "PR-AUC (higher is better)", "PR-AUC"))
        for a, (key, title, ylabel) in zip(ax, panels):
            for split in SPLITS:
                _line(a, *_xy(rows, "epoch", f"{split}_{key}"), split)
            if best_epoch is not None:
                a.axvline(best_epoch, color=INK_2, linestyle=":", linewidth=1.2,
                          label=f"best validation (epoch {best_epoch})" if key == "loss" else None)
            _finish(a, title, "epoch", ylabel)
        x, y = _xy(rows, "epoch", "lr")
        if len(x):
            ax[5].step(x, y, where="post", color=COLORS["train"])
        ax[5].set_yscale("log")
        if best_epoch is not None:
            ax[5].axvline(best_epoch, color=INK_2, linestyle=":", linewidth=1.2)
        _finish(ax[5], "Learning rate (scheduler)", "epoch", "learning rate")
        fig.suptitle(f"MLP head · {model_name}", x=0.01, ha="left", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        paths.append(_save(fig, out_dir / "mlp_curves.png"))

    if preds is not None and len(preds):
        paths.append(plot_performance(preds, out_dir / "mlp_performance_curves.png",
                                      f"MLP head, best epoch · {model_name}"))
    return paths


def plot_performance(preds: pd.DataFrame, path: str | Path, title: str) -> Path:
    """ROC, precision-recall and cumulative-gains curves, one line per split.

    ``preds`` has columns ``split``, ``label`` and ``prob`` (the predictions.parquet layout every
    head writes). Splits with only one class are skipped.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for split in SPLITS:
        part = preds[preds["split"] == split]
        y, p = part["label"].to_numpy(), part["prob"].to_numpy()
        if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
            continue
        (fpr, tpr), (rec, prec), (frac, cum) = _roc_pr_gains(y, p)
        name = f"{LABELS[split]} ({int(y.sum())} of {len(y):,} positive)"
        axes[0].plot(fpr, tpr, color=COLORS[split], label=name)
        axes[1].plot(rec, prec, color=COLORS[split], label=name)
        axes[1].axhline(y.mean(), color=COLORS[split], linestyle=":", linewidth=1.0)
        axes[2].plot(frac * 100, cum, color=COLORS[split], label=name)
    axes[0].plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1.2, label="random")
    axes[2].plot([0, 100], [0, 1], color=AXIS, linestyle="--", linewidth=1.2, label="random")
    axes[2].axvline(5, color=INK_2, linestyle=":", linewidth=1.0)
    axes[2].set_xlim(0, 100)
    axes[1].set_ylim(0, 1.02)
    _finish(axes[0], "ROC curve", "false-positive rate", "true-positive rate")
    _finish(axes[1], "Precision-recall curve (dotted = share of positives)", "recall", "precision")
    _finish(axes[2], "Cumulative gains (dotted line: top 5%)", "% of customers reviewed, highest score first",
            "share of all defaulters found")
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, Path(path))
