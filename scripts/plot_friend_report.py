"""Plot Yogesh's fm_medium run: pretraining from the raw logs, heads from the report.

    python scripts/plot_friend_report.py --run ~/intake-bench/upstream/friend_fm_medium \
        --out outputs/friend_report

Pretraining panels read the run folder pushed in yogesh-siriusai/pragma @ ff7f377
(Data_Pipeline/pragma_runs/runs/fm_medium: eval_metrics.jsonl, metrics.jsonl).
The head results (ROC-AUC, PR-AUC, defaulters caught, MLP variants) are not in the
repo as files, so those panels use values transcribed from Tables 6-8 of
fm_medium_default_prediction_report.pdf (@ 521b9a9).
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C1, C2, C3 = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#eeeeee"

def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# Table 7: seed-0 test results with 95% bootstrap ranges
HEADS = ["MLP", "Logistic regression", "XGBoost"]
HEAD_COLORS = [C1, C2, C3]
ROC = {  # population -> head -> (point, lo, hi)
    "All customers\n(1,272 test, 6 defaulters)": [(0.896, 0.83, 0.95), (0.882, 0.81, 0.95), (0.909, 0.86, 0.95)],
    "Card/loan customers\n(895 test, 6 defaulters)": [(0.845, 0.78, 0.90), (0.862, 0.78, 0.94), (0.872, 0.77, 0.94)],
}
PR = {
    "All customers": [(0.027, 0.010, 0.075), (0.028, 0.007, 0.087), (0.029, 0.011, 0.069)],
    "Card/loan": [(0.024, 0.009, 0.060), (0.033, 0.011, 0.112), (0.035, 0.012, 0.096)],
}
BASE_RATE = {"All customers": 0.0047, "Card/loan": 0.0067}

# Table 8: test defaulters (of 6) found in the top 5 / 10 / 20 % (seed 0)
CAUGHT = {
    "All customers": [[1, 3, 5], [2, 2, 5], [1, 5, 6]],
    "Card/loan": [[0, 1, 5], [2, 2, 5], [2, 3, 5]],
}

# Table 6: MLP class-imbalance variants, mean of 3 seeds
VARIANTS = ["Full weight (x208)", "Sqrt weight (x14.4)", "Sqrt + balanced batches",
            "... + stop on val PR-AUC", "... + focal loss", "... + ranking loss", "All of the above"]
VAR_VAL_ROC = [0.813, 0.810, 0.781, 0.790, 0.784, 0.793, 0.792]
VAR_TEST_ROC = [0.904, 0.880, 0.909, 0.901, 0.908, 0.904, 0.907]
VAR_CARD_ROC = [0.817, 0.817, 0.857, 0.830, 0.825, 0.830, 0.832]


def style(ax, title, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(Path.home() / "intake-bench/upstream/friend_fm_medium"))
    ap.add_argument("--out", default="outputs/friend_report")
    args = ap.parse_args()
    run, out = Path(args.run).expanduser(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = load_jsonl(run / "eval_metrics.jsonl")
    tr = load_jsonl(run / "metrics.jsonl")
    best = min(ev, key=lambda r: r["val_loss"])
    es = [r["step"] for r in ev]
    ts = [r["step"] for r in tr]

    fig, axes = plt.subplots(5, 2, figsize=(14, 25))

    # (a) held-out eval loss
    ax = axes[0, 0]
    for k, lab, c in (("train_loss", "train", C1), ("val_loss", "val", C2), ("test_loss", "test", C3)):
        ax.plot(es, [r[k] for r in ev], color=c, lw=2, marker="o", ms=5, label=lab)
    ax.axvline(best["step"], color="#999999", ls=":", lw=1)
    ax.annotate(f"best val loss: step {best['step']:,}\nval {best['val_loss']:.3f} · test {best['test_loss']:.3f}",
                (best["step"], best["val_loss"]), xytext=(-170, 45), textcoords="offset points", fontsize=8.5,
                color=INK, arrowprops=dict(arrowstyle="-", color="#999999"))
    style(ax, "(a) Held-out masked-token loss, every 250 steps", "optimiser step", "loss (label smoothing 0.1)")
    ax.legend(frameon=False, fontsize=9)

    # (b) held-out accuracy
    ax = axes[0, 1]
    for k, lab, c in (("train_acc", "train", C1), ("val_acc", "val", C2), ("test_acc", "test", C3)):
        ax.plot(es, [r[k] for r in ev], color=c, lw=2, marker="o", ms=5, label=lab)
    ax.axvline(best["step"], color="#999999", ls=":", lw=1)
    style(ax, "(b) Held-out masked-token accuracy", "optimiser step", "accuracy")
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    # (c) val loss by masking type
    ax = axes[1, 0]
    for k, lab, c in (("val_loss_token", "token mask", C1), ("val_loss_key", "key mask", C2),
                      ("val_loss_event", "event mask", C3)):
        ax.plot(es, [r[k] for r in ev], color=c, lw=2, marker="o", ms=5, label=lab)
    style(ax, "(c) Validation loss by masking type", "optimiser step", "loss")
    ax.legend(frameon=False, fontsize=9)

    # (d) val perplexity from plain CE
    ax = axes[1, 1]
    import math
    ax.plot(es, [math.exp(r["val_ce"]) for r in ev], color=C2, lw=2, marker="o", ms=5, label="val")
    ax.plot(es, [math.exp(r["test_ce"]) for r in ev], color=C3, lw=2, marker="o", ms=5, label="test")
    for r in (ev[0], best):
        ax.annotate(f"{math.exp(r['val_ce']):.2f}", (r["step"], math.exp(r["val_ce"])), xytext=(6, 6),
                    textcoords="offset points", fontsize=8.5, color=INK)
    style(ax, "(d) Perplexity, exp(plain cross-entropy)", "optimiser step", "perplexity")
    ax.legend(frameon=False, fontsize=9)

    # (e) per-step training loss + MLM accuracy (two charts' worth of data -> loss only, acc in (b))
    ax = axes[2, 0]
    ax.plot(ts, [r["loss"] for r in tr], color=C1, lw=1.5, label="training loss (per log step)")
    ax.set_ylim(1.4, max(r["loss"] for r in tr[3:]) + 0.2)
    style(ax, "(e) Training loss, every 10 steps (metrics.jsonl)", "optimiser step", "loss")
    ax.text(0.98, 0.9, f"start {tr[0]['loss']:.2f} (off scale) → end {tr[-1]['loss']:.3f}", transform=ax.transAxes,
            ha="right", fontsize=8.5, color=INK2)

    # (f) throughput
    ax = axes[2, 1]
    tw = [r["tokens_per_sec_window"] / 1e3 for r in tr]
    med = statistics.median(r["tokens_per_sec_window"] for r in tr[len(tr) // 20:]) / 1e3
    ax.plot(ts, tw, color=C1, lw=1.5, label="tokens/s (window)")
    ax.axhline(med, color="#999999", ls="--", lw=1)
    ax.text(ts[-1], med - 3.5, f"median {med:,.1f}k tok/s", ha="right", fontsize=8.5, color=INK)
    ax.set_ylim(0, max(tw) * 1.15)
    style(ax, "(f) Training throughput on the A10G (SDPA, no flash-attn)", "optimiser step", "thousand tokens / s")

    # (g) test ROC-AUC with 95% CI (report)
    ax = axes[3, 0]
    groups = list(ROC)
    w = 0.25
    for gi, g in enumerate(groups):
        for hi, (p, lo, hi_) in enumerate(ROC[g]):
            x = gi + (hi - 1) * w
            ax.errorbar(x, p, yerr=[[p - lo], [hi_ - p]], fmt="o", color=HEAD_COLORS[hi], ms=8, capsize=4, lw=2,
                        label=HEADS[hi] if gi == 0 else None)
            ax.text(x + 0.04, p, f"{p:.3f}", va="center", fontsize=8.5, color=INK)
    ax.axhline(0.5, color="#bbbbbb", ls="--", lw=1)
    ax.text(1.45, 0.51, "random 0.5", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0.45, 1.0)
    style(ax, "(g) Test ROC-AUC, 95% bootstrap range (report Table 7)", None, "ROC-AUC")
    ax.legend(frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.06))

    # (h) test PR-AUC with CI vs base rate (report)
    ax = axes[3, 1]
    for gi, g in enumerate(PR):
        for hi, (p, lo, hi_) in enumerate(PR[g]):
            x = gi + (hi - 1) * w
            ax.errorbar(x, p, yerr=[[p - lo], [hi_ - p]], fmt="o", color=HEAD_COLORS[hi], ms=8, capsize=4, lw=2,
                        label=HEADS[hi] if gi == 0 else None)
            ax.text(x + 0.04, p, f"{p:.3f}", va="center", fontsize=8.5, color=INK)
        ax.hlines(BASE_RATE[g], gi - 0.4, gi + 0.4, color="#999999", ls="--", lw=1)
        ax.text(gi + 0.4, BASE_RATE[g] + 0.002, f"base rate {BASE_RATE[g]}", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(len(PR)), list(PR))
    ax.set_ylim(0, 0.12)
    style(ax, "(h) Test PR-AUC, 95% bootstrap range (report Table 7)", None, "PR-AUC")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # (i) defaulters caught in top k% (report)
    ax = axes[4, 0]
    cats = [f"{pop}\ntop {k}%" for pop in CAUGHT for k in (5, 10, 20)]
    xs = range(len(cats))
    bw = 0.26
    for hi in range(3):
        vals = [CAUGHT[pop][hi][ki] for pop in CAUGHT for ki in range(3)]
        bars = ax.bar([x + (hi - 1) * bw for x in xs], vals, width=bw - 0.03, color=HEAD_COLORS[hi], label=HEADS[hi])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, str(v), ha="center", fontsize=8, color=INK)
    ax.axvline(2.5, color="#dddddd", lw=1)
    ax.set_xticks(list(xs), cats, fontsize=8)
    ax.set_ylim(0, 6.6)
    style(ax, "(i) Test defaulters found (of 6) in the top k% (report Table 8)", None, "defaulters found")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # (j) MLP class-imbalance variants (report)
    ax = axes[4, 1]
    y = list(range(len(VARIANTS)))[::-1]
    for vals, lab, c, dy in ((VAR_VAL_ROC, "val ROC-AUC", C1, 0.22), (VAR_TEST_ROC, "test ROC-AUC", C2, 0.0),
                             (VAR_CARD_ROC, "card/loan test ROC-AUC", C3, -0.22)):
        ax.scatter(vals, [yy + dy for yy in y], color=c, s=45, label=lab, zorder=3)
    ax.set_yticks(y, VARIANTS, fontsize=8.5)
    ax.set_xlim(0.75, 0.93)
    style(ax, "(j) MLP class-imbalance variants, mean of 3 seeds (report Table 6)", "ROC-AUC", None)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.45, -0.2), ncol=3)

    fig.suptitle(f"fm_medium (Yogesh): {len(ev)} held-out evals, {ts[-1]:,} steps, "
                 f"peak GPU {max(r['gpu_mem_gb'] for r in tr):.1f} GB, cut 2026-06-01",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.004, "(a)-(f): raw logs, yogesh-siriusai/pragma @ ff7f377, Data_Pipeline/pragma_runs/runs/fm_medium. "
             "(g)-(j): values transcribed from fm_medium_default_prediction_report.pdf (@ 521b9a9); "
             "head metric files are not in the repo.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.01, 1, 0.985), h_pad=3)
    path = out / "friend_fm_medium_metrics.png"
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
