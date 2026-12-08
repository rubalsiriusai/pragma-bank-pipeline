"""Compare our flash-attn fm_medium run with Yogesh's SDPA fm_medium run, step by step.

    python scripts/compare_vs_friend.py \
        --theirs ~/intake-bench/upstream/friend_fm_medium \
        --ours outputs/fm_medium_flash/runs/fm_medium_flash \
        --util outputs/fm_medium_flash/util_fm_medium_flash.csv \
        --out outputs/fm_medium_flash/compare

Both runs are his train_pragma.py with the same split, cut, schedule and evaluation; his used
PyTorch SDPA attention, ours flash-attn. Same GPU type (A10G), same torch/CUDA. Tokenizers
differ (his re-fit, vocab 8,842; ours vocab 3,681), so per-token speed is compared on the same
model and batch shape but not on byte-identical batches.

Throughput is compared over the steps both runs completed; the headline is the median
tokens_per_sec_window after the first 5% of shared steps. Time-to-step for his run uses his
own cumulative tokens/s (his `minutes` column resets at a resume).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

C_THEIRS, C_OURS = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#eeeeee"
TOKENS_PER_STEP = 6912 * 38


def jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def minutes_to(rows: list[dict], step: int) -> float | None:
    """Training minutes to reach `step`, summed log interval by log interval.

    Each row's tokens_per_sec_window is the rate over the steps since the previous row, so
    time = sum(steps_in_interval * tokens_per_step / window_rate). The cumulative
    tokens_per_sec column is not used: the trainer resets it on every fit() call, and
    train_pragma.py calls fit() once per 250-step evaluation chunk (and again on a resume).
    """
    if not any(x["step"] == step for x in rows):
        return None
    total, prev = 0.0, 0
    for r in rows:
        if r["step"] > step:
            break
        total += (r["step"] - prev) * TOKENS_PER_STEP / r["tokens_per_sec_window"]
        prev = r["step"]
    return total / 60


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
    ap.add_argument("--theirs", default=str(Path.home() / "intake-bench/upstream/friend_fm_medium"))
    ap.add_argument("--ours", default="outputs/fm_medium_flash/runs/fm_medium_flash")
    ap.add_argument("--util", default="outputs/fm_medium_flash/util_fm_medium_flash.csv")
    ap.add_argument("--out", default="outputs/fm_medium_flash/compare")
    a = ap.parse_args()
    theirs, ours, out = Path(a.theirs).expanduser(), Path(a.ours), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tm, om = jl(theirs / "metrics.jsonl"), jl(ours / "metrics.jsonl")
    te, oe = jl(theirs / "eval_metrics.jsonl"), jl(ours / "eval_metrics.jsonl")
    if not om:
        raise SystemExit(f"no metrics yet in {ours}")

    shared = sorted({r["step"] for r in tm} & {r["step"] for r in om})
    last = shared[-1]
    cut = shared[len(shared) // 20] if len(shared) > 20 else shared[0]
    t_win = statistics.median(r["tokens_per_sec_window"] for r in tm if cut <= r["step"] <= last)
    o_win = statistics.median(r["tokens_per_sec_window"] for r in om if cut <= r["step"] <= last)
    t_mem = max(r["gpu_mem_gb"] for r in tm if r["step"] <= last)
    o_mem = max(r["gpu_mem_gb"] for r in om if r["step"] <= last)
    t_min, o_min = minutes_to(tm, last), minutes_to(om, last)

    util = []
    if Path(a.util).exists():
        util = list(csv.DictReader(Path(a.util).open()))
    u = util[len(util) // 10:] if util else []
    mean = lambda k: statistics.mean(float(r[k]) for r in u if r[k] not in ("", "nan"))  # noqa: E731

    L = [
        "# fm_medium: flash-attn (ours) vs SDPA (Yogesh), same script, split, schedule, GPU",
        "",
        f"Compared over steps 1-{last:,} (both runs reached them).",
        "",
        "| metric | Yogesh (SDPA) | ours (flash-attn) | change |",
        "|---|---:|---:|---:|",
        f"| training throughput, median tokens/s (steps {cut:,}-{last:,}) | {t_win:,.0f} | {o_win:,.0f} | **{o_win / t_win:.2f}x** |",
        f"| seconds per optimiser step (262,656 tokens) | {TOKENS_PER_STEP / t_win:.2f} | {TOKENS_PER_STEP / o_win:.2f} | |",
        f"| training time to step {last:,} (excl. evals) | {t_min:.0f} min | {o_min:.0f} min | {t_min / o_min:.2f}x faster |"
        if t_min and o_min else None,
        f"| peak GPU memory (GB) | {t_mem:.2f} | {o_mem:.2f} | {o_mem - t_mem:+.2f} GB |",
    ]
    if u:
        L += [
            f"| CPU utilisation, 4 cores (mean %) | not recorded | {mean('cpu_pct'):.1f} | |",
            f"| busiest CPU core (mean %) | not recorded | {mean('cpu_max_core_pct'):.1f} | |",
            f"| GPU utilisation (mean %) | not recorded | {mean('gpu_util_pct'):.1f} | |",
            f"| host RAM peak (GB) | not recorded | {max(float(r['ram_used_gb']) for r in u):.1f} | |",
        ]
    L = [x for x in L if x is not None]
    common_eval = sorted({r["step"] for r in te} & {r["step"] for r in oe})
    if common_eval:
        L += ["", "## Held-out evaluation (150 fixed customers per part)", "",
              "| step | val loss Y / ours | test loss Y / ours | val acc Y / ours | val ppl Y / ours |",
              "|---:|---|---|---|---|"]
        for s in common_eval:
            t = next(r for r in te if r["step"] == s)
            o = next(r for r in oe if r["step"] == s)
            L.append(f"| {s:,} | {t['val_loss']:.4f} / {o['val_loss']:.4f} | {t['test_loss']:.4f} / {o['test_loss']:.4f} | "
                     f"{t['val_acc']:.4f} / {o['val_acc']:.4f} | {math.exp(t['val_ce']):.3f} / {math.exp(o['val_ce']):.3f} |")
    extra = [r for r in oe if r["step"] not in {x["step"] for x in te}]
    if extra:
        L += ["", "Ours only (beyond his last evaluation): " +
              ", ".join(f"step {r['step']:,} val {r['val_loss']:.4f} test {r['test_loss']:.4f}" for r in extra)]
    md = "\n".join(L) + "\n"
    (out / "fm_medium_flash_vs_sdpa.md").write_text(md)
    print(md)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 2, figsize=(14, 14))
    # throughput
    x = ax[0, 0]
    x.plot([r["step"] for r in tm], [r["tokens_per_sec_window"] / 1e3 for r in tm], color=C_THEIRS, lw=1.5, label="Yogesh, SDPA")
    x.plot([r["step"] for r in om], [r["tokens_per_sec_window"] / 1e3 for r in om], color=C_OURS, lw=1.5, label="ours, flash-attn")
    for v, c, lab in ((t_win, C_THEIRS, "SDPA"), (o_win, C_OURS, "flash")):
        x.axhline(v / 1e3, color=c, ls="--", lw=1)
        x.text(last, v / 1e3 + (0.6 if lab == "flash" else -2.2), f"{lab} median {v / 1e3:,.1f}k", ha="right", fontsize=8.5, color=INK)
    x.set_ylim(0, max(r["tokens_per_sec_window"] for r in tm + om) / 1e3 * 1.15)
    style(x, f"(a) Training throughput: flash {o_win / t_win:.2f}x SDPA", "optimiser step", "thousand tokens / s")
    x.legend(frameon=False, fontsize=9, loc="lower right")
    # time to step
    x = ax[0, 1]
    for rows, c, lab in ((tm, C_THEIRS, "Yogesh, SDPA"), (om, C_OURS, "ours, flash-attn")):
        st = [r["step"] for r in rows if r["step"] >= 10]
        x.plot(st, [minutes_to(rows, s) for s in st], color=c, lw=2, label=lab)
    style(x, "(b) Training minutes to reach each step (excl. evaluation)", "optimiser step", "minutes")
    x.legend(frameon=False, fontsize=9)
    # held-out loss
    x = ax[1, 0]
    for rows, c, lab in ((te, C_THEIRS, "Yogesh"), (oe, C_OURS, "ours")):
        x.plot([r["step"] for r in rows], [r["val_loss"] for r in rows], color=c, lw=2, marker="o", ms=5, label=f"{lab} val")
        x.plot([r["step"] for r in rows], [r["test_loss"] for r in rows], color=c, lw=1.5, ls="--", marker="s", ms=4,
               label=f"{lab} test")
    style(x, "(c) Held-out masked-token loss (every 250 steps)", "optimiser step", "loss (label smoothing 0.1)")
    x.legend(frameon=False, fontsize=9, ncol=2)
    # held-out acc
    x = ax[1, 1]
    for rows, c, lab in ((te, C_THEIRS, "Yogesh"), (oe, C_OURS, "ours")):
        x.plot([r["step"] for r in rows], [r["val_acc"] for r in rows], color=c, lw=2, marker="o", ms=5, label=f"{lab} val")
    style(x, "(d) Held-out masked-token accuracy (val)", "optimiser step", "accuracy")
    x.legend(frameon=False, fontsize=9)
    # lr schedule
    x = ax[2, 0]
    x.plot([r["step"] for r in tm], [r["lr_factor"] for r in tm], color=C_THEIRS, lw=3, alpha=0.6, label="Yogesh")
    x.plot([r["step"] for r in om], [r["lr_factor"] for r in om], color=C_OURS, lw=1.5, label="ours")
    style(x, "(e) LR schedule (x base LR): warm-up 24, cosine over 5,000", "optimiser step", "lr factor")
    x.legend(frameon=False, fontsize=9)
    # utilisation
    x = ax[2, 1]
    if util:
        t = [float(r["t"]) / 60 for r in util]

        def roll(key: str, w: int = 30) -> list[float]:
            v = [float(r[key]) if r[key] not in ("", "nan") else 0.0 for r in util]
            return [statistics.mean(v[max(0, i - w + 1):i + 1]) for i in range(len(v))]

        x.plot(t, roll("cpu_pct"), color="#00b894", lw=1.5, label=f"CPU, 4 cores (mean {mean('cpu_pct'):.0f}%)")
        x.plot(t, roll("gpu_util_pct"), color=C_OURS, lw=1.5,
               label=f"GPU (mean {mean('gpu_util_pct'):.0f}%)")
        x.set_ylim(0, 105)
        x.legend(frameon=False, fontsize=9, loc="lower right")
    style(x, "(f) Our run: CPU and GPU utilisation, 30 s rolling mean (not recorded in his run)", "minutes since start", "%")

    fig.suptitle("fm_medium pretraining on the A10G: flash-attn (ours) vs SDPA (Yogesh)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.004, "Same train_pragma.py, split (6,490/721/1,272), cut 2026-06-01, batch 6,912x38, schedule. "
             "Tokenizers differ (vocab 8,842 vs 3,681).", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.01, 1, 0.98), h_pad=2.5)
    fig.savefig(out / "fm_medium_flash_vs_sdpa.png", dpi=120)
    print("wrote", out / "fm_medium_flash_vs_sdpa.png")


if __name__ == "__main__":
    main()
