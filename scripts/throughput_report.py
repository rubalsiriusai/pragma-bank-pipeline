"""Throughput and speed-up of our flash-attn fm_medium run vs Yogesh's SDPA run.

    python scripts/throughput_report.py
    python scripts/throughput_report.py --ours <run dir> --theirs <run dir> --out <folder>

Reads only the training logs both runs write (metrics.jsonl: tokens_per_sec_window every
10 steps, gpu_mem_gb) plus our per-second utilisation CSV, and writes:
  <out>/throughput_report.txt   the numbers below
  <out>/throughput.png          throughput per step + peak GPU memory per step
  <out>/speedup_summary.png     throughput distribution, median, time per 262,656 tokens, memory

Definitions
  tokens/s          tokens_per_sec_window: event tokens actually processed in the last 10 steps / their
                    wall time (the trainer counts real tokens after the eval-date cut)
  steady state      median tokens/s after warm-up (first 5% of compared steps dropped);
                    robust to the periodic dips (checkpoint saves, post-evaluation restarts)
  time per 262,656  that many tokens (one full step budget) / median tokens/s. Steps themselves carry
  tokens            different token counts (micro-batches shrink after the cut; tokenizers differ),
                    so time is compared per token, not per step
Both runs: same model (medium), token budget (6,912 tokens x 38 accumulation = 262,656 per step),
GPU (A10G), torch 2.15 / CUDA 13.2. Only the compared steps (reached by both) are used.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

TOKENS_PER_STEP = 6912 * 38
C_SDPA, C_FLASH = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#eeeeee"


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", default=str(root / "outputs/fm_medium_flash/runs/fm_medium_flash"))
    ap.add_argument("--theirs", default=str(Path.home() / "intake-bench/upstream/friend_fm_medium"))
    ap.add_argument("--util", default=str(root / "outputs/fm_medium_flash/util_fm_medium_flash.csv"))
    ap.add_argument("--out", default=str(root / "outputs/fm_medium_flash/throughput"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    flash, sdpa = load(Path(a.ours) / "metrics.jsonl"), load(Path(a.theirs).expanduser() / "metrics.jsonl")

    last = min(flash[-1]["step"], sdpa[-1]["step"])
    warm = max(10, last // 20)
    f_win = [r["tokens_per_sec_window"] for r in flash if warm < r["step"] <= last]
    s_win = [r["tokens_per_sec_window"] for r in sdpa if warm < r["step"] <= last]
    f_med, s_med = statistics.median(f_win), statistics.median(s_win)
    f_p90, s_p90 = sorted(f_win)[int(0.9 * len(f_win))], sorted(s_win)[int(0.9 * len(s_win))]
    f_mem = max(r["gpu_mem_gb"] for r in flash if r["step"] <= last)
    s_mem = max(r["gpu_mem_gb"] for r in sdpa if r["step"] <= last)

    util = []
    if Path(a.util).exists():
        rows = list(csv.DictReader(Path(a.util).open()))
        util = rows[len(rows) // 10:]
    um = (lambda k: statistics.mean(float(r[k]) for r in util if r[k] not in ("", "nan"))) if util else None

    lines = [
        "THROUGHPUT: fm_medium pretraining on one NVIDIA A10G",
        f"  flash-attn vs SDPA, compared over steps 1-{last:,}",
        "",
        f"{'':38}{'SDPA':>12}{'flash-attn':>14}{'flash vs SDPA':>16}",
        f"{'steady-state tokens/s (median)':38}{s_med:>12,.0f}{f_med:>14,.0f}{f_med / s_med:>15.2f}x",
        f"{'peak-window tokens/s (90th pct)':38}{s_p90:>12,.0f}{f_p90:>14,.0f}{f_p90 / s_p90:>15.2f}x",
        f"{'seconds per 262,656 tokens':38}{TOKENS_PER_STEP / s_med:>12.2f}{TOKENS_PER_STEP / f_med:>14.2f}"
        f"{(TOKENS_PER_STEP / s_med - TOKENS_PER_STEP / f_med):>14.2f} s saved",
        f"{'peak GPU memory (GB)':38}{s_mem:>12.2f}{f_mem:>14.2f}{f_mem - s_mem:>+16.2f}",
    ]
    if um:
        lines += [
            f"{'GPU utilisation, mean %':38}{'n/a':>12}{um('gpu_util_pct'):>14.1f}",
            f"{'CPU utilisation, 4 cores, mean %':38}{'n/a':>12}{um('cpu_pct'):>14.1f}",
        ]
    lines += ["", "tokens/s = tokens_per_sec_window: event tokens actually processed in the last 10 steps / their wall time.",
              "Steps carry different token counts (micro-batches are cut at the eval date; tokenizers differ),",
              f"so time is expressed per {TOKENS_PER_STEP:,} tokens (one full step budget, 6,912 x 38), not per step."]
    report = "\n".join(lines) + "\n"
    (out / "throughput_report.txt").write_text(report)
    print(report)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bbbbbb")
        ax.tick_params(colors=INK2, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("optimiser step", color=INK2, fontsize=9)

    xs = lambda rows: [r["step"] for r in rows if r["step"] <= last]  # noqa: E731
    ys = lambda rows: [r["tokens_per_sec_window"] / 1e3 for r in rows if r["step"] <= last]  # noqa: E731
    ax1.plot(xs(sdpa), ys(sdpa), color=C_SDPA, lw=1.6, label="SDPA")
    ax1.plot(xs(flash), ys(flash), color=C_FLASH, lw=1.6, label="flash-attn")
    for v, c, name, dy in ((s_med, C_SDPA, "SDPA", -3.4), (f_med, C_FLASH, "flash-attn", 1.2)):
        ax1.axhline(v / 1e3, color=c, ls="--", lw=1)
        ax1.text(last * 0.02, v / 1e3 + dy, f"{name} median {v / 1e3:,.1f}k tokens/s", ha="left", fontsize=9,
                 color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax1.set_ylim(0, max(max(ys(sdpa)), max(ys(flash))) * 1.18)
    ax1.set_ylabel("thousand tokens / second", color=INK2, fontsize=9)
    ax1.set_title(f"Training throughput: flash-attn {f_med / s_med:.2f}x SDPA", loc="left", color=INK, fontsize=12)
    ax1.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.02))

    ax2.plot([r["step"] for r in sdpa if r["step"] <= last], [r["gpu_mem_gb"] for r in sdpa if r["step"] <= last],
             color=C_SDPA, lw=2, label="SDPA")
    ax2.plot([r["step"] for r in flash if r["step"] <= last], [r["gpu_mem_gb"] for r in flash if r["step"] <= last],
             color=C_FLASH, lw=2, label="flash-attn")
    ax2.annotate(f"{s_mem:.1f} GB", (last, s_mem), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax2.annotate(f"{f_mem:.1f} GB", (last, f_mem), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax2.set_xlim(0, last * 1.12)
    ax2.set_ylim(0, s_mem * 1.2)
    ax2.set_ylabel("peak GPU memory allocated (GB)", color=INK2, fontsize=9)
    ax2.set_title(f"Peak GPU memory: {(1 - f_mem / s_mem) * 100:.0f}% lower with flash-attn", loc="left", color=INK, fontsize=12)
    ax2.legend(frameon=False, fontsize=9, loc="lower right")

    fig.suptitle(f"fm_medium pretraining on one A10G: flash-attn vs SDPA", x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.01, f"Same model, token budget (6,912 x 38), GPU and torch/CUDA; tokenizers differ (vocab 8,842 vs 3,681). Steps 1-{last:,}. "
             "Dips: checkpoint saves and restarts after evaluation.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out / "throughput.png", dpi=150)
    # ---- second figure: the speed-up at a glance
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw={"width_ratios": [2.2, 1, 1, 1]})
    for ax in axes:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bbbbbb")
        ax.tick_params(colors=INK2, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    ax = axes[0]
    lo = min(min(s_win), min(f_win)) / 1e3
    hi = max(max(s_win), max(f_win)) / 1e3
    bins = [lo + i * (hi - lo) / 40 for i in range(41)]
    ax.hist([v / 1e3 for v in s_win], bins=bins, color=C_SDPA, alpha=0.85, label="SDPA",
            edgecolor="white", linewidth=0.5)
    ax.hist([v / 1e3 for v in f_win], bins=bins, color=C_FLASH, alpha=0.85, label="flash-attn",
            edgecolor="white", linewidth=0.5)
    for v, c in ((s_med, C_SDPA), (f_med, C_FLASH)):
        ax.axvline(v / 1e3, color=c, ls="--", lw=1.2)
    ax.annotate("", xy=(f_med / 1e3, ax.get_ylim()[1] * 0.92), xytext=(s_med / 1e3, ax.get_ylim()[1] * 0.92),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
    ax.text((s_med + f_med) / 2e3, ax.get_ylim()[1] * 0.95, f"+{(f_med / s_med - 1) * 100:.0f}%", ha="center",
            fontsize=10, color=INK)
    ax.set_xlabel("thousand tokens / second (each 10-step interval)", color=INK2, fontsize=9)
    ax.set_ylabel("number of intervals", color=INK2, fontsize=9)
    ax.set_title("(a) Where each run spends its time", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    def bars(ax, vals, fmt, title, ylabel, note):
        b = ax.bar(["SDPA", "flash-attn"], vals, color=[C_SDPA, C_FLASH], width=0.55)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v * 1.01, fmt(v), ha="center", va="bottom", fontsize=10,
                    color=INK)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
        ax.text(0.5, 0.93, note, transform=ax.transAxes, ha="center", fontsize=10, color=INK, weight="bold")

    bars(axes[1], [s_med / 1e3, f_med / 1e3], lambda v: f"{v:,.1f}k", "(b) Median throughput",
         "thousand tokens / s", f"{f_med / s_med:.2f}x")
    bars(axes[2], [TOKENS_PER_STEP / s_med, TOKENS_PER_STEP / f_med], lambda v: f"{v:.2f} s",
         "(c) Time per 262,656 tokens", "seconds",
         f"-{(1 - s_med / f_med) * 100:.0f}%")
    bars(axes[3], [s_mem, f_mem], lambda v: f"{v:.1f} GB", "(d) Peak GPU memory", "GB",
         f"-{(1 - f_mem / s_mem) * 100:.0f}%")
    fig.suptitle("flash-attn speeds up fm_medium pretraining on one A10G", x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.01, f"Steps {warm + 1:,}-{last:,} of both runs (warm-up excluded); same model, token "
             f"budget (6,912 x 38), GPU and torch/CUDA. Differences: attention kernel, and tokenizer (vocab 8,842 vs 3,681).", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out / "speedup_summary.png", dpi=150)
    print("wrote", out / "throughput_report.txt", "and", out / "throughput.png", out / "speedup_summary.png")


if __name__ == "__main__":
    main()
