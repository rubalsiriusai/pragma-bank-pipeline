"""Compare the SDPA and flash-attn pretraining runs written by scripts/flash_bench.sh.

    python scripts/compare_flash_runs.py [--out outputs/flash_bench] [--model-size small]

Writes <out>/flash_vs_sdpa.md (table) and <out>/flash_vs_sdpa.png (throughput + loss).
Steady-state throughput is the median of the per-window tokens/s after the first 5%
of steps (skips CUDA warm-up / allocator growth).
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

COLORS = {"sdpa": "#257de0", "flash": "#f47230"}  # categorical slots 1, 2
LABELS = {"sdpa": "SDPA (no flash)", "flash": "flash-attn"}


def load_run(run_dir: Path) -> dict:
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "tokens_per_sec_window" in r]
    n = len(rows)
    steady = rows[max(1, n // 20):] or rows
    wall = json.loads((run_dir / "wall_time.json").read_text())["wall_s"] if (run_dir / "wall_time.json").exists() else None
    tail = rows[-max(1, n // 20):]
    return {
        "rows": rows,
        "steps": rows[-1]["step"],
        "tok_s": statistics.median(r["tokens_per_sec_window"] for r in steady),
        "tok_s_overall": rows[-1]["tokens_per_sec"],
        "mem_gb": max(r.get("gpu_mem_gb", 0.0) for r in rows),
        "final_loss": statistics.mean(r["loss"] for r in tail),
        "final_acc": statistics.mean(r["mlm_acc"] for r in tail),
        "wall_s": wall,
    }


def load_util(path: Path) -> dict | None:
    """Mean CPU / GPU utilisation over a run, skipping the first 10% (startup, data loading)."""
    import csv
    if not path.exists():
        return None
    rows = list(csv.DictReader(path.open()))
    rows = rows[len(rows) // 10:] or rows
    if not rows:
        return None
    m = lambda k: statistics.mean(float(r[k]) for r in rows if r[k] not in ("", "nan"))  # noqa: E731
    return {"cpu_pct": m("cpu_pct"), "cores_busy": m("cpu_cores_busy"), "max_core": m("cpu_max_core_pct"),
            "ram_gb": max(float(r["ram_used_gb"]) for r in rows), "gpu_util": m("gpu_util_pct"),
            "rows": rows}


def load_probes(out: Path, name: str) -> dict:
    res = {}
    for f in sorted(out.glob(f"probe_{name}_*.json")):
        txt = f.read_text().strip()
        if txt:
            res[f.stem.removeprefix(f"probe_{name}_")] = json.loads(txt)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/flash_bench")
    ap.add_argument("--model-size", default="small")
    a = ap.parse_args()
    out = Path(a.out)
    names = {b: f"bank_{a.model_size}_{b}" for b in ("sdpa", "flash")}
    runs = {b: load_run(out / "runs" / n) for b, n in names.items()}
    probes = {b: load_probes(out, n) for b, n in names.items()}
    util = {b: load_util(out / f"util_{n}.csv") for b, n in names.items()}
    s, f = runs["sdpa"], runs["flash"]

    def fmt_wall(x):
        return f"{x / 60:.1f} min" if x else "n/a"

    lines = [
        f"# flash-attn vs SDPA: pretraining `{a.model_size}` on the bank data",
        "",
        "| metric | SDPA (no flash) | flash-attn | flash vs SDPA |",
        "|---|---:|---:|---:|",
        f"| steps | {s['steps']:,} | {f['steps']:,} | |",
        f"| steady-state throughput (tokens/s, median) | {s['tok_s']:,.0f} | {f['tok_s']:,.0f} | **{f['tok_s'] / s['tok_s']:.2f}x** |",
        f"| overall throughput incl. warm-up (tokens/s) | {s['tok_s_overall']:,.0f} | {f['tok_s_overall']:,.0f} | {f['tok_s_overall'] / s['tok_s_overall']:.2f}x |",
    ]
    if s["wall_s"] and f["wall_s"]:
        lines.append(f"| pretrain wall time (incl. startup) | {fmt_wall(s['wall_s'])} | {fmt_wall(f['wall_s'])} | {s['wall_s'] / f['wall_s']:.2f}x faster |")
    lines += [
        f"| peak GPU memory (GB) | {s['mem_gb']:.2f} | {f['mem_gb']:.2f} | {f['mem_gb'] - s['mem_gb']:+.2f} GB |",
        f"| final loss (mean of last 5% of logs) | {s['final_loss']:.4f} | {f['final_loss']:.4f} | {f['final_loss'] - s['final_loss']:+.4f} |",
        f"| final MLM accuracy | {s['final_acc']:.4f} | {f['final_acc']:.4f} | {f['final_acc'] - s['final_acc']:+.4f} |",
    ]
    us, uf = util["sdpa"], util["flash"]
    if us and uf:
        import os
        ncpu = os.cpu_count()
        lines += [
            f"| CPU utilisation, all {ncpu} cores (mean %) | {us['cpu_pct']:.1f} | {uf['cpu_pct']:.1f} | {uf['cpu_pct'] - us['cpu_pct']:+.1f} pts |",
            f"| CPU cores busy (mean, of {ncpu}) | {us['cores_busy']:.2f} | {uf['cores_busy']:.2f} | |",
            f"| busiest core (mean %) | {us['max_core']:.1f} | {uf['max_core']:.1f} | |",
            f"| GPU utilisation (mean %) | {us['gpu_util']:.1f} | {uf['gpu_util']:.1f} | {uf['gpu_util'] - us['gpu_util']:+.1f} pts |",
            f"| peak host RAM (GB) | {us['ram_gb']:.1f} | {uf['ram_gb']:.1f} | |",
        ]
    tasks = sorted(set(probes["sdpa"]) | set(probes["flash"]))
    if tasks:
        lines += ["", "## Downstream probes (ROC-AUC, GBDT on embeddings)", "",
                  "| task | SDPA | flash-attn | raw-count baseline |", "|---|---:|---:|---:|"]
        for t in tasks:
            ps, pf = probes["sdpa"].get(t, {}), probes["flash"].get(t, {})
            g = lambda d, k: f"{d[k]:.4f}" if k in d else "n/a"  # noqa: E731
            lines.append(f"| {t} | {g(ps, 'probe_auc')} | {g(pf, 'probe_auc')} | {g(pf or ps, 'baseline_auc')} |")
    md = "\n".join(lines) + "\n"
    (out / "flash_vs_sdpa.md").write_text(md)
    print(md)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(2, 2, figsize=(13, 9))
    axes = grid.ravel()
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#bbbbbb"); ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(colors="#666666")
        ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    for b, r in runs.items():
        st = [x["step"] for x in r["rows"]]
        axes[0].plot(st, [x["tokens_per_sec_window"] / 1e3 for x in r["rows"]], color=COLORS[b], lw=2, label=LABELS[b])
        axes[1].plot(st, [x["loss"] for x in r["rows"]], color=COLORS[b], lw=2, label=LABELS[b], alpha=0.9)
        axes[0].annotate(f"{r['tok_s'] / 1e3:,.0f}k", (st[-1], r["tok_s"] / 1e3),
                         xytext=(6, 0), textcoords="offset points", va="center", color="#191919", fontsize=9)
        u = util.get(b)
        if u:
            t = [float(x["t"]) / 60 for x in u["rows"]]
            axes[2].plot(t, [float(x["cpu_pct"]) for x in u["rows"]], color=COLORS[b], lw=1.5,
                         label=f"{LABELS[b]} (mean {u['cpu_pct']:.0f}%)")
            axes[3].plot(t, [float(x["gpu_util_pct"]) for x in u["rows"]], color=COLORS[b], lw=1.5,
                         label=f"{LABELS[b]} (mean {u['gpu_util']:.0f}%)")
    axes[0].set_title(f"Training throughput: flash-attn {f['tok_s'] / s['tok_s']:.2f}x SDPA", loc="left", color="#191919")
    axes[0].set_ylabel("thousand tokens / s", color="#666666")
    axes[0].set_ylim(bottom=0)
    axes[1].set_title("Training loss (should overlap: same model, same data)", loc="left", color="#191919")
    axes[1].set_ylabel("MLM loss", color="#666666")
    for ax in axes[:2]:
        ax.set_xlabel("step", color="#666666")
    import os
    axes[2].set_title(f"CPU utilisation, all {os.cpu_count()} cores", loc="left", color="#191919")
    axes[3].set_title("GPU utilisation", loc="left", color="#191919")
    for ax in axes[2:]:
        ax.set_xlabel("minutes since run start (first 10% excluded from means)", color="#666666")
        ax.set_ylabel("%", color="#666666")
        ax.set_ylim(0, 105)
    for ax in axes:
        ax.legend(frameon=False, labelcolor="#191919", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "flash_vs_sdpa.png", dpi=140, bbox_inches="tight")
    print(f"wrote {out / 'flash_vs_sdpa.md'} and {out / 'flash_vs_sdpa.png'}")


if __name__ == "__main__":
    main()
