"""Build the fm_medium SDPA vs flash-attention report page (one self-contained HTML file).

    python scripts/build_report_page.py   ->  outputs/fm_medium_flash/report/index.html

Every chart is inline SVG drawn from the raw logs:
  SDPA run   : ~/intake-bench/upstream/friend_fm_medium/{metrics,eval_metrics}.jsonl, meta.json, run.yaml
  flash run  : outputs/fm_medium_flash/runs/fm_medium_flash/{metrics,eval_metrics}.jsonl, util CSV
Downstream (heads) numbers of the SDPA model come from its evaluation report's tables.
Styling follows the pragmatiq Architecture Atlas page (same fonts, tokens and figure classes).
"""
from __future__ import annotations

import csv
import html
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SDPA_DIR = Path.home() / "intake-bench/upstream/friend_fm_medium"
FLASH_DIR = ROOT / "outputs/fm_medium_flash/runs/fm_medium_flash"
UTIL = ROOT / "outputs/fm_medium_flash/util_fm_medium_flash.csv"
OUT = ROOT / "outputs/fm_medium_flash/report/index.html"
TPS = 6912 * 38  # token budget per optimiser step (real tokens per step vary; used only as a unit of work)


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


S_M, S_E = jl(SDPA_DIR / "metrics.jsonl"), jl(SDPA_DIR / "eval_metrics.jsonl")
F_M, F_E = jl(FLASH_DIR / "metrics.jsonl"), jl(FLASH_DIR / "eval_metrics.jsonl")
UROWS = list(csv.DictReader(UTIL.open()))
esc = html.escape


# ------------------------------------------------------------------ throughput numbers
LAST = min(S_M[-1]["step"], F_M[-1]["step"])
WARM = max(10, LAST // 20)
s_win = [r["tokens_per_sec_window"] for r in S_M if WARM < r["step"] <= LAST]
f_win = [r["tokens_per_sec_window"] for r in F_M if WARM < r["step"] <= LAST]
S_MED, F_MED = statistics.median(s_win), statistics.median(f_win)
S_MEM = max(r["gpu_mem_gb"] for r in S_M if r["step"] <= LAST)
F_MEM = max(r["gpu_mem_gb"] for r in F_M if r["step"] <= LAST)
u_tail = UROWS[len(UROWS) // 10:]
U_CPU = statistics.mean(float(r["cpu_pct"]) for r in u_tail)
U_GPU = statistics.mean(float(r["gpu_util_pct"]) for r in u_tail)
U_MAXC = statistics.mean(float(r["cpu_max_core_pct"]) for r in u_tail)
U_RAM = max(float(r["ram_used_gb"]) for r in UROWS)
SPEED = F_MED / S_MED
BEST = min(S_E, key=lambda r: r["val_loss"])


# ------------------------------------------------------------------ SVG chart helpers
def nice_ticks(lo, hi, n=5):
    span = hi - lo
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=mag * 10)
    start = math.ceil(lo / step) * step
    out, v = [], start
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def fmt(v, d=None):
    if d is not None:
        return f"{v:,.{d}f}"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if float(v).is_integer():
        return f"{int(v)}"
    return f"{v:g}"


def line_chart(series, *, xlab, ylab, ymin=None, ymax=None, xmin=None, xmax=None, W=460, H=250,
               aria, vlines=(), hlines=(), yfmt=None, xfmt=None, end_labels=True, right=96):
    L, T, B = 52, 14, 38
    R = right if end_labels else 14
    xs = [p[0] for s in series for p in s["pts"]]
    ys = [p[1] for s in series for p in s["pts"]]
    x0 = min(xs) if xmin is None else xmin
    x1 = max(xs) if xmax is None else xmax
    y0 = min(ys) if ymin is None else ymin
    y1 = max(ys) if ymax is None else ymax
    pad = (y1 - y0) * 0.06 or 1
    if ymin is None:
        y0 -= pad
    if ymax is None:
        y1 += pad
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    Y = lambda v: T + (1 - (v - y0) / (y1 - y0)) * (H - T - B)  # noqa: E731
    yf = yfmt or fmt
    xf = xfmt or fmt
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(aria)}">']
    for t in nice_ticks(y0, y1, 4):
        o.append(f'<line x1="{L}" y1="{Y(t):.1f}" x2="{W - R}" y2="{Y(t):.1f}" class="grid"/>'
                 f'<text x="{L - 6}" y="{Y(t) + 4:.1f}" text-anchor="end" class="xs mu">{yf(t)}</text>')
    for t in nice_ticks(x0, x1, 5):
        o.append(f'<text x="{X(t):.1f}" y="{H - B + 16}" text-anchor="middle" class="xs mu">{xf(t)}</text>')
    o.append(f'<line x1="{L}" y1="{H - B}" x2="{W - R}" y2="{H - B}" class="ln"/>')
    o.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 4}" text-anchor="middle" class="xs mu">{esc(xlab)}</text>')
    o.append(f'<text x="12" y="{(T + H - B) / 2:.0f}" transform="rotate(-90 12 {(T + H - B) / 2:.0f})" '
             f'text-anchor="middle" class="xs mu">{esc(ylab)}</text>')
    for v, lab in vlines:
        o.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{H - B}" class="lnf dash"/>'
                 f'<text x="{X(v) - 4:.1f}" y="{T + 10}" text-anchor="end" class="xs mu">{esc(lab)}</text>')
    for v, lab, cls in hlines:
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" class="{cls} dash" stroke-width="1.2"/>')
        if lab:
            o.append(f'<text x="{L + 6}" y="{Y(v) - 5:.1f}" class="xs lab">{esc(lab)}</text>')
    ends = []
    for s in series:
        pts = s["pts"]
        d = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts)
        dash = ' stroke-dasharray="5 4"' if s.get("dash") else ""
        o.append(f'<polyline points="{d}" fill="none" class="{s["cls"]}" stroke-width="{s.get("w", 2)}"{dash}/>')
        if s.get("markers"):
            for x, y in pts:
                o.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3.4" class="{s["cls"]}f"><title>{esc(s["name"])} · step {x:,}: {y:.4g}</title></circle>')
        else:
            k = max(1, len(pts) // 60)
            for x, y in pts[::k]:
                o.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="5" class="hit"><title>{esc(s["name"])} · {x:,}: {y:,.4g}</title></circle>')
        ends.append([Y(pts[-1][1]), X(pts[-1][0]), s])
    if end_labels:
        ends.sort(key=lambda e: e[0])
        for i in range(1, len(ends)):
            if ends[i][0] - ends[i - 1][0] < 13:
                ends[i][0] = ends[i - 1][0] + 13
        for y, x, s in ends:
            o.append(f'<text x="{x + 6:.1f}" y="{y + 4:.1f}" class="xs b halo {s["cls"]}t">{esc(s["name"])}</text>')
    o.append("</svg>")
    return "".join(o)


def fig(svg, cap, scroll=False):
    inner = f'<div class="scroll">{svg}</div>' if scroll else f'<div class="scroll nar">{svg}</div>'
    return f"<figure>{inner}<figcaption>{cap}</figcaption></figure>"


# ------------------------------------------------------------------ SDPA result charts
def ev(rows, k):
    return [(r["step"], r[k]) for r in rows]


sd_loss = line_chart([
    {"name": "train", "pts": ev(S_E, "train_loss"), "cls": "c-tr", "markers": True},
    {"name": "val", "pts": ev(S_E, "val_loss"), "cls": "c-va", "markers": True},
    {"name": "test", "pts": ev(S_E, "test_loss"), "cls": "c-te", "markers": True}],
    xlab="optimiser step", ylab="loss (label smoothing 0.1)", vlines=[(BEST["step"], "best")],
    aria="SDPA model held-out masked-token loss for train, validation and test falling from about 2.07 to 1.59 by step 2,250",
    yfmt=lambda v: f"{v:.1f}")
sd_acc = line_chart([
    {"name": "train", "pts": ev(S_E, "train_acc"), "cls": "c-tr", "markers": True},
    {"name": "val", "pts": ev(S_E, "val_acc"), "cls": "c-va", "markers": True},
    {"name": "test", "pts": ev(S_E, "test_acc"), "cls": "c-te", "markers": True}],
    xlab="optimiser step", ylab="masked-token accuracy", vlines=[(BEST["step"], "best")],
    aria="SDPA model masked-token accuracy rising from 0.72 to 0.87", yfmt=lambda v: f"{v:.2f}")
sd_ppl = line_chart([
    {"name": "val", "pts": [(r["step"], math.exp(r["val_ce"])) for r in S_E], "cls": "c-va", "markers": True},
    {"name": "test", "pts": [(r["step"], math.exp(r["test_ce"])) for r in S_E], "cls": "c-te", "markers": True}],
    xlab="optimiser step", ylab="perplexity = exp(CE)", aria="SDPA model perplexity falling from 2.79 to 1.63",
    yfmt=lambda v: f"{v:.1f}")
sd_mask = line_chart([
    {"name": "token", "pts": ev(S_E, "val_loss_token"), "cls": "c-ev", "markers": True},
    {"name": "key", "pts": ev(S_E, "val_loss_key"), "cls": "c-pr", "markers": True},
    {"name": "event", "pts": ev(S_E, "val_loss_event"), "cls": "c-tm", "markers": True}],
    xlab="optimiser step", ylab="validation loss", aria="SDPA model validation loss by masking type; event masking is hardest",
    yfmt=lambda v: f"{v:.1f}")
sd_train = line_chart([{"name": "loss", "pts": [(r["step"], r["loss"]) for r in S_M if r["step"] >= 20], "cls": "c-sd", "w": 1.6}],
                      xlab="optimiser step (from step 20; step 1 = 9.09)", ylab="training loss", end_labels=False,
                      aria="SDPA model training loss logged every 10 steps, from 7.5 at step 20 to 1.58 at step 2,400",
                      yfmt=lambda v: f"{v:.1f}")
sd_gn = line_chart([{"name": "grad norm", "pts": [(r["step"], r["grad_norm"]) for r in S_M], "cls": "c-sd", "w": 1.6}],
                   xlab="optimiser step", ylab="gradient norm (before clip)", end_labels=False, ymin=0,
                   aria="SDPA model gradient norm, spiking during warm-up then settling near 0.1",
                   yfmt=lambda v: f"{v:.1f}")
sd_lr = line_chart([{"name": "lr factor", "pts": [(r["step"], r["lr_factor"]) for r in S_M], "cls": "c-tm", "w": 2}],
                   xlab="optimiser step", ylab="× base learning rate", end_labels=False, ymin=0, ymax=1.05,
                   aria="SDPA model learning-rate factor: 24-step warm-up to 1.0, then cosine decay to 0.58 at step 2,400",
                   yfmt=lambda v: f"{v:.1f}")
sd_tps = line_chart([{"name": "tokens/s", "pts": [(r["step"], r["tokens_per_sec_window"] / 1e3) for r in S_M], "cls": "c-sd", "w": 1.5}],
                    xlab="optimiser step", ylab="thousand tokens / s", end_labels=False, ymin=0,
                    hlines=[(statistics.median(r["tokens_per_sec_window"] for r in S_M[len(S_M) // 20:]) / 1e3, "median 38.5k", "c-sd")],
                    aria="SDPA model training throughput around 38.5 thousand tokens per second")

# LR schedule (planned) chart
def lr_factor(step, warm=24, total=5000, mn=0.1):
    if step < warm:
        return (step + 1) / warm
    p = min(1.0, (step - warm) / (total - warm))
    return mn + 0.5 * (1 - mn) * (1 + math.cos(math.pi * p))


lr_plan = line_chart([
    {"name": "planned (5,000)", "pts": [(s, lr_factor(s)) for s in range(0, 5001, 25)], "cls": "c-tm", "w": 2.4},
    {"name": "SDPA logged", "pts": [(r["step"], r["lr_factor"]) for r in S_M], "cls": "c-sd", "w": 1.4, "dash": True},
    {"name": "flash logged", "pts": [(r["step"], r["lr_factor"]) for r in F_M], "cls": "c-fl", "w": 1.4, "dash": True}],
    xlab="optimiser step", ylab="× base learning rate", ymin=0, ymax=1.05, W=920, H=260, right=130,
    vlines=[(2400, "SDPA stopped 2,400"), (980, "flash stopped 980")],
    aria="Learning-rate schedule: 24-step linear warm-up, cosine decay over 5,000 steps to 10 percent; both runs' logged values lie on the planned curve",
    yfmt=lambda v: f"{v:.1f}")

# ------------------------------------------------------------------ throughput comparison charts
tp_line = line_chart([
    {"name": "SDPA", "pts": [(r["step"], r["tokens_per_sec_window"] / 1e3) for r in S_M if r["step"] <= LAST], "cls": "c-sd", "w": 1.6},
    {"name": "flash-attention", "pts": [(r["step"], r["tokens_per_sec_window"] / 1e3) for r in F_M if r["step"] <= LAST], "cls": "c-fl", "w": 1.6}],
    xlab="optimiser step", ylab="thousand tokens / s", ymin=0, W=920, H=280, right=120,
    hlines=[(S_MED / 1e3, f"SDPA median {S_MED / 1e3:.1f}k", "c-sd"), (F_MED / 1e3, f"flash-attention median {F_MED / 1e3:.1f}k", "c-fl")],
    aria=f"Training throughput per 10-step interval: flash-attention around {F_MED / 1e3:.1f} thousand tokens per second, SDPA around {S_MED / 1e3:.1f} thousand",
    yfmt=lambda v: f"{v:.0f}")
mem_line = line_chart([
    {"name": f"SDPA {S_MEM:.1f} GB", "pts": [(r["step"], r["gpu_mem_gb"]) for r in S_M if r["step"] <= LAST], "cls": "c-sd", "w": 2},
    {"name": f"flash {F_MEM:.1f} GB", "pts": [(r["step"], r["gpu_mem_gb"]) for r in F_M if r["step"] <= LAST], "cls": "c-fl", "w": 2.4}],
    xlab="optimiser step", ylab="peak GPU memory allocated (GB)", ymin=0, W=920, H=250, right=120,
    aria=f"Peak GPU memory: SDPA rises to {S_MEM:.1f} GB, flash-attention stays at {F_MEM:.1f} GB",
    yfmt=lambda v: f"{v:.0f}")


def histogram():
    W, H, L, R, T, B = 920, 270, 52, 16, 14, 40
    lo, hi = 28.0, 47.0
    nb = 38
    bw = (hi - lo) / nb
    def counts(v):
        c = [0] * nb
        for x in v:
            i = min(nb - 1, max(0, int((x / 1e3 - lo) / bw)))
            c[i] += 1
        return c
    cs, cf = counts(s_win), counts(f_win)
    top = max(cs + cf) * 1.15
    X = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)  # noqa: E731
    Y = lambda v: T + (1 - v / top) * (H - T - B)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Histogram of 10-step throughput: SDPA intervals cluster at {S_MED / 1e3:.1f}k tokens per second, flash-attention at {F_MED / 1e3:.1f}k">']
    for t in nice_ticks(0, top, 4):
        o.append(f'<line x1="{L}" y1="{Y(t):.1f}" x2="{W - R}" y2="{Y(t):.1f}" class="grid"/><text x="{L - 6}" y="{Y(t) + 4:.1f}" text-anchor="end" class="xs mu">{fmt(t)}</text>')
    for t in range(30, 47, 2):
        o.append(f'<text x="{X(t):.1f}" y="{H - B + 16}" text-anchor="middle" class="xs mu">{t}k</text>')
    for c, cls, name in ((cs, "c-sd", "SDPA"), (cf, "c-fl", "flash-attention")):
        for i, n in enumerate(c):
            if n:
                x = X(lo + i * bw)
                o.append(f'<rect x="{x + 1:.1f}" y="{Y(n):.1f}" width="{X(lo + bw) - X(lo) - 2:.1f}" height="{Y(0) - Y(n):.1f}" class="{cls}f" opacity=".8"><title>{name}: {n} intervals at {lo + i * bw:.1f}-{lo + (i + 1) * bw:.1f}k tokens/s</title></rect>')
    for v, cls, lab, anc, dx in ((S_MED, "c-sd", f"SDPA median {S_MED / 1e3:.1f}k", "end", -6), (F_MED, "c-fl", f"flash median {F_MED / 1e3:.1f}k", "end", -6)):
        o.append(f'<line x1="{X(v / 1e3):.1f}" y1="{T}" x2="{X(v / 1e3):.1f}" y2="{H - B}" class="{cls}" stroke-width="1.4" stroke-dasharray="4 3"/>')
        o.append(f'<text x="{X(v / 1e3) + dx:.1f}" y="{T + 12 if cls == "c-fl" else T + 28}" text-anchor="{anc}" class="xs b halo {cls}t">{lab}</text>')
    ya = T + 48
    o.append(f'<line x1="{X(S_MED / 1e3):.1f}" y1="{ya}" x2="{X(F_MED / 1e3) - 6:.1f}" y2="{ya}" class="ln" marker-end="url(#ah)"/>'
             f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" class="arrowhead"/></marker></defs>'
             f'<text x="{(X(S_MED / 1e3) + X(F_MED / 1e3)) / 2:.1f}" y="{ya - 6}" text-anchor="middle" class="sm b halo">+{(SPEED - 1) * 100:.0f}% throughput</text>')
    o.append(f'<line x1="{L}" y1="{H - B}" x2="{W - R}" y2="{H - B}" class="ln"/>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 4}" text-anchor="middle" class="xs mu">tokens per second in each 10-step interval (steps {WARM + 1}-{LAST}, warm-up excluded)</text>')
    o.append(f'<text x="12" y="{(T + H - B) / 2}" transform="rotate(-90 12 {(T + H - B) / 2})" text-anchor="middle" class="xs mu">number of intervals</text>')
    o.append("</svg>")
    return "".join(o)


def roll(key, w=30):
    v = [float(r[key]) for r in UROWS]
    return [statistics.mean(v[max(0, i - w + 1):i + 1]) for i in range(len(v))]


cpu_r, gpu_r = roll("cpu_pct"), roll("gpu_util_pct")
ts = [float(r["t"]) / 60 for r in UROWS]
util_chart = line_chart([
    {"name": f"GPU {U_GPU:.0f}%", "pts": [(round(ts[i], 2), gpu_r[i]) for i in range(0, len(ts), 15)], "cls": "c-fl", "w": 1.6},
    {"name": f"CPU {U_CPU:.0f}%", "pts": [(round(ts[i], 2), cpu_r[i]) for i in range(0, len(ts), 15)], "cls": "c-ev", "w": 1.6}],
    xlab="minutes since the flash-attention run started", ylab="% busy (30 s rolling mean)", ymin=0, ymax=100, W=920, H=250,
    aria=f"Flash-attention run utilisation: GPU about {U_GPU:.0f} percent busy, CPU about {U_CPU:.0f} percent of four cores",
    yfmt=lambda v: f"{v:.0f}", xfmt=lambda v: f"{v:.0f}")


# ------------------------------------------------------------------ tables
def eval_table(rows):
    body = "".join(
        f'<tr{" class=hl" if r["step"] == BEST["step"] else ""}><td class="num">{r["step"]:,}</td><td class="num">{r["train_loss"]:.3f}</td><td class="num">{r["val_loss"]:.3f}</td>'
        f'<td class="num">{r["test_loss"]:.3f}</td><td class="num">{math.exp(r["val_ce"]):.2f}</td><td class="num">{r["train_acc"]:.3f}</td>'
        f'<td class="num">{r["val_acc"]:.3f}</td><td class="num">{r["test_acc"]:.3f}</td><td class="num">{r["val_loss_token"]:.3f}</td>'
        f'<td class="num">{r["val_loss_key"]:.3f}</td><td class="num">{r["val_loss_event"]:.3f}</td></tr>' for r in rows)
    return ('<div class="tbl"><table><thead><tr><th class="num">step</th><th class="num">train loss</th><th class="num">val loss</th>'
            '<th class="num">test loss</th><th class="num">val ppl</th><th class="num">train acc</th><th class="num">val acc</th>'
            '<th class="num">test acc</th><th class="num">val token</th><th class="num">val key</th><th class="num">val event</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


fe = {r["step"]: r for r in F_E}
se = {r["step"]: r for r in S_E}
parity = "".join(
    f'<tr><td class="num">{s:,}</td><td class="num">{se[s]["val_acc"]:.4f}</td><td class="num">{fe[s]["val_acc"]:.4f}</td>'
    f'<td class="num">{se[s]["val_ce"]:.3f}</td><td class="num">{fe[s]["val_ce"]:.3f}</td>'
    f'<td class="num">{se[s]["val_loss"]:.3f}</td><td class="num">{fe[s]["val_loss"]:.3f}</td></tr>' for s in sorted(fe) if s in se)


def bar_rows(title, unit, sv, fv, fmtv, note):
    m = max(sv, fv)
    return (f'<div class="bars"><div class="bt">{title}<span class="bn">{note}</span></div>'
            f'<div class="br"><span class="bl">SDPA</span><span class="bk"><i class="bsd" style="width:{sv / m * 100:.1f}%"></i></span><span class="bv">{fmtv(sv)}</span></div>'
            f'<div class="br"><span class="bl">flash-attention</span><span class="bk"><i class="bfl" style="width:{fv / m * 100:.1f}%"></i></span><span class="bv">{fmtv(fv)}</span></div></div>')


bars = "".join([
    bar_rows("Median throughput", "", S_MED, F_MED, lambda v: f"{v / 1e3:.1f}k tokens/s", f"{SPEED:.2f}×"),
    bar_rows("Time per 262,656 tokens", "", TPS / S_MED, TPS / F_MED, lambda v: f"{v:.2f} s", f"−{(1 - S_MED / F_MED) * 100:.0f}%"),
    bar_rows("Peak GPU memory", "", S_MEM, F_MEM, lambda v: f"{v:.1f} GB", f"−{(1 - F_MEM / S_MEM) * 100:.0f}%"),
])

TEMPLATE = (ROOT / "scripts/report_template.html").read_text()
values = {
    "SPEED": f"{SPEED:.2f}", "SMED": f"{S_MED:,.0f}", "FMED": f"{F_MED:,.0f}", "SMEDK": f"{S_MED / 1e3:.1f}",
    "FMEDK": f"{F_MED / 1e3:.1f}", "SSTEP": f"{TPS / S_MED:.2f}", "FSTEP": f"{TPS / F_MED:.2f}",
    "STEPCUT": f"{(1 - S_MED / F_MED) * 100:.0f}", "SMEM": f"{S_MEM:.1f}", "FMEM": f"{F_MEM:.1f}",
    "MEMCUT": f"{(1 - F_MEM / S_MEM) * 100:.0f}", "LAST": f"{LAST}",  "UCPU": f"{U_CPU:.0f}", "UGPU": f"{U_GPU:.0f}", "UMAXC": f"{U_MAXC:.0f}", "URAM": f"{U_RAM:.1f}",
    "WARM": f"{WARM + 1}", "BESTSTEP": f"{BEST['step']:,}", "BESTVAL": f"{BEST['val_loss']:.3f}", "BESTTEST": f"{BEST['test_loss']:.3f}",
    "BESTVACC": f"{BEST['val_acc']:.3f}", "BESTTACC": f"{BEST['test_acc']:.3f}", "BESTPPL": f"{math.exp(BEST['val_ce']):.2f}",
    "SDPA_LOSS": fig(sd_loss, "<b>Figure 11a.</b> Held-out masked-token loss. The dotted line marks the best checkpoint."),
    "SDPA_ACC": fig(sd_acc, "<b>Figure 11b.</b> Held-out masked-token accuracy: the share of hidden values predicted exactly."),
    "SDPA_PPL": fig(sd_ppl, "<b>Figure 11c.</b> Perplexity, exp(plain cross-entropy): the effective number of choices the model hesitates between."),
    "SDPA_MASK": fig(sd_mask, "<b>Figure 11d.</b> Validation loss by masking mode (§4.5). Hidden events start hardest and improve most; single tokens are easiest."),
    "SDPA_TRAIN": fig(sd_train, "<b>Figure 11e.</b> Training loss every 10 steps, on the batch being trained (noisier than the held-out curves)."),
    "SDPA_GN": fig(sd_gn, "<b>Figure 11f.</b> Gradient norm before clipping at 1.0. Large during warm-up, then small and steady: a stable run."),
    "SDPA_LR": fig(sd_lr, "<b>Figure 11g.</b> Logged learning-rate factor: warm-up to 1.0 in 24 steps, then cosine decay."),
    "SDPA_TPS": fig(sd_tps, "<b>Figure 11h.</b> SDPA training throughput every 10 steps. The dips are checkpoint saves and restarts after evaluations."),
    "LRPLAN": fig(lr_plan, "<b>Figure 10.</b> The learning-rate schedule both runs used, with the values each logged laid over it. They sit on the planned curve, which confirms the two runs share one schedule.", scroll=True),
    "EVALTABLE": eval_table(S_E),
    "PARITY": parity,
    "HIST": fig(histogram(), f"<b>Figure 12.</b> Where each run spends its time. Every bar counts the 10-step intervals that ran at that speed. The whole flash-attention distribution sits to the right; the few slow intervals on the left of both are checkpoint saves and restarts after evaluations.", scroll=True),
    "BARS": bars,
    "TPLINE": fig(tp_line, "<b>Figure 14.</b> Throughput at each step. Dashed lines are the medians. Flash-attention holds about 45k tokens/s between its dips; SDPA holds about 38.6k.", scroll=True),
    "MEMLINE": fig(mem_line, f"<b>Figure 15.</b> Peak GPU memory as logged by each run. SDPA's padded blocks and stored score matrices grow with the longest segments it meets; flash-attention stays flat at {F_MEM:.1f} GB.", scroll=True),
    "UTIL": fig(util_chart, f"<b>Figure 16.</b> Flash-attention run, sampled every second (30-second rolling mean). The GPU is the busy part ({U_GPU:.0f}% on average, 85–90% between pauses); the CPU uses about one of its four cores. The dips line up with evaluations and checkpoint saves.", scroll=True),
}
page = TEMPLATE
for k, v in values.items():
    page = page.replace("{{" + k + "}}", v)
missing = [p.split("}}")[0] for p in page.split("{{")[1:]]
if missing:
    raise SystemExit(f"unfilled placeholders: {missing}")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(page)
print("wrote", OUT, f"({len(page) / 1024:.0f} KB)")
