"""Compare two intake runs: how much faster, and is the output really the same?

Give it the output folders of two `fluxtra-intake run`s over the same data
(e.g. the serial baseline and a parallel run, or a CPU run and a GPU run):

    .venv/Scripts/python scripts/compare_intake_runs.py outputs/intake_bench/serial outputs/intake_bench/parallel

It refuses to report a speed-up unless both runs wrote byte-identical
events.parquet and profiles.parquet (same sha256) and reconciled every row
(0 unexplained). Then it prints, per part of the work:

    part | before s | after s | speed-up

Totals come from output_report.json -> resources.seconds, which every intake
version writes. The per-part rows need the timings that intake records since
the parallel-intake change; a run from older code shows only its total.
--force prints the table even when the outputs differ (marked clearly).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(folder: Path) -> dict:
    rep = json.loads((folder / "output_report.json").read_text(encoding="utf-8"))
    res = rep.get("resources", {})
    t = res.get("timings") or {}
    rows: dict[str, float | None] = {"total": res.get("seconds")}
    p1, p2 = t.get("pass1", {}), t.get("pass2", {})
    if p1:
        rows["pass 1 (wall)"] = p1.get("wall")
        for name, s in p1.get("by_table", {}).items():
            rows[f"  pass 1 {name}"] = s
    if p2:
        rows["pass 2 (wall)"] = p2.get("wall")
        parts = p2.get("parts", {})
        for part in ("read", "compute", "to_events", "tally", "write_events", "profiles"):
            if part in parts:
                rows[f"  pass 2 {part}"] = parts[part]
    rows["peak RAM GB"] = res.get("peak_rss_gb")
    if p1.get("peak_total_rss_gb"):
        rows["peak RAM GB (pass 1, all workers)"] = p1["peak_total_rss_gb"]
    unexplained = {n: r["unexplained"] for n, r in rep.get("reconciliation", {}).items()
                   if r.get("unexplained")}
    setup = {"workers": p1.get("workers", 1), "depth": p2.get("depth", 1),
             "gpu_steps": res.get("gpu_steps"), "cpu_steps": res.get("cpu_steps"),
             "ranges": res.get("ranges")}
    return {"rows": rows, "unexplained": unexplained, "setup": setup}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--force", action="store_true", help="show timings even if outputs differ")
    args = ap.parse_args()

    same = True
    for name in ("events.parquet", "profiles.parquet"):
        a, b = sha256(args.before / name), sha256(args.after / name)
        ok = a == b
        same &= ok
        print(f"{name:18} {'identical' if ok else 'DIFFERENT'}   {a[:16]}…  {b[:16]}…")
    before, after = load(args.before), load(args.after)
    for label, run in (("before", before), ("after", after)):
        if run["unexplained"]:
            same = False
            print(f"{label}: unexplained rows {run['unexplained']}")
    print(f"before: {before['setup']}\nafter:  {after['setup']}\n")
    if not same and not args.force:
        print("the outputs differ, so a speed-up would mean nothing; not reporting it "
              "(--force to see the timings anyway)")
        return 1
    if not same:
        print("WARNING: outputs differ - timings below compare different work\n")

    keys = list(dict.fromkeys(list(before["rows"]) + list(after["rows"])))
    if before["setup"]["workers"] != after["setup"]["workers"]:
        # serial runs time each table alone; parallel runs record when each table
        # finished, queueing included, so per-table rows would not compare like for like
        keys = [k for k in keys if not k.startswith("  pass 1 ")]
        print("(per-table pass 1 rows hidden: the runs used different --workers, "
              "so only the pass 1 wall time compares)\n")
    print(f"{'part':38} {'before s':>10} {'after s':>10} {'speed-up':>9}")
    for k in keys:
        a, b = before["rows"].get(k), after["rows"].get(k)
        fa = f"{a:10.1f}" if isinstance(a, (int, float)) else f"{'–':>10}"
        fb = f"{b:10.1f}" if isinstance(b, (int, float)) else f"{'–':>10}"
        if "RAM" in k:
            sp = f"{'':>9}"
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and b > 0:
            sp = f"{a / b:8.2f}x"
        else:
            sp = f"{'–':>9}"
        print(f"{k:38} {fa} {fb} {sp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
