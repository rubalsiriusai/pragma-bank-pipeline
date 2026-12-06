"""Prove a change to intake leaves its output byte-identical.

Runs `fluxtra-intake run` on a small fixture (scripts/make_intake_fixture.py)
once per setting in a matrix of --workers x --pipeline-depth x --memory-fraction,
and checks that every run gives:

  * the same sha256 for events.parquet and profiles.parquet as the baseline;
  * the same report (output_report.json without timings and machine numbers);
  * zero unexplained rows in the reconciliation.

First record the baseline with the code you trust (e.g. before a change):
    .venv/Scripts/python scripts/check_intake_identity.py --record
then check any later code against it:
    .venv/Scripts/python scripts/check_intake_identity.py
    .venv/Scripts/python scripts/check_intake_identity.py --matrix 1x1,4x3 --fractions 0.85

Failure injection (FLUXTRA_INTAKE_FAIL_AT=pass1:2 | reader:3 | compute:3 | writer:3)
is checked with --failures: each injected failure must exit non-zero, without
hanging, and leave no events/profiles file behind; a --resume afterwards must
give the baseline output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin") / "fluxtra-intake"
MAPPING = ROOT / "configs" / "intake_mapping.yaml"
NOW = "2028-10-13"

# report fields that legitimately differ between runs (timings, machine size)
VOLATILE = {"resources", "generated", "generated_at", "seconds"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normal_report(out: Path) -> dict:
    rep = json.loads((out / "output_report.json").read_text(encoding="utf-8"))
    return {k: v for k, v in rep.items() if k not in VOLATILE}


def run(raw: Path, out: Path, workers: str | None, depth: str | None,
        fraction: float | None, device: str, extra: list[str] | None = None,
        env: dict | None = None, timeout: int = 900) -> tuple[int, float, str]:
    cmd = [str(EXE), "--device", device]
    if fraction is not None:
        cmd += ["--memory-fraction", str(fraction)]
    cmd += ["run", str(raw), "--mapping", str(MAPPING), "--out", str(out), "--now", NOW,
            "--skip-check", "--work-dir", str(out.parent / (out.name + "_work"))]
    if workers is not None:
        cmd += ["--workers", workers]
    if depth is not None:
        cmd += ["--pipeline-depth", depth]
    cmd += extra or []
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout, env={**os.environ, **(env or {})})
    return p.returncode, time.time() - t0, p.stdout + p.stderr


def result_of(out: Path) -> dict:
    rep = normal_report(out)
    bad = {n: r["unexplained"] for n, r in rep.get("reconciliation", {}).items()
           if r.get("unexplained")}
    return {"events": sha256(out / "events.parquet"),
            "profiles": sha256(out / "profiles.parquet"),
            "report": rep, "unexplained": bad}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "fixture" / "raw")
    ap.add_argument("--scratch", type=Path, default=ROOT / "outputs" / "intake_identity")
    ap.add_argument("--baseline", type=Path, default=None,
                    help="default: <raw>/../baseline.json")
    ap.add_argument("--record", action="store_true", help="save this code's output as baseline")
    ap.add_argument("--matrix", default="1x1,2x1,3x2,autox3,1x4,2x4",
                    help="comma list of WORKERSxDEPTH")
    ap.add_argument("--fractions", default="0.85,0.05",
                    help="--memory-fraction values; a tiny one forces many small ranges")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--failures", action="store_true", help="also test failure injection")
    ap.add_argument("--min-chunk-rows", type=int, default=20_000,
                    help="pass-1 chunk floor for these runs; small, so the fixture's tables "
                         "really are split across workers (production default 2,000,000)")
    ap.add_argument("--legacy", action="store_true",
                    help="code without --workers/--pipeline-depth (for --record on old code)")
    args = ap.parse_args()

    baseline = args.baseline or args.raw.parent / "baseline.json"
    args.scratch.mkdir(parents=True, exist_ok=True)
    os.environ["FLUXTRA_INTAKE_MIN_CHUNK_ROWS"] = str(args.min_chunk_rows)

    if args.record:
        out = args.scratch / "record"
        shutil.rmtree(out, ignore_errors=True)
        w, d = (None, None) if args.legacy else ("1", "1")
        code, secs, log = run(args.raw, out, w, d, None, args.device)
        if code:
            print(log)
            return code
        res = result_of(out)
        baseline.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
        print(f"baseline recorded in {baseline} ({secs:.1f}s)\n  events   {res['events']}"
              f"\n  profiles {res['profiles']}\n  unexplained {res['unexplained'] or 0}")
        return 0

    base = json.loads(baseline.read_text(encoding="utf-8"))
    base["report"] = {k: v for k, v in base["report"].items() if k not in VOLATILE}
    failures = 0
    print(f"{'workers':>7} {'depth':>5} {'mem':>5} {'secs':>6}  result")
    for combo in args.matrix.split(","):
        w, d = combo.split("x")
        for frac in [float(f) for f in args.fractions.split(",")]:
            out = args.scratch / f"w{w}_d{d}_m{frac}"
            shutil.rmtree(out, ignore_errors=True)
            code, secs, log = run(args.raw, out, w, d, frac, args.device)
            if code:
                print(f"{w:>7} {d:>5} {frac:>5} {secs:6.1f}  FAILED (exit {code})\n{log[-3000:]}")
                failures += 1
                continue
            res = result_of(out)
            problems = [k for k in ("events", "profiles") if res[k] != base[k]]
            problems += [f"report.{k}" for k in sorted(set(res["report"]) | set(base["report"]))
                         if res["report"].get(k) != base["report"].get(k)]
            if res["unexplained"]:
                problems.append(f"unexplained {res['unexplained']}")
            print(f"{w:>7} {d:>5} {frac:>5} {secs:6.1f}  "
                  + ("identical" if not problems else "DIFFERS: " + ", ".join(problems)))
            failures += bool(problems)
            shutil.rmtree(out, ignore_errors=True)

    if args.failures:
        print("\nfailure injection (each must fail cleanly, then --resume must match)")
        for spot in ["pass1:2", "reader:2", "compute:2", "writer:2"]:
            out = args.scratch / f"fail_{spot.replace(':', '_')}"
            shutil.rmtree(out, ignore_errors=True)
            shutil.rmtree(out.parent / (out.name + "_work"), ignore_errors=True)
            code, secs, _ = run(args.raw, out, "2", "3", 0.05, args.device,
                                env={"FLUXTRA_INTAKE_FAIL_AT": spot}, timeout=300)
            leftover = [p.name for p in out.glob("*.parquet")]
            ok = code != 0 and not leftover
            code2, _, log2 = run(args.raw, out, "3", "2", 0.05, args.device, extra=["--resume"])
            same = code2 == 0 and all(result_of(out)[k] == base[k]
                                      for k in ("events", "profiles", "report"))
            print(f"  {spot:12} failed cleanly: {'yes' if ok else 'NO'} "
                  f"(exit {code}, {secs:.1f}s, leftover {leftover or 'none'})   "
                  f"resume matches: {'yes' if same else 'NO'}")
            if code2:
                print(log2[-2000:])
            failures += (not ok) + (not same)
            shutil.rmtree(out, ignore_errors=True)
            shutil.rmtree(out.parent / (out.name + "_work"), ignore_errors=True)

    print("\nALL IDENTICAL" if not failures else f"\n{failures} PROBLEM(S)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
