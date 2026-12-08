"""Sample CPU / RAM / GPU utilisation once per interval to a CSV until killed.

    python scripts/sample_util.py --out util.csv [--interval 1.0]

Columns: t (s since start), cpu_pct (all cores, 0-100), cpu_max_core_pct, cpu_cores_busy
(sum of per-core % / 100, i.e. "how many cores' worth"), ram_used_gb, gpu_util_pct,
gpu_mem_used_gb. Started/stopped by scripts/flash_bench.sh around each pretrain.
"""
from __future__ import annotations

import argparse
import csv
import signal
import subprocess
import sys
import time

import psutil


def gpu_sample() -> tuple[float, float]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip().splitlines()[0]
        util, mem = (float(x) for x in out.split(","))
        return util, mem / 1024
    except Exception:
        return float("nan"), float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=1.0)
    a = ap.parse_args()
    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    psutil.cpu_percent(percpu=True)  # prime the counters
    t0 = time.time()
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "cpu_pct", "cpu_max_core_pct", "cpu_cores_busy", "ram_used_gb",
                    "gpu_util_pct", "gpu_mem_used_gb"])
        while not stop:
            time.sleep(a.interval)
            per = psutil.cpu_percent(percpu=True)
            gu, gm = gpu_sample()
            w.writerow([round(time.time() - t0, 1), round(sum(per) / len(per), 1), round(max(per), 1),
                        round(sum(per) / 100, 2), round(psutil.virtual_memory().used / 1e9, 2),
                        gu, round(gm, 2)])
            f.flush()
    sys.exit(0)


if __name__ == "__main__":
    main()
