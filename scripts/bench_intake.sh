#!/usr/bin/env bash
# Time intake on this machine: CPU vs GPU, serial vs parallel.
#
#   bash scripts/bench_intake.sh                    # all four runs + comparisons
#   nohup bash scripts/bench_intake.sh > outputs/intake_bench.log 2>&1 &
#
# Each run writes into its own folder under $BENCH (never data/processed):
#   cpu_serial    --device cpu  --workers 1    --pipeline-depth 1   (the old way)
#   cpu_parallel  --device cpu  --workers auto --pipeline-depth 3
#   gpu_serial    --device cuda --workers 1    --pipeline-depth 1
#   gpu_parallel  --device cuda --workers auto --pipeline-depth 3
# then compare_intake_runs.py prints the speed-ups (it refuses unless the outputs are
# byte-identical), and validate_outputs.py checks the last run against the raw tables.
# Everything printed is also saved to $BENCH/summary.txt.
#
# The GPU runs need the GPU engine (bash scripts/vm_setup.sh installs it). If the GPU
# self-test fails they are skipped: on CPU they would only repeat the CPU runs.
#
# Re-running skips runs that already finished (delete a run's folder to redo it).
#
# Env overrides:
#   BENCH     output root                         (default outputs/intake_bench)
#   RAW       raw tables                          (default data/raw)
#   NOW       intake clock                        (default 2028-10-13)
#   RUNS      which runs, space-separated         (default all four, in the order above)
set -euo pipefail
cd "$(dirname "$0")/.."

BENCH="${BENCH:-outputs/intake_bench}"
RAW="${RAW:-data/raw}"
NOW="${NOW:-2028-10-13}"
RUNS="${RUNS:-cpu_serial cpu_parallel gpu_serial gpu_parallel}"
MAPPING=configs/intake_mapping.yaml

# shellcheck disable=SC1091
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; else source .venv/Scripts/activate; fi
mkdir -p "$BENCH"
SUMMARY="$BENCH/summary.txt"
say() { echo "$*" | tee -a "$SUMMARY"; }
stage() { say; say "=== [$(date '+%F %T')] $* ==="; }

stage "machine"
{ echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "cores:  $(nproc 2>/dev/null || echo '?')"
  command -v nvidia-smi >/dev/null 2>&1 \
    && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
    || echo "gpu:    none (no nvidia-smi)"; } | tee -a "$SUMMARY"

stage "gpu check (fluxtra-intake doctor)"
GPU_OK=0
doctor_out=$(fluxtra-intake --device cuda doctor 2>&1 || true)
echo "$doctor_out" | tee -a "$SUMMARY"
if grep -q "gpu self-test PASSED" <<<"$doctor_out"; then
  GPU_OK=1
else
  say "GPU engine not usable here: the gpu_* runs will be skipped."
  say "On the VM, install it with:  uv pip install --python .venv/bin/python -e \"intake[gpu]\""
fi

done_run() { [ -f "$BENCH/$1/events.parquet" ] && [ -f "$BENCH/$1/output_report.json" ]; }

for name in $RUNS; do
  case "$name" in
    cpu_serial)   device=cpu;  workers=1;    depth=1 ;;
    cpu_parallel) device=cpu;  workers=auto; depth=3 ;;
    gpu_serial)   device=cuda; workers=1;    depth=1 ;;
    gpu_parallel) device=cuda; workers=auto; depth=3 ;;
    *) echo "unknown run '$name'" >&2; exit 2 ;;
  esac
  if [ "$device" = cuda ] && [ "$GPU_OK" != 1 ]; then
    stage "$name: skipped (no usable GPU engine)"; continue
  fi
  if done_run "$name"; then
    stage "$name: already done (delete $BENCH/$name to redo)"; continue
  fi
  stage "$name: --device $device --workers $workers --pipeline-depth $depth"
  # a fresh folder and work folder every time, so a run never resumes from another one
  rm -rf "${BENCH:?}/$name" "${BENCH:?}/${name}_work"
  t0=$(date +%s)
  fluxtra-intake --device "$device" run "$RAW" --mapping "$MAPPING" --now "$NOW" \
      --out "$BENCH/$name" --work-dir "$BENCH/${name}_work" \
      --workers "$workers" --pipeline-depth "$depth" 2>&1 | tee "$BENCH/$name.log"
  say "$name finished in $(( $(date +%s) - t0 )) s (log: $BENCH/$name.log)"
done

compare() {
  if done_run "$1" && done_run "$2"; then
    stage "$3: $1 -> $2"
    python scripts/compare_intake_runs.py "$BENCH/$1" "$BENCH/$2" 2>&1 | tee -a "$SUMMARY" || true
  fi
}
compare cpu_serial   cpu_parallel "parallel gain on CPU"
compare cpu_serial   gpu_serial   "CPU vs GPU (both serial)"
compare gpu_serial   gpu_parallel "parallel gain on GPU"
compare cpu_serial   gpu_parallel "old way vs best"
compare cpu_parallel gpu_parallel "CPU vs GPU (both parallel)"

last=""
for name in $RUNS; do done_run "$name" && last="$name"; done
if [ -n "$last" ]; then
  stage "validate $last against the raw tables (24 checks)"
  python scripts/validate_outputs.py --raw "$RAW" --processed "$BENCH/$last" --now "$NOW" \
      --no-labels 2>&1 | tee -a "$SUMMARY"
fi

stage "done: summary in $SUMMARY"
