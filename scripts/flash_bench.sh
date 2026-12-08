#!/usr/bin/env bash
# Flash-attention speed-up benchmark: pretrain the same model twice from the same
# tokenized shards, once with PyTorch SDPA attention and once with flash-attn, then
# embed + probe both so quality can be compared as well as speed.
#
#   nohup bash scripts/flash_bench.sh > outputs/flash_bench/bench.log 2>&1 &
#
# Needs: the tokenized shards in $TOK (scripts/vm_train.sh steps 1-4b), and flash-attn
# importable in .venv (otherwise the "flash" run would silently fall back to SDPA, so
# the script refuses to start).
#
# The only difference between the two runs is PRAGMATIQ_DISABLE_FLASH=1 on the SDPA run.
# Both use the same auto config (token_budget sized from GPU memory, not from the
# attention backend), seed and data.
#
# Env overrides:
#   MODEL_SIZE       small | medium | large   (default small)
#   PRETRAIN_CONFIG  auto or a YAML            (default auto = 1 epoch)
#   TOK              tokenized shards          (default outputs/tok_eval_cut: cut at the label eval point)
#   OUT              benchmark output root     (default outputs/flash_bench)
#   ORDER            run order                 (default "sdpa flash")
#   SKIP_PROBE       1 = only pretrain, no embed/probe
#
# CPU / RAM / GPU utilisation is sampled every second during each pretrain into
# $OUT/util_<run>.csv (scripts/sample_util.py).
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_SIZE="${MODEL_SIZE:-small}"
PRETRAIN_CONFIG="${PRETRAIN_CONFIG:-auto}"
TOK="${TOK:-outputs/tok_eval_cut}"
OUT="${OUT:-outputs/flash_bench}"
ORDER="${ORDER:-sdpa flash}"
RUNS="$OUT/runs"
PROCESSED=data/processed
mkdir -p "$RUNS"

# shellcheck disable=SC1091
source .venv/bin/activate
stage() { echo; echo "=== [$(date '+%F %T')] $* ==="; }

stage "environment"
pragmatiq info | grep -E '"device"|"torch"|"flash_attn"|"cuda/bf16"|"version"|"importable"' | head -8
python - <<'PY'
from pragmatiq.models.layers import flash_available
if not flash_available():
    raise SystemExit("flash-attn is not importable in .venv: the flash run would fall back to SDPA. Install it first.")
PY
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

for backend in $ORDER; do
  name="bank_${MODEL_SIZE}_${backend}"
  if [ "$backend" = "sdpa" ]; then export PRAGMATIQ_DISABLE_FLASH=1; else unset PRAGMATIQ_DISABLE_FLASH; fi
  stage "$backend: attention backend check"
  python -c "import torch; from pragmatiq.models.layers import attention_backend as a; print('cuda/bf16 ->', a('cuda', torch.bfloat16))"

  stage "$backend: pretrain $MODEL_SIZE ($name)"
  pragmatiq pretrain "$TOK" --name "$name" --model-size "$MODEL_SIZE" \
      --config "$PRETRAIN_CONFIG" --runs-root "$RUNS" --show-config
  python scripts/sample_util.py --out "$OUT/util_${name}.csv" --interval 1 &
  sampler=$!
  start=$(date +%s)
  pragmatiq pretrain "$TOK" --name "$name" --model-size "$MODEL_SIZE" \
      --config "$PRETRAIN_CONFIG" --runs-root "$RUNS" --resume auto
  end=$(date +%s)
  kill "$sampler"; wait "$sampler" || true
  echo "{\"backend\": \"$backend\", \"wall_s\": $((end - start))}" > "$RUNS/$name/wall_time.json"
  echo "$backend pretrain wall time: $((end - start)) s"

  if [ "${SKIP_PROBE:-0}" != "1" ]; then
    stage "$backend: embed"
    pragmatiq embed "$TOK" --run "$RUNS/$name" --out "$OUT/embeddings_${name}.parquet"
    stage "$backend: probes"
    for label in "$PROCESSED"/labels/*.parquet; do
      task=$(basename "$label" .parquet)
      pragmatiq --quiet probe "$TOK" --run "$RUNS/$name" --label "$label" \
          | tee "$OUT/probe_${name}_${task}.json"
    done
  fi
done
unset PRAGMATIQ_DISABLE_FLASH

stage "done"
ls -1 "$RUNS"
