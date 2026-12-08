#!/usr/bin/env bash
# Re-run Yogesh's fm_medium pretraining exactly, but with flash-attn, and record the same metrics.
#
#   nohup bash scripts/run_fm_medium_flash.sh > outputs/fm_medium_flash/run.log 2>&1 &
#
# Uses his own Data_Pipeline/train_pragma.py (yogesh-siriusai/pragma @ 62948b1, the commit in his
# run's meta.json) unchanged, from ~/intake-bench/upstream/friend_src, so the split, the eval-point
# cut, held-out evaluation, early stopping, LR schedule, metric files and plots are his code.
# The only differences from his run:
#   * attention: flash-attn varlen kernel (his run: PyTorch SDPA, flash-attn not installed)
#   * tokenizer: our existing trained tokenizer / shards (outputs/tok), not a re-fit
#
# Settings, matched to his run:
#   --auto-config --model-size medium     -> token_budget 6912 x grad_accum 38 on the A10G (his run.yaml)
#   --max-steps 5000 --set warmup_steps=24 -> his logged lr_factor fits warm-up 24 + cosine over exactly
#                                            5,000 steps (0.97991 @ 500, 0.58208 @ 2400), not the 20,000
#                                            in his run.yaml; this reproduces the LR curve he trained with
#   --eval-every 250                      -> his eval_metrics.jsonl steps
#   --patience 5 --min-delta 1e-3 --eval-users 150 --test-frac 0.15 --val-frac 0.10 --split-seed 0 --seed 0
#                                         -> his script's defaults (not overridden in his README commands)
#   labels: default within 12 months of 2026-06-01, his build_labels.py (8,483 customers, 40 defaulters)
#   STOP_AT (optional)                    -> stop at a given step, e.g. 2400 = where his run ended;
#                                            default empty: train to 5,000 steps or until early stopping
# CPU / RAM / GPU utilisation is sampled every second into $W/util.csv.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${SRC:-$HOME/intake-bench/upstream/friend_src}"
W="${W:-$REPO/outputs/fm_medium_flash}"
MODEL_NAME="${MODEL_NAME:-fm_medium_flash}"
STOP_AT="${STOP_AT:-}"   # empty = run to max_steps 5000 or early stopping
PY="$REPO/.venv/bin/python"
mkdir -p "$W"

echo "=== [$(date '+%F %T')] environment"
"$PY" -c "import torch; from pragmatiq.models.layers import attention_backend as a, flash_available as f; print('flash importable:', f(), '| cuda/bf16 ->', a('cuda', torch.bfloat16))"
if [ -z "${PRAGMATIQ_DISABLE_FLASH:-}" ]; then
  "$PY" -c "from pragmatiq.models.layers import flash_available as f; import sys; sys.exit(0 if f() else 'flash-attn not importable: refusing to run a flash benchmark on SDPA')"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

"$PY" "$REPO/scripts/sample_util.py" --out "$W/util_${MODEL_NAME}.csv" --interval 1 &
sampler=$!
cleanup() { kill "$sampler" 2>/dev/null || true; }
trap cleanup EXIT

cd "$SRC"
start=$(date +%s)
"$PY" train_pragma.py --model-name "$MODEL_NAME" \
    --labels "$W/labels/default_12m_20260601.parquet" \
    --shards "$REPO/outputs/tok" --work "$W" \
    --model-size medium --auto-config --max-steps 5000 --set warmup_steps=24 \
    --eval-every 250 --patience 5 --min-delta 1e-3 --eval-users 150 \
    --test-frac 0.15 --val-frac 0.10 --split-seed 0 --seed 0 --skip-validation &
trainer=$!

# stop once the training log reaches STOP_AT (his run's last step); eval rows and logs are already on disk
metrics="$W/runs/$MODEL_NAME/metrics.jsonl"
while kill -0 "$trainer" 2>/dev/null; do
  if [ -n "$STOP_AT" ] && [ -f "$metrics" ] && tail -n 1 "$metrics" | grep -q "\"step\": $STOP_AT,"; then
    echo "=== [$(date '+%F %T')] reached step $STOP_AT: stopping (matches his run)"
    kill -INT "$trainer"; sleep 20; kill "$trainer" 2>/dev/null || true
    break
  fi
  sleep 5
done
wait "$trainer" || true
end=$(date +%s)
echo "{\"model\": \"$MODEL_NAME\", \"wall_s\": $((end - start)), \"stop_at\": \"$STOP_AT\"}" > "$W/runs/$MODEL_NAME/wall_time.json"
echo "=== [$(date '+%F %T')] done: $((end - start)) s"
"$PY" -c "import sys; sys.path.insert(0, '$SRC'); from plotting import plot_pretraining; print(plot_pretraining('$W/runs/$MODEL_NAME', '$W/runs/$MODEL_NAME/plots', '$MODEL_NAME'))" || true
