#!/usr/bin/env bash
# One-time environment setup on a Linux GPU VM.
#
#   bash scripts/vm_setup.sh
#
# Creates .venv (Python 3.12) with CUDA-enabled torch, installs intake and pragmatiq
# (editable, with the [train] extra), and prints `pragmatiq info` so you can confirm
# "device": "cuda". Run it from the repository root.
#
# Env overrides:
#   TORCH_INDEX   PyTorch wheel index, e.g. https://download.pytorch.org/whl/cu126
#                 (default: chosen from the driver's CUDA version shown by nvidia-smi)
#   PYTHON        Python version for the venv (default 3.12)
#   FLASH_ATTN    auto  = install a prebuilt flash-attn wheel if one matches this
#                         torch/CUDA/Python, keep it only if it runs on this GPU (default)
#                 build = compile flash-attn from source when no wheel matches
#                         (needs the CUDA toolkit / nvcc; can take an hour or more)
#                 0     = skip flash-attn
#                 Without flash-attn pragmatiq uses PyTorch SDPA attention: same
#                 results, slower. flash-attn 2 needs an Ampere or newer GPU (A100,
#                 A10, L4, L40, H100, RTX 30xx/40xx); on older cards (T4, V100) it is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-3.12}"
FLASH_ATTN="${FLASH_ATTN:-auto}"

# ---- GPU present?
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Install the NVIDIA driver first (the VM image usually has it)." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# ---- uv (fast Python + package installer)
if ! command -v uv >/dev/null 2>&1; then
  echo "installing uv ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# ---- pick the torch wheel index from the highest CUDA version the driver supports
if [ -z "${TORCH_INDEX:-}" ]; then
  cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\)\.\([0-9]*\).*/\1\2/p' | head -1)
  cuda=${cuda:-0}
  if   [ "$cuda" -ge 128 ]; then TORCH_INDEX=https://download.pytorch.org/whl/cu128
  elif [ "$cuda" -ge 126 ]; then TORCH_INDEX=https://download.pytorch.org/whl/cu126
  else
    echo "ERROR: driver supports CUDA ${cuda:0:2}.${cuda:2} — too old for current torch wheels." >&2
    echo "       Update the NVIDIA driver, or set TORCH_INDEX to a matching wheel index." >&2
    exit 1
  fi
fi
echo "torch wheels from: $TORCH_INDEX"

# ---- environment
uv venv --python "$PYTHON" .venv
uv pip install --python .venv/bin/python --index-url "$TORCH_INDEX" "torch>=2.6"
uv pip install --python .venv/bin/python -e "pragmatiq[train]" -e intake
# headless run of notebooks/foundation_model_data_pipeline_validation.ipynb (vm_train.sh step 4b)
uv pip install --python .venv/bin/python "pandas>=2.0" nbconvert ipykernel

# ---- intake's GPU engine (cudf-polars). Without it intake quietly runs on the CPU.
# Optional: if the install fails, intake still works on the CPU with the same output.
echo "installing intake's GPU engine (cudf-polars) ..."
if uv pip install --python .venv/bin/python -e "intake[gpu]"; then
  .venv/bin/fluxtra-intake --device cuda doctor || true
else
  echo "WARNING: cudf-polars did not install; intake will run on the CPU (same output, slower)." >&2
fi

# ---- flash-attn: pragmatiq's fast padding-free attention kernel (optional)
# Its PyPI package is source-only. Its setup first tries to download a prebuilt wheel
# matching this torch / CUDA / Python; FLASH_ATTENTION_SKIP_CUDA_BUILD stops it from
# falling back to a long compile, so with no matching wheel the install has no CUDA
# kernel and the check below removes it again.
flash_check() {
  # import the kernel and run it once on this GPU in bf16, the way pretraining uses it
  .venv/bin/python - <<'PY'
import torch
from flash_attn import flash_attn_varlen_func
major, minor = torch.cuda.get_device_capability()
if major < 8:
    raise SystemExit(f"GPU compute capability {major}.{minor}: flash-attn 2 needs 8.0 (Ampere) or newer")
q = torch.randn(8, 2, 64, device="cuda", dtype=torch.bfloat16)
cu = torch.tensor([0, 3, 8], device="cuda", dtype=torch.int32)
out = flash_attn_varlen_func(q, q, q, cu, cu, 5, 5)
assert out.shape == q.shape and torch.isfinite(out).all()
import flash_attn
print(f"flash-attn {flash_attn.__version__} OK on {torch.cuda.get_device_name()}")
PY
}

if [ "$FLASH_ATTN" = "0" ]; then
  echo "flash-attn: skipped (FLASH_ATTN=0); pragmatiq will use PyTorch SDPA attention"
else
  echo "installing flash-attn (FLASH_ATTN=$FLASH_ATTN) ..."
  # build helpers flash-attn's setup needs when it runs without build isolation
  uv pip install --python .venv/bin/python packaging ninja wheel setuptools psutil
  if [ "$FLASH_ATTN" = "build" ]; then
    # MAX_JOBS limits parallel nvcc jobs so the compile does not run out of RAM
    flash_env=(MAX_JOBS="${MAX_JOBS:-4}")
  else
    flash_env=(FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE)
  fi
  # --no-cache: never reuse a kernel-less build cached by an earlier FLASH_ATTN=auto run
  if env "${flash_env[@]}" uv pip install --python .venv/bin/python --no-build-isolation --no-cache \
        "flash-attn>=2.4.1" && flash_check; then
    echo "flash-attn: installed and working"
  else
    echo "WARNING: flash-attn is not usable here (no prebuilt wheel for this torch/CUDA/Python," >&2
    echo "         or the GPU is older than Ampere). Removing it; pragmatiq will use PyTorch SDPA" >&2
    echo "         attention instead: same results, slower. FLASH_ATTN=build compiles it from source." >&2
    uv pip uninstall --python .venv/bin/python flash-attn >/dev/null 2>&1 || true
  fi
fi

echo
echo "=== pragmatiq info (look for \"device\": \"cuda\"; \"cuda/bf16\": \"flash\" means flash-attn is in use) ==="
.venv/bin/pragmatiq info
echo
echo "done. Activate with:  source .venv/bin/activate"
