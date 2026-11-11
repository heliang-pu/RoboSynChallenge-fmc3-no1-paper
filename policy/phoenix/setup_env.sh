#!/bin/bash
# ----------------------------------------------------------------------------
# Set up Phoenix-MWA for policy/phoenix (team fmc3-no1): the upstream code, its interpreter and the weights.
#
#   bash policy/phoenix/setup_env.sh                          # code + interpreter
#   bash policy/phoenix/setup_env.sh --download-checkpoints   # + all weights inference needs (one HF repository)
#
# - Upstream code: Phoenix-MWA (https://github.com/Anyverse-Dynamics/Phoenix-MWA, post-train branch, commit 6491476)
#   cloned into policy/phoenix/Phoenix-MWA.
# - Interpreter: policy/phoenix/.venv_phoenix, built with uv: Python 3.11, torch 2.7.1 / torchvision 0.22.1 for CUDA
#   12.8 (upstream's pin; sm_120 included, so RTX 5090 works), then Phoenix-MWA editable. TORCH_INDEX_URL (default the
#   PyTorch cu128 index) and uv's UV_DEFAULT_INDEX choose other mirrors; TORCH_FIND_LINKS takes torch from a
#   find-links mirror instead.
# - Weights: --download-checkpoints fetches from HF puheliang/RoboSynChallenge-fmc3-no1-paper (export HF_TOKEN of an
#   account with access while it is private; HF_ENDPOINT selects a mirror) into policy/phoenix/checkpoints: our weights
#   (real/, one folder per task), the upstream visual encoders (encoders/) and the Wan2.2 VAE + umT5 tokenizer (wan_base/).
#   Downloads resume where they stopped.
# ----------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv_phoenix"
MODEL_ROOT="$SCRIPT_DIR/checkpoints"
HF_REPO=puheliang/RoboSynChallenge-fmc3-no1-paper  # needs an account with access while private, see README.md
UPSTREAM_URL=https://github.com/Anyverse-Dynamics/Phoenix-MWA.git
UPSTREAM_COMMIT=64914764a837461f9e12765e7952760cdba0ff47  # post-train branch
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
UPSTREAM="$SCRIPT_DIR/Phoenix-MWA"

DOWNLOAD=0
for arg in "$@"; do
    case "$arg" in
        --download-checkpoints) DOWNLOAD=1 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

if [[ ! -f "$UPSTREAM/pyproject.toml" ]]; then
    echo "Phoenix-MWA -> $UPSTREAM"
    git clone --branch post-train "$UPSTREAM_URL" "$UPSTREAM"
    git -C "$UPSTREAM" checkout --quiet "$UPSTREAM_COMMIT"
fi

command -v uv >/dev/null || { echo "uv is required (https://docs.astral.sh/uv/)" >&2; exit 1; }
PY="$VENV_DIR/bin/python"
if [[ ! -x "$PY" ]]; then
    uv venv --python 3.11 "$VENV_DIR"
fi

echo "[1/3] torch 2.7.1 + torchvision 0.22.1 (CUDA 12.8)"
if [[ -n "${TORCH_FIND_LINKS:-}" ]]; then
    uv pip install --python "$PY" --find-links "$TORCH_FIND_LINKS" torch==2.7.1+cu128 torchvision==0.22.1+cu128
else
    # +cu128 pins the CUDA 12.8 build: PyPI's torch 2.7.1 (and so a PyPI mirror's, UV_DEFAULT_INDEX) is cu126, which
    # has no sm_120 kernels (RTX 5090); with UV_DEFAULT_INDEX set, --index-url alone still installed that one
    uv pip install --python "$PY" --index "$TORCH_INDEX_URL" torch==2.7.1+cu128 torchvision==0.22.1+cu128
fi

echo "[2/3] the post-train code, editable"
uv pip install --python "$PY" -e "$UPSTREAM"

echo "[3/3] import check (what phoenix_worker.py imports) and the CUDA build"
(cd "$UPSTREAM" && "$PY" - <<'PYEOF'
import torch, wam.model.factory, wam.inference.frame_joint, wam.training.checkpoint
import eval.robotwin.current_visual_adapter
arch = torch.cuda.get_arch_list()
print(f"torch {torch.__version__} (cuda {torch.version.cuda}, available={torch.cuda.is_available()}, archs {arch})")
if torch.version.cuda != "12.8" or "sm_120" not in arch:
    raise SystemExit("not the CUDA 12.8 build of torch (no sm_120: an RTX 5090 cannot run it); rerun setup_env.sh")
PYEOF
)
echo "Phoenix interpreter ready: $VENV_DIR"

if [[ "$DOWNLOAD" == 1 ]]; then
    echo "our weights ($HF_REPO) -> $MODEL_ROOT"
    "$VENV_DIR/bin/hf" download "$HF_REPO" --include "real/*" "encoders/*" "wan_base/*" --local-dir "$MODEL_ROOT"
fi
