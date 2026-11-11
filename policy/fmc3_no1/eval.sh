#!/bin/bash
# ----------------------------------------------------------------------------
# fmc3_no1 evaluation: pi0.5, one checkpoint per task (download them first: download_checkpoints.sh).
#   bash policy/fmc3_no1/eval.sh <task_name> [setting=random] [gpu_id=0] [--key value ...]
#   bash policy/fmc3_no1/eval.sh <task_name> <setting> <train_config|auto> <model_name|auto> <gpu_id> [--key value ...]
# e.g.
#   bash policy/fmc3_no1/eval.sh click_bell random 0 --headless True
#   bash policy/fmc3_no1/eval.sh sample_loading random 3 --headless True --max_episodes 100
# gpu_id is the physical GPU index (as in nvidia-smi); do not set CUDA_VISIBLE_DEVICES on multi-GPU hosts.
# ----------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
EMBODICHAIN_ROOT="${EMBODICHAIN_ROOT:-$WORKSPACE_ROOT/EmbodiChain}"
VENV_DIR="$SCRIPT_DIR/.venv"
if [[ -z "${PYTHON_BIN:-}" && -x "$VENV_DIR/bin/python" ]]; then
    PYTHON_BIN="$VENV_DIR/bin/python"
else
    PYTHON_BIN="${PYTHON_BIN:-python}"
fi

POLICY_NAME=fmc3_no1

if [[ $# -lt 1 || "$1" == -* ]]; then
    echo "Usage: bash policy/$POLICY_NAME/eval.sh <task_name> [setting=random] [gpu_id=0] [--key value ...]" >&2
    exit 2
fi
TASK_NAME="$1"
shift
SETTING=random
if [[ $# -gt 0 && "$1" != -* && ! "$1" =~ ^[0-9]+$ ]]; then
    SETTING="$1"
    shift
fi
TRAIN_CONFIG=auto
MODEL_NAME=auto
GPU_ID=0
if [[ $# -ge 3 && "$1" != -* && "$2" != -* && "$3" =~ ^[0-9]+$ ]]; then
    # official pi05 form: <train_config> <model_name> <gpu_id>
    TRAIN_CONFIG="$1"
    MODEL_NAME="$2"
    GPU_ID="$3"
    shift 3
elif [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then
    GPU_ID="$1"
    shift
fi
if [[ $# -gt 0 && "$1" != --* ]]; then
    echo "Error: unexpected argument '$1' (options go last, as --key value pairs)" >&2
    echo "Usage: bash policy/$POLICY_NAME/eval.sh <task_name> [setting=random] [gpu_id=0] [--key value ...]" >&2
    exit 2
fi
EXTRA_ARGS=("$@")

# CUDA_VISIBLE_DEVICES is deliberately not set: DexSim uses gpu_id both as its Vulkan device and as its CUDA
# ordinal, which only agree while the simulator sees every GPU. JAX is restricted to the same GPU in get_model.
# JAX compiles with the ptxas of the environment (CUDA 12.9, supports RTX 50-series); CUDA_ROOT would make it use a
# system toolkit instead, whose older ptxas cannot target Blackwell GPUs.
unset CUDA_ROOT
# JAX preallocates 40% of the GPU memory instead of 75% (jaxlib refuses to start when both variables are set).
if [[ -z "${XLA_PYTHON_CLIENT_MEM_FRACTION:-}" && -z "${XLA_CLIENT_MEM_FRACTION:-}" ]]; then
    export XLA_PYTHON_CLIENT_MEM_FRACTION=0.4
fi

echo "========================================="
echo "  fmc3_no1 (pi0.5) Policy Evaluation"
echo "  Task:       $TASK_NAME ($SETTING)"
echo "  Config:     $TRAIN_CONFIG / $MODEL_NAME (auto = per-task table in deploy_policy.yml)"
echo "  GPU:        $GPU_ID"
echo "========================================="

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: cannot find Python command: $PYTHON_BIN" >&2
    exit 1
fi

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/policy:$SCRIPT_DIR/src:$SCRIPT_DIR/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$EMBODICHAIN_ROOT" ]]; then
    export PYTHONPATH="$EMBODICHAIN_ROOT:$PYTHONPATH"
fi
cd "$REPO_ROOT" # move to RoboSynChallenge root

PYTHONWARNINGS=ignore::UserWarning \
EMBODICHAIN_SIM_EXIT_PROCESS=0 \
"$PYTHON_BIN" scripts/eval_policy.py \
    --config policy/$POLICY_NAME/deploy_policy.yml \
    --overrides \
    --task_name "$TASK_NAME" \
    --setting "$SETTING" \
    --model_name "$MODEL_NAME" \
    --train_config_name "$TRAIN_CONFIG" \
    --gpu_id "$GPU_ID" \
    "${EXTRA_ARGS[@]}"
