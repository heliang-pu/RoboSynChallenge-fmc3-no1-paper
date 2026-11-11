#!/bin/bash
# ----------------------------------------------------------------------------
# Phoenix-MWA evaluation entry point (team fmc3-no1).
#
#   bash policy/phoenix/eval.sh <task_name> <setting> [gpu_id] [--key value ...]
#
#   bash policy/phoenix/eval.sh click_bell random 0
#   bash policy/phoenix/eval.sh water_pouring random 0 --max_episodes 100
#
# Runs the official scripts/eval_policy.py with policy/phoenix/deploy_policy.yml. Each task's weights and settings come
# from phoenix_task_settings there; extra --key value pairs override deploy_policy.yml (e.g. --max_episodes 100).
# The simulator side runs in $PYTHON_BIN (default: python, the RoboSynChallenge / EmbodiChain environment); the model
# runs in its own interpreter ($PHOENIX_PYTHON, default policy/phoenix/.venv_phoenix from setup_env.sh), pinned to
# gpu_id.
# ----------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
export EMBODICHAIN_ROOT="${EMBODICHAIN_ROOT:-$WORKSPACE_ROOT/EmbodiChain}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PHOENIX_PYTHON="${PHOENIX_PYTHON:-$SCRIPT_DIR/.venv_phoenix/bin/python}"

USAGE="Usage: bash policy/phoenix/eval.sh <task_name> <setting> [gpu_id] [--key value ...]"
TASK_NAME="${1:?$USAGE}"
SETTING="${2:?$USAGE}"
GPU_ID="${3:-0}"
shift 3 2>/dev/null || shift $#
EXTRA_ARGS=("$@")
for i in "${!EXTRA_ARGS[@]}"; do  # Python literals for --overrides
    case "${EXTRA_ARGS[$i]}" in
        true) EXTRA_ARGS[$i]=True ;;
        false) EXTRA_ARGS[$i]=False ;;
        none|null) EXTRA_ARGS[$i]=None ;;
    esac
done

command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "Error: cannot find Python command: $PYTHON_BIN" >&2; exit 1; }
[[ -x "$PHOENIX_PYTHON" ]] || { echo "Error: Phoenix Python not found: $PHOENIX_PYTHON (run policy/phoenix/setup_env.sh)" >&2; exit 1; }
[[ -f "$SCRIPT_DIR/Phoenix-MWA/pyproject.toml" ]] || { echo "Error: policy/phoenix/Phoenix-MWA missing (run policy/phoenix/setup_env.sh)" >&2; exit 1; }

# DexSim picks the physical GPU from --gpu_id and cannot be isolated with CUDA_VISIBLE_DEVICES; only the worker
# gets the mask (phoenix_cuda_visible_devices).
unset CUDA_VISIBLE_DEVICES

echo "========================================="
echo "  Phoenix-MWA (fmc3-no1) Evaluation"
echo "  Task:       $TASK_NAME ($SETTING)"
echo "  GPU:        $GPU_ID"
echo "========================================="

cd "$REPO_ROOT"
PYTHONWARNINGS=ignore::UserWarning PYTHONUNBUFFERED=1 EMBODICHAIN_SIM_EXIT_PROCESS=0 \
"$PYTHON_BIN" scripts/eval_policy.py \
    --config policy/phoenix/deploy_policy.yml \
    --overrides \
    --task_name "$TASK_NAME" \
    --setting "$SETTING" \
    --gpu_id "$GPU_ID" \
    --phoenix_cuda_visible_devices "$GPU_ID" \
    "${EXTRA_ARGS[@]}"
