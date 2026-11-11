#!/bin/bash
# ----------------------------------------------------------------------------
# One-click evaluation of all tasks with the official protocol + the official leaderboard score.
#   bash policy/fmc3_no1/eval_all.sh                                  # all tasks on GPU 0, one after another
#   bash policy/fmc3_no1/eval_all.sh --gpus 0,1,2,3                   # four tasks at a time
#   bash policy/fmc3_no1/eval_all.sh --tasks click_bell -- --max_episodes 20
# Results and summary.md / summary.json go to eval_result/fmc3_no1_all/<timestamp>/ (see tools/eval_all.py -h).
# ----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
if [[ -z "${PYTHON_BIN:-}" && -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
fi
export PYTHON_BIN="${PYTHON_BIN:-python}"
exec "$PYTHON_BIN" "$SCRIPT_DIR/tools/eval_all.py" "$@"
