#!/bin/bash
# ----------------------------------------------------------------------------
# Download the checkpoints (pinned Hugging Face revision) before evaluating; the evaluation itself downloads
# nothing. Every file is checked against checkpoints.sha256.
#   bash policy/fmc3_no1/download_checkpoints.sh                      # all tasks (about 125 GB)
#   bash policy/fmc3_no1/download_checkpoints.sh click_bell water_pouring
# ----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
if [[ -z "${PYTHON_BIN:-}" && -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
fi
exec "${PYTHON_BIN:-python}" "$SCRIPT_DIR/tools/fetch_checkpoints.py" "$@"
