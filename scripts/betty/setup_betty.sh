#!/bin/bash
# One-time setup on a Betty LOGIN node (needs internet; run from the repo root):
#     bash scripts/betty/setup_betty.sh
# Creates the Python environment ~/litm-venv used by run_cpu_job.sh. The 27B model is
# queried through PARCC LiteLLM, so the job itself needs no GPU and no model download.
set -euo pipefail

module load python/3.12 2>/dev/null || module load python 2>/dev/null || true
python3 --version

if [ ! -x "$HOME/litm-venv/bin/python" ]; then
    python3 -m venv "$HOME/litm-venv"
fi
source "$HOME/litm-venv/bin/activate"
pip install --upgrade pip
pip install numpy tokenizers huggingface_hub
echo "setup done"
