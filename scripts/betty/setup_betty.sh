#!/bin/bash
# One-time setup on a Betty LOGIN node (needs internet; run from the repo root):
#     bash scripts/betty/setup_betty.sh
# Creates a Python environment with vLLM in ~/litm-venv and downloads the two small
# models into ~/hf (Hugging Face cache). Home quota is 50 GB; this uses about 25 GB.
set -euo pipefail

module load python/3.12 2>/dev/null || module load python 2>/dev/null || true
python3 --version

if [ ! -x "$HOME/litm-venv/bin/python" ]; then
    python3 -m venv "$HOME/litm-venv"
fi
source "$HOME/litm-venv/bin/activate"
pip install --upgrade pip
python -c "import vllm" 2>/dev/null || pip install vllm numpy tokenizers huggingface_hub

export HF_HOME="$HOME/hf"
# Both repos are public (no Hugging Face login needed).
# Newer huggingface_hub names the command `hf`; older versions call it `huggingface-cli`.
if command -v hf > /dev/null; then HFDL="hf download"; else HFDL="huggingface-cli download"; fi
$HFDL Qwen/Qwen3-1.7B
$HFDL unsloth/gemma-3-4b-it
du -sh "$HOME/hf" "$HOME/litm-venv"
echo "setup done"
