#!/bin/bash
#SBATCH --job-name=litm
#SBATCH --partition=b200-mig45
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6          # b200-mig45 allows 6 CPUs per GPU
#SBATCH --mem=48G                  # and 8 GB per CPU
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Start a vLLM server for one model on one GPU slice, run an experiment script
# against it, then stop the server. Submit from the repository root:
#
#   mkdir -p logs
#   sbatch scripts/betty/run_vllm_job.sh Qwen/Qwen3-1.7B local/qwen3-1.7b 32768 -- \
#       python3 scripts/part1/dense_instance.py --model local/qwen3-1.7b --window 32768 --fill 0.5
#
# Arguments: <Hugging Face model> <name the scripts use> <max context length> -- <command>
# The experiment scripts talk to the server exactly as they talk to PARCC's LiteLLM
# (same OpenAI-compatible API, prefill, top-20 logprobs); only the address changes.
# If Slurm rejects --gpus on the MIG partition, try --gres=gpu:1 instead.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/litm-venv/bin/activate"
export HF_HOME="$HOME/hf"

MODEL=$1; NAME=$2; MAXLEN=$3; shift 3
[ "${1:-}" = "--" ] && shift
PORT=$((8000 + SLURM_JOB_ID % 1000))

# vLLM JIT-compiles some kernels at start-up and needs nvcc ("Could not find nvcc and
# default cuda_home='/usr/local/cuda' doesn't exist" on Betty's compute nodes).
# Prefer the nvcc that pip installed with vLLM (it matches the CUDA version torch and
# vLLM were built for, cu13); fall back to a CUDA module.
NVCC=$(find "$VIRTUAL_ENV" -path '*/bin/nvcc' -type f 2>/dev/null | head -1)
if [ -n "$NVCC" ]; then
    export CUDA_HOME="$(dirname "$(dirname "$NVCC")")"
    export PATH="$CUDA_HOME/bin:$PATH"
else
    set +u; module load cuda 2>/dev/null || true; set -u   # module scripts may use unset variables
fi
export PATH="$VIRTUAL_ENV/bin:$PATH"          # ninja from pip
echo "nvcc: $(command -v nvcc || echo NOT FOUND)   CUDA_HOME=${CUDA_HOME:-unset}"

nvidia-smi --query-gpu=name,memory.total --format=csv
# --enforce-eager: skip torch.compile / CUDA-graph capture. Compute nodes have no CUDA
# toolkit (nvcc), and warm-up compilation failed there; we generate one token per
# request, so the speed-up from compilation is small anyway.
vllm serve "$MODEL" --served-model-name "$NAME" --max-model-len "$MAXLEN" \
    --port "$PORT" --gpu-memory-utilization 0.90 --max-logprobs 20 --enforce-eager \
    > "logs/vllm_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM on port $PORT ..."
for i in $(seq 1 180); do
    if curl -sf "http://localhost:$PORT/v1/models" > /dev/null; then break; fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM died; see logs/vllm_${SLURM_JOB_ID}.log"; exit 1; fi
    sleep 5
done
curl -sf "http://localhost:$PORT/v1/models" > /dev/null || { echo "vLLM did not start in 15 min"; exit 1; }
echo "vLLM is up"

export LITELLM_BASE_URL="http://localhost:$PORT"
export LITELLM_API_KEY="local"          # the local server needs no key
"$@"
