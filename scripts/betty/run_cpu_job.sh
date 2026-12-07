#!/bin/bash
# CPU-only Slurm job for experiments that query PARCC LiteLLM (no local GPU needed).
# Betty is inside the PARCC network, so LiteLLM is reachable without a VPN.
# The command is retried (up to 50 times, 5 minutes apart) if it fails, e.g. on a
# network error; every answer is cached, so each retry resumes where it stopped.
#
#   sbatch --export=ALL,N=20 scripts/betty/run_cpu_job.sh bash scripts/run_all.sh
#
#SBATCH --job-name=litm-cpu
#SBATCH --partition=genoa-std-mem
#SBATCH --cpus-per-task=2
# memory: derived by the Betty filter from the CPUs (5632M per CPU on genoa-std-mem)
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/litm-venv/bin/activate"
echo "host $(hostname), start $(date)"
for t in $(seq 1 50); do
    "$@" && { echo "done $(date)"; exit 0; }
    echo "=== failed (try $t), retrying in 5 min: $(date) ==="
    sleep 300
done
exit 1
