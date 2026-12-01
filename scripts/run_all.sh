#!/usr/bin/env bash
# Parts 2-6 in one go (overnight). Run from the repository root, inside the venv:
#   caffeinate -i bash scripts/run_all.sh 2>&1 | tee results/run_all.log
# Settings (environment variables, defaults below), e.g. N=12 bash scripts/run_all.sh
#   MODEL, WINDOW   model and its context window
#   TAG             short name for the text logs
#   FILL            main length for Parts 2, 3, 4, 6
#   N               Part 2 instances at FILL
#   R               positions per block (B = 10 blocks)
#   FILLS5, N5      extra lengths for Part 5 and instances at each
#   K4              Part 4 instances (x 5 depths x 7 swaps queries)
#   VARIANT         optional tag for every results file (e.g. exact); empty = the usual names
#   PART2_ARGS      extra Part 2 options, e.g. "--exhaustive" (query every position)
#   PY              how to run a script: "python3" (PARCC), or on a GPU (Colab)
#                   PY="python3 scripts/colab/run_hf.py" MODEL=local/qwen3-1.7b WINDOW=32768
# Every answer is cached: rerunning the same command resumes where it stopped.
set -euo pipefail

MODEL=${MODEL:-parcc/Qwen}
WINDOW=${WINDOW:-262144}
TAG=${TAG:-qwen27b}
FILL=${FILL:-0.99}
N=${N:-10}
R=${R:-50}
FILLS5=${FILLS5:-"0.5 0.25"}
N5=${N5:-4}
K4=${K4:-5}
PY=${PY:-python3}
VARIANT=${VARIANT:-}
PART2_ARGS=${PART2_ARGS:-}
T=${VARIANT:+_$VARIANT}                     # suffix for the text logs

stamp() { echo; echo "=== $(date '+%H:%M:%S') $* ==="; }
mkdir -p results/part2 results/part3 results/part4 results/part5 results/part6

# never write the cache from two processes: wait for a running Part 2 (e.g. --seeds 5100)
while pgrep -f "scripts/part2/part2.py" >/dev/null; do
    stamp "another part2.py is running; waiting"
    sleep 120
done

stamp "Part 2: $MODEL fill $FILL, N=$N, R=$R"
$PY scripts/part2/part2.py --model "$MODEL" --window "$WINDOW" --fill "$FILL" --instances "$N" \
    --per-block "$R" ${VARIANT:+--tag "$VARIANT"} $PART2_ARGS | tee "results/part2/part2_${TAG}_fill${FILL}${T}.txt"

stamp "Part 3"
$PY scripts/part3/part3.py --model "$MODEL" --fill "$FILL" ${VARIANT:+--tag "$VARIANT"} | tee "results/part3/part3_${TAG}_fill${FILL}${T}.txt"

stamp "Part 6"
$PY scripts/part6/part6.py --model "$MODEL" --fill "$FILL" ${VARIANT:+--tag "$VARIANT"} | tee "results/part6/part6_${TAG}_fill${FILL}${T}.txt"

stamp "Part 4: $K4 instances"
$PY scripts/part4/part4.py --model "$MODEL" --fill "$FILL" --instances "$K4" ${VARIANT:+--tag "$VARIANT"} \
    | tee "results/part4/part4_${TAG}_fill${FILL}${T}.txt"

for F in $FILLS5; do
    stamp "Part 5: Part 2 at fill $F, N=$N5"
    $PY scripts/part2/part2.py --model "$MODEL" --window "$WINDOW" --fill "$F" --instances "$N5" \
        --per-block "$R" ${VARIANT:+--tag "$VARIANT"} $PART2_ARGS | tee "results/part2/part2_${TAG}_fill${F}${T}.txt"
    $PY scripts/part3/part3.py --model "$MODEL" --fill "$F" ${VARIANT:+--tag "$VARIANT"} | tee "results/part3/part3_${TAG}_fill${F}${T}.txt"
done

stamp "Part 5: summary"
$PY scripts/part5/part5.py --model "$MODEL" ${VARIANT:+--tag "$VARIANT"} | tee "results/part5/part5_${TAG}${T}.txt"

stamp "all done"
