# Testing for Lost-in-the-Middle

CIS 6770 final project (Jiantang Ma, Rita Wang). The paper is [`paper/main.pdf`](paper/main.pdf); the slides are [`presentation/Testing_for_Lost_in_the_Middle.pptx`](presentation/Testing_for_Lost_in_the_Middle.pptx).

We ask whether "lost in the middle" happens on individual inputs or only in the average over many inputs. For one input, the position curve h(i) is the model's probability of the correct answer when the relevant record sits at position i. We test whether its block-average curve H has a dip in the middle (Tester 2, the binned tester) without learning the whole curve. We run it on Qwen3-1.7B (every position queried) and on a 27B Qwen model through Penn PARCC (the strict, sublinear test).

## Folder structure

```
CIS6770_project/
├── README.md
├── requirements.txt         Python packages
├── .gitignore               ignores cache/, .env, the Colab bundle, LaTeX build files
├── .env                     PARCC key, LITELLM_API_KEY=... (git-ignored, never commit)
├── cache/                   cached model answers (git-ignored, see "Cache" below)
├── logs/                    Slurm job logs (empty; run_cpu_job.sh writes here)
├── paper/
│   ├── main.tex, refs.bib   the paper
│   ├── main.pdf             compiled paper
│   ├── make_figures.py      draws every figure from results/
│   └── figures/             fig1–fig5, figA1 (PDF)
├── presentation/
│   └── Testing_for_Lost_in_the_Middle.pptx
├── results/                 every result the paper uses (see the table below)
│   ├── part0/ … part6/      one folder per experiment part; .json = data, .txt = printed report
│   └── analysis/            outputs of scripts/analysis/
└── scripts/
    ├── common/              shared code
    │   ├── task.py              the key–value retrieval task (records, prompt, depths)
    │   ├── value_tokens.py      single-token gold values from the tokenizer
    │   ├── gold_check.py        rejects unsuitable gold values (not English, copied too easily)
    │   ├── oracle.py            queries h(i) through PARCC LiteLLM (27B model), with cache
    │   ├── hf_oracle.py         same interface with Hugging Face on a GPU (small model, Colab)
    │   ├── tester.py            Tester 1 (point tester, m = ⌈ln(3/δ)/ε⌉ = 21)
    │   ├── binned_tester.py     Tester 2 (B = ⌈2/ε⌉ blocks, R per block, reject if D̂ ≥ τ/2)
    │   ├── analysis.py          helpers for Parts 2–6
    │   ├── paths.py             repository paths and the results writer
    │   └── english_words.txt    word list used by gold_check.py
    ├── part0/part0.py           Part 0: Tester 1 on planted curves, no model (curves.py)
    ├── part1/part1.py           Part 1: calibration, the four measurement gates
    ├── part2/part2.py           Part 2: Tester 2 on single inputs (--exhaustive or --strict)
    ├── part3/part3.py           Part 3: single inputs vs the average curve (no model calls)
    ├── part4/part4.py           Part 4: record swaps, position vs local context
    ├── part5/part5.py           Part 5: context length summary (no model calls)
    ├── part6/part6.py           Part 6: cost and subsampling (no model calls)
    ├── run_all.sh               Parts 2–6 in one go, settings via environment variables
    ├── analysis/
    │   ├── small_model_tau.py   Table 2 and Section 6.1–6.2 numbers
    │   └── inside_dip.py        Section 6.4 numbers (Figure 5)
    ├── colab/
    │   ├── small_model_colab.ipynb   runs the small model on a Colab GPU
    │   ├── run_hf.py                 runs any part with hf_oracle instead of PARCC
    │   └── BUNDLE_VERSION            version check for the uploaded bundle
    └── betty/
        ├── setup_betty.sh       creates the venv on the Betty cluster
        └── run_cpu_job.sh       Slurm job that retries a command until it finishes
```

## Where each result in the paper comes from

| Paper | File(s) in `results/` |
|---|---|
| Section 4.1 (Tester 1 synthetic check: 99.2%, 17%, 99.9%) | `part0/part0_output.txt`, `part0/results.json` |
| Section 4.2 (Tester 1 rejects flat inputs: 60%, 64%, 94%), Figure 2 | `part1/part1_qwen27b.txt`, `part2/part2_parcc_Qwen_fill0.99*.json`, `part2/part2_qwen27b_*.txt` |
| Section 5, measurement gates | `part1/part1_qwen1.7b.txt`, `part1/part1_qwen27b.txt` (+ the `.json` files) |
| Table 1 (latency 0.1 s and 4.5 s, hours to learn a curve) | `part6/part6_qwen1.7b_fill0.12_exact.txt`, `part6/part6_qwen27b_fill0.99.txt` |
| Table 2, Sections 6.1–6.2, Figure 3 (small model, every position) | `part2/part2_local_qwen3-1.7b_fill{0.03,0.06,0.12,0.25}_exact.json`, `part3/*_exact*`, `analysis/small_model_tau.txt` |
| Section 6.3, Figure 4a (27B strict test, τ = 0.4, R = 300) | `part2/part2_parcc_Qwen_fill0.99_seeds9012_strict_tau0.4.json`, `part2/part2_qwen27b_zipper_strict_tau0.4.txt` |
| Section 6.4, Figure 5 (inside the dip) | `analysis/inside_dip.txt` |
| Section 6.5, Figure 4b (context length) | `part5/part5_qwen1.7b_exact.txt`, `analysis/small_model_tau.txt` |
| Section 6.6, Table 3 (swaps) | `part4/part4_qwen27b_fill0.99.txt`, `part4/part4_qwen1.7b_fill0.12_exact.txt` (+ `.json`) |
| Section 6.7 (subsampling: 88%, 95%) | `part6/part6_qwen1.7b_fill0.12_exact.txt` |

File names: `local_qwen3-1.7b` / `qwen1.7b` = small model, `parcc_Qwen` / `qwen27b` = 27B model, `fill` = fraction of the context window used, `exact` = every position queried.

## Reproduce

Setup (Python 3.10+), from the repository root:

```bash
pip install -r requirements.txt           # torch/transformers only for the small model (Colab has them)
echo "LITELLM_API_KEY=sk-..." > .env      # PARCC key, only needed for the 27B model
```

The 27B model is reachable only inside the PARCC network (Betty cluster, or Penn VPN). On Betty, `bash scripts/betty/setup_betty.sh` creates the venv and `sbatch scripts/betty/run_cpu_job.sh <command>` runs a command as a job.

**Part 0 (no model)**
```bash
python3 scripts/part0/part0.py | tee results/part0/part0_output.txt
```

**27B model (PARCC)**
```bash
# Part 1: gates
python3 scripts/part1/part1.py --model parcc/Qwen --window 262144 --fills 0.25 0.99 --instances 3 \
    | tee results/part1/part1_qwen27b.txt
# Parts 2, 3, 4, 6 at 99% fill (N=20 inputs, R=50, tau=0.15): screen, Figure 2, Table 3, Table 1
sbatch --export=ALL,N=20 scripts/betty/run_cpu_job.sh bash scripts/run_all.sh
# Figure 2b input
python3 scripts/part2/part2.py --model parcc/Qwen --window 262144 --fill 0.99 --seeds 5100 \
    | tee results/part2/part2_qwen27b_seed5100.txt
# Section 6.3: the strict test
python3 scripts/part2/part2.py --model parcc/Qwen --window 262144 --fill 0.99 --seeds 9012 \
    --strict --tau 0.4 --no-gate4 --tag strict_tau0.4 | tee results/part2/part2_qwen27b_zipper_strict_tau0.4.txt
```

**Small model (Colab GPU).** Build the bundle, upload it to the notebook `scripts/colab/small_model_colab.ipynb` and run its cells:
```bash
zip -r scripts/colab/colab_bundle.zip scripts cache/value_tokens_qwen3.json -x '*__pycache__*'
```
The notebook runs these two commands and downloads `results/`:
```bash
python3 scripts/colab/run_hf.py scripts/part1/part1.py --model local/qwen3-1.7b --window 32768 \
    --fills 0.06 0.12 --instances 3 --grid 100 --workers 1
PY="python3 scripts/colab/run_hf.py" MODEL=local/qwen3-1.7b WINDOW=32768 TAG=qwen1.7b FILL=0.12 N=40 \
    FILLS5="0.03 0.06 0.25" N5=10 K4=5 VARIANT=exact PART2_ARGS="--exhaustive" bash scripts/run_all.sh
```

**Analyses and figures (no model calls)**
```bash
python3 scripts/analysis/small_model_tau.py    # -> results/analysis/small_model_tau.txt
python3 scripts/analysis/inside_dip.py         # -> results/analysis/inside_dip.txt (needs cache/)
python3 paper/make_figures.py                  # -> paper/figures/*.pdf
cd paper && latexmk -pdf main.tex
```

## Cache

Every model answer is cached in `cache/<model>.jsonl` (`cache/parcc_Qwen.jsonl`: about 19.5k answers of the 27B model), so rerunning a command resumes where it stopped and makes no new calls for answers already cached. `cache/value_tokens_qwen3.json` holds the single-token gold values. `cache/` is git-ignored; `inside_dip.py` needs it, everything else in "Analyses and figures" runs from `results/` alone.
