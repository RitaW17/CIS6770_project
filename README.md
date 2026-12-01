# Testing for Lost-in-the-Middle

CIS 6770 final project. We turn the "lost in the middle" phenomenon (Liu et al., 2024) into a property-testing problem and ask:

> **Is lost-in-the-middle something that happens on individual inputs, or only something that appears in the average over many inputs?**

An averaged accuracy curve cannot answer this: a mixture of inputs that only favour the start and inputs that only favour the end averages to a U shape, even though no single input has a dip. We therefore test each input's position curve on its own, with a sublinear one-sided tester, and compare the per-input rejection rate with the averaged curve.

## Formalization

| | |
|---|---|
| **Instance** `q` | One long context of `k` items (key–value lines with filler), exactly one of which (the gold item) answers the question at the end. |
| **Object** | The position curve `h_q : [k] → [0,1]`, `h_q(i) = p_M(a_q \| x_i(q))`: the model's probability of the correct answer when the gold item is moved to slot `i` (other items keep their relative order). |
| **Query** | One forward pass over the whole context, returning `h_q(i)` exactly (logit access). |
| **Property P** | `h` is quasi-concave: weakly rises, then weakly falls. Contains flat, primacy (decreasing), recency (increasing) and hump curves; excludes exactly a dip. |
| **Witness** | A V-triple: slots `i < j < l` with `h(j) ≤ min{h(i), h(l)} − τ`. `h` is quasi-concave iff it has no V-triple (Ex. 1). |
| **Depth vs. breadth** | `τ` = how deep a dip must be. `ε` = how broad: distance `d_τ(h)` is the fraction of slots that must move by ≥ `τ/2` to remove every dip. |
| **(ε, τ)-broad V** | Intervals `I₁ < I₂ < I₃`, each with ≥ `εk` slots, with `max_{I₂} h ≤ min_{I₁∪I₃} h − τ`. Implies `d_τ(h) ≥ ε` (Ex. 2). |

### The tester

1. Pick `m = ⌈ln(3/δ)/ε⌉` slots uniformly at random from `[k]`.
2. Query `h` at each (m forward passes).
3. Sort by position; reject and output the triple if any three form a V-triple with margin `τ`; otherwise accept.

**Guarantees (Ex. 3).** One-sided: a quasi-concave curve is never rejected. If `h` has an `(ε, τ)`-broad V, it is rejected with probability ≥ `1 − δ`. With `ε = 0.2, δ = 0.05`: **m = 21 queries, independent of k**, versus `k` queries to learn the whole curve.

**Limit (Ex. 5).** The guarantee covers broad dips, not every curve that is far from P (e.g. an alternating curve is far but has no broad V). An accept means "no broad dip", not "close to P".

### Query complexity (in number of queries)

| Access | Learner (whole curve) | Tester |
|---|---|---|
| Exact logits | Θ(k) | O(log(1/δ)/ε) |
| Sampling only (Ex. 6) | O(k · log(k/δ) / τ²) | O(log(1/δ)/ε · log(m/δ) / τ²) |

## Setup

- **Task:** synthetic key–value retrieval. Keys are distinct random 6-digit numbers; values are common nouns, each a single token (with leading space) for the tokenizer; each slot holds `Key 483920: lantern` plus neutral filler. The assistant turn starts with `The value is`, so the next token is the answer.
- **Model:** Qwen3-1.7B via `mlx-lm` (32,768-token window, full-vocabulary logits), `enable_thinking=False`. The Week 4 `next_token_probs` is changed to feed the prompt in ~2k-token chunks through a prompt cache and keep only the last position's logits.
- **Slots vs. length:** `k = 100` is fixed; context length is controlled only by the amount of filler per slot.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `k` | 100 | slots per instance |
| `τ` | 0.1, or set by the jitter gate | how deep a dip must be |
| `ε` | 0.2 | how broad: each interval covers ≥ `εk` slots |
| `δ` | 0.05 | failure probability per instance |
| `m` | 21 | tester queries per instance |
| `N` | 30–40 | instances per condition (sized from measured query time) |
| lengths | 2k, 4k, 8k, 16k (+24k) | ≈ 6%, 12%, 25%, 50% (75%) of the window |

## Workflow

Validate the tester offline, gate the setup, then ask the questions.

| Part | Question | What we do | Output | Tier | Status |
|---|---|---|---|---|---|
| **0** | Is the tester correct? | Run the tester on 8 planted curves, 1,000 runs each, at `m = 5, 10, 21, 40`. No model. | Rejection-rate table | Core | ✅ done |
| **1** | Can we trust a single query? | Four gates (below). | Time/query per length, mean `h` per length, jitter, chosen `τ` | Core | ⬜ |
| **2** | How often does a single input have a dip? | Tester on `N = 40` fresh instances at one length (8k). | Rejection rate + 95% Wilson interval; three witness triples | Core | ⬜ |
| **3** | Individual inputs or only the average? | Same `N` instances, fixed grid `{1, 10, …, 100}`; average with error bars. | Cell of the 2×2 table below | Core | ⬜ |
| **4** | Is position the right variable? | 10 instances × 5 gold positions × 5 swaps of two random distractors (never the gold item). | Median `\|Δh\|`, fraction with `\|Δh\| ≥ τ/2` | Full | ⬜ |
| **5** | Does the effect depend on length? | Repeat Parts 2–3 at each length. | Rejection rate vs. fraction of window | Full | ⬜ |
| **6** | What does sublinearity buy? | Query all 100 slots for 5 instances per length. | Exact broad-V decision vs. tester; largest `ε`; queries and wall-clock, 21 vs. 100 | Full | ⬜ |

### Part 0 — planted curves (`k = 100, τ = 0.1, ε = 0.2`)

| Curve | m=5 | m=10 | m=21 | m=40 | Expected |
|---|---|---|---|---|---|
| Flat | 0 | 0 | 0 | 0 | never rejects |
| Primacy | 0 | 0 | 0 | 0 | never rejects |
| Recency | 0 | 0 | 0 | 0 | never rejects |
| Hump | 0 | 0 | 0 | 0 | never rejects |
| Broad V | 0.533 | 0.918 | 0.992 | 1.000 | ≥ 0.95 at m = 21 |
| Narrow V | 0.046 | 0.081 | 0.170 | 0.328 | ≈ 0.19 (only when slot 50 is sampled) |
| Jagged flat | 0.312 | 0.824 | 0.999 | 1.000 | rejects often: the jitter trap |
| Mixture, each instance | 0 | 0 | 0 | 0 | never rejects |
| Mixture, average | 0.621 | 0.934 | 0.999 | 1.000 | has a broad V: the averaging trap |

Jagged flat has range 0.199 but median neighbour difference only 0.060, so `τ = 3 × median = 0.18` would still leave V-triples. In Part 1 we also run the tester on the fully queried gate curves and require a near-zero rejection rate before fixing `τ`.

### Part 1 — gates (must pass before any rejection counts)

1. **Truncation** — assert the number of tokens fed equals the tokenized prompt length (silent truncation can fake a dip).
2. **Floor / ceiling** — find lengths where the mean of `h` over slots is roughly 0.2–0.8; adjust filler or key similarity otherwise.
3. **Jitter** — on 3 instances, query all 100 slots; set `τ ≥ 3 × median |h(i+1) − h(i)|`, check it against the noise range, and report it.
4. **Determinism** — run the same query twice; any difference must be far below `τ`.

### Part 3 — reading the result

| | Many instances rejected | Few instances rejected |
|---|---|---|
| **Averaged curve has a broad V** | Lost-in-the-middle happens on individual inputs. | Mixture effect: classify single-instance grid curves as primacy, recency, hump or V. |
| **Averaged curve has no broad V** | Individual dips sit in different places and cancel in the average. | No effect at this length. |

### Written exercises

| Ex. | Content | Tier |
|---|---|---|
| 1 | Quasi-concave ⟺ no V-triple | Core |
| 2 | Broad V ⟹ `d_τ(h) ≥ ε`; why `τ/2` | Core |
| 3 | One-sidedness and `m = ⌈ln(3/δ)/ε⌉` | Core |
| 4 | Averages mislead in both directions | Core |
| 5 | Alternating curve: far from P but no broad V | Full |
| 6 | Sample cost without logits (Hoeffding + union bound) | Full |

**Tiers.** Core = Parts 0–3 at one length + Ex. 1–4. Full = add Parts 4–6 + Ex. 5–6. Stretch = run Ex. 6 for real by sampling answers, or repeat Part 3 on Liu et al.'s multi-document QA task.

## Repository layout

```
scripts/
  common/          code shared by every part
    tester.py        tester, exact checks (has_broad_v, is_quasi_concave)
    task.py          instance generator, move-gold, prompt builder, filler sizing
    oracle.py        PARCC LiteLLM oracle: prefilled answer, top-20 logprobs, disk cache
    paths.py         repository paths; save_results(part, ...) -> results/<part>/results.json
    binned_tester.py block-mean (binned) tester: B blocks, samples per block, decision
    analysis.py      Wilson interval, robust V check, shape classification (Parts 2-6)
    value_tokens.py  distinct single-token values from the model's own tokenizer
  betty/           setup_betty.sh (once), run_vllm_job.sh (Slurm: vLLM + an experiment)
  part0/           part0.py, curves.py (planted curves)                 [done]
  part1/           part1.py (gates, dense task), dense_instance.py (one quick instance),
                   probe_litellm.py, max_context.py; legacy/ = first k=100+filler design
  part2/           part2.py: binned tester on N fresh instances at one length (B blocks x R positions)
  part3/           part3.py: per-instance shapes vs the averaged curve, 2x2 cell (no model calls)
  part4/           part4.py: swap distractors far from / next to the gold record, compare with moving it
  part5/           part5.py: Part 3 table across lengths (no model calls)
  part6/           part6.py: cost of learning vs testing, subsampled R, single-position tester (no model calls)
  run_all.sh       Parts 2-6 in one command
results/
  part0/           part0_output.txt, results.json
  part1/           part1_<model>_<keys>.json and .txt, probe_results.json;
                   exploration/ (single dense instances), legacy/ (k=100+filler runs)
  part2/ ... part6/
cache/             every model answer, per model (git-ignored; makes runs resumable)
.env               PARCC key (git-ignored)
```

The tester only calls `h_fn(i)`. Part 0 passes a planted array; from Part 2 on, `h_fn` runs the model. The tester code is identical in both, so Part 0 validates exactly the code used in the experiments.

## Running

Run every script from the repository root.

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install numpy   # once

python3 scripts/part0/part0.py | tee results/part0/part0_output.txt
python3 scripts/part1/probe_litellm.py                     # needs LITELLM_API_KEY in .env
python3 scripts/part1/part1.py --model parcc/Qwen --window 262144 --fills 0.25 0.99 --instances 3
caffeinate -i bash scripts/run_all.sh 2>&1 | tee results/run_all.log   # Parts 2-6; settings at the top of the script
```

Models (Penn PARCC LiteLLM): `parcc/Qwen` = Qwen3.8-27B (262,144-token window) and `parcc/GLM` = GLM-5.3-NVFP4 (window not published). gpt-oss models are not usable: their first token is always `<|channel|>`.

## Report must state

1. The tester's guarantee covers broad dips, not every curve that is far from the property.
2. Whether the effect lives in individual instances or only in the average (Part 3).
3. How `τ` was chosen, and the jitter value that justified it.

## Notes: closed-source models (sampling only)

Without logits, a query returns one sampled answer. Options:
- **Greedy (temperature 0):** redefine `h_q(i) ∈ {0, 1}` (greedy answer correct). Queries are exact again if the API is deterministic; all guarantees and `m = 21` carry over. Requires a determinism gate.
- **Sampling:** estimate each `h(i)` from `R` samples and reject on `ĥ(j) ≤ min{ĥ(i), ĥ(l)} − τ/2`. Needs `R ≥ 8 ln(2m/δ)/τ²` per slot (≈ 5,400 at `τ = 0.1`); one-sidedness holds only with high probability.
- **Binned tester (extension):** split `[k]` into `⌈2/ε⌉` bins; each call at a uniformly random slot in a bin is a Bernoulli sample of the bin average. Bin averages of a quasi-concave curve are quasi-concave, and a broad V survives binning. Cost `O((1/ε) log(1/(εδ)) / τ²)`, about 3× fewer calls than the per-slot tester.

## References

- Liu, Lin, Hewitt, Paranjape, Bevilacqua, Petroni, Liang. *Lost in the Middle: How Language Models Use Long Contexts.* TACL 12, 2024.
- Veseli, Chibane, Toneva, Koller. *Positional Biases Shift as Inputs Approach Context Window Limits.* arXiv 2508.07479, 2025.
- Newman, Rabinovich, Rajendraprasad, Sohler. *Testing for forbidden order patterns in an array.* SODA 2017.
- Qwen3-1.7B (MLX) model card.
