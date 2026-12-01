# Testing for Lost-in-the-Middle

CIS 6770 final project. We turn the "lost in the middle" phenomenon (Liu et al., 2024) into a property-testing problem and ask:

> **Is lost-in-the-middle something that happens on individual inputs, or only something that appears in the average over many inputs?**

An averaged accuracy curve cannot answer this: a mixture of inputs that only favour the start and inputs that only favour the end averages to a U shape, even though no single input has a dip. We therefore test each input's position curve on its own, with a sublinear one-sided tester, and compare the per-input rejection rate with the averaged curve.

## Formalization

| | |
|---|---|
| **Instance** `q` | One long context of `k` items (key–value lines with filler), exactly one of which (the gold item) answers the question at the end. |
| **Object** | The position curve `h_q : [k] → [0,1]`: the model's probability of answering with the gold value when the gold item is moved to slot `i` (other items keep their relative order). Summed over answer formats (plain, bold, colon, quotes; see Setup). |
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
- **Models (Part 1 runs both):**
  - **Qwen3-1.7B** via `mlx-lm` (32,768-token window, exact full-vocabulary logits), `enable_thinking=False`. The prompt is fed in 2,048-token chunks through `model.model` (no vocabulary projection) into a prompt cache; no chunk builds a tokens × vocabulary logits matrix. The last hidden state is projected onto the vocabulary in **float32**: the bf16 head quantizes logits to steps of 0.25 at their typical magnitude, so `h` moved in visible steps (0.731, 0.777, 0.817 = sigmoid of multiples of 0.25 in the first quick run), which would masquerade as jitter.
  - **gemma3:4b** via Ollama (128k window, **top-20 log-probabilities only**), `raw` prompt in Gemma's chat format, `num_ctx` set explicitly. If the gold token is not in the top 20, `h` is recorded as 0 and the true value is at most the smallest returned probability (≤ 1/20 = 0.05); the fraction of such queries is reported.
- **Slots vs. length:** `k = 100` is fixed; context length is controlled only by the average number of filler sentences per slot (fractional: each slot gets ⌊n⌋ or ⌈n⌉), calibrated per model to hit each target length.
- **Answer formats:** after `The value is`, Qwen3 writes the value in markdown bold (`The value is **lantern**`): its first token is ` **`, so `P(" lantern")` alone is ≈ 0 at every slot (first quick run). gemma3:4b usually answers plainly but sometimes opens with a colon (`The value is: window`); counting only the plain token gave `h = 0.09` at one slot where the answer was right, which is a fake dip. So `h` sums the exact probability of the value over answer paths: `h(state) = P(value | state) + Σ_w P(w | state) · h(state + w)` for wrappers `w ∈ {" **", ' "', " `", " *", ":"}`, up to two wrappers deep (e.g. `: **lantern**`). After the prompt or a colon the value has a leading space; after an opening mark it does not. Qwen: each path is a few one-token steps on the same KV cache, trimmed back afterwards (paths with probability < 1e-4 are skipped). gemma: one extra Ollama call per wrapper with probability ≥ 0.01. The per-path terms are stored per query (`h_parts`).
- **Single-token values:** Qwen filters nouns with its tokenizer; for gemma (no tokenizer through Ollama) each noun is probed once ("Repeat this word") and kept only if the model's top next token is exactly `' <noun>'`.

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
| **1** | Can we trust a single query? | Four gates (below), for Qwen and gemma. | Time/query per length, mean `h` per length, jitter, chosen `τ` | Core | 🟡 code ready, to run |
| **2** | How often does a single input have a dip? | Tester on `N = 40` fresh instances at one length (8k), run together with Part 3 (`part2` command). | Rejection rate + 95% Wilson interval; three witness triples; permutation baseline; per-instance binned-dip test | Core | 🟡 code ready, to run |
| **3** | Individual inputs or only the average? | Same `N` instances, fixed grid `{1, 10, …, 100}`; average with error bars. | Cell of the 2×2 table below | Core | 🟡 same run as Part 2 |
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

Jagged flat has range 0.199 but median neighbour difference only 0.060, so `τ = 3 × median = 0.18` would still leave V-triples. Part 1 therefore adds a direct jitter check (below).

### Part 1 — gates (must pass before any rejection counts)

1. **Truncation** — Qwen: assert on every query that the number of tokens fed equals the tokenized prompt length and is below the window. gemma: a cold call (unique first line, so nothing comes from Ollama's cache) at each length; `prompt_eval_count` must be < 95% of `num_ctx`, and tokens per character must stay constant across lengths (truncation caps the count).
2. **Floor / ceiling** — 3 instances × 11 grid slots per length; the mean of `h` must be in [0.2, 0.8]. Adjust filler or key similarity (`key_shared_digits`) otherwise. Also records seconds per query.
3. **Jitter** — 3 instances × all 100 slots at one length (8k if it passes gate 2). `τ = max(0.1, 3 × median |h(i+1) − h(i)|)`. Check: smooth each curve with a 9-slot rolling median, put the residual on a flat line, and run the tester 1,000 times on that flat-but-jagged curve; it must reject ≤ 5% of the time. This isolates jaggedness from a real dip, which the smoothing removes. If it fails, the smallest safe `τ` is reported (rerun with `--tau`).
4. **Determinism** — 6 queries run twice without the cache; max difference must be ≤ `τ/100`. Qwen is bitwise identical. gemma through Ollama was not: a query repeated with Ollama's prompt cache warm differed from the cold one by 0.024 in `h`, because reusing a cached prefix changes how the prompt is split into batches. The gemma oracle therefore sends a tiny unrelated request before every query (`cold=True`), so nothing is reused and every query is computed the same way.

Every query also records the model's greedy answer text (`answer`), and gate 2 reports the fraction of wrong answers, so a low `h` can be told apart from a scoring problem.

The 300 full curves from gate 3 are saved in `results.json` and can be reused in Part 6.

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
tester.py        tester, exact checks (has_broad_v, is_quasi_concave)   [done]
curves.py        planted curves for Part 0                               [done]
walkthrough.py   one function per part: part0() ... part6()             [part0, part1 done]
results.json     every number in the report
part0_output.txt printed output of Part 0
task.py          instance generator, move-gold, user prompt, noun list  [done]
oracle.py        Qwen (mlx-lm) and gemma (Ollama) oracles, disk cache   [done]
cache/           every model query, so nothing is computed twice        [git-ignored]
```

The tester only calls `h_fn(i)`. Part 0 passes a planted array; from Part 2 on, `h_fn` runs the model. The tester code is identical in both, so Part 0 validates exactly the code used in the experiments.

## Running

```bash
python3 walkthrough.py part0                          # planted curves, < 1 s

# Part 1, Qwen3-1.7B (Apple Silicon)
pip install -r requirements.txt                       # numpy, requests, mlx-lm
python3 walkthrough.py part1 --backend qwen --quick   # smoke test first
python3 walkthrough.py part1 --backend qwen

# Part 1, gemma3:4b (Ollama >= 0.12.11 running, `ollama pull gemma3:4b`)
python3 walkthrough.py part1 --backend gemma --quick
python3 walkthrough.py part1 --backend gemma
```

Parts 2 and 3 run together, one model at a time (results are saved after every instance; rerunning resumes from the cache):

```bash
python3 walkthrough.py timing --backend qwen --lengths 4000 8000        # seconds per query
caffeinate -i python3 walkthrough.py part2 --backend qwen  --length 8000 --n 40 | tee logs/part2_qwen.log
caffeinate -i python3 walkthrough.py part2 --backend gemma --length 8000 --n 30 | tee logs/part2_gemma.log
```

Part 2 reports, besides the tester's rejection rate: (a) a **permutation baseline**, the rejection rate the same sampled values would get at random positions (no extra queries); because per-slot `h` is 0/1, the tester rejects most curves even with no position effect, so only rejections beyond this baseline say anything about position; and (b) a **per-instance positional-dip test**: the ~32 queried points (tester + grid) are averaged in 5 bins of 20 slots and the deepest one-bin dip is compared with 1,000 random re-orderings (p < 0.05 counts). Under a simulated no-position null it flags 2/40 (≈ 5%); on planted U curves 12/12. Part 3's 2×2 reading uses (b) for the individual axis and, for the averaged axis, a dip ≥ τ in the grid means with non-overlapping 95% intervals (groups of 2 grid points ≈ 20 slots). Qwen reuses the KV cache between queries of one instance (slots in descending order: only the part from the gold item on is recomputed); `--no-reuse` turns this off. gemma clears Ollama's cache before each query unless `--warm`.

Options: `--lengths 2000 4000 8000 16000`, `--jitter-length 8000`, `--tau 0.15`, `--key-shared-digits 3` (all keys share their first 3 digits: harder, for when `h` is near 1; results go under `part1_ksd3`), `--model <repo or Ollama tag>`, `--num-ctx <n>` (gemma). `--backend fake` runs the whole pipeline on a synthetic curve with no model. Results go to `results.json` under `part1` (or `part1_quick`), keyed by backend.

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
