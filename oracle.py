"""Query oracles: h_q(i) = probability that the model answers with the gold value, with the
gold item at slot i.

After "The value is" the model may write the value plainly (" lantern"), or open with a
wrapper first: markdown bold (" **lantern**", Qwen3's habit), a colon (": lantern",
gemma's occasional habit), quotes or backticks, or two of these (": **lantern**").
h sums the exact probability of the value over these answer paths:

    h(state) = P(value | state) + sum over wrappers w of P(w | state) * h(state + w)

with w in WRAPPERS, up to MAX_WRAP_DEPTH wrappers deep. After the prompt or a colon the
value comes with a leading space (" lantern"); after an opening mark it does not
("lantern"). Each term is computed exactly by feeding the wrapper and the value's tokens
and multiplying next-token probabilities. Without this, a model that bolds its answer has
h = 0 everywhere, and a model that sometimes writes a colon has fake dips.

Backends
  QwenMLXOracle     Qwen3-1.7B through mlx-lm. Exact, full vocabulary.
  GemmaOllamaOracle gemma3:4b through Ollama. Top-20 log-probabilities only.
  FakeOracle        Synthetic curves, no model. For testing the pipeline.

Every backend has the same interface:
  oracle.name                         string used in the cache and results
  oracle.allowed_nouns(nouns)         nouns that are a single token for this model
  oracle.count_tokens(inst, slot)     prompt length in tokens
  oracle.query(inst, slot)            dict with "h" plus diagnostics (see below)

CachedOracle wraps any backend and stores every query on disk, so a value is never
computed twice (queries are deterministic). Pass use_cache=False to force a fresh
forward pass (the determinism gate does this).
"""

import json
import math
import os
import time

import numpy as np

from task import ASSISTANT_PREFIX, user_content


def value_form(value, path):
    """How the value is written after the answer prefix and the wrappers in path."""
    return " " + value if (not path or path[-1] == ":") else value

WRAPPERS = [" **", ' "', " `", " *", ":"]
MAX_WRAP_DEPTH = 2
H_VERSION = "h5"            # bump when the definition of h changes, so old cache entries are not reused


# ---------------------------------------------------------------------------
# Qwen3-1.7B via mlx-lm (exact logits)
# ---------------------------------------------------------------------------

class QwenMLXOracle:
    """Week 4's next_token_probs, changed to prefill in chunks through a prompt cache.

    The prompt is fed in chunks of `chunk` tokens through model.model (the transformer
    without the vocabulary projection), so no chunk ever builds a (tokens x vocab) logits
    matrix. Only the last token's hidden state is projected onto the vocabulary, and that
    projection is done in float32. The model computes logits in bf16, whose resolution at
    logit magnitudes of 30-60 is 0.25: probabilities then move in visible steps
    (0.731, 0.777, 0.817, ... = sigmoid of multiples of 0.25), which looks like jitter.
    """

    WINDOW = 32768                      # Qwen3-1.7B context window (model card)

    def __init__(self, repo="Qwen/Qwen3-1.7B-MLX-bf16", chunk=2048):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import (can_trim_prompt_cache, make_prompt_cache,
                                         trim_prompt_cache)

        self.mx = mx
        self.make_prompt_cache = make_prompt_cache
        self.trim_prompt_cache = trim_prompt_cache
        self.can_trim_prompt_cache = can_trim_prompt_cache
        # reuse=True: keep the KV cache between queries and recompute only from the first
        # token where the new prompt differs from the last one (longest common prefix).
        # Queries of one instance in DESCENDING slot order then recompute only the part
        # from the gold item onwards. Off by default; part2 turns it on.
        self.reuse = False
        self._kept = None                                     # (cache, token ids in it)
        self.model, self.tok = load(repo)
        self.repo = repo
        self.chunk = chunk
        self.name = f"qwen3-1.7b-mlx:{repo.split('/')[-1]}:{H_VERSION}"
        self._token_cache = {}
        self._w32 = None

    def _head_weight32(self):
        """Output projection (vocab x hidden) in float32, built once."""
        if self._w32 is None:
            mx = self.mx
            head = getattr(self.model, "lm_head", None)
            layer = head if head is not None else self.model.model.embed_tokens
            if hasattr(layer, "scales"):                      # quantized checkpoint
                w = mx.dequantize(layer.weight, layer.scales, getattr(layer, "biases", None),
                                  layer.group_size, layer.bits)
            else:
                w = layer.weight
            self._w32 = w.astype(mx.float32)
            mx.eval(self._w32)
        return self._w32

    def _next_probs(self, token_ids, cache):
        """Feed token_ids through the transformer (updating cache) and return the
        next-token distribution after the last one, with the projection in float32."""
        mx = self.mx
        hidden = self.model.model(token_ids, cache=cache)[0, -1]
        logits = self._head_weight32() @ hidden.astype(mx.float32)
        return mx.softmax(logits, axis=-1)

    # prompt ------------------------------------------------------------
    def prompt_text(self, inst, slot):
        messages = [{"role": "user", "content": user_content(inst, slot)}]
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return text + ASSISTANT_PREFIX

    def prompt_ids(self, inst, slot):
        return self.tok.encode(self.prompt_text(inst, slot), add_special_tokens=False)

    def count_tokens(self, inst, slot):
        return len(self.prompt_ids(inst, slot))

    def value_token_id(self, value):
        if value not in self._token_cache:
            ids = self.tok.encode(" " + value, add_special_tokens=False)
            self._token_cache[value] = ids[0] if len(ids) == 1 else None
        return self._token_cache[value]

    def allowed_nouns(self, nouns):
        return [n for n in nouns if self.value_token_id(n) is not None]

    # query -------------------------------------------------------------
    def query(self, inst, slot):
        mx = self.mx
        ids = self.prompt_ids(inst, slot)
        n = len(ids)
        if n >= self.WINDOW:
            raise ValueError(f"prompt has {n} tokens, window is {self.WINDOW}")
        if self.value_token_id(inst.gold_value) is None:
            raise ValueError(f"value {inst.gold_value!r} is not a single token")

        t0 = time.perf_counter()
        start = 0
        if self.reuse and self._kept is not None:
            cache, kept_ids = self._kept
            lcp = 0
            for a, b in zip(kept_ids, ids):
                if a != b:
                    break
                lcp += 1
            start = min(lcp, n - 1)                          # always feed >= 1 token
            drop = len(kept_ids) - start
            if drop and self.trim_prompt_cache(cache, drop) != drop:
                cache, start = self.make_prompt_cache(self.model), 0
        else:
            cache = self.make_prompt_cache(self.model)
        arr = mx.array(ids)
        fed = 0
        for s in range(start, n - 1, self.chunk):
            e = min(s + self.chunk, n - 1)
            self.model.model(arr[None, s:e], cache=cache)      # hidden states only
            mx.eval([c.state for c in cache])
            fed += e - s
        base = self._next_probs(arr[None, n - 1:], cache)
        fed += 1
        top_id = int(mx.argmax(base).item())
        top_prob = self._pick(base, [top_id])[0]

        # h = sum over answer paths (plain, or after wrappers) of P(path) * P(value | path)
        parts = {}
        self._score(cache, base, inst.gold_value, [], 1.0, parts)
        h = float(sum(parts.values()))
        answer = self._greedy_answer(cache, base)
        seconds = time.perf_counter() - t0
        if self.reuse and self.can_trim_prompt_cache(cache):
            self._kept = (cache, ids)                        # cache now holds exactly ids
        else:
            self._kept = None
            del cache
        clear = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None),
                                                             "clear_cache", None)
        if clear:
            clear()

        # Gate 1 (truncation), checked on every query: every token is in the cache,
        # either reused from the previous query or fed now.
        if start + fed != n:
            raise RuntimeError(f"reused {start} + fed {fed} tokens but prompt has {n}")
        return {
            "h": h,
            "h_parts": parts,
            "answer": answer,
            "n_tokens": n,
            "tokens_reused": start,
            "tokens_fed": start + fed,
            "seconds": seconds,
            "top_token": self.tok.decode([top_id]),
            "top_prob": top_prob,
            "gold_in_topk": True,
        }

    def _pick(self, probs, ids):
        """probs[ids] as Python floats, without converting the whole vocabulary."""
        return [float(x) for x in self.mx.take(probs, self.mx.array(ids)).tolist()]

    def _step(self, tok_id, cache):
        return self._next_probs(self.mx.array([[tok_id]]), cache)

    def _score(self, cache, probs, value, path, p_path, parts, min_p=1e-4):
        """Add P(path) * P(value | path) to parts, then recurse into wrappers.
        probs is the next-token distribution after prompt + path. The cache is restored."""
        ids = self.tok.encode(value_form(value, path), add_special_tokens=False)
        parts["".join(path) or "plain"] = p_path * self._sequence_prob(cache, probs, ids)
        if len(path) >= MAX_WRAP_DEPTH:
            return
        w_ids_all = [self.tok.encode(w, add_special_tokens=False) for w in WRAPPERS]
        first = self._pick(probs, [w[0] for w in w_ids_all])
        for w, w_ids, p_w in zip(WRAPPERS, w_ids_all, first):
            if p_path * p_w < min_p:
                continue
            cur, fed = probs, 0
            for t, tok_id in enumerate(w_ids):
                if t > 0:
                    p_w *= self._pick(cur, [tok_id])[0]
                cur = self._step(tok_id, cache)
                fed += 1
            self._score(cache, cur, value, path + [w], p_path * p_w, parts, min_p)
            if self.trim_prompt_cache(cache, fed) != fed:
                raise RuntimeError("could not trim the prompt cache")

    def _sequence_prob(self, cache, base, ids):
        """P(ids) after the current state: base gives the first token's distribution;
        each later token is read after feeding the previous ones. Cache restored."""
        p = self._pick(base, [ids[0]])[0]
        fed = 0
        for prev, nxt in zip(ids[:-1], ids[1:]):
            if p < 1e-9:
                break
            probs = self._step(prev, cache)
            fed += 1
            p *= self._pick(probs, [nxt])[0]
        if fed and self.trim_prompt_cache(cache, fed) != fed:
            raise RuntimeError("could not trim the prompt cache")
        return p

    def _greedy_answer(self, cache, base, max_tokens=8):
        """What the model would actually write (greedy), for diagnostics. Cache restored."""
        mx = self.mx
        out, probs, fed = [], base, 0
        for _ in range(max_tokens):
            t = int(mx.argmax(probs).item())
            piece = self.tok.decode([t])
            if t in getattr(self.tok, "eos_token_ids", set()) or "\n" in piece or "<|" in piece:
                break
            out.append(t)
            probs = self._step(t, cache)
            fed += 1
        if fed and self.trim_prompt_cache(cache, fed) != fed:
            raise RuntimeError("could not trim the prompt cache")
        return self.tok.decode(out).strip()


# ---------------------------------------------------------------------------
# gemma3:4b via Ollama (top-20 log-probabilities)
# ---------------------------------------------------------------------------

class GemmaOllamaOracle:
    """Reads the next-token log-probabilities from Ollama's /api/generate.

    raw=True: we write Gemma's chat format ourselves, ending the model turn with
    "The value is", so the next token should be the answer.
    Only the top `top_logprobs` (max 20) tokens are returned. If the gold token is not
    among them, h is recorded as 0 and the true value is at most the smallest returned
    probability (<= 1/20), stored as "h_upper".
    num_ctx is set explicitly; silent truncation is checked by gate 1.
    """

    WINDOW = 131072                     # gemma3:4b context window

    def __init__(self, model="gemma3:4b", host="http://localhost:11434", num_ctx=20480,
                 top_logprobs=20, noun_cache="cache/gemma_single_token_nouns.json",
                 cold=True):
        import requests
        self.requests = requests
        self.model = model
        self.url = host.rstrip("/") + "/api/generate"
        self.num_ctx = num_ctx
        self.top_logprobs = top_logprobs
        self.noun_cache = noun_cache
        self.name = f"gemma-ollama:{model}:{H_VERSION}"
        self._nonce = 0
        # cold=True: before every query, send a tiny unrelated request so Ollama's prompt
        # cache holds nothing to reuse. Reusing a cached prefix changes how the prompt is
        # split into batches, which changes the result in the 2nd-3rd decimal (a query
        # repeated warm vs cold differed by 0.024 in h). Cold queries are reproducible.
        self.cold = cold

    def prompt_text(self, inst, slot, nonce=None):
        content = user_content(inst, slot)
        if nonce is not None:            # unique first line: forces a cold prefill
            content = f"[run {nonce}]\n" + content
        return (f"<start_of_turn>user\n{content}<end_of_turn>\n"
                f"<start_of_turn>model\n{ASSISTANT_PREFIX}")

    def _flush(self):
        self._generate("<start_of_turn>user\nok<end_of_turn>\n<start_of_turn>model\n")

    def _generate(self, prompt, num_ctx=None, num_predict=1):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "keep_alive": "30m",
            "options": {"num_ctx": num_ctx or self.num_ctx, "num_predict": num_predict,
                        "temperature": 0, "seed": 0},
        }
        r = self.requests.post(self.url, json=payload, timeout=1800)
        r.raise_for_status()
        return r.json()

    @staticmethod
    def _top(data):
        lp = data.get("logprobs") or []
        if not lp:
            raise RuntimeError("Ollama returned no logprobs: update Ollama (needs >= 0.12.11)")
        first = lp[0]
        return first.get("token", ""), first.get("top_logprobs") or []

    def count_tokens(self, inst, slot):
        """Prompt length as Ollama counts it, from a cold (uncached) call."""
        self._nonce += 1
        data = self._generate(self.prompt_text(inst, slot, nonce=f"count-{self._nonce}"))
        return int(data.get("prompt_eval_count", 0))

    def allowed_nouns(self, nouns):
        """Keep nouns that are a single token for gemma in the two answer formats h uses.

        Ollama has no tokenizer endpoint, so we probe: ask the model to repeat the word and
        look at the top-20 next tokens (not just the top one: the model may open with a
        wrapper such as ' **'). A single-token word appears whole; a split word shows only
        a fragment such as ' lan'.
          plain: prompt ends with "The word is"    -> ' <noun>' among the top 20
          bold:  prompt ends with "The word is **" -> '<noun>'  among the top 20
        Nouns that pass both are kept. Results are cached on disk.
        """
        probe_version = 2
        if self.noun_cache and os.path.exists(self.noun_cache):
            with open(self.noun_cache) as f:
                saved = json.load(f)
            if (saved.get("model") == self.model and saved.get("nouns_in") == list(nouns)
                    and saved.get("probe_version") == probe_version):
                self.noun_probe = saved.get("probe", {})
                return saved["allowed"]
        probe, first_tokens = {}, {}
        for n in nouns:
            base = ("<start_of_turn>user\nRepeat this word exactly: " + n +
                    "<end_of_turn>\n<start_of_turn>model\nThe word is")
            first, top1 = self._top(self._generate(base, num_ctx=2048))
            _, top2 = self._top(self._generate(base + " **", num_ctx=2048))
            plain_ok = any(t["token"] == " " + n for t in top1)
            bold_ok = any(t["token"] == n for t in top2)
            probe[n] = {"plain": plain_ok, "bold": bold_ok}
            first_tokens[first] = first_tokens.get(first, 0) + 1
        both = [n for n in nouns if probe[n]["plain"] and probe[n]["bold"]]
        allowed = both
        print(f"  noun probe: plain single-token {sum(p['plain'] for p in probe.values())}, "
              f"bold single-token {sum(p['bold'] for p in probe.values())}, both {len(both)}; "
              f"most common first token: "
              f"{sorted(first_tokens.items(), key=lambda x: -x[1])[:5]}", flush=True)
        self.noun_probe = probe
        if self.noun_cache:
            os.makedirs(os.path.dirname(self.noun_cache) or ".", exist_ok=True)
            with open(self.noun_cache, "w") as f:
                json.dump({"model": self.model, "nouns_in": list(nouns), "allowed": allowed,
                           "probe_version": probe_version, "probe": probe,
                           "first_tokens": first_tokens}, f, indent=1)
        return allowed

    def _score(self, prompt, probs, value, path, p_path, parts, acc, min_p=0.01):
        form = value_form(value, path)
        p_val = probs.get(form, 0.0)
        parts["".join(path) or "plain"] = p_path * p_val
        if p_val == 0.0:
            acc["bound"] += p_path * min(probs.values(), default=0.0)
            acc["split"] = acc["split"] or any(len(t.strip()) >= 2 and form.startswith(t)
                                               for t in probs)
        if len(path) >= MAX_WRAP_DEPTH:
            return
        for w in WRAPPERS:
            p_w = probs.get(w, 0.0)
            if p_path * p_w < min_p:
                continue
            _, top2 = self._top(self._generate(prompt + "".join(path) + w))
            acc["calls"] += 1
            probs2 = {t["token"]: math.exp(t["logprob"]) for t in top2}
            self._score(prompt, probs2, value, path + [w], p_path * p_w, parts, acc, min_p)

    def query(self, inst, slot, nonce=None):
        t0 = time.perf_counter()
        prompt = self.prompt_text(inst, slot, nonce=nonce)
        if self.cold:
            self._flush()
        data = self._generate(prompt, num_predict=8)       # 8 tokens: the greedy answer text
        token, top = self._top(data)
        probs = {t["token"]: math.exp(t["logprob"]) for t in top}

        # h = sum over answer paths of P(path) * P(value | path). Each wrapper with
        # P >= 0.01 costs one more call with the wrapper appended (Ollama reuses the
        # cached prompt, so it is cheap). Mass outside the top 20 is bounded in h_upper.
        parts, acc = {}, {"bound": 0.0, "split": False, "calls": 1}
        self._score(prompt, probs, inst.gold_value, [], 1.0, parts, acc)
        h = float(sum(parts.values()))
        bound, split = acc["bound"], acc["split"]
        seconds = time.perf_counter() - t0
        n_tokens = int(data.get("prompt_eval_count", 0))
        cached = data.get("prompt_eval_cached_count")
        return {
            "h": h,
            "h_parts": parts,
            "h_upper": h + bound,
            "answer": (data.get("response") or "").strip().split("\n")[0],
            "value_split_after_wrapper": split,
            "gold_in_topk": h > 0,
            "n_tokens": n_tokens,
            "cached_tokens": cached,
            "num_ctx": self.num_ctx,
            "seconds": seconds,
            "top_token": token,
            "top1_prob": float(max((math.exp(t["logprob"]) for t in top), default=0.0)),
            "topk_mass": float(sum(math.exp(t["logprob"]) for t in top)),
        }


# ---------------------------------------------------------------------------
# Fake backend for testing the pipeline without a model
# ---------------------------------------------------------------------------

class FakeOracle:
    """A U-shaped curve plus per-slot noise; deeper dip at longer contexts.
    Token count = words * 1.3, a rough stand-in for a tokenizer."""

    WINDOW = 32768

    def __init__(self, jitter=0.03, seconds_per_1k=0.0):
        self.name = "fake"
        self.jitter = jitter
        self.seconds_per_1k = seconds_per_1k

    def allowed_nouns(self, nouns):
        return list(nouns)

    def count_tokens(self, inst, slot):
        return int(1.3 * len(user_content(inst, slot).split())) + 20

    def query(self, inst, slot):
        n = self.count_tokens(inst, slot)
        x = (slot - 1) / (inst.k - 1)
        depth = min(0.5, n / 40000)
        base = 0.85 - depth * 4 * x * (1 - x)
        rng = np.random.default_rng(hash((inst.seed, inst.n_filler, slot)) % (2**32))
        h = float(np.clip(base + rng.uniform(-self.jitter, self.jitter), 0, 1))
        if self.seconds_per_1k:
            time.sleep(self.seconds_per_1k * n / 1000)
        return {"h": h, "n_tokens": n, "tokens_fed": n, "seconds": n / 1e6,
                "top_token": " " + inst.gold_value, "gold_in_topk": True}


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------

class CachedOracle:
    """Stores every query result in cache/<backend>.jsonl, keyed by instance and slot."""

    def __init__(self, oracle, cache_dir="cache"):
        self.oracle = oracle
        self.name = oracle.name
        os.makedirs(cache_dir, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in oracle.name)
        self.path = os.path.join(cache_dir, safe + ".jsonl")
        self.store = {}
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    rec = json.loads(line)
                    self.store[rec["key"]] = rec["result"]
        self.n_model_calls = 0

    def _key(self, inst, slot):
        return f"{inst.cache_key()}|{slot}"

    def count_tokens(self, inst, slot):
        """Prompt length in tokens, cached on disk (for gemma each count is a model call)."""
        if not hasattr(self, "_counts"):
            self._counts_path = self.path.replace(".jsonl", "_counts.json")
            try:
                with open(self._counts_path) as f:
                    self._counts = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                self._counts = {}
        key = self._key(inst, slot)
        if key not in self._counts:
            self._counts[key] = self.oracle.count_tokens(inst, slot)
            with open(self._counts_path, "w") as f:
                json.dump(self._counts, f)
        return self._counts[key]

    def query(self, inst, slot, use_cache=True):
        key = self._key(inst, slot)
        if use_cache and key in self.store:
            return {**self.store[key], "cached": True}
        result = self.oracle.query(inst, slot)
        self.n_model_calls += 1
        if use_cache:
            self.store[key] = result
            with open(self.path, "a") as f:
                f.write(json.dumps({"key": key, "result": result}) + "\n")
        return {**result, "cached": False}

    def h(self, inst, slot):
        return self.query(inst, slot)["h"]

    def h_fn(self, inst):
        """The interface the tester uses: slot -> h(slot)."""
        return lambda i: self.h(inst, i)

    def __getattr__(self, attr):
        return getattr(self.oracle, attr)


def make_oracle(backend, **kw):
    if backend == "qwen":
        return QwenMLXOracle(**kw)
    if backend == "gemma":
        return GemmaOllamaOracle(**kw)
    if backend == "fake":
        return FakeOracle(**kw)
    raise ValueError(f"unknown backend {backend!r}: use qwen, gemma or fake")
