"""Local oracle with Hugging Face transformers on a GPU (Colab), same interface as
LiteLLMOracle: next_token(user, gold) and query(...) with the same on-disk cache format.

The prompt is built exactly as vLLM builds it behind PARCC: the model's chat template
with the user turn, then the assistant turn "The value is:" continued
(continue_final_message=True, add_generation_prompt=False, enable_thinking=False).
Only the last position goes through the LM head (32k x 152k logits would not fit).

Two corrections for small models, which do not always answer with the gold value's
single token " word":
  1. Format tokens are followed one step. If the answer opens with a quote, a space,
     a newline or similar (norm(token) == ""), that token is appended and the next
     distribution is read from the KV cache: p(format) is replaced by p(format) * p(next).
  2. Split words are completed. If a candidate token is a proper prefix of the gold word
     (" leg" or, after a quote, "leg" for "legislature"), the rest of the word is
     teacher-forced and the candidate's probability is split into p * P(rest) for the
     gold word and p * (1 - P(rest)) for the prefix itself.
So h = P(the answer, ignoring one leading format token, spells the gold word).
Version 3 answers are cached in cache/<model>_v3.jsonl, apart from earlier versions.
"""

import json
import math
import os
import threading
import time

from oracle import LiteLLMOracle, PREFILL, norm
from paths import CACHE

HF_REPOS = {"local/qwen3-1.7b": "Qwen/Qwen3-1.7B", "local/qwen3-4b": "Qwen/Qwen3-4B",
            "local/qwen3-8b": "Qwen/Qwen3-8B", "local/qwen3-0.6b": "Qwen/Qwen3-0.6B"}
FOLLOW, MIN_FOLLOW_P = 3, 0.01        # format tokens followed per prompt, and their minimum p
COMPLETE, MIN_COMPLETE_P = 5, 0.005   # gold-prefix candidates completed per prompt
CACHE_TAG = "_v3"


def merge_follow(dist, conts, k=20):
    """dist: [(token, p)]. conts: {format token: [(token, q)] after it}. Each followed
    format token is replaced by its continuations with probability p * q; equal token
    strings are summed; the k most likely are returned."""
    out = {}
    for t, p in dist:
        if t in conts:
            for u, q in conts[t]:
                out[u] = out.get(u, 0.0) + p * q
        else:
            out[t] = out.get(t, 0.0) + p
    return sorted(out.items(), key=lambda x: -x[1])[:k]


def assemble(entries, gold, completion, k=20):
    """entries: [(path, token, p)], a path being the token ids after the prompt.
    completion: {path: P(rest of the gold word | path)} for paths whose token is a proper
    prefix of `gold`. Returns the k most likely [(token, p)], with each completed path
    split into the gold word (p * c) and its own token (p * (1 - c))."""
    out = {}
    for path, t, p in entries:
        c = completion.get(path, 0.0)
        if c > 0:
            out[gold] = out.get(gold, 0.0) + p * c
        out[t] = out.get(t, 0.0) + p * (1 - c)
    return sorted(out.items(), key=lambda x: -x[1])[:k]


def is_gold_prefix(tok, gold):
    w = norm(tok)
    return bool(gold) and bool(w) and w != gold and gold.startswith(w)


class HFOracle(LiteLLMOracle):
    def __init__(self, model, cache_dir=CACHE, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model not in HF_REPOS:
            raise SystemExit(f"no Hugging Face repo configured for {model}; add it to HF_REPOS in hf_oracle.py")
        self.model, self.repo = model, HF_REPOS[model]
        os.makedirs(cache_dir, exist_ok=True)
        self.cache_path = os.path.join(cache_dir, model.replace("/", "_") + CACHE_TAG + ".jsonl")
        self.cache, self.lock, self.gpu = {}, threading.Lock(), threading.Lock()
        if os.path.exists(self.cache_path):
            for line in open(self.cache_path):
                try:
                    r = json.loads(line)
                    self.cache[r["id"]] = r
                except (json.JSONDecodeError, KeyError):
                    pass
        if not torch.cuda.is_available():
            raise SystemExit("no GPU: Runtime > Change runtime type > GPU")
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        print(f"loading {self.repo} on {torch.cuda.get_device_name(0)} in {self.dtype}", flush=True)
        self.tok = AutoTokenizer.from_pretrained(self.repo)
        self.lm = AutoModelForCausalLM.from_pretrained(
            self.repo, dtype=self.dtype, attn_implementation="sdpa").to("cuda").eval()

    # ------------------------------------------------------------------ #
    def next_token(self, user, gold=None):
        import torch

        text = self.tok.apply_chat_template(
            [{"role": "user", "content": user}, {"role": "assistant", "content": PREFILL}],
            tokenize=False, continue_final_message=True, add_generation_prompt=False,
            enable_thinking=False)
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        gold = gold.lower() if gold else None
        with self.gpu, torch.inference_mode():
            t0 = time.time()
            out = self.lm.model(input_ids=ids, use_cache=True)
            cache, L = out.past_key_values, ids.shape[1]
            first = self._top(out.last_hidden_state[:, -1])

            # 1. follow format tokens
            entries, followed = [], 0
            for tid, tok, p in first:
                if followed < FOLLOW and p >= MIN_FOLLOW_P and norm(tok) == "":
                    followed += 1
                    for t2id, t2, q in self._top(self._extend(cache, L, [tid])):
                        entries.append(((tid, t2id), t2, p * q))
                else:
                    entries.append(((tid,), tok, p))

            # 2. complete split gold words
            completion = {}
            if gold:
                cands = sorted((e for e in entries if e[2] >= MIN_COMPLETE_P and is_gold_prefix(e[1], gold)),
                               key=lambda e: -e[2])[:COMPLETE]
                for path, tok, p in cands:
                    rest = self.tok.encode(gold[len(norm(tok)):], add_special_tokens=False)
                    if rest:
                        completion[path] = self._teacher_forced(cache, L, list(path), rest)
            torch.cuda.synchronize()
            dt = time.time() - t0
        return assemble(entries, gold, completion), int(L), self.repo, dt

    # ------------------------------------------------------------------ #
    def _reset(self, cache, L):
        extra = cache.get_seq_length() - L
        if extra > 0:
            cache.crop(-extra)          # negative = remove; works in old and new transformers

    def _extend(self, cache, L, path):
        """Hidden states of `path` appended after the prompt (cache reset to the prompt)."""
        import torch

        self._reset(cache, L)
        o = self.lm.model(input_ids=torch.tensor([path], device="cuda"), past_key_values=cache, use_cache=True)
        return o.last_hidden_state[0]

    def _teacher_forced(self, cache, L, path, rest):
        """P(rest tokens | prompt + path)."""
        import torch

        hs = self._extend(cache, L, path + rest[:-1])          # positions predicting rest[0..]
        lp = torch.log_softmax(self.lm.lm_head(hs[len(path) - 1:]).float(), dim=-1)
        return math.exp(float(sum(lp[i, t] for i, t in enumerate(rest))))

    def _top(self, hidden, k=20):
        import torch

        if hidden.dim() == 2:
            hidden = hidden[-1]
        lp = torch.log_softmax(self.lm.lm_head(hidden).float(), dim=-1)
        if not torch.isfinite(lp).all():
            raise RuntimeError(f"non-finite logits in {self.dtype}; use a GPU with bfloat16 (L4/A100)")
        top = torch.topk(lp, k)
        return [(int(i), self.tok.decode([int(i)]), math.exp(v))
                for v, i in zip(top.values.tolist(), top.indices.tolist())]
