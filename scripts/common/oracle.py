"""Query oracle for h_q(i) through Penn PARCC's LiteLLM (OpenAI-compatible, vLLM behind it).

One query = one request whose assistant turn is prefilled with "The value is:", with
max_tokens = 1 and top_logprobs = 20. h_q(i) is the probability of the gold value's
token in that next-token distribution (exact, deterministic; probe_litellm.py checked
both). If the gold value is not in the top 20, h is recorded as 0 (true value < the
20th probability), and `in_top20` is False.

Route chosen by probe_litellm.py: chat + continue_final_message (prefill) with
enable_thinking=False. gpt-oss models do not work this way (first token <|channel|>).

Every answer is cached on disk (<repo>/cache/<model>.jsonl), so runs are resumable and a
repeated query costs nothing. `fresh=True` bypasses the cache (determinism gate).
"""

import hashlib
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request

from paths import CACHE, ENV

PREFILL = "The value is:"


def load_env(path=ENV):
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def norm(tok):
    return tok.replace("▁", " ").replace("Ġ", " ").strip().strip(".,:;\"'*`").lower()


class LiteLLMOracle:
    def __init__(self, model, cache_dir=CACHE, timeout=900, max_retries=8):
        load_env()
        self.key = os.environ.get("LITELLM_API_KEY", "")
        if not self.key or "your-generated-key" in self.key:
            raise SystemExit("Put your PARCC key in .env (LITELLM_API_KEY=sk-...) first.")
        self.base = os.environ.get("LITELLM_BASE_URL", "https://litellm.parcc.upenn.edu").rstrip("/")
        self.model, self.timeout, self.max_retries = model, timeout, max_retries
        os.makedirs(cache_dir, exist_ok=True)
        self.cache_path = os.path.join(cache_dir, model.replace("/", "_") + ".jsonl")
        self.cache, self.lock = {}, threading.Lock()
        if os.path.exists(self.cache_path):
            for line in open(self.cache_path):
                try:
                    r = json.loads(line)
                    self.cache[r["id"]] = r
                except (json.JSONDecodeError, KeyError):
                    pass

    # ------------------------------------------------------------------ #
    def _post(self, body):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        delay = 5
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read()), time.time() - t0
            except urllib.error.HTTPError as e:
                msg = e.read()[:400].decode(errors="replace")
                if e.code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                raise RuntimeError(f"HTTP {e.code} from PARCC: {msg}")
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < self.max_retries - 1:
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                raise RuntimeError(f"network error: {e}")

    def next_token(self, user, gold=None):
        """`gold` is unused here (HFOracle uses it to complete split words).
        Top-20 next tokens after the prefill: (dist [(tok, p)], prompt_tokens, served model, seconds)."""
        body = {
            "model": self.model, "max_tokens": 1, "temperature": 0,
            "logprobs": True, "top_logprobs": 20,
            "messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": PREFILL}],
            "continue_final_message": True, "add_generation_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp, dt = self._post(body)
        lp = resp["choices"][0].get("logprobs") or {}
        content = lp.get("content") or []
        if not content:
            raise RuntimeError("PARCC returned no logprobs; rerun probe_litellm.py for this model")
        first = content[0]
        tops = first.get("top_logprobs") or [first]
        dist = [(t["token"], math.exp(t["logprob"])) for t in tops]
        return dist, resp.get("usage", {}).get("prompt_tokens"), resp.get("model"), dt

    def query(self, user, gold, order=None, gold_slot=None, fresh=False):
        """h for one prompt. `order` (records in prompt order) lets us say whose value
        the top token is when the model is wrong."""
        qid = hashlib.sha256(f"{self.model}\n{PREFILL}\n{user}".encode()).hexdigest()[:24]
        if not fresh and qid in self.cache:
            return self.cache[qid]
        dist, n_tok, served, dt = self.next_token(user, gold)
        g = gold.lower()
        h = sum(p for t, p in dist if norm(t) == g)
        rank = next((r for r, (t, _) in enumerate(dist, 1) if norm(t) == g), None)
        top_tok, top_p = dist[0]
        src = None
        if order is not None:
            src = next((s for s, (_, v) in enumerate(order, 1) if v.lower() == norm(top_tok)), None)
        rec = {"id": qid, "h": h, "in_top20": rank is not None, "rank": rank,
               "top1": top_tok, "top1_p": top_p,
               "top1_slot": src, "top1_offset": None if src is None or gold_slot is None else src - gold_slot,
               "prompt_tokens": n_tok, "served_model": served, "seconds": round(dt, 3)}
        if not fresh:
            with self.lock:
                self.cache[qid] = rec
                with open(self.cache_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        return rec

    # ------------------------------------------------------------------ #
    def single_token_values(self, words, path):
        """Nouns the model answers as ONE whole token (with the prefill), from a
        one-record prompt. Cached in `path`."""
        if os.path.exists(path):
            saved = json.load(open(path))
            if saved.get("model") == self.model and saved.get("prefill") == PREFILL:
                return saved["values"]
        keep, dropped = [], {}
        for w in words:
            user = ("Below is a list of records.\n\nKey 123456: " + w + ".\n\n"
                    "Question: what is the value of Key 123456? "
                    "Reply with only that one word, in plain text with no quotes or formatting.")
            dist, *_ = self.next_token(user)
            if norm(dist[0][0]) == w and dist[0][1] > 0.5:
                keep.append(w)
            else:
                dropped[w] = [t for t, _ in dist[:3]]
        json.dump({"model": self.model, "prefill": PREFILL, "values": keep, "dropped": dropped},
                  open(path, "w"), indent=1)
        return keep
