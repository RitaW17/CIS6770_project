"""
probe_litellm.py -- can Penn PARCC's LiteLLM serve the lost-in-the-middle oracle?

Part 1 reads h_q(i) = Pr[next token is the gold value] straight from the model's
next-token distribution. Before writing Part 1 against PARCC we need to know, per model:

  1. logprobs    does the API return top_logprobs for the first generated token?
  2. thinking    is the first token the answer, or does the model start "thinking"?
  3. prefill     can we start the assistant turn with "The value is:"?
                 (tries chat + continue_final_message, then raw /v1/completions)
  4. truncation  for a long prompt, does usage.prompt_tokens grow as expected?
  5. determinism same request twice -> same probabilities?
  6. speed       seconds per query at ~2k and ~8k tokens

Usage (with LITELLM_API_KEY filled in .env):
    python3 scripts/part1/probe_litellm.py                      # all models
    python3 scripts/part1/probe_litellm.py --models parcc/Qwen  # just one

Prints a summary table and writes results/part1/probe_results.json (no key is written anywhere).
Standard library only.
"""

import argparse
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODELS = ["parcc/Qwen", "parcc/GLM", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
PREFILL = "The value is:"
FILLER = [
    "The weather report for the region mentioned mild temperatures and light wind.",
    "A committee met on Tuesday to review the schedule for the coming quarter.",
    "Several volunteers arrived early to help arrange the chairs in the hall.",
    "The train left the station a few minutes after the announcement.",
    "Most of the shops on the main street close shortly after sunset.",
    "The museum added a small exhibit about the history of local trade.",
    "A new bus route now connects the northern suburbs to the city center.",
    "The library extended its opening hours during the examination period.",
]
NOUNS = ("lantern river window garden pencil bottle castle forest blanket ladder engine "
         "mirror basket candle carpet button pocket rabbit tiger dragon pirate wizard violin "
         "trumpet guitar piano rocket planet comet island desert valley canyon meadow harbor "
         "bridge tunnel tower palace temple museum library kitchen cellar attic chimney fence "
         "gate hammer shovel bucket barrel saddle anchor compass helmet shield sword arrow "
         "cannon wagon carriage sleigh kettle teapot spoon ladle napkin pillow mattress curtain "
         "ribbon thread needle zipper wallet ticket stamp envelope parcel magnet battery cable "
         "socket printer camera puzzle marble pebble crystal diamond pearl silver copper bronze "
         "velvet cotton leather cactus tulip daisy maple cedar willow acorn walnut").split()


# --------------------------------------------------------------------------- #

def load_env(path=ROOT / ".env"):
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def call(path, body=None, timeout=300):
    base = os.environ["LITELLM_BASE_URL"].rstrip("/")
    req = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + os.environ["LITELLM_API_KEY"],
                 "Content-Type": "application/json"},
        method="GET" if body is None else "POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read()), time.time() - t0, None
    except urllib.error.HTTPError as e:
        return None, time.time() - t0, f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
    except Exception as e:  # network, timeout
        return None, time.time() - t0, f"{type(e).__name__}: {e}"


def make_prompt(n_records, filler_per, seed=0, gold_slot=None):
    rng = random.Random(seed)
    keys = rng.sample(range(100000, 1000000), n_records)
    vals = rng.sample(NOUNS, n_records)
    gold = gold_slot - 1 if gold_slot else n_records // 2
    lines = [f"Key {k}: {v}. " + " ".join(rng.sample(FILLER, filler_per))
             for k, v in zip(keys, vals)]
    user = ("Below is a list of records. Each record starts with a key and its value, "
            "followed by unrelated notes.\n\n" + "\n".join(lines) +
            f"\n\nQuestion: what is the value of Key {keys[gold]}? "
            "Reply with only that one word, in plain text with no quotes or formatting.")
    return user, vals[gold]


def norm(tok):
    return tok.replace("▁", " ").replace("Ġ", " ").strip().strip(".,:;\"'*`").lower()


def first_token_dist(resp):
    """[(token, prob)] of the first generated token, from a chat or completions response."""
    try:
        ch = resp["choices"][0]
    except (KeyError, IndexError, TypeError):
        return None
    lp = ch.get("logprobs")
    if not lp:
        return None
    if isinstance(lp, dict) and lp.get("content"):            # chat format
        first = lp["content"][0]
        tops = first.get("top_logprobs") or [first]
        return [(t["token"], math.exp(t["logprob"])) for t in tops]
    if isinstance(lp, dict) and lp.get("top_logprobs"):       # completions format
        first = lp["top_logprobs"][0] or {}
        return sorted(((t, math.exp(v)) for t, v in first.items()), key=lambda x: -x[1])
    return None


def text_of(resp):
    try:
        ch = resp["choices"][0]
        return (ch.get("message", {}) or {}).get("content") or ch.get("text") or ""
    except Exception:
        return ""


def gold_p(dist, gold):
    return sum(p for t, p in dist if norm(t) == gold) if dist else None


NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def attempts(model, user):
    """Ways to ask for the answer token, most preferred first."""
    yield "chat+prefill", "/v1/chat/completions", {
        "model": model, "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20,
        "messages": [{"role": "user", "content": user},
                     {"role": "assistant", "content": PREFILL}],
        "continue_final_message": True, "add_generation_prompt": False, **NO_THINK}
    yield "chat", "/v1/chat/completions", {
        "model": model, "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20,
        "messages": [{"role": "user", "content": user}], **NO_THINK}
    yield "completions", "/v1/completions", {
        "model": model, "max_tokens": 1, "temperature": 0, "logprobs": 20,
        "prompt": f"User: {user}\nAssistant: {PREFILL}"}


def probe_model(model):
    out = {"model": model}
    user, gold = make_prompt(8, 1)
    out["gold"] = gold

    # 1-3: logprobs, thinking, prefill
    for name, path, body in attempts(model, user):
        resp, dt, err = call(path, body)
        dist = first_token_dist(resp) if resp else None
        out[name] = {
            "error": err,
            "seconds": round(dt, 2),
            "text": text_of(resp)[:60] if resp else None,
            "has_logprobs": dist is not None,
            "n_top": len(dist) if dist else 0,
            "top5": [(t, round(p, 4)) for t, p in dist[:5]] if dist else None,
            "gold_p": None if dist is None else round(gold_p(dist, gold), 4),
            "prompt_tokens": (resp or {}).get("usage", {}).get("prompt_tokens"),
        }
    usable = [n for n in ("chat+prefill", "chat", "completions")
              if out[n]["has_logprobs"] and (out[n]["gold_p"] or 0) > 0.5]
    out["best_route"] = usable[0] if usable else None
    if not usable:
        return out

    route = out["best_route"]
    _, path, _ = next(a for a in attempts(model, user) if a[0] == route)

    def body_for(u):
        return next(a for a in attempts(model, u) if a[0] == route)[2]

    # 5: determinism
    r1, _, _ = call(path, body_for(user))
    r2, _, _ = call(path, body_for(user))
    p1, p2 = gold_p(first_token_dist(r1), gold), gold_p(first_token_dist(r2), gold)
    out["determinism_abs_diff"] = None if None in (p1, p2) else abs(p1 - p2)

    # 4 + 6: truncation and speed at ~2k and ~8k tokens (k = 100 records, filler varies)
    out["lengths"] = {}
    for label, filler in (("~2k", 1), ("~8k", 4)):
        u, g = make_prompt(100, filler, seed=1)
        resp, dt, err = call(path, body_for(u), timeout=600)
        dist = first_token_dist(resp) if resp else None
        out["lengths"][label] = {
            "error": err, "seconds": round(dt, 2),
            "prompt_tokens": (resp or {}).get("usage", {}).get("prompt_tokens"),
            "chars": len(u), "gold_p": None if dist is None else round(gold_p(dist, g), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "part1" / "probe_results.json"))
    args = ap.parse_args()

    load_env()
    key = os.environ.get("LITELLM_API_KEY", "")
    if not key or "your-generated-key" in key:
        raise SystemExit("Put your PARCC key in .env (LITELLM_API_KEY=sk-...) first.")
    os.environ.setdefault("LITELLM_BASE_URL", "https://litellm.parcc.upenn.edu")

    listed, _, err = call("/v1/models")
    available = [m["id"] for m in (listed or {}).get("data", [])]
    print("models visible to this key:", available or err)
    models = args.models or [m for m in DEFAULT_MODELS if not available or m in available]

    results = {"available_models": available, "probes": []}
    for model in models:
        print(f"\n=== {model} ===", flush=True)
        r = probe_model(model)
        results["probes"].append(r)
        for name in ("chat+prefill", "chat", "completions"):
            a = r.get(name, {})
            status = a.get("error") or (
                f"logprobs={a['has_logprobs']} (top {a['n_top']})  text={a['text']!r}  "
                f"P(gold='{r['gold']}')={a['gold_p']}")
            print(f"  {name:13s} {status}")
            if a.get("top5"):
                print(f"  {'':13s} top5 = {a['top5']}")
        print(f"  best route: {r['best_route']}")
        if r.get("best_route"):
            print(f"  determinism |diff| = {r['determinism_abs_diff']}")
            for lab, v in r["lengths"].items():
                print(f"  {lab}: {v['prompt_tokens']} prompt tokens, {v['seconds']} s, "
                      f"P(gold)={v['gold_p']}" + (f"  ERROR {v['error']}" if v["error"] else ""))

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}")
    print("\nSUMMARY  (usable for Part 1 = logprobs + answer as first token)")
    for r in results["probes"]:
        print(f"  {r['model']:22s} route={r['best_route']}")


if __name__ == "__main__":
    main()
