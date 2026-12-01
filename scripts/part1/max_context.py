"""Find the largest prompt the PARCC server really accepts for a model.

Run from the repository root:
    python3 scripts/part1/max_context.py --model parcc/Qwen

1. Sends one prompt a little over the advertised window. vLLM rejects an over-long
   prompt before computing anything, and its error message usually states the real
   limit ("maximum context length is N tokens").
2. If the message has no number (or with --search), binary-searches the length with real requests
   (each accepted request costs one forward pass over the prompt).
Prompts are dense key-value lists (12 tokens per record on Qwen3); every accepted
request prints usage.prompt_tokens, so nothing is estimated silently.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import argparse
import re

from oracle import LiteLLMOracle
from task import make_dense_instance, build_dense_prompt
from value_tokens import value_tokens

TOK_PER_REC, OVERHEAD = 12.0, 64      # measured on parcc/Qwen (dense_instance.py calibration)


def attempt(oracle, values, tokens, seed):
    n = max(2, int((tokens - OVERHEAD) / TOK_PER_REC))
    inst = make_dense_instance(n, values, seed)
    try:
        _, pt, _, dt = oracle.next_token(build_dense_prompt(inst, n // 2))
        print(f"  {n:6d} records (~{tokens} tokens): ACCEPTED, prompt_tokens = {pt}, {dt:.1f}s", flush=True)
        return True, pt, None
    except RuntimeError as e:
        msg = str(e)
        print(f"  {n:6d} records (~{tokens} tokens): REJECTED: {msg[:300]}", flush=True)
        return False, None, msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="parcc/Qwen")
    ap.add_argument("--advertised", type=int, default=262144)
    ap.add_argument("--seed", type=int, default=3000)
    ap.add_argument("--search", action="store_true",
                    help="binary-search the limit even if the error message states it "
                         "(each accepted step is one ~260k-token request)")
    args = ap.parse_args()

    oracle = LiteLLMOracle(args.model)
    oracle.max_retries = 1                      # a rejection should not be retried
    values = value_tokens(args.model, oracle)

    print(f"{args.model}: advertised window {args.advertised} tokens")
    ok, pt, msg = attempt(oracle, values, args.advertised + 8000, args.seed)
    if ok:
        print(f"\nA prompt of {pt} tokens was accepted: the server allows MORE than advertised.")
        return
    nums = [int(x) for x in re.findall(r"\b(\d{5,7})\b", msg or "")]
    if nums:
        print(f"\nnumbers in the server's error message: {nums}")
        print(f"-> the server's limit is most likely {min(nums)} tokens (prompt + output).")
        if not args.search:
            print("(run with --search to confirm it with real requests)")
            return

    lo, hi = 250000, args.advertised + 8000      # lo: 259,511 tokens were accepted earlier
    print(f"\nbinary search between {lo} and {hi} tokens (each accepted step = one long request):")
    while hi - lo > 1000:
        mid = (lo + hi) // 2
        ok, pt, _ = attempt(oracle, values, mid, args.seed)
        lo, hi = (mid, hi) if ok else (lo, mid)
    print(f"\nlargest accepted: about {lo} tokens; rejected at about {hi} tokens.")


if __name__ == "__main__":
    main()
