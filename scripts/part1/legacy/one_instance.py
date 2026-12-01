"""Query all k slots of ONE instance at one context length (a quick look before a full run).

Run from the repository root:
    python3 scripts/part1/one_instance.py --model parcc/Qwen --tokens 131000
    python3 scripts/part1/one_instance.py --model parcc/Qwen --tokens 196000   # ~75% of window
    python3 scripts/part1/one_instance.py --tokens 196000 --keys similar       # harder task

--tokens is the ACTUAL prompt length wanted. The filler is sized for it using the
measured ratio (actual/target ~ 0.865 on Qwen3.8-27B); the true length is printed.
The instance seed matches what part1.py uses at the same position in --lengths, and
every answer goes to the shared cache/, so a later full Part 1 run reuses these queries.
Writes results/part1/one_instance_<model>_<tokens>.json.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import time

import numpy as np

from oracle import LiteLLMOracle
from paths import CACHE, save_results
from part1_k100_filler import _query_curve
from task import NOUNS, make_instance, filler_for_tokens
from tester import tester, sample_size, has_broad_v

ACTUAL_OVER_TARGET = 0.865      # measured: 14.7k/16k, 28.2k/32k, 55.3k/64k on Qwen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="parcc/Qwen")
    ap.add_argument("--tokens", type=int, default=131000, help="actual prompt length wanted")
    ap.add_argument("--seed", type=int, default=1300)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--keys", choices=["random", "similar"], default="random",
                    help="similar = distractor keys differ from the gold key in 1-2 digits (harder)")
    args = ap.parse_args()

    k = args.k
    oracle = LiteLLMOracle(args.model)
    values = oracle.single_token_values(NOUNS, CACHE / f"values_{args.model.replace('/', '_')}.json")
    target = round(args.tokens / ACTUAL_OVER_TARGET)
    f = filler_for_tokens(target, k)
    inst = make_instance(k, f, values, args.seed, keys=args.keys)
    print(f"{args.model}: k={k}, {f} filler sentences per slot (aiming at ~{args.tokens} tokens), keys={args.keys}", flush=True)

    t0 = time.time()
    recs = _query_curve(oracle, inst, args.workers)
    h = np.array([r["h"] for r in recs])
    secs = [r["seconds"] for r in recs]
    toks = [r["prompt_tokens"] for r in recs]
    rng = np.random.default_rng(0)
    m = sample_size(0.2, 0.05)
    rej = float(np.mean([tester(lambda i: h[i - 1], k, m, args.tau, rng)["decision"] == "reject"
                         for _ in range(1000)]))
    wrong = [(i + 1, r) for i, r in enumerate(recs) if r["rank"] != 1]

    print(f"\nprompt tokens: {min(toks)}-{max(toks)}   ({time.time() - t0:.0f}s, "
          f"median {np.median(secs):.1f}s per query)")
    print(f"mean h = {h.mean():.3f}   wrong (gold not top token) = {len(wrong)}/{k}   "
          f"not in top 20 = {sum(not r['in_top20'] for r in recs)}")
    print("10-slot means: " + " ".join(f"{h[b:b + 10].mean():.2f}" for b in range(0, k, 10)))
    print("h by slot:")
    for b in range(0, k, 20):
        print("  " + " ".join(f"{x:.2f}" for x in h[b:b + 20]))
    print(f"broad V: (eps .2, tau .1) {has_broad_v(h, .2, .1)}   (eps .1, tau .1) {has_broad_v(h, .1, .1)}"
          f"   (eps .2, tau .2) {has_broad_v(h, .2, .2)}")
    print(f"tester (m={m}, tau={args.tau}) reject rate on this curve: {rej:.2f}")
    if wrong:
        print("when wrong, the top token is:")
        for i, r in wrong[:25]:
            src = f"value of slot {r['top1_slot']} ({r['top1_offset']:+d})" if r["top1_slot"] else "not a record value"
            print(f"  slot {i:3d}: h={r['h']:.3f}  top1={r['top1'].strip()!r} p={r['top1_p']:.2f}  {src}")

    name = f"one_instance_{args.model.replace('/', '_')}_{args.tokens}_{args.keys}.json"
    path = save_results("part1", {
        "model": args.model, "tokens_wanted": args.tokens, "prompt_tokens": int(np.median(toks)),
        "filler_per_slot": f, "seed": args.seed, "keys": args.keys, "mean_h": float(h.mean()),
        "wrong": len(wrong), "tester_reject_rate": rej,
        "broad_v": {"eps.2_tau.1": bool(has_broad_v(h, .2, .1)), "eps.1_tau.1": bool(has_broad_v(h, .1, .1)),
                    "eps.2_tau.2": bool(has_broad_v(h, .2, .2))},
        "seconds_per_query_median": float(np.median(secs)),
        "curve": [round(float(x), 6) for x in h],
        "records": recs}, name=name)
    print(f"\nsaved to {path}")


if __name__ == "__main__":
    main()
