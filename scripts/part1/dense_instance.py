"""ONE dense instance: fill a fraction of the context window with key-value records only
(no filler), and query the gold record at a grid of depths.

Run from the repository root:
    python3 scripts/part1/dense_instance.py --model parcc/Qwen --fill 0.75
    python3 scripts/part1/dense_instance.py --model parcc/Qwen --fill 0.75 --keys similar
Values are distinct single tokens from the model's own vocabulary (--values tokens, needs
`pip install tokenizers` once); --values nouns uses the old noun list instead.

Steps
  1. single-token values from NOUNS + EXTRA_NOUNS (cached per model)
  2. calibrate: two short prompts (200 and 1,000 records) give tokens per record
  3. n = records that fill --fill of --window tokens
  4. query the gold record at --grid depths, evenly spaced from position 1 to n
Prints the depth curve, 10-block means, broad-V checks and what the model said when
wrong; writes results/part1/dense_<model>_<fill>_<keys>.json. Answers are cached.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from oracle import LiteLLMOracle, norm
from paths import CACHE, save_results
from task import NOUNS, EXTRA_NOUNS, make_dense_instance, build_dense_prompt, dense_order
from value_tokens import value_tokens
from gold_check import gold_ok
from tester import tester, sample_size, has_broad_v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="parcc/Qwen")
    ap.add_argument("--window", type=int, default=262144, help="model context window (tokens)")
    ap.add_argument("--fill", type=float, default=0.75, help="fraction of the window to fill")
    ap.add_argument("--grid", type=int, default=100, help="number of gold depths to query")
    ap.add_argument("--keys", choices=["random", "similar"], default="random")
    ap.add_argument("--values", choices=["tokens", "nouns"], default="tokens",
                    help="tokens = distinct single tokens from the model's vocabulary (all values unique); "
                         "nouns = single-token nouns (only the gold value unique)")
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.1)
    args = ap.parse_args()

    oracle = LiteLLMOracle(args.model)
    if args.values == "tokens":
        values = value_tokens(args.model, oracle)
    else:
        words = list(dict.fromkeys(NOUNS + EXTRA_NOUNS))
        values = oracle.single_token_values(words, CACHE / f"values_dense_{args.model.replace('/', '_')}.json")
    print(f"{args.model}: {len(values)} single-token values ({args.values})", flush=True)

    # calibrate tokens per record on two short prompts
    sizes, toks = (200, 1000), []
    for n in sizes:
        inst = make_dense_instance(n, values, args.seed, keys="random")
        _, pt, _, _ = oracle.next_token(build_dense_prompt(inst, 1))
        toks.append(pt)
    per_rec = (toks[1] - toks[0]) / (sizes[1] - sizes[0])
    overhead = toks[0] - per_rec * sizes[0]
    target = int(args.fill * args.window)
    n = int((target - overhead) / per_rec)
    print(f"calibration: {per_rec:.2f} tokens per record, {overhead:.0f} overhead -> "
          f"n = {n} records for ~{target} tokens ({args.fill:.0%} of {args.window})", flush=True)

    seed = args.seed
    while True:                                  # gold must be a word the model says as one token
        inst = make_dense_instance(n, values, seed, keys=args.keys)
        ok, why = gold_ok(oracle, inst["gold"][1])
        if ok:
            break
        print(f"  seed {seed}: gold {inst['gold'][1]!r} skipped ({why})", flush=True)
        seed += 100000
    gold_val = inst["gold"][1]
    grid = sorted(set(int(round(x)) for x in np.linspace(1, n, args.grid)))
    print(f"gold = Key {inst['gold'][0]}: {gold_val}   keys={args.keys}   all values unique: "
          f"{inst['unique_values']}   querying {len(grid)} depths", flush=True)

    def one(pos):
        return oracle.query(build_dense_prompt(inst, pos), gold_val, order=None, gold_slot=pos)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        recs = list(ex.map(one, grid))
    h = np.array([r["h"] for r in recs])
    depth = np.array([(p - 1) / (n - 1) for p in grid])
    secs = [r["seconds"] for r in recs]
    pts = [r["prompt_tokens"] for r in recs]

    # where the model's wrong answer lives: the nearest record carrying that value
    wrong = []
    for p, r in zip(grid, recs):
        if r["rank"] == 1:
            continue
        order = dense_order(inst, p)
        hits = [i + 1 for i, (_, v) in enumerate(order) if v == norm(r["top1"])]
        near = min(hits, key=lambda q: abs(q - p)) if hits else None
        nkey = order[near - 1][0] if near else None
        wrong.append({"pos": p, "depth": round((p - 1) / (n - 1), 3), "h": r["h"], "top1": r["top1"].strip(),
                      "top1_p": r["top1_p"], "copies_in_context": len(hits),
                      "nearest_copy_offset": None if near is None else near - p,
                      "nearest_copy_key": nkey})

    G = len(grid)
    rng = np.random.default_rng(0)
    m = sample_size(0.2, 0.05)
    rej = float(np.mean([tester(lambda i: h[i - 1], G, m, args.tau, rng)["decision"] == "reject"
                         for _ in range(1000)]))

    print(f"\nprompt tokens: {min(pts)}-{max(pts)}  ({time.time() - t0:.0f}s, median {np.median(secs):.1f}s per query)")
    print(f"mean h = {h.mean():.3f}   wrong = {len(wrong)}/{G}   not in top 20 = {sum(not r['in_top20'] for r in recs)}")
    print("10-block means by depth (0-10%, ..., 90-100%):")
    print("  " + " ".join(f"{h[(depth >= b / 10) & (depth < (b + 1) / 10 + (b == 9))].mean():.2f}" for b in range(10)))
    print("h by depth:")
    for b in range(0, G, 20):
        print("  " + " ".join(f"{x:.2f}" for x in h[b:b + 20]))
    print(f"broad V on the {G}-point grid: (eps .2, tau .1) {has_broad_v(h, .2, .1)}   "
          f"(eps .1, tau .1) {has_broad_v(h, .1, .1)}   (eps .2, tau .2) {has_broad_v(h, .2, .2)}")
    print(f"tester (m={m}, tau={args.tau}) on the grid curve: reject rate {rej:.2f}")
    if wrong:
        print("when wrong:")
        for w in wrong[:25]:
            loc = (f"nearest copy {w['nearest_copy_offset']:+d} records away (Key {w['nearest_copy_key']}), "
                   f"{w['copies_in_context']} copies" if w["copies_in_context"] else "not a value in the context")
            print(f"  depth {w['depth']:.2f} (pos {w['pos']}): h={w['h']:.3f}  said {w['top1']!r} "
                  f"p={w['top1_p']:.2f}; {loc}")

    name = f"exploration/dense_{args.model.replace('/', '_')}_{args.fill}_{args.keys}_{args.values}.json"
    path = save_results("part1", {
        "model": args.model, "window": args.window, "fill": args.fill, "keys": args.keys,
        "seed": seed, "values": args.values, "unique_values": inst["unique_values"], "n_records": n, "tokens_per_record": per_rec,
        "prompt_tokens": int(np.median(pts)), "gold": inst["gold"], "values_pool": len(values),
        "grid_positions": grid, "depth": [round(float(d), 4) for d in depth],
        "h": [round(float(x), 6) for x in h], "mean_h": float(h.mean()),
        "wrong": wrong, "tester_reject_rate_on_grid": rej,
        "seconds_per_query_median": float(np.median(secs))}, name=name)
    print(f"\nsaved to {path}")


if __name__ == "__main__":
    main()
