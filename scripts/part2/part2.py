"""Part 2: how often does a single input have a dip?

Binned tester on N fresh dense instances at one context length. For each instance:
  1. split the n record positions into B equal depth blocks;
  2. put the gold record at R random positions inside every block (B*R model queries);
  3. H(b) = mean h over block b; reject iff the block means contain a V-triple with
     margin tau/2 (binned_tester.py), and keep the triple as the witness.
Gate 3 is checked on each instance's own data: the instance counts as "G3 ok" when
3 x (largest block standard error) <= tau. A rejection is also marked "robust" when
the witness V keeps margin tau/2 after moving its three blocks 2 SE against it. Gate 4 (determinism) is checked once at this
length before the instances. Output: rejection rate with a 95% Wilson interval, over all
instances and over the G3-ok ones, plus the witnesses.

Run from the repository root (try N=1 first):
  python3 scripts/part2/part2.py --model parcc/Qwen --window 262144 --fill 0.99 \
      --instances 1 | tee results/part2/part2_qwen27b.txt
Re-test chosen instances by seed, e.g. Part 1's deepest dip:
  python3 scripts/part2/part2.py --seeds 5100
Every answer is cached, so the same command resumes after an interruption, and a
larger --instances reuses the instances already done (same seeds).
Writes results/part2/part2_<model>_fill<fill>.json after every instance.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "part1"))

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from analysis import part2_path, robust_v, wilson
from binned_tester import block_stats, binned_decision, samples_per_block
from oracle import LiteLLMOracle
from paths import save_results
from part1 import calibrate, checked_instance
from task import build_dense_prompt
from value_tokens import value_tokens


def block_positions(n, B, R, seed):
    """R uniform positions in each of the B blocks, from a separate random stream per
    (seed, block). The first R positions do not depend on R, so a rerun with a larger
    --per-block reuses every answer already cached and only queries the new ones."""
    out = []
    for b in range(B):
        lo, hi = b * n // B + 1, (b + 1) * n // B
        out.extend(int(x) for x in np.random.default_rng([seed, b]).integers(lo, hi + 1, size=R))
    return sorted(out)


def gate4(oracle, inst, n, reps=5):
    diffs = []
    for p in np.linspace(1, n, reps).astype(int):
        a = oracle.query(build_dense_prompt(inst, int(p)), inst["gold"][1], fresh=True)["h"]
        b = oracle.query(build_dense_prompt(inst, int(p)), inst["gold"][1], fresh=True)["h"]
        diffs.append(abs(a - b))
    return float(max(diffs))


def query_all(oracle, inst, positions, workers, label):
    gold = inst["gold"][1]
    uniq = sorted(set(positions))
    got, t0 = {}, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(oracle.query, build_dense_prompt(inst, p), gold, None, p): p for p in uniq}
        for k, f in enumerate(as_completed(futs), 1):
            got[futs[f]] = f.result()
            if k % 50 == 0 or k == len(uniq):
                el = time.time() - t0
                print(f"    {label}: {k}/{len(uniq)} queries, {el:.0f}s "
                      f"(about {el / k * (len(uniq) - k) / 60:.0f} min left)", flush=True)
    return [got[p] for p in positions]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="parcc/Qwen")
    ap.add_argument("--window", type=int, default=262144)
    ap.add_argument("--fill", type=float, default=0.99)
    ap.add_argument("--instances", type=int, default=1)
    ap.add_argument("--keys", choices=["random", "similar"], default="random")
    ap.add_argument("--blocks", type=int, default=10, help="B (B >= 2/eps; eps = 0.2)")
    ap.add_argument("--per-block", type=int, default=50, help="R, positions sampled per block")
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=9000, help="fresh seeds (Part 1 used 5000-5199)")
    ap.add_argument("--seeds", type=int, nargs="+",
                    help="exact instance seeds instead of --seed/--instances (e.g. 5100 = Part 1's "
                         "fill-0.99 instance 1, which had the deepest dip)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-gate4", action="store_true")
    ap.add_argument("--exhaustive", action="store_true",
                    help="query EVERY position (no sampling): exact block means, SE 0, exact decision")
    ap.add_argument("--tag", default="", help="suffix of the results file name, e.g. exact")
    ap.add_argument("--strict", action="store_true",
                    help="R from the theorem: R = ceil(8 ln(2B/delta) / tau^2) per block (Hoeffding + union "
                         "bound), so the decision is correct with probability >= 1 - delta")
    args = ap.parse_args()

    oracle = LiteLLMOracle(args.model)
    values = value_tokens(args.model, oracle)
    per, overhead = calibrate(oracle, values, 5000)
    n = int((args.fill * args.window - overhead) / per)
    B, R = args.blocks, args.per_block
    seeds = args.seeds or [args.seed + j for j in range(args.instances)]
    args.instances = len(seeds)
    print(f"{args.model}: fill {args.fill} = {n} records (~{per * n + overhead:.0f} tokens); "
          f"B={B} blocks x R={R} positions = {B * R} queries per instance; tau={args.tau}; "
          f"seeds {seeds}; keys={args.keys}", flush=True)
    print(f"(Hoeffding R for a guaranteed tester at this tau: {samples_per_block(args.tau, B, args.delta)} per block; "
          f"we use R={R} and check the measured block SE instead)", flush=True)

    if args.strict:
        R = samples_per_block(args.tau, B, args.delta)
        print(f"strict: R = ceil(8 ln(2B/delta)/tau^2) = {R} per block, {B * R} draws per instance "
              f"(tau={args.tau}, delta={args.delta}). With probability >= {1 - args.delta}: a quasi-concave h "
              f"is accepted and an (eps, tau)-broad V is rejected.", flush=True)
    if args.exhaustive:
        R = n // B
        print(f"exhaustive: every one of the {n} positions is queried; block means are exact", flush=True)
    tag = part2_path(args.model, args.fill, args.seeds, args.tag).name
    out = {"model": args.model, "window": args.window, "fill": args.fill, "n_records": n,
           "keys": args.keys, "blocks": B, "per_block": R, "tau": args.tau,
           "exhaustive": args.exhaustive, "strict": args.strict, "delta": args.delta, "instances": []}

    for j in range(args.instances):
        t0 = time.time()
        inst, skipped = checked_instance(oracle, n, values, seeds[j], args.keys)
        if skipped:
            print(f"  skipped seeds (unsuitable gold value): {skipped}", flush=True)
        if j == 0 and not args.no_gate4:
            out["gate4_max_abs_diff"] = gate4(oracle, inst, n)
            print(f"  Gate 4 at fill {args.fill}: max |diff| over 5 repeated queries = "
                  f"{out['gate4_max_abs_diff']:.3g}", flush=True)
        pos = list(range(1, n + 1)) if args.exhaustive else block_positions(n, B, R, inst["seed"])
        recs = query_all(oracle, inst, pos, args.workers, f"instance {j + 1}/{args.instances}")
        h = np.array([r["h"] for r in recs])
        bs = block_stats(pos, h, n, B)
        if args.exhaustive:                  # every position seen: the block means are exact
            for b in bs:
                b["se"] = 0.0
        means = [b["mean"] for b in bs]
        max_se = float(np.nanmax([b["se"] for b in bs]))
        dec, wit = binned_decision(means, args.tau)
        margin, trip = robust_v(means, [b["se"] for b in bs], args.tau)
        robust = dec == "reject" and margin >= args.tau / 2
        pts = [r["prompt_tokens"] for r in recs]
        out["instances"].append({
            "seed": inst["seed"], "skipped_seeds": skipped, "gold": inst["gold"],
            "prompt_tokens": int(np.median(pts)),
            "gate1_ok": max(pts) - min(pts) <= 3 and max(pts) < args.window,
            "mean_h": float(h.mean()), "n_wrong": int(sum(r["rank"] != 1 for r in recs)),
            "block_means": means, "block_se": [b["se"] for b in bs], "max_se": max_se,
            "g3_ok": 3 * max_se <= args.tau, "decision": dec,
            "robust_margin": margin, "robust_triple": list(trip), "robust_reject": robust,
            "witness": None if wit is None else {"blocks": [int(x) for x in wit[0]],
                                                 "means": [float(x) for x in wit[1]]},
            "seconds": round(time.time() - t0, 1),
            "positions": [int(p) for p in pos], "h": [round(float(x), 6) for x in h]})
        save_results("part2", out, name=tag)
        w = out["instances"][-1]["witness"]
        print(f"  instance {j + 1}/{args.instances} (gold {inst['gold'][1]!r}): {dec.upper()}"
              f"{' (robust)' if robust else ''}, "
              f"mean h {h.mean():.2f}, max SE {max_se:.3f} (G3 {'ok' if 3 * max_se <= args.tau else 'NO'}), "
              f"{time.time() - t0:.0f}s", flush=True)
        print("    block means " + " ".join(f"{x:.2f}" for x in means), flush=True)
        if w:
            print(f"    witness: blocks {w['blocks']} with means "
                  + ", ".join(f"{x:.2f}" for x in w["means"]), flush=True)

    # ---------------- report ---------------- #
    I = out["instances"]
    print(f"\n== Part 2: {args.model}, fill {args.fill} ({n} records), B={B}, R={R}, tau={args.tau} ==")
    for name, S, key in (("all instances", I, "decision"), ("G3-ok instances", [i for i in I if i["g3_ok"]], "decision"),
                         ("robust rejects", I, "robust_reject")):
        k = sum(i[key] in ("reject", True) for i in S)
        lo, hi = wilson(k, len(S))
        print(f"{name:>16}: {k}/{len(S)} rejected, rate {k / len(S) if S else float('nan'):.2f}, "
              f"95% Wilson [{lo:.2f}, {hi:.2f}]")
    print(f"Gate 1 all ok: {all(i['gate1_ok'] for i in I)}; "
          f"Gate 4: {out.get('gate4_max_abs_diff', 'not run')}")
    path = save_results("part2", out, name=tag)
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
