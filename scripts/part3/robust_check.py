"""Part 3 supplement: is the robust binned rejection a valid test?  (no model calls)

Uses the same decision code as Part 2 (binned_tester.block_stats / binned_decision and
analysis.robust_v): reject iff the block means contain a V-triple with margin tau/2, and the
rejection is robust iff the witness keeps margin tau/2 after moving its blocks 2 SE against it.

1. Completeness: planted quasi-concave curves (flat, primacy, recency, hump) with 0/1 h,
   i.e. every position is answered right or wrong, as in the measured curves.
2. Soundness: planted broad V's of varying depth and width, and smooth U's like the measured
   averages. Each planted curve: h(i) ~ Bernoulli(p(i)) frozen per instance, then B x R
   positions sampled exactly as in Part 2.
3. Permutation null on the real Part 2 data: within each instance, shuffle the measured h
   values over the queried positions (removes any position effect, keeps the error rate and
   the sampling design) and count robust rejections.

Run from the repository root:
  python3 scripts/part3/robust_check.py --model local/qwen3-1.7b | tee results/part3/robust_check_qwen1.7b.txt
Writes results/part3/robust_check_<model>.json.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import argparse
import json
import math

import numpy as np

from analysis import robust_v
from binned_tester import binned_decision, block_stats, sample_positions
from paths import RESULTS, save_results


def decide(pos, val, n, B, tau, z=2.0):
    """(plain reject, robust reject) exactly as Part 2."""
    bs = block_stats(pos, val, n, B)
    means = [b["mean"] for b in bs]
    dec = binned_decision(means, tau)[0] == "reject"
    margin, _ = robust_v(means, [b["se"] for b in bs], tau, z)
    return dec, dec and margin >= tau / 2


def planted(pfun, n, B, R, tau, rng, reps):
    x = (np.arange(1, n + 1) - 0.5) / n
    p = np.clip(pfun(x), 0, 1)
    plain = robust = 0
    for _ in range(reps):
        h = (rng.random(n) < p).astype(float)
        pos = np.array(sample_positions(n, B, R, rng))
        a, b = decide(pos, h[pos - 1], n, B, tau)
        plain += a
        robust += b
    return plain / reps, robust / reps


def dip(base, depth, width, center=0.5):
    return lambda x: base - depth * (np.abs(x - center) <= width / 2)


def smooth_u(top, bottom):
    return lambda x: bottom + (top - bottom) * (2 * np.abs(x - 0.5)) ** 1.5


GROUPS = [
    ("quasi-concave (should accept)", [
        ("flat 0.95", lambda x: 0 * x + 0.95), ("flat 0.80", lambda x: 0 * x + 0.80),
        ("flat 0.60", lambda x: 0 * x + 0.60), ("flat 0.40", lambda x: 0 * x + 0.40),
        ("primacy 0.95 -> 0.50", lambda x: 0.95 - 0.45 * x),
        ("recency 0.50 -> 0.95", lambda x: 0.50 + 0.45 * x),
        ("hump 0.5 / 0.9 / 0.5", lambda x: 0.9 - 0.8 * np.abs(x - 0.5))]),
    ("broad V, width 0.3, base 0.9 (should reject)", [
        (f"depth {d}", dip(0.9, d, 0.3)) for d in (0.15, 0.20, 0.30, 0.45, 0.60)]),
    ("V of depth 0.3, base 0.9, varying width", [
        (f"width {w}", dip(0.9, 0.3, w)) for w in (0.05, 0.1, 0.2, 0.3, 0.5)]),
    ("smooth U like the measured averages", [
        ("0.85 -> 0.45 -> 0.85", smooth_u(0.85, 0.45)),
        ("0.70 -> 0.20 -> 0.70", smooth_u(0.70, 0.20)),
        ("0.90 -> 0.75 -> 0.90 (shallow)", smooth_u(0.90, 0.75))]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="local/qwen3-1.7b")
    ap.add_argument("--n", type=int, default=351, help="positions of the planted curves (fill 0.12)")
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--per-block", type=int, default=50)
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = {"model": a.model, "n": a.n, "blocks": a.blocks, "per_block": a.per_block, "tau": a.tau,
           "reps": a.reps, "perms": a.perms, "planted": {}, "permutation": {}}

    print(f"== Robust binned tester: planted curves with 0/1 h (n={a.n}, B={a.blocks}, "
          f"R={a.per_block}, tau={a.tau}, {a.reps} instances each) ==")
    for group, items in GROUPS:
        print(f"\n{group}")
        for name, f in items:
            p, r = planted(f, a.n, a.blocks, a.per_block, a.tau, rng, a.reps)
            out["planted"][f"{group}: {name}"] = {"plain": p, "robust": r}
            print(f"  {name:34s} plain {p:5.2f}   robust {r:5.2f}")

    print("\n== Real Part 2 data, h shuffled over the queried positions within each instance ==")
    print(f"{'fill':>5} {'n':>5} {'per block':>9} {'observed':>9} {'shuffled':>9} {'p':>9}  matches saved")
    files = sorted((RESULTS / "part2").glob(f"part2_{a.model.replace('/', '_')}_fill*.json"))
    for path in files:
        d = json.load(open(path))
        if "_seeds" in path.stem:
            continue
        n, B, tau, I = d["n_records"], d["blocks"], d["tau"], d["instances"]
        obs = sum(i["robust_reject"] for i in I)
        agree, nulls = 0, []
        for inst in I:
            pos, h = np.array(inst["positions"]), np.array(inst["h"], float)
            agree += decide(pos, h, n, B, tau)[1] == inst["robust_reject"]
            u, idx = np.unique(pos, return_inverse=True)
            val_u = np.zeros(len(u))
            val_u[idx] = h
            nulls.append(np.mean([decide(pos, rng.permutation(val_u)[idx], n, B, tau)[1]
                                  for _ in range(a.perms)]))
        nulls = np.array(nulls)
        sims = (rng.random((20000, len(I))) < nulls).sum(1)
        pval = float((sims >= obs).mean())
        ptxt = "< 5e-5" if pval == 0 else f"{pval:.4f}"
        print(f"{d['fill']:>5} {n:>5} {n / B:>9.1f} {obs:>4}/{len(I):<4} {nulls.sum():>5.1f}/{len(I):<3} "
              f"{ptxt:>9}  {agree}/{len(I)}")
        out["permutation"][str(d["fill"])] = {
            "n_records": n, "N": len(I), "observed_robust": obs,
            "expected_under_shuffle": float(nulls.sum()), "null_rate": float(nulls.mean()),
            "p_value": pval, "decisions_reproduced": agree}
    print("\nReading: a length counts as evidence of lost-in-the-middle only when the observed robust\n"
          "rejections clearly exceed the shuffled count; with few records per block a few wrong answers\n"
          "already make a block dip, so the shuffled count is high.")
    path = save_results("part3", out, f"robust_check_{a.model.replace('/', '_')}.json")
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
