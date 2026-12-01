"""Part 6: what does sublinearity buy?  (analysis only, no model calls)

The README's Part 6 queries every slot. In the dense task an instance has ~21,600
positions at fill 0.99 (about a day of queries each), so the full curve is out of
reach -- which is the point of testing. Instead, from the Part 2 samples:
  1. Cost: queries and wall-clock for learning the curve (n), the binned tester (B*R),
     the Hoeffding-guaranteed binned tester (B*R_theory) and the single-position
     tester (m = 21).
  2. How few samples per block would have given the same decision: subsample r of the
     R positions in every block (300 times) and report how often the binned tester
     still makes the R-sample decision.
  3. The single-position tester (m = 21 drawn from the same samples): its reject rate
     on instances the binned tester accepts shows the jitter trap.
  4. Part 1's 100-point grid vs Part 2's random samples on any seed present in both.

Run from the repository root:
  python3 scripts/part6/part6.py --model parcc/Qwen --fill 0.99 | tee results/part6/part6_qwen27b.txt
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import argparse
import json

import numpy as np

from analysis import load_json, part2_path, suffix
from binned_tester import block_of, binned_decision, samples_per_block
from paths import RESULTS, save_results
from tester import find_v_triple, sample_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="parcc/Qwen")
    ap.add_argument("--fill", type=float, default=0.99)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--tag", default="", help="read the Part 2 file with this tag (e.g. exact)")
    args = ap.parse_args()

    d = load_json(part2_path(args.model, args.fill, tag=args.tag))
    extra = [] if args.tag else sorted(
        (RESULTS / "part2").glob(f"part2_{args.model.replace('/', '_')}_fill{args.fill}_seeds*.json"))
    I = list(d["instances"])
    for f in extra:
        I += [{**i, "source": f.name} for i in json.loads(f.read_text())["instances"]]
    tau, n, B, R = d["tau"], d["n_records"], d["blocks"], d["per_block"]
    rng = np.random.default_rng(0)
    m = sample_size(0.2, 0.05)
    out = {"model": args.model, "fill": args.fill, "n_records": n, "tau": tau, "B": B, "R": R}

    # 1. cost
    sq = np.median([i["seconds"] / max(1, len(set(i["positions"]))) for i in I])
    Rth = samples_per_block(tau, B, 0.05)
    cost = [("learn the whole curve", n), ("binned tester, Hoeffding R", B * Rth),
            (f"binned tester, R={R} (used)", B * R), (f"single-position tester, m={m}", m)]
    print(f"== Part 6: {args.model}, fill {args.fill}, n = {n} positions, tau={tau} ==")
    print(f"wall-clock per query (median, 4 parallel workers, cache hits included): {sq:.1f}s\n")
    print(f"{'method':>34} {'queries':>9} {'hours/instance':>15}")
    for name, q in cost:
        print(f"{name:>34} {q:>9} {q * sq / 3600:>15.1f}")
    out["cost"] = {"seconds_per_query": float(sq), "rows": [{"method": a, "queries": b} for a, b in cost]}

    # 2 + 3. subsampling and the single-position tester
    rs = [r for r in (3, 5, 10, 20, 30, 40) if r < R]
    print(f"\nsame decision as R={R} when only r positions per block are used ({args.reps} subsamples):")
    print(f"{'seed':>7} {'R-dec':>7} " + " ".join(f"{'r=' + str(r):>6}" for r in rs) + f" {'pt rej':>7}")
    rows = []
    for i in I:
        pos, h = np.array(i["positions"]), np.array(i["h"])
        blk = np.array([block_of(int(p), n, B) for p in pos])
        idx = [np.where(blk == b)[0] for b in range(B)]
        agree = {}
        for r in rs:
            same = 0
            for _ in range(args.reps):
                means = [h[rng.choice(ix, size=min(r, len(ix)), replace=False)].mean() for ix in idx]
                same += binned_decision(means, tau)[0] == i["decision"]
            agree[r] = same / args.reps
        pt = 0
        for _ in range(args.reps):
            k = np.sort(rng.choice(len(pos), size=m, replace=True))
            pt += find_v_triple(pos[k], h[k], 0.1) is not None
        rows.append({"seed": i["seed"], "decision": i["decision"], "agree": agree,
                     "point_tester_reject": pt / args.reps, "source": i.get("source", "part2")})
        print(f"{i['seed']:>7} {i['decision']:>7} " + " ".join(f"{agree[r]:>6.2f}" for r in rs)
              + f" {pt / args.reps:>7.2f}")
    acc = [r for r in rows if r["decision"] == "accept"]
    if acc:
        print(f"single-position tester (m={m}, tau=0.1) rejects binned-accepted instances "
              f"{np.mean([r['point_tester_reject'] for r in acc]):.2f} of the time (jitter trap)")
    out["instances"] = rows

    # 4. Part 1 grid vs Part 2 samples on shared seeds
    p1 = RESULTS / "part1" / f"part1_{args.model.replace('/', '_')}_{d['keys']}.json"
    if p1.exists():
        g = json.loads(p1.read_text())["fills"].get(str(args.fill), {})
        by_seed = {x["seed"]: x for x in g.get("instances", [])}
        shared = [i for i in I if i["seed"] in by_seed]
        if shared:
            print("\nPart 1 grid (100 equally spaced depths) vs Part 2 random samples, same instance:")
        for i in shared:
            x = by_seed[i["seed"]]
            print(f"  seed {i['seed']}: grid  " + " ".join(f"{v:.2f}" for v in x["block_means"])
                  + f"  -> {x['binned_decision']}")
            print(f"  {'':>{len(str(i['seed'])) + 6}}random " + " ".join(f"{v:.2f}" for v in i["block_means"])
                  + f"  -> {i['decision']}")
    path = save_results("part6", out, name=f"part6_{args.model.replace('/', '_')}_fill{args.fill}{suffix(args.tag)}.json")
    print(f"\nsaved to {path}")


if __name__ == "__main__":
    main()
