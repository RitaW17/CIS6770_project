"""Part 4: is position the right variable?

h_q(i) is meant to depend on WHERE the gold record is. If rearranging the other records
(gold position unchanged) moves h as much as moving the gold record does, then the
curve is driven by the surroundings, not by depth. On the first K Part 2 instances, at
P depths (one Part 2 position in each of P evenly spaced blocks):
  base     h at that position (already in the cache from Part 2)
  far      S swaps of two random distractors, both > min(100, n/4) records away from the gold
  near     the gold record's left neighbour, then its right neighbour, swapped with a
           random far distractor (changes only the gold's immediate context)
Compared with the position effect: |h(p) - h(p')| for consecutive Part 2 positions in
the same block (similar depth, different place).

Run from the repository root (after Part 2):
  python3 scripts/part4/part4.py --model parcc/Qwen --fill 0.99 | tee results/part4/part4_qwen27b.txt
K*P*(S+2) model queries (default 5*5*7 = 175). Cached and resumable.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "part1"))

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from analysis import load_json, part2_path, suffix
from binned_tester import block_of
from oracle import LiteLLMOracle
from part1 import checked_instance
from paths import save_results
from task import build_dense_prompt
from value_tokens import value_tokens

FAR = 100


def swapped(inst, a, b):
    d = list(inst["distractors"])
    d[a], d[b] = d[b], d[a]
    return {**inst, "distractors": d}


def far_index(rng, nd, g):
    """A random distractor index more than `far` records from the gold record, with
    far = min(FAR, nd // 4) so that short contexts always have such records."""
    far = min(FAR, max(1, nd // 4))
    pool = [x for x in range(nd) if abs(x - g) > far]
    return int(pool[rng.integers(0, len(pool))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="parcc/Qwen")
    ap.add_argument("--fill", type=float, default=0.99)
    ap.add_argument("--instances", type=int, default=5, help="K: first K Part 2 instances")
    ap.add_argument("--depths", type=int, default=5, help="P depths per instance")
    ap.add_argument("--swaps", type=int, default=5, help="S far swaps per depth")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="", help="read the Part 2 file with this tag (e.g. exact)")
    args = ap.parse_args()

    d = load_json(part2_path(args.model, args.fill, tag=args.tag))
    tau, n, B = d["tau"], d["n_records"], d["blocks"]
    oracle = LiteLLMOracle(args.model)
    values = value_tokens(args.model, oracle)
    print(f"== Part 4: {args.model}, fill {args.fill} ({n} records), {args.instances} instances x "
          f"{args.depths} depths x ({args.swaps} far + 2 near swaps), tau={tau} ==", flush=True)

    out = {"model": args.model, "fill": args.fill, "tau": tau, "instances": []}
    for rec in d["instances"][:args.instances]:
        inst, _ = checked_instance(oracle, n, values, rec["seed"], d["keys"])
        assert inst["gold"][1] == rec["gold"][1], "rebuilt instance differs from Part 2"
        gold = inst["gold"][1]
        pos_h = dict(zip(rec["positions"], rec["h"]))
        # position effect: consecutive sampled positions inside the same block
        pe = []
        for b in range(B):
            ps = sorted({p for p in rec["positions"] if block_of(p, n, B) == b})
            pe += [abs(pos_h[x] - pos_h[y]) for x, y in zip(ps, ps[1:])]
        jobs = []
        for b in np.linspace(0, B - 1, args.depths).round().astype(int):
            ps = sorted({p for p in rec["positions"] if block_of(p, n, B) == b})
            p = ps[len(ps) // 2]
            g = p - 1                        # gold sits between distractors g-1 and g
            rng = np.random.default_rng([rec["seed"], p])
            nd = len(inst["distractors"])
            jobs.append((p, "base", None, inst))
            for _ in range(args.swaps):
                a = far_index(rng, nd, g)
                c = far_index(rng, nd, g)
                while c == a:
                    c = far_index(rng, nd, g)
                jobs.append((p, "far", (a, c), swapped(inst, a, c)))
            if g >= 1:
                jobs.append((p, "near-left", (g - 1, None), swapped(inst, g - 1, far_index(rng, nd, g))))
            if g < nd:
                jobs.append((p, "near-right", (g, None), swapped(inst, g, far_index(rng, nd, g))))

        def one(job):
            p, kind, _, x = job
            return oracle.query(build_dense_prompt(x, p), gold, None, p)["h"]

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            hs = list(ex.map(one, jobs))
        base = {p: h for (p, kind, _, _), h in zip(jobs, hs) if kind == "base"}
        rows = [{"pos": p, "kind": kind, "h": h, "dh": h - base[p]}
                for (p, kind, _, _), h in zip(jobs, hs) if kind != "base"]
        out["instances"].append({"seed": rec["seed"], "gold": gold, "base": base, "swaps": rows,
                                 "position_effect": pe})
        far = [abs(r["dh"]) for r in rows if r["kind"] == "far"]
        near = [abs(r["dh"]) for r in rows if r["kind"] != "far"]
        print(f"  seed {rec['seed']} ({gold!r}): base h " + " ".join(f"{base[p]:.2f}" for p in sorted(base))
              + f"; median |dh| far {np.median(far):.3f}, near {np.median(near):.3f}, "
              f"position {np.median(pe):.3f}", flush=True)

    allr = [r for i in out["instances"] for r in i["swaps"]]
    pe = [x for i in out["instances"] for x in i["position_effect"]]
    print(f"\n{'':>22} {'n':>5} {'median |dh|':>12} {'frac >= tau/2':>14} {'flips 0.5':>10}")
    summary = {}
    for name, xs, flips in (
            ("far swaps", [r for r in allr if r["kind"] == "far"], True),
            ("near swaps", [r for r in allr if r["kind"] != "far"], True),
            ("position (same block)", pe, False)):
        v = np.abs([r["dh"] for r in xs]) if flips else np.asarray(xs)
        fl = (float(np.mean([(r["h"] >= 0.5) != (r["h"] - r["dh"] >= 0.5) for r in xs]))
              if flips and xs else float("nan"))
        summary[name] = {"n": len(v), "median_abs": float(np.median(v)), "frac_ge_tau_half": float(np.mean(v >= tau / 2)),
                         "flip_rate": fl}
        print(f"{name:>22} {len(v):>5} {np.median(v):>12.3f} {np.mean(v >= tau / 2):>14.2f} "
              f"{'' if fl != fl else f'{fl:.2f}':>10}")
    out["summary"] = summary
    print("\nReading: if near swaps move h about as much as moving the gold record within its block,\n"
          "h depends on the gold record's local context, and depth explains only the block averages.")
    path = save_results("part4", out, name=f"part4_{args.model.replace('/', '_')}_fill{args.fill}{suffix(args.tag)}.json")
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
