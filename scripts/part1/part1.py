"""Part 1: the four gates on the dense task, per context length, on several instances.

Dense task: the context is filled with "Key 570241: avid." records only; keys are
6-digit numbers, values are distinct single tokens from the model's vocabulary. Each
instance is queried at --grid depths evenly spaced from the first to the last record.

Run from the repository root:
  PARCC (Qwen3.8-27B, 262k window):
    python3 scripts/part1/part1.py --model parcc/Qwen --window 262144 \
        --fills 0.25 0.99 --instances 3 | tee results/part1/part1_qwen27b.txt
  Colab GPU (Qwen3-1.7B, 32k window), see scripts/colab/small_model_colab.ipynb:
    python3 scripts/colab/run_hf.py scripts/part1/part1.py --model local/qwen3-1.7b \
        --window 32768 --fills 0.06 0.12 --instances 3 --grid 100 --workers 1

Gates
  1 truncation   every depth of an instance has the same prompt_tokens, below the window
  2 floor/ceil   mean h in [0.2, 0.8] (also reported: how many answers were wrong)
  3 jitter       on the BLOCK means (B blocks): the largest standard error of a block mean
                 sets the smallest usable tau (tau >= 3 x max SE); single-position jumps are
                 reported for comparison, with the single-position tester's reject rate
  4 determinism  the same query twice (5 queries, no cache)
Each instance's gold value must be an English word that the model copies as ONE
confident token (gold_check.py); otherwise the next seed is used and the skip is recorded.
Writes results/part1/part1_<model>_<keys>.json. All answers are cached (resumable).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from binned_tester import block_stats, binned_decision
from gold_check import gold_ok
from oracle import LiteLLMOracle, norm
from paths import save_results
from task import make_dense_instance, build_dense_prompt, dense_order
from tester import tester, sample_size, has_broad_v
from value_tokens import value_tokens


def calibrate(oracle, values, seed, **kw):
    sizes, toks = (200, 1000), []
    for n in sizes:
        inst = make_dense_instance(n, values, seed, **kw)
        _, pt, _, _ = oracle.next_token(build_dense_prompt(inst, 1))
        toks.append(pt)
    per = (toks[1] - toks[0]) / (sizes[1] - sizes[0])
    return per, toks[0] - per * sizes[0]


def common_prefix(a, b):
    a, b = str(a), str(b)
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


SKIP = 100000


def checked_instance(oracle, n, values, seed, keys, tries=20, **kw):
    """The instance for `seed`, or for the next seed (seed+100000, seed+200000, ...; far
    from the other instances' seeds, so no two instances collide) whose gold value
    passes gold_check.gold_ok (an English word the model copies as one confident
    token). Returns (instance, skipped seeds with the reason)."""
    skipped = []
    for t in range(tries):
        inst = make_dense_instance(n, values, seed + SKIP * t, keys=keys, **kw)
        ok, why = gold_ok(oracle, inst["gold"][1])
        if ok:
            return inst, skipped
        skipped.append({"seed": seed + SKIP * t, "gold_value": inst["gold"][1], "reason": why})
    raise RuntimeError(f"no usable gold value in {tries} seeds from {seed}")


def run_instance(oracle, inst, grid, workers):
    gold = inst["gold"][1]

    def one(p):
        return oracle.query(build_dense_prompt(inst, p), gold, order=None, gold_slot=p)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(one, grid))
    wrong = []
    for p, r in zip(grid, recs):
        if r["rank"] == 1:
            continue
        order = dense_order(inst, p)
        hits = [i + 1 for i, (_, v) in enumerate(order) if v == norm(r["top1"])]
        q = min(hits, key=lambda x: abs(x - p)) if hits else None
        key = order[q - 1][0] if q else None
        wrong.append({"pos": p, "h": r["h"], "said": r["top1"].strip(), "p": r["top1_p"],
                      "from_key": key, "from_pos": q,
                      "shared_prefix_with_gold_key": None if key is None else common_prefix(key, inst["gold"][0])})
    return recs, wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="parcc/Qwen")
    ap.add_argument("--window", type=int, default=262144)
    ap.add_argument("--fills", nargs="+", type=float, default=[0.25, 0.99])
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--keys", choices=["random", "similar"], default="random")
    ap.add_argument("--grid", type=int, default=100, help="depths queried per instance")
    ap.add_argument("--blocks", type=int, default=10, help="B for the block-mean gate")
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--near", type=int, default=0, help="near-miss keys among the random ones")
    ap.add_argument("--format", choices=["key", "compact"], default="key",
                    help="record format: 'Key 570241: avid.' or '570241: avid'")
    ap.add_argument("--tag", default="", help="suffix of the results file name (e.g. sweep)")
    args = ap.parse_args()

    oracle = LiteLLMOracle(args.model)
    values = value_tokens(args.model, oracle)
    kw = {"near": args.near, "fmt": args.format}
    per, overhead = calibrate(oracle, values, args.seed, **kw)
    print(f"{args.model}: {len(values)} single-token values; {per:.2f} tokens per record, "
          f"{overhead:.0f} overhead; keys={args.keys}, near={args.near}, format={args.format}; {args.instances} instances x {args.grid} depths "
          f"per length; B={args.blocks}, tau={args.tau}", flush=True)

    m_star = sample_size(0.2, 0.05)
    rng = np.random.default_rng(0)
    out = {"model": args.model, "window": args.window, "keys": args.keys, "near": args.near,
           "format": args.format, "grid": args.grid,
           "blocks": args.blocks, "tau": args.tau, "tokens_per_record": per, "fills": {}}

    for fi, fill in enumerate(args.fills):
        n = int((fill * args.window - overhead) / per)
        grid = sorted(set(int(round(x)) for x in np.linspace(1, n, args.grid)))
        t0 = time.time()
        res = {"n_records": n, "instances": []}
        try:
            for j in range(args.instances):
                inst, skipped = checked_instance(oracle, n, values, args.seed + 100 * fi + j, args.keys, **kw)
                if skipped:
                    print(f"  skipped seeds (unsuitable gold value): {skipped}", flush=True)
                recs, wrong = run_instance(oracle, inst, grid, args.workers)
                h = np.array([r["h"] for r in recs])
                bs = block_stats(grid, h, n, args.blocks)
                bmeans = [b["mean"] for b in bs]
                dec, wit = binned_decision(bmeans, args.tau)
                rej = float(np.mean([tester(lambda i: h[i - 1], len(h), m_star, 0.1, rng)["decision"] == "reject"
                                     for _ in range(500)]))
                pts = [r["prompt_tokens"] for r in recs]
                res["instances"].append({
                    "seed": inst["seed"], "skipped_seeds": skipped, "gold": inst["gold"],
                    "prompt_tokens": int(np.median(pts)),
                    "gate1_ok": max(pts) - min(pts) <= 3 and max(pts) < args.window,
                    "mean_h": float(h.mean()), "wrong": wrong, "n_wrong": len(wrong),
                    "not_in_top20": int(sum(not r["in_top20"] for r in recs)),
                    "block_means": bmeans, "block_se": [b["se"] for b in bs],
                    "binned_decision": dec, "binned_witness": wit,
                    "point_jitter_median": float(np.median(np.abs(np.diff(h)))),
                    "point_jumps_ge_0.5": float(np.mean(np.abs(np.diff(h)) >= 0.5)),
                    "point_tester_reject_rate": rej,
                    "exact_broad_v_points": bool(has_broad_v(h, 0.2, args.tau)),
                    "seconds_per_query_median": float(np.median([r["seconds"] for r in recs])),
                    "grid": grid, "h": [round(float(x), 6) for x in h]})
                print(f"  fill {fill:.2f}: instance {j + 1}/{args.instances} done ({time.time() - t0:.0f}s), "
                      f"mean h {h.mean():.2f}, wrong {len(wrong)}", flush=True)
        except RuntimeError as e:
            print(f"  fill {fill:.2f}: STOPPED: {e}")
            res["error"] = str(e)
            out["fills"][str(fill)] = res
            break
        out["fills"][str(fill)] = res

    # Gate 4 on the first length
    if out["fills"] and "error" not in next(iter(out["fills"].values())):
        fill = args.fills[0]
        n = out["fills"][str(fill)]["n_records"]
        inst, _ = checked_instance(oracle, n, values, args.seed, args.keys, **kw)
        diffs = []
        for p in np.linspace(1, n, 5).astype(int):
            a = oracle.query(build_dense_prompt(inst, int(p)), inst["gold"][1], fresh=True)["h"]
            b = oracle.query(build_dense_prompt(inst, int(p)), inst["gold"][1], fresh=True)["h"]
            diffs.append(abs(a - b))
        out["gate4_max_abs_diff"] = float(max(diffs))

    # ---------------- report ---------------- #
    print(f"\n== Part 1 (dense, keys={args.keys}, near={args.near}, format={args.format}): {args.model} ==")
    print(f"{'fill':>5} {'records':>8} {'tokens':>8} {'s/q':>5} {'G1':>3} {'mean h':>7} {'G2':>3} "
          f"{'wrong':>6} {'max SE':>9} {'tau min':>8} {'G3':>3} {'binned':>8} {'pt rej':>7}")
    for fill, res in out["fills"].items():
        if "error" in res and not res["instances"]:
            print(f"{float(fill):5.2f}  ERROR {res['error'][:80]}")
            continue
        I = res["instances"]
        mh = float(np.mean([i["mean_h"] for i in I]))
        se = float(np.nanmedian([np.nanmax(i["block_se"]) for i in I]))   # worst block, typical instance
        tau_min = 3 * se
        binned = "".join("R" if i["binned_decision"] == "reject" else "a" for i in I)
        print(f"{float(fill):5.2f} {res['n_records']:>8} {int(np.median([i['prompt_tokens'] for i in I])):>8} "
              f"{np.median([i['seconds_per_query_median'] for i in I]):>5.1f} "
              f"{'ok' if all(i['gate1_ok'] for i in I) else 'NO':>3} {mh:>7.2f} "
              f"{'ok' if 0.2 <= mh <= 0.8 else '--':>3} {sum(i['n_wrong'] for i in I):>6} "
              f"{se:>9.3f} {tau_min:>8.2f} {'ok' if args.tau >= tau_min else 'NO':>3} {binned:>8} "
              f"{np.mean([i['point_tester_reject_rate'] for i in I]):>7.2f}")
        for k, i in enumerate(I):
            print(f"      instance {k + 1}: block means " + " ".join(f"{x:.2f}" for x in i["block_means"]))
    if "gate4_max_abs_diff" in out:
        print(f"Gate 4 determinism: max |diff| over 5 repeated queries = {out['gate4_max_abs_diff']:.3g}")
    print("binned: one letter per instance, R = binned tester rejects (V of margin tau/2 in the block means), "
          "a = accepts.\npt rej = single-position tester (m=21, tau=0.1) reject rate, for comparison. "
          "max SE = largest standard error of a block mean (median over instances); tau min = 3 x max SE.")

    wrong = [w for res in out["fills"].values() for i in res.get("instances", []) for w in i["wrong"]]
    if wrong:
        pref = [w["shared_prefix_with_gold_key"] for w in wrong if w["shared_prefix_with_gold_key"] is not None]
        print(f"\nwrong answers: {len(wrong)}; the record the model named shares a key prefix of "
              f"length >= 3 with the gold key in {sum(p >= 3 for p in pref)} of {len(pref)}")

    path = save_results("part1", out, name=f"part1_{args.model.replace('/', '_')}_{args.keys}"
                        + (f"_{args.tag}" if args.tag else "") + ".json")
    print(f"\nsaved to {path}")


if __name__ == "__main__":
    main()
