"""Part 1: the four gates, on fully queried curves, through Penn PARCC's LiteLLM.

Run from the repository root (needs LITELLM_API_KEY in .env):
    python3 scripts/part1/part1.py --lengths 16000 | tee results/part1/part1_output.txt
Writes results/part1/results.json. Model answers are cached in cache/ (resumable).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from oracle import LiteLLMOracle
from paths import CACHE, save_results
from task import NOUNS, make_instance, filler_for_tokens, build_prompt, record_order
from tester import tester, sample_size, has_broad_v


def _query_curve(oracle, inst, workers):
    """All k slots of one instance. Returns the list of query records, slot order."""
    gold = inst["gold"][1]

    def one(i):
        return oracle.query(build_prompt(inst, i), gold, order=record_order(inst, i), gold_slot=i)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, range(1, inst["k"] + 1)))


def part1(models=("parcc/Qwen", "parcc/GLM"), lengths=(16000, 32000, 64000, 128000),
          k=100, n_inst=3, eps=0.2, delta=0.05, tau=0.1, workers=4, seed=1000, runs=1000):
    """Part 1: the four gates, per model and context length, on fully queried curves.

    Gate 1 truncation   prompt_tokens is the same at every slot of an instance, and the
                        API accepted the prompt (an over-long prompt is an error, not a cut).
    Gate 2 floor/ceil   mean h over slots in [0.2, 0.8] at some length.
    Gate 3 jitter       tau >= 3 * median |h(i+1) - h(i)|, and the tester (m*, tau) on the
                        full gate curves should rarely reject a curve with no broad V.
    Gate 4 determinism  the same query twice gives the same h.
    Also: time per query, how 0/1 the curves are, and what the model says when wrong.
    """
    rng = np.random.default_rng(seed)
    m_star = sample_size(eps, delta)
    out = {"params": {"models": list(models), "lengths": list(lengths), "k": k, "n_inst": n_inst,
                      "eps": eps, "delta": delta, "tau": tau, "m_star": m_star, "seed": seed},
           "models": {}}

    for model in models:
        print(f"\n=== Part 1: {model} ===", flush=True)
        oracle = LiteLLMOracle(model)
        values = oracle.single_token_values(NOUNS, CACHE / f"values_{model.replace('/', '_')}.json")
        print(f"single-token values: {len(values)} of {len(NOUNS)}")
        if len(values) < k:
            print(f"  not enough single-token values for k={k}; skipping {model}")
            continue
        mres = {"values": len(values), "lengths": {}}

        for li, L in enumerate(lengths):
            f = filler_for_tokens(L, k)
            insts = [make_instance(k, f, values, seed + 100 * li + j) for j in range(n_inst)]
            t0 = time.time()
            try:
                recs = []
                for j, inst in enumerate(insts):
                    recs.append(_query_curve(oracle, inst, workers))
                    print(f"  target {L:>6} tokens  instance {j + 1}/{n_inst} done  "
                          f"({time.time() - t0:.0f}s)", flush=True)
            except RuntimeError as e:
                print(f"  target {L} tokens: STOPPED: {e}")
                mres["lengths"][str(L)] = {"error": str(e), "filler_per_slot": f}
                break

            curves = [np.array([r["h"] for r in rr]) for rr in recs]
            allh = np.concatenate(curves)
            ptoks = [[r["prompt_tokens"] for r in rr] for rr in recs]
            trunc_ok = all(max(p) - min(p) <= 3 for p in ptoks)
            diffs = np.concatenate([np.abs(np.diff(c)) for c in curves])
            jitter = float(np.median(diffs))
            reject_full = [float(np.mean([tester(lambda i, c=c: c[i - 1], k, m_star, tau, rng)["decision"] == "reject"
                                          for _ in range(runs)])) for c in curves]
            wrong = [r for rr in recs for r in rr if r["rank"] != 1]
            offs = [r["top1_offset"] for r in wrong if r["top1_offset"] is not None]
            secs = [r["seconds"] for rr in recs for r in rr]
            res = {
                "filler_per_slot": f,
                "prompt_tokens": int(np.median([p for pp in ptoks for p in pp])),
                "served_model": recs[0][0]["served_model"],
                "gate1_truncation_ok": trunc_ok,
                "mean_h": float(allh.mean()),
                "mean_h_per_instance": [float(c.mean()) for c in curves],
                "gate2_in_band": bool(0.2 <= allh.mean() <= 0.8),
                "frac_mid_values": float(np.mean((allh > 0.05) & (allh < 0.95))),
                "frac_not_in_top20": float(np.mean([not r["in_top20"] for rr in recs for r in rr])),
                "jitter_median": jitter,
                "frac_neighbour_jumps_ge_0.5": float(np.mean(diffs >= 0.5)),
                "tau_suggested": 3 * jitter,
                "gate3_tau_ok": bool(tau >= 3 * jitter),
                "tester_reject_rate_full_curves": reject_full,
                "broad_v": [bool(has_broad_v(c, eps, tau)) for c in curves],
                "broad_v_eps_0.1": [bool(has_broad_v(c, 0.1, tau)) for c in curves],
                "wrong": len(wrong),
                "wrong_top1_is_record_value": len(offs),
                "wrong_median_abs_offset": float(np.median(np.abs(offs))) if offs else None,
                "wrong_frac_offset_le_2": float(np.mean(np.abs(offs) <= 2)) if offs else None,
                "seconds_per_query_median": float(np.median(secs)),
                "curves": [[round(float(x), 6) for x in c] for c in curves],
            }
            mres["lengths"][str(L)] = res

        # Gate 4: repeat a few queries without the cache
        ok_L = [L for L in lengths if "mean_h" in mres["lengths"].get(str(L), {})]
        if ok_L:
            L = ok_L[0]
            inst = make_instance(k, filler_for_tokens(L, k), values, seed)
            diffs = []
            for i in rng.choice(np.arange(1, k + 1), size=5, replace=False):
                i = int(i)
                a = oracle.query(build_prompt(inst, i), inst["gold"][1], fresh=True)["h"]
                b = oracle.query(build_prompt(inst, i), inst["gold"][1], fresh=True)["h"]
                diffs.append(abs(a - b))
            mres["gate4_determinism_max_abs_diff"] = float(max(diffs))
        out["models"][model] = mres

    # ---------------- report ---------------- #
    print(f"\nPart 1 gates  (k={k}, {n_inst} instances per length, tau={tau}, m*={m_star})")
    hdr = (f"{'model':<12}{'target':>8}{'tokens':>8}{'s/query':>8}{'G1':>4}{'mean h':>8}{'G2':>4}"
           f"{'jitter':>8}{'jumps':>7}{'G3':>4}{'0<h<1':>7}{'reject(full)':>15}{'broadV':>8}")
    print(hdr)
    print("-" * len(hdr))
    for model, mres in out["models"].items():
        for L, r in mres["lengths"].items():
            name = model.split("/")[-1]
            if "error" in r:
                print(f"{name:<12}{L:>8}   ERROR: {r['error'][:70]}")
                continue
            rej = ",".join(f"{x:.2f}" for x in r["tester_reject_rate_full_curves"])
            bv = "".join("Y" if b else "." for b in r["broad_v"])
            print(f"{name:<12}{L:>8}{r['prompt_tokens']:>8}{r['seconds_per_query_median']:>8.2f}"
                  f"{'ok' if r['gate1_truncation_ok'] else 'NO':>4}{r['mean_h']:>8.2f}"
                  f"{'ok' if r['gate2_in_band'] else '--':>4}{r['jitter_median']:>8.4f}"
                  f"{r['frac_neighbour_jumps_ge_0.5']:>7.2f}{'ok' if r['gate3_tau_ok'] else 'NO':>4}"
                  f"{r['frac_mid_values']:>7.2f}{rej:>15}{bv:>8}")
        if "gate4_determinism_max_abs_diff" in mres:
            print(f"{'':<12}Gate 4 determinism: max |diff| over 5 repeated queries = "
                  f"{mres['gate4_determinism_max_abs_diff']:.2e}")
        served = {r.get("served_model") for r in mres["lengths"].values() if "served_model" in r}
        print(f"{'':<12}served model: {', '.join(sorted(s for s in served if s))}")
    print("\ncolumns: G1 truncation, G2 mean h in [0.2, 0.8], G3 tau >= 3*median jitter; "
          "jumps = share of neighbouring slots with |dh| >= 0.5;\n"
          "0<h<1 = share of h strictly between 0.05 and 0.95; reject(full) = tester rate on each "
          "fully queried curve; broadV = exact (eps, tau)-broad V per curve")

    print("\nWhen the gold value is not the top token:")
    for model, mres in out["models"].items():
        for L, r in mres["lengths"].items():
            if r.get("wrong"):
                print(f"  {model.split('/')[-1]:<10} {L:>7}: {r['wrong']} wrong; top token is another "
                      f"record's value in {r['wrong_top1_is_record_value']}; median |offset| = "
                      f"{r['wrong_median_abs_offset']}; within 2 slots: {r['wrong_frac_offset_le_2']}")

    path = save_results("part1", out)
    print(f"\nsaved to {path}")
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Part 1: gates on fully queried curves (PARCC LiteLLM)")
    ap.add_argument("--models", nargs="+", default=["parcc/Qwen", "parcc/GLM"])
    ap.add_argument("--lengths", nargs="+", type=int, default=[16000, 32000, 64000, 128000])
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.1)
    args = ap.parse_args()
    part1(models=args.models, lengths=args.lengths, n_inst=args.instances,
          workers=args.workers, tau=args.tau)


if __name__ == "__main__":
    main()
