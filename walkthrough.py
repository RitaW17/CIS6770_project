"""Lost-in-the-Middle final project: walkthrough, one function per part.

Run:
  python walkthrough.py part0
  python walkthrough.py part1 --backend qwen  --quick     # smoke test, a few minutes
  python walkthrough.py part1 --backend qwen
  python walkthrough.py part1 --backend gemma --quick
  python walkthrough.py part1 --backend gemma
Every number printed is also written to results.json. Model queries are cached in cache/.
"""

import json
import time

import numpy as np

import curves
import task
from tester import tester, sample_size, has_broad_v, is_quasi_concave

RESULTS_FILE = "results.json"


def save_results(key, value):
    try:
        with open(RESULTS_FILE) as f:
            results = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        results = {}
    results[key] = value
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)


def rejection_rate(h, k, m, tau, runs, rng):
    """Run the tester `runs` times on a fixed planted curve; return the fraction rejected."""
    h_fn = lambda i: h[i - 1]
    rejects = sum(tester(h_fn, k, m, tau, rng)["decision"] == "reject" for _ in range(runs))
    return rejects / runs


def part0(k=100, tau=0.1, eps=0.2, delta=0.05, budgets=(5, 10, 21, 40), runs=1000, seed=0):
    """Part 0: validate the tester on planted curves (no model)."""
    rng = np.random.default_rng(seed)
    m_star = sample_size(eps, delta)
    print(f"Part 0  k={k}  tau={tau}  eps={eps}  delta={delta}  "
          f"m*=ceil(ln(3/delta)/eps)={m_star}  runs={runs}\n")

    # Ground truth from the full curves (exact, no sampling)
    table = {}
    header = f"{'Curve':<22}{'quasi-conc.':>12}{'broad V':>9}" + "".join(f"{'m='+str(m):>9}" for m in budgets)
    print(header)
    print("-" * len(header))
    for name, make in curves.PLANTED.items():
        h = make(k)
        qc = is_quasi_concave(h, tau)
        bv = has_broad_v(h, eps, tau)
        rates = {m: rejection_rate(h, k, m, tau, runs, rng) for m in budgets}
        table[name] = {"quasi_concave": qc, "broad_v": bv, "reject_rate": rates}
        print(f"{name:<22}{str(qc):>12}{str(bv):>9}" + "".join(f"{rates[m]:>9.3f}" for m in budgets))

    # Mixture: test each kind of instance, then their average
    a, b = curves.mixture_parts(k)
    avg = curves.mixture_average(k)
    mix = {}
    for name, h in [("Mixture: instance A", a), ("Mixture: instance B", b), ("Mixture: average", avg)]:
        qc = is_quasi_concave(h, tau)
        bv = has_broad_v(h, eps, tau)
        rates = {m: rejection_rate(h, k, m, tau, runs, rng) for m in budgets}
        mix[name] = {"quasi_concave": qc, "broad_v": bv, "reject_rate": rates}
        print(f"{name:<22}{str(qc):>12}{str(bv):>9}" + "".join(f"{rates[m]:>9.3f}" for m in budgets))
    table.update(mix)

    # Extra facts used in the report
    jag = curves.jagged_flat(k)
    jag_info = {
        "range": float(jag.max() - jag.min()),
        "median_abs_neighbour_diff": float(np.median(np.abs(np.diff(jag)))),
    }
    narrow_theory = 1 - (1 - 1 / k) ** m_star          # P(slot 50 is sampled)
    mix_avg_broad_03 = has_broad_v(avg, 0.3, 0.3 - 1e-9)  # Exercise 4a: (0.3, 0.3)-broad V
    print(f"\nNarrow V, theory at m={m_star}: P(slot 50 sampled) = 1-(1-1/k)^m = {narrow_theory:.3f}")
    print(f"Jagged flat: range = {jag_info['range']:.3f}, "
          f"median |h(i+1)-h(i)| = {jag_info['median_abs_neighbour_diff']:.3f}")
    print(f"Mixture average has a (0.3, 0.3)-broad V: {mix_avg_broad_03}")

    # Checks against the expected behaviour in the handout
    checks = {
        "one-sided: Flat/Primacy/Recency/Hump never reject at any m": all(
            table[n]["reject_rate"][m] == 0.0 for n in ["Flat", "Primacy", "Recency", "Hump"] for m in budgets),
        f"Broad V rejects >= 0.95 at m={m_star}": table["Broad V"]["reject_rate"][m_star] >= 0.95,
        f"Narrow V near {narrow_theory:.2f} at m={m_star}": abs(table["Narrow V"]["reject_rate"][m_star] - narrow_theory) < 0.04,
        "Mixture instances never reject": all(
            table[n]["reject_rate"][m] == 0.0 for n in ["Mixture: instance A", "Mixture: instance B"] for m in budgets),
        "Mixture average has a broad V": table["Mixture: average"]["broad_v"],
    }
    print("\nChecks")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    save_results("part0", {
        "params": {"k": k, "tau": tau, "eps": eps, "delta": delta, "m_star": m_star,
                   "budgets": list(budgets), "runs": runs, "seed": seed},
        "table": {n: {**v, "reject_rate": {str(m): r for m, r in v["reject_rate"].items()}}
                  for n, v in table.items()},
        "narrow_v_theory": narrow_theory,
        "jagged_flat": jag_info,
        "mixture_average_is_03_03_broad_v": mix_avg_broad_03,
        "checks": checks,
    })
    return table


# ---------------------------------------------------------------------------
# Part 1: gates
# ---------------------------------------------------------------------------

GRID = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def save_nested(key, sub, value):
    """results[key][sub] = value, keeping the other entries under key."""
    try:
        with open(RESULTS_FILE) as f:
            results = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        results = {}
    results.setdefault(key, {})[sub] = value
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)


def log(msg):
    print(msg, flush=True)


def rolling_median(h, window):
    """Centered rolling median; the window shrinks at the ends."""
    half = window // 2
    return np.array([np.median(h[max(0, i - half): i + half + 1]) for i in range(len(h))])


def calibrate_filler(oracle, target_tokens, k, nouns, probe_seed=999, ksd=0):
    """Average filler sentences per slot that gives about target_tokens.
    Prompt length is linear in the number of filler sentences, so two probes suffice."""
    c0 = oracle.count_tokens(task.make_instance(probe_seed, k, 0, nouns, ksd), 1)
    c2 = oracle.count_tokens(task.make_instance(probe_seed, k, 2, nouns, ksd), 1)
    per_sentence = (c2 - c0) / (2 * k)
    n = max(0.0, (target_tokens - c0) / (k * per_sentence))
    n = round(n, 3)
    actual = oracle.count_tokens(task.make_instance(probe_seed, k, n, nouns, ksd), 1)
    return {"n_filler": n, "tokens_no_filler": c0, "tokens_per_sentence": per_sentence,
            "tokens_actual": actual}


def query_grid(oracle, inst, slots, label=""):
    """Query h at the given slots; returns values and the per-query records."""
    values, records = [], []
    for t, s in enumerate(slots):
        r = oracle.query(inst, s)
        values.append(r["h"])
        records.append({"slot": s, **{k: v for k, v in r.items()
                                      if k in ("h", "h_parts", "h_upper", "gold_in_topk",
                                               "n_tokens", "seconds", "cached", "top_token",
                                               "answer")}})
        if not r.get("cached"):
            ans = r.get("answer")
            mark = "" if ans is None else ("" if inst.gold_value in ans else "  WRONG")
            if ans is not None and inst.gold_value in ans and r["h"] < 0.1:
                mark = "  INCONSISTENT (correct answer but h < 0.1)"
            log(f"    {label} slot {s:>3}: h={r['h']:.4f}  answer={ans!r}{mark}  "
                f"({r['seconds']:.1f}s, {r['n_tokens']} tok)  [{t + 1}/{len(slots)}]")
    return values, records


def part1(backend="qwen", lengths=(2000, 4000, 8000, 16000), k=100, tau_min=0.1, eps=0.2,
          delta=0.05, n_floor=3, n_jitter=3, jitter_length=None, quick=False,
          oracle_kwargs=None, seed_base=1000, tester_runs=1000, tau_override=None,
          key_shared_digits=0):
    """Part 1: run the four gates for one backend ("qwen", "gemma" or "fake").

    Gate 1  Truncation      every token reaches the model
    Gate 2  Floor/ceiling   mean h over slots in [0.2, 0.8] at some lengths
    Gate 3  Jitter          tau >= 3 x median |h(i+1) - h(i)|, checked against the tester
    Gate 4  Determinism     the same query twice gives the same value

    Also records the time per query at each length (to size N for Parts 2-6).
    """
    from oracle import CachedOracle, make_oracle

    out_key = ("part1_quick" if quick else "part1") + (f"_ksd{key_shared_digits}" if key_shared_digits else "")
    if quick:
        lengths, n_floor, n_jitter = lengths[:1], 1, 1
    grid = GRID[::5] if quick else GRID                   # quick: slots 1, 50, 100
    jitter_slots = list(range(1, k + 1, 10)) if quick else list(range(1, k + 1))
    m = sample_size(eps, delta)
    rng = np.random.default_rng(seed_base)

    log(f"Part 1 [{backend}]  lengths={list(lengths)}  k={k}  quick={quick}  "
        f"key_shared_digits={key_shared_digits}")
    oracle = CachedOracle(make_oracle(backend, **(oracle_kwargs or {})))
    log(f"  model: {oracle.name}")

    # Values must be single tokens for this model's tokenizer
    nouns = oracle.allowed_nouns(task.NOUNS)
    log(f"  single-token nouns: {len(nouns)} of {len(task.NOUNS)}")
    if len(nouns) < k:
        raise RuntimeError(f"only {len(nouns)} single-token nouns; need {k}")

    res = {"backend": backend, "model": oracle.name, "k": k, "eps": eps, "delta": delta,
           "key_shared_digits": key_shared_digits,
           "m": m, "n_nouns": len(nouns), "lengths": {}}

    # ---- calibrate filler per length --------------------------------------------
    log("\n  Calibrating filler per length")
    cal = {}
    for L in lengths:
        cal[L] = calibrate_filler(oracle, L, k, nouns, ksd=key_shared_digits)
        log(f"    target {L:>6}: n_filler={cal[L]['n_filler']:.3f} "
            f"-> {cal[L]['tokens_actual']} tokens")

    # ---- Gate 1: truncation -------------------------------------------------------
    log("\n  Gate 1: truncation")
    gate1 = {}
    for L in lengths:
        inst = task.make_instance(seed_base, k, cal[L]["n_filler"], nouns, key_shared_digits)
        expected = oracle.count_tokens(inst, 50)
        if backend == "gemma":
            # cold call (unique first line) so nothing is read from Ollama's cache
            r = oracle.oracle.query(inst, 50, nonce=f"gate1-{L}-{time.time()}")
            seen, num_ctx = r["n_tokens"], r["num_ctx"]
            ok = 0 < seen < 0.95 * num_ctx
            gate1[L] = {"tokens_reported": seen, "num_ctx": num_ctx,
                        "cached_tokens": r.get("cached_tokens"),
                        "chars": len(oracle.prompt_text(inst, 50)), "pass": ok}
            log(f"    {L:>6}: Ollama saw {seen} tokens, num_ctx={num_ctx}  "
                f"{'PASS' if ok else 'FAIL'}")
        else:
            r = oracle.query(inst, 50, use_cache=False)
            window = getattr(oracle.oracle, "WINDOW", None)
            ok = (r["tokens_fed"] == r["n_tokens"] == expected
                  and (window is None or expected < window))
            gate1[L] = {"tokens_prompt": expected, "tokens_fed": r["tokens_fed"],
                        "window": window, "pass": ok}
            log(f"    {L:>6}: fed {r['tokens_fed']} of {expected} tokens (window {window})  "
                f"{'PASS' if ok else 'FAIL'}")
    if backend == "gemma":
        # Truncation would cap the count below what the prompt holds. Compare Ollama's count
        # with the calibration's linear model: tokens = no-filler tokens + per-sentence x k x n.
        # (Tokens per character is NOT constant across lengths: keys are digit-heavy and
        # filler is plain English, so that ratio falls as filler grows.)
        for L in lengths:
            c = cal[L]
            pred = c["tokens_no_filler"] + c["tokens_per_sentence"] * k * c["n_filler"]
            dev = (gate1[L]["tokens_reported"] - pred) / pred
            gate1[L]["tokens_predicted"] = pred
            # truncation only lowers the count, and by a lot; instances differ by a few %
            gate1[L]["pass"] = gate1[L]["pass"] and dev > -0.10
            log(f"    {L:>6}: predicted {pred:.0f} tokens, deviation {100 * dev:+.1f}%  "
                f"{'PASS' if gate1[L]['pass'] else 'FAIL'}")

    # ---- Gate 2: floor / ceiling + timing ------------------------------------
    log("\n  Gate 2: floor / ceiling (mean h over the grid)")
    gate2 = {}
    for L in lengths:
        per_inst, times, missing, wrong, inconsistent = [], [], 0, 0, 0
        n_calls = 0
        for j in range(n_floor):
            inst = task.make_instance(seed_base + j, k, cal[L]["n_filler"], nouns, key_shared_digits)
            vals, recs = query_grid(oracle, inst, grid, label=f"{L} inst{j}")
            per_inst.append(float(np.mean(vals)))
            times += [x["seconds"] for x in recs if not x["cached"]]
            missing += sum(1 for x in recs if not x.get("gold_in_topk", True))
            wrong += sum(1 for x in recs if x.get("answer") is not None
                         and inst.gold_value not in x["answer"])
            inconsistent += sum(1 for x in recs if x.get("answer") is not None
                                and inst.gold_value in x["answer"] and x["h"] < 0.1)
            n_calls += len(recs)
        mean_h = float(np.mean(per_inst))
        ok = 0.2 <= mean_h <= 0.8
        gate2[L] = {"mean_h": mean_h, "mean_h_per_instance": per_inst,
                    "seconds_per_query_median": float(np.median(times)) if times else None,
                    "gold_not_in_topk_fraction": missing / n_calls,
                    "wrong_answer_fraction": wrong / n_calls,
                    "inconsistent": inconsistent, "pass": ok}
        log(f"    {L:>6}: mean h = {mean_h:.3f} {['%.3f' % x for x in per_inst]}  "
            f"{'PASS' if ok else 'FAIL (floor)' if mean_h < 0.2 else 'FAIL (ceiling)'}"
            + (f"   median {np.median(times):.2f}s/query" if times else "")
            + f"   wrong answers {wrong}/{n_calls}"
            + (f"   INCONSISTENT {inconsistent}" if inconsistent else ""))

    # ---- choose the length for gates 3 and 4 --------------------------------
    if jitter_length is None:
        passing = [L for L in lengths if gate2[L]["pass"]]
        if 8000 in passing:
            jitter_length = 8000
        else:
            pool = passing or list(lengths)
            jitter_length = min(pool, key=lambda L: abs(gate2[L]["mean_h"] - 0.5))
    if jitter_length not in cal:
        cal[jitter_length] = calibrate_filler(oracle, jitter_length, k, nouns, ksd=key_shared_digits)
    nf = cal[jitter_length]["n_filler"]
    log(f"\n  Using length {jitter_length} for gates 3 and 4")

    # ---- Gate 3: jitter -------------------------------------------------------
    log(f"\n  Gate 3: jitter ({n_jitter} instances x {len(jitter_slots)} slots)")
    curves_full = []
    for j in range(n_jitter):
        inst = task.make_instance(seed_base + j, k, nf, nouns, key_shared_digits)
        vals, _ = query_grid(oracle, inst, jitter_slots, label=f"jitter inst{j}")
        curves_full.append(vals)
    diffs = [np.abs(np.diff(c)) for c in curves_full]
    med = float(np.median(np.concatenate(diffs)))
    tau = round(max(tau_min, 3 * med), 3) if tau_override is None else float(tau_override)
    per_curve = []
    for c, d in zip(curves_full, diffs):
        h = np.array(c)
        if len(h) == k:
            h_fn = lambda i, h=h: h[i - 1]
            rej = np.mean([tester(h_fn, k, m, tau, rng)["decision"] == "reject"
                           for _ in range(tester_runs)])
            bv = bool(has_broad_v(h, eps, tau))
            qc = bool(is_quasi_concave(h, tau))
        else:
            rej, bv, qc = None, None, None
        per_curve.append({"range": float(h.max() - h.min()),
                          "median_abs_diff": float(np.median(d)),
                          "p90_abs_diff": float(np.percentile(d, 90)),
                          "offline_reject_rate": None if rej is None else float(rej),
                          "has_broad_v": bv, "no_v_triple": qc})
    # Jitter check. Separate jaggedness from shape: smooth each curve with a rolling
    # median (window 9), keep the residual, and put it on a flat line. A flat-but-jagged
    # curve has no dip, so the tester should almost never reject it. A real dip in the
    # curve is removed by this construction and does not count as jitter.
    tau_safe, null_rates = None, None
    if all(len(c) == k for c in curves_full):
        nulls = [0.5 + (np.array(c) - rolling_median(np.array(c), 9)) for c in curves_full]

        def null_reject(t, runs):
            return [float(np.mean([tester(lambda i, h=h: h[i - 1], k, m, t, rng)["decision"]
                                   == "reject" for _ in range(runs)])) for h in nulls]

        for t in np.arange(tau, 0.61, 0.01):
            t = round(float(t), 3)
            if max(null_reject(t, 200)) <= 0.05:
                tau_safe = t
                break
        null_rates = null_reject(tau, tester_runs)
        for pc, r in zip(per_curve, null_rates):
            pc["jitter_only_reject_rate"] = r
    gate3 = {"length": jitter_length, "median_abs_neighbour_diff": med,
             "tau_rule": tau, "tau_jitter_safe": tau_safe, "per_curve": per_curve,
             "curves": curves_full, "slots": jitter_slots,
             "pass": tau_safe is not None and tau_safe <= tau}
    log(f"    median |h(i+1)-h(i)| = {med:.4f}  ->  tau = "
        + (f"max({tau_min}, 3 x median) = {tau}" if tau_override is None else f"{tau} (set by --tau)"))
    for j, pc in enumerate(per_curve):
        log(f"    inst{j}: range {pc['range']:.3f}  median|d| {pc['median_abs_diff']:.4f}  "
            f"p90|d| {pc['p90_abs_diff']:.4f}  broad V: {pc['has_broad_v']}  "
            f"reject rate: curve {pc['offline_reject_rate']}, "
            f"jitter only {pc.get('jitter_only_reject_rate')}")
    if tau_safe is not None and tau_safe > tau:
        log(f"    WARNING: at tau={tau} a flat curve with this jitter is rejected > 5% of the "
            f"time. Smallest jitter-safe tau = {tau_safe}; consider --tau {tau_safe}.")

    # ---- Gate 4: determinism ------------------------------------------------
    log("\n  Gate 4: determinism (same query twice, no cache)")
    det = []
    for j in range(1 if quick else 2):
        inst = task.make_instance(seed_base + j, k, nf, nouns, key_shared_digits)
        for s in ([50] if quick else [10, 50, 90]):
            a = oracle.query(inst, s, use_cache=False)["h"]
            b = oracle.query(inst, s, use_cache=False)["h"]
            det.append({"instance": j, "slot": s, "h1": a, "h2": b, "abs_diff": abs(a - b)})
    max_diff = max(d["abs_diff"] for d in det)
    gate4 = {"pairs": det, "max_abs_diff": max_diff, "bitwise_identical": max_diff == 0.0,
             "pass": max_diff <= tau / 100}
    log(f"    max |h1 - h2| = {max_diff:.2e}  "
        f"({'identical' if max_diff == 0 else 'differs'})  "
        f"{'PASS' if gate4['pass'] else 'FAIL'}")

    # ---- summary -------------------------------------------------------------
    timing = {}
    for L in lengths:
        sec = gate2[L]["seconds_per_query_median"]
        timing[L] = {"tokens": cal[L]["tokens_actual"], "seconds_per_query": sec,
                     "est_minutes_parts2_3_N40": None if sec is None else sec * 40 * (m + 11) / 60}
    res.update({"calibration": {str(L): v for L, v in cal.items()},
                "gate1_truncation": {str(L): v for L, v in gate1.items()},
                "gate2_floor_ceiling": {str(L): v for L, v in gate2.items()},
                "gate3_jitter": gate3, "gate4_determinism": gate4,
                "timing": {str(L): v for L, v in timing.items()},
                "tau": tau, "model_calls": oracle.n_model_calls})
    save_nested(out_key, backend, res)

    log("\n  Summary")
    log(f"    {'length':>7} {'tokens':>7} {'s/query':>8} {'mean h':>7} {'G1':>5} {'G2':>5} "
        f"{'Parts 2-3, N=40':>16}")
    for L in lengths:
        t = timing[L]
        log(f"    {L:>7} {t['tokens']:>7} "
            f"{(t['seconds_per_query'] or 0):>8.2f} {gate2[L]['mean_h']:>7.3f} "
            f"{'PASS' if gate1[L]['pass'] else 'FAIL':>5} {'PASS' if gate2[L]['pass'] else 'FAIL':>5} "
            f"{(t['est_minutes_parts2_3_N40'] or 0):>12.0f} min")
    log(f"    Gate 3 (length {jitter_length}): tau = {tau}"
        + (f", jitter-safe tau = {tau_safe}" if tau_safe is not None else "")
        + f"  {'PASS' if gate3['pass'] else 'CHECK'}")
    log(f"    Gate 4: max diff {max_diff:.2e}  {'PASS' if gate4['pass'] else 'FAIL'}")
    log(f"    model calls this run: {oracle.n_model_calls}   results -> {RESULTS_FILE}[{out_key!r}][{backend!r}]")
    return res


def timing(backend="qwen", lengths=(8000,), n=5, k=100, oracle_kwargs=None, seed_base=5000,
           key_shared_digits=0):
    """Time uncached queries at each length, one model at a time.

    The first query is a warm-up (model load, compilation) and is not counted. Every timed
    query uses a fresh instance and slot and bypasses the cache, so nothing is reused.
    Prints the median and range, and what Parts 2-3 and full curves would cost.
    """
    from oracle import CachedOracle, make_oracle
    oracle = CachedOracle(make_oracle(backend, **(oracle_kwargs or {})))
    nouns = oracle.allowed_nouns(task.NOUNS)
    rng = np.random.default_rng(seed_base)
    m = sample_size(0.2, 0.05)
    log(f"Timing [{oracle.name}]  {n} queries per length (+1 warm-up), no cache")
    out = {}
    for L in lengths:
        cal = calibrate_filler(oracle, L, k, nouns, ksd=key_shared_digits)
        warm = task.make_instance(seed_base, k, cal["n_filler"], nouns, key_shared_digits)
        oracle.query(warm, 50, use_cache=False)
        secs = []
        for j in range(n):
            inst = task.make_instance(seed_base + 1 + j, k, cal["n_filler"], nouns, key_shared_digits)
            slot = int(rng.integers(1, k + 1))
            t0 = time.perf_counter()
            oracle.query(inst, slot, use_cache=False)
            secs.append(time.perf_counter() - t0)
            log(f"    {L:>6} query {j + 1}/{n}: slot {slot:>3}  {secs[-1]:.1f}s")
        med = float(np.median(secs))
        out[str(L)] = {"tokens": cal["tokens_actual"], "seconds": secs, "median": med}
        log(f"  {L:>6} ({cal['tokens_actual']} tokens): median {med:.1f}s, "
            f"range {min(secs):.1f}-{max(secs):.1f}s")
    log("\n  Estimated wall-clock (median seconds x queries):")
    log(f"    {'length':>7} {'1 instance, tester (21)':>24} {'N=40, Parts 2-3':>16} "
        f"{'1 full curve (100)':>19} {'10 full curves':>15}")
    for L, v in out.items():
        sec = v["median"]
        log(f"    {L:>7} {sec * m / 60:>21.1f} min {sec * 40 * (m + 11) / 3600:>13.1f} h "
            f"{sec * k / 60:>16.1f} min {sec * k * 10 / 3600:>12.1f} h")
    save_nested("timing", backend, out)
    return out


def main():
    import argparse
    p = argparse.ArgumentParser(description="Lost-in-the-Middle walkthrough")
    p.add_argument("part", nargs="?", default="part0", choices=["part0", "part1", "timing"])
    p.add_argument("--backend", default="qwen", choices=["qwen", "gemma", "fake"])
    p.add_argument("--lengths", type=int, nargs="+", default=[2000, 4000, 8000, 16000])
    p.add_argument("--jitter-length", type=int, default=None)
    p.add_argument("--quick", action="store_true", help="small smoke test")
    p.add_argument("--n", type=int, default=5, help="timing: queries per length")
    p.add_argument("--model", default=None,
                   help="qwen: MLX repo (default Qwen/Qwen3-1.7B-MLX-bf16); "
                        "gemma: Ollama model (default gemma3:4b)")
    p.add_argument("--num-ctx", type=int, default=None, help="gemma: Ollama num_ctx")
    p.add_argument("--key-shared-digits", type=int, default=0,
                   help="all keys share their first d digits (harder task; use if h is near 1)")
    p.add_argument("--tau", type=float, default=None,
                   help="set tau directly instead of max(0.1, 3 x median jitter)")
    a = p.parse_args()
    if a.part == "part0":
        part0()
    else:
        kw = {}
        if a.model:
            kw["repo" if a.backend == "qwen" else "model"] = a.model
        if a.num_ctx and a.backend == "gemma":
            kw["num_ctx"] = a.num_ctx
        if a.backend == "gemma" and "num_ctx" not in kw:
            kw["num_ctx"] = int(np.ceil((1.25 * max(a.lengths) + 512) / 2048) * 2048)
        if a.part == "timing":
            timing(a.backend, lengths=tuple(a.lengths), n=a.n, oracle_kwargs=kw,
                   key_shared_digits=a.key_shared_digits)
            return
        part1(a.backend, lengths=tuple(a.lengths), jitter_length=a.jitter_length,
              quick=a.quick, oracle_kwargs=kw, tau_override=a.tau,
              key_shared_digits=a.key_shared_digits)


if __name__ == "__main__":
    main()
