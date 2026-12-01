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
from tester import tester, sample_size, has_broad_v, is_quasi_concave, find_v_triple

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


# ---------------------------------------------------------------------------
# Parts 2 and 3: tester on fresh instances, and the averaged curve
# ---------------------------------------------------------------------------

def wilson(k, n, z=1.96):
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(centre - half), float(centre + half))


def poisson_binomial_tail(probs, k):
    """P(X >= k) for X = sum of independent Bernoulli(probs)."""
    dist = np.zeros(len(probs) + 1)
    dist[0] = 1.0
    for p in probs:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= (1 - p)
    return float(dist[k:].sum())


def permutation_reject_rate(slots, values, tau, rng, runs=1000):
    """The tester's rejection rate if the same sampled values sat at the sampled slots in
    random order: same errors, no position. Uses only the values already queried."""
    values = np.asarray(values)
    hits = 0
    for _ in range(runs):
        hits += find_v_triple(slots, rng.permutation(values), tau) is not None
    return hits / runs


def binned_dip(slots, values, k=100, bins=5):
    """Deepest one-bin dip after averaging the sampled points in `bins` equal position
    bins: max over middle bin b of min(best bin to its left, best bin to its right) - bin b.
    With 5 bins each bin is 20 slots (eps = 0.2)."""
    slots = np.asarray(slots); values = np.asarray(values, dtype=float)
    idx = np.minimum((slots - 1) * bins // k, bins - 1)
    means = np.array([values[idx == b].mean() if np.any(idx == b) else np.nan for b in range(bins)])
    best = -1.0
    for b in range(1, bins - 1):
        left, right = np.nanmax(means[:b]), np.nanmax(means[b + 1:])
        if not np.isnan(means[b]):
            best = max(best, min(left, right) - means[b])
    return float(best), means


def dip_permutation_test(slots, values, rng, runs=1000, k=100, bins=5):
    """Is the binned dip deeper than the same values at random positions? Uses only the
    points already queried (tester sample + grid). Returns (dip, p-value, bin means)."""
    d, means = binned_dip(slots, values, k, bins)
    values = np.asarray(values, dtype=float)
    null = [binned_dip(slots, rng.permutation(values), k, bins)[0] for _ in range(runs)]
    p = (1 + sum(x >= d for x in null)) / (runs + 1)
    return d, float(p), means


def grid_shape(g, tau):
    """Classify an 11-point grid curve: V (has a V-triple), flat, primacy, recency, hump."""
    g = np.asarray(g)
    if find_v_triple(GRID, g, tau) is not None:
        return "V"
    if g.max() - g.min() < tau:
        return "flat"
    if all(g[i + 1] <= g[i] + tau for i in range(len(g) - 1)):
        return "primacy"
    if all(g[i + 1] >= g[i] - tau for i in range(len(g) - 1)):
        return "recency"
    return "hump"


def averaged_curve_broad_v(mean, lo, hi, tau, width=2):
    """Broad V on the averaged grid curve: groups of `width` consecutive grid points
    (2 points span >= 20 slots, i.e. eps = 0.2). on_means: the middle group's max mean is
    at least tau below both outer groups' min means. beyond_bars: in addition, the error
    bars do not overlap (middle upper-CI < outer lower-CI). Returns (beyond, on_means, best)."""
    G = len(mean)
    best = None
    beyond = on_means = False
    for a in range(0, G - 3 * width + 1):
        for b in range(a + width, G - 2 * width + 1):
            for c in range(b + width, G - width + 1):
                outer = list(range(a, a + width)) + list(range(c, c + width))
                mid = list(range(b, b + width))
                gap_bars = min(lo[i] for i in outer) - max(hi[i] for i in mid)
                gap_means = min(mean[i] for i in outer) - max(mean[i] for i in mid)
                if gap_means >= tau:
                    on_means = True
                if gap_means >= tau and gap_bars > 0:
                    beyond = True
                if best is None or gap_means > best["gap_means"]:
                    best = {"left": [GRID[i] for i in range(a, a + width)],
                            "middle": [GRID[i] for i in mid],
                            "right": [GRID[i] for i in range(c, c + width)],
                            "gap_means": float(gap_means), "gap_bars": float(gap_bars)}
    return beyond, on_means, best


def part2(backend="qwen", length=8000, n_instances=40, k=100, eps=0.2, tau=0.1, delta=0.05,
          seed_base=2000, oracle_kwargs=None, key_shared_digits=0, reuse=True,
          perm_runs=1000):
    """Parts 2 and 3 in one pass over fresh instances (seeds seed_base, seed_base+1, ...).

    Per instance: the tester's m random slots (with replacement) plus the 11 grid slots,
    queried together in DESCENDING slot order (so the Qwen oracle can reuse the prompt
    prefix). Saved after every instance; rerunning resumes from the cache.

    Part 2: rejection rate + Wilson interval, witnesses, and the permutation baseline
            (expected rejections if the same sampled values had no position structure).
    Part 3: averaged grid curve with 95% intervals, broad V beyond the error bars,
            per-instance grid shapes, and the 2x2 reading.
    """
    from oracle import CachedOracle, make_oracle

    m = sample_size(eps, delta)
    oracle = CachedOracle(make_oracle(backend, **(oracle_kwargs or {})))
    if reuse and hasattr(oracle.oracle, "reuse"):
        oracle.oracle.reuse = True
    nouns = oracle.allowed_nouns(task.NOUNS)
    cal = calibrate_filler(oracle, length, k, nouns, ksd=key_shared_digits)
    out_key = "part2" + (f"_ksd{key_shared_digits}" if key_shared_digits else "")
    sub = f"{backend}_{length}"
    log(f"Part 2+3 [{oracle.name}]  length {length} ({cal['tokens_actual']} tokens)  "
        f"N={n_instances}  m={m}  eps={eps}  tau={tau}  delta={delta}  reuse={reuse}")

    records, t_start = [], time.time()
    for j in range(n_instances):
        seed = seed_base + j
        inst = task.make_instance(seed, k, cal["n_filler"], nouns, key_shared_digits)
        rng = np.random.default_rng(seed)                 # tester's sample, fixed per seed
        t_slots = sorted(int(x) for x in rng.integers(1, k + 1, size=m))
        need = sorted(set(t_slots) | set(GRID), reverse=True)
        vals, n_new, t0 = {}, 0, time.time()
        for s in need:
            r = oracle.query(inst, s)
            vals[s] = r["h"]
            n_new += not r.get("cached")
        t_vals = [vals[s] for s in t_slots]
        w = find_v_triple(t_slots, t_vals, tau)
        p_null = permutation_reject_rate(t_slots, t_vals, tau, np.random.default_rng(seed + 10**6),
                                         perm_runs)
        g = [vals[s] for s in GRID]
        u_slots = sorted(vals)                             # every distinct slot queried
        dip, p_dip, bmeans = dip_permutation_test(u_slots, [vals[s] for s in u_slots],
                                                  np.random.default_rng(seed + 2 * 10**6),
                                                  perm_runs, k)
        rec = {"seed": seed, "gold_value": inst.gold_value,
               "tester_slots": t_slots, "tester_values": t_vals,
               "decision": "reject" if w else "accept",
               "witness": None if w is None else {"slots": list(w[0]), "values": list(w[1])},
               "errors_in_sample": int(sum(v < 0.5 for v in t_vals)),
               "perm_reject_rate": p_null, "grid": g, "grid_shape": grid_shape(g, tau),
               "bin_means_5": [round(float(x), 4) for x in bmeans], "binned_dip": dip,
               "binned_dip_p": p_dip,
               "queries_new": n_new, "seconds": time.time() - t0}
        records.append(rec)
        done = j + 1
        eta = (time.time() - t_start) / done * (n_instances - done) / 60
        log(f"  [{done:>2}/{n_instances}] seed {seed}: {rec['decision']:6s}"
            + (f" witness {tuple(rec['witness']['slots'])}" if w else " " * 22)
            + f"  errors {rec['errors_in_sample']:>2}/{m}  perm-baseline {p_null:.2f}"
            + f"  dip {max(dip, 0):.2f} (p={p_dip:.3f})"
            + f"  grid {rec['grid_shape']:7s}  {n_new} new queries, {rec['seconds'] / 60:.1f} min"
            + f"  (ETA {eta:.0f} min)")
        summary = summarize_part2(records, m, tau)
        save_nested(out_key, sub, {"backend": backend, "model": oracle.name, "length": length,
                                   "tokens": cal["tokens_actual"], "k": k, "eps": eps,
                                   "tau": tau, "delta": delta, "m": m, "seed_base": seed_base,
                                   "key_shared_digits": key_shared_digits,
                                   "summary": summary, "instances": records})
    print_part2(summary, out_key, sub)
    return summary


def summarize_part2(records, m, tau):
    N = len(records)
    rej = sum(r["decision"] == "reject" for r in records)
    lo, hi = wilson(rej, N)
    exp_null = float(sum(r["perm_reject_rate"] for r in records))
    p_more = poisson_binomial_tail([r["perm_reject_rate"] for r in records], rej)
    # witnesses: three rejections with the largest gap
    wit = []
    for r in records:
        if r["witness"]:
            a, b, c = r["witness"]["values"]
            wit.append({"seed": r["seed"], "slots": r["witness"]["slots"],
                        "values": [round(x, 4) for x in r["witness"]["values"]],
                        "gap": round(min(a, c) - b, 4)})
    wit.sort(key=lambda x: -x["gap"])
    # Part 3: averaged grid curve
    G = np.array([r["grid"] for r in records])
    mean = G.mean(0)
    sd = G.std(0, ddof=1) if N > 1 else np.zeros(len(GRID))
    half = 1.96 * sd / np.sqrt(N) if N > 1 else np.ones(len(GRID))
    lo_c, hi_c = mean - half, mean + half
    beyond, on_means, best = averaged_curve_broad_v(mean, lo_c, hi_c, tau)
    shapes = {}
    for r in records:
        shapes[r["grid_shape"]] = shapes.get(r["grid_shape"], 0) + 1
    n_sig = sum(r["binned_dip_p"] < 0.05 for r in records)
    sig_lo, sig_hi = wilson(n_sig, N)
    p_sig = poisson_binomial_tail([0.05] * N, n_sig)    # vs 5% false positives
    many = p_sig < 0.05                        # more instances with a dip than chance gives
    cell = {(True, True): "1: lost in the middle in individual inputs",
            (True, False): "2: averaged dip is a mixture effect",
            (False, True): "3: individual dips that cancel in the average",
            (False, False): "4: no effect at this length"}[(bool(beyond), bool(many))]
    return {"N": N, "rejections": rej, "rate": rej / N if N else None,
            "wilson95": [lo, hi], "perm_expected_rejections": exp_null,
            "perm_expected_rate": exp_null / N if N else None,
            "p_rejections_beyond_baseline": p_more,
            "witnesses_top3": wit[:3],
            "grid": GRID, "grid_mean": mean.tolist(), "grid_ci95": [lo_c.tolist(), hi_c.tolist()],
            "averaged_broad_v_beyond_bars": bool(beyond), "averaged_broad_v_on_means": bool(on_means),
            "averaged_deepest_dip": best, "grid_shapes": shapes,
            "rejections_beyond_baseline": bool(p_more < 0.05),
            "dip_significant": n_sig, "dip_significant_wilson95": [sig_lo, sig_hi],
            "p_dip_count_vs_chance": p_sig, "individual_dips_beyond_chance": bool(many),
            "two_by_two": cell}


def print_part2(sm, out_key, sub):
    log("\n  Part 2")
    log(f"    rejected {sm['rejections']}/{sm['N']} = {sm['rate']:.0%}  "
        f"(95% Wilson {sm['wilson95'][0]:.0%}-{sm['wilson95'][1]:.0%})")
    log(f"    permutation baseline (same sampled values, no position): "
        f"{sm['perm_expected_rejections']:.1f} expected = {sm['perm_expected_rate']:.0%};  "
        f"P(>= observed | baseline) = {sm['p_rejections_beyond_baseline']:.3f}")
    for w in sm["witnesses_top3"]:
        log(f"    witness seed {w['seed']}: slots {tuple(w['slots'])}  h {tuple(w['values'])}  gap {w['gap']}")
    log(f"    instances with a positional dip (5 bins of 20 slots, permutation p < 0.05): "
        f"{sm['dip_significant']}/{sm['N']}  (95% Wilson "
        f"{sm['dip_significant_wilson95'][0]:.0%}-{sm['dip_significant_wilson95'][1]:.0%}; "
        f"chance alone gives 5%, P = {sm['p_dip_count_vs_chance']:.3g})")
    log("\n  Part 3")
    lo, hi = sm["grid_ci95"]
    for s, mu, a, b in zip(sm["grid"], sm["grid_mean"], lo, hi):
        log(f"    slot {s:>3}: mean h {mu:.3f}  [{a:.3f}, {b:.3f}]")
    d = sm["averaged_deepest_dip"]
    log(f"    deepest dip on means: left {d['left']} middle {d['middle']} right {d['right']}  "
        f"gap {d['gap_means']:.3f} (beyond bars: {d['gap_bars']:.3f})")
    log(f"    averaged broad V: on means {sm['averaged_broad_v_on_means']}, "
        f"beyond error bars {sm['averaged_broad_v_beyond_bars']}")
    log(f"    per-instance grid shapes: {sm['grid_shapes']}")
    log(f"    2x2 cell: {sm['two_by_two']}  (individual axis = instances with a positional dip "
        f"beyond chance; averaged axis = broad V beyond error bars)")
    log(f"    results -> {RESULTS_FILE}[{out_key!r}][{sub!r}]")



def main():
    import argparse
    p = argparse.ArgumentParser(description="Lost-in-the-Middle walkthrough")
    p.add_argument("part", nargs="?", default="part0",
                   choices=["part0", "part1", "timing", "part2"])
    p.add_argument("--backend", default="qwen", choices=["qwen", "gemma", "fake"])
    p.add_argument("--lengths", type=int, nargs="+", default=[2000, 4000, 8000, 16000])
    p.add_argument("--jitter-length", type=int, default=None)
    p.add_argument("--quick", action="store_true", help="small smoke test")
    p.add_argument("--n", type=int, default=None,
                   help="timing: queries per length (default 5); part2: instances (default 40)")
    p.add_argument("--length", type=int, default=8000, help="part2: context length")
    p.add_argument("--warm", action="store_true",
                   help="gemma: let Ollama reuse its prompt cache (faster, ~0.02 numeric noise)")
    p.add_argument("--no-reuse", action="store_true", help="qwen: do not reuse the prompt prefix")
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
            longest = a.length if a.part == "part2" else max(a.lengths)
            kw["num_ctx"] = int(np.ceil((1.25 * longest + 512) / 2048) * 2048)
        if a.warm and a.backend == "gemma":
            kw["cold"] = False
        if a.part == "part2":
            tau = a.tau if a.tau is not None else 0.1
            part2(a.backend, length=a.length, n_instances=a.n or 40, tau=tau, oracle_kwargs=kw,
                  key_shared_digits=a.key_shared_digits, reuse=not a.no_reuse)
            return
        if a.part == "timing":
            timing(a.backend, lengths=tuple(a.lengths), n=a.n or 5, oracle_kwargs=kw,
                   key_shared_digits=a.key_shared_digits)
            return
        part1(a.backend, lengths=tuple(a.lengths), jitter_length=a.jitter_length,
              quick=a.quick, oracle_kwargs=kw, tau_override=a.tau,
              key_shared_digits=a.key_shared_digits)


if __name__ == "__main__":
    main()
