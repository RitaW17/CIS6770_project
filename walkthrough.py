"""Lost-in-the-Middle final project: walkthrough, one function per part.

Run:  python walkthrough.py
Every number printed is also written to results.json.
"""

import json
import numpy as np

import curves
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


if __name__ == "__main__":
    part0()
