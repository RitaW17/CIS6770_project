"""Shared analysis helpers for Parts 2-6 (no model calls)."""

import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from binned_tester import binned_decision
from paths import RESULTS


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - w), min(1.0, c + w)


def robust_v(means, ses, tau, z=2.0):
    """Best V-triple of the block means after moving every block z standard errors
    against the V (outer blocks down, middle block up). Returns (margin, (i, j, l)).
    margin >= tau/2 means the rejection survives the sampling noise of exactly the
    blocks that make up the witness; noisy blocks elsewhere do not matter."""
    m = np.asarray(means, dtype=float)
    s = np.nan_to_num(np.asarray(ses, dtype=float), nan=0.0)
    best, arg = -np.inf, None
    for i, j, l in combinations(range(len(m)), 3):
        g = min(m[i] - z * s[i], m[l] - z * s[l]) - (m[j] + z * s[j])
        if g > best:
            best, arg = g, (i, j, l)
    return float(best), arg


def classify(means, tau):
    """Shape of a block curve: V (binned tester rejects), flat, primacy, recency or hump."""
    m = np.asarray(means, dtype=float)
    if binned_decision(list(m), tau)[0] == "reject":
        return "V"
    if m.max() - m.min() < tau / 2:
        return "flat"
    p, B = int(np.argmax(m)), len(m)
    if p < 0.3 * B:
        return "primacy"
    if p >= 0.7 * B:
        return "recency"
    return "hump"


def part2_path(model, fill, seeds=None, tag=""):
    name = f"part2_{model.replace('/', '_')}_fill{fill}"
    if seeds:
        name += "_seeds" + "-".join(map(str, seeds))
    if tag:
        name += "_" + tag
    return RESULTS / "part2" / f"{name}.json"


def suffix(tag):
    return f"_{tag}" if tag else ""


def load_json(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"missing {path}: run the part that writes it first")
    return json.loads(path.read_text())


def block_curve_summary(instances, tau, z=2.0):
    """Per-instance decisions and the averaged curve, from Part 2 instance records."""
    rows = []
    for i in instances:
        margin, trip = robust_v(i["block_means"], i["block_se"], tau, z)
        rows.append({"seed": i["seed"], "gold": i["gold"][1], "mean_h": i["mean_h"],
                     "block_means": i["block_means"], "max_se": i["max_se"],
                     "decision": i["decision"], "shape": classify(i["block_means"], tau),
                     "robust_margin": margin, "robust_triple": trip,
                     "robust_reject": i["decision"] == "reject" and margin >= tau / 2})
    M = np.array([r["block_means"] for r in rows])
    avg = M.mean(axis=0)
    se = M.std(axis=0, ddof=1) / math.sqrt(len(M)) if len(M) > 1 else np.zeros(M.shape[1])
    dec, wit = binned_decision(list(avg), tau)
    margin, trip = robust_v(avg, se, tau, z)
    return rows, {"block_means": [float(x) for x in avg], "block_se": [float(x) for x in se],
                  "decision": dec, "witness": None if wit is None else [int(x) for x in wit[0]],
                  "robust_margin": margin, "robust_triple": trip,
                  "robust_reject": dec == "reject" and margin >= tau / 2}
