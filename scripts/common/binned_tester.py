"""Binned tester: test the block-average curve instead of single positions.

The positions 1..n are split into B equal blocks. H(b) is the mean of h over block b.
  Lemma A: if h is quasi-concave, so is H (block means of a unimodal sequence are unimodal).
  Lemma B: if h has an (eps, tau)-broad V and every block has at most eps*n/2 positions
           (B >= 2/eps), each interval of the V contains a whole block, so H has a V-triple
           with margin tau.
H(b) is estimated from positions sampled in block b. If every estimate is within tau/4
of the truth, rejecting on a V-triple of margin tau/2 in the estimates never rejects a
quasi-concave h and always rejects an (eps, tau)-broad V. Hoeffding + a union bound over
the B blocks: R >= 8 ln(2B/delta) / tau^2 samples per block suffice (with probability
1 - delta).
"""

import math

import numpy as np

from tester import find_v_triple


def n_blocks(eps):
    return math.ceil(2 / eps)


def samples_per_block(tau, B, delta):
    """Hoeffding + union bound: every block mean within tau/4 with probability >= 1 - delta."""
    return math.ceil(8 * math.log(2 * B / delta) / tau ** 2)


def block_of(pos, n, B):
    """0-based block of 1-based position pos among n positions."""
    return min(B - 1, (pos - 1) * B // n)


def sample_positions(n, B, R, rng):
    """R positions drawn uniformly (with replacement) inside each of the B blocks."""
    out = []
    for b in range(B):
        lo = b * n // B + 1
        hi = (b + 1) * n // B
        out.extend(int(x) for x in rng.integers(lo, hi + 1, size=R))
    return sorted(out)


def block_stats(positions, values, n, B):
    """Per-block mean, standard deviation, count and standard error of the mean."""
    positions, values = np.asarray(positions), np.asarray(values, dtype=float)
    blocks = np.array([block_of(int(p), n, B) for p in positions])
    stats = []
    for b in range(B):
        v = values[blocks == b]
        m = float(v.mean()) if len(v) else float("nan")
        sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        se = sd / math.sqrt(len(v)) if len(v) > 1 else float("nan")
        stats.append({"block": b, "mean": m, "sd": sd, "count": int(len(v)), "se": se})
    return stats


def binned_decision(block_means, tau):
    """Reject iff the estimated block means contain a V-triple with margin tau/2.
    Returns (decision, witness) with witness ((b1, b2, b3), (H1, H2, H3)) in 0-based blocks."""
    w = find_v_triple(list(range(len(block_means))), list(block_means), tau / 2)
    return ("reject" if w else "accept"), w
