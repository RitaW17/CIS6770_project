"""Tester for "no dip in the middle" (quasi-concavity) on a curve h : [k] -> [0, 1].

Slots are 1-indexed throughout: slot i in {1, ..., k}.

The tester never looks at the curve directly. It only calls h_fn(i), which returns
h(i). In Part 0, h_fn reads from a planted array; from Part 2 on, h_fn runs the model.
The tester code is the same in both cases.
"""

import math
import numpy as np


def sample_size(eps, delta):
    """m = ceil(ln(3/delta) / eps): enough samples to hit all three intervals of an
    (eps, tau)-broad V with probability >= 1 - delta (Exercise 3)."""
    return math.ceil(math.log(3 / delta) / eps)


def find_v_triple(slots, values, tau):
    """Look for slots i < j < l with h(j) <= min(h(i), h(l)) - tau.

    slots  : slot indices, sorted in increasing order (repeats allowed)
    values : h at those slots
    Returns ((i, j, l), (h_i, h_j, h_l)) for the first witness found, or None.

    Runs in O(m): for each middle point j, the best partners are the largest value
    to its left and the largest value to its right.
    """
    slots = list(slots)
    values = list(values)
    m = len(values)
    if m < 3:
        return None

    # best_left[t] = index of the largest value among positions 0..t-1
    best_left = [None] * m
    best = None
    for t in range(m):
        best_left[t] = best
        if best is None or values[t] > values[best]:
            best = t

    # best_right[t] = index of the largest value among positions t+1..m-1
    best_right = [None] * m
    best = None
    for t in range(m - 1, -1, -1):
        best_right[t] = best
        if best is None or values[t] > values[best]:
            best = t

    for t in range(1, m - 1):
        a, c = best_left[t], best_right[t]
        # repeated slots have equal values, so they can never satisfy the margin
        if slots[a] < slots[t] < slots[c] and values[t] <= min(values[a], values[c]) - tau:
            return (slots[a], slots[t], slots[c]), (values[a], values[t], values[c])
    return None


def tester(h_fn, k, m, tau, rng):
    """One run of the tester on one curve.

    1. Pick m slots uniformly at random from {1, ..., k} (with replacement).
    2. Query h at each of them (m calls to h_fn).
    3. Sort by position; reject if any three form a V-triple with margin tau.

    Returns a dict: decision ("reject"/"accept"), witness (or None),
    and the sampled slots and values (kept for logging).
    """
    slots = np.sort(rng.integers(1, k + 1, size=m))
    values = [float(h_fn(int(i))) for i in slots]
    witness = find_v_triple(slots, values, tau)
    return {
        "decision": "reject" if witness is not None else "accept",
        "witness": witness,
        "slots": [int(i) for i in slots],
        "values": values,
    }


def has_broad_v(h, eps, tau):
    """Exact check on a full curve (Part 6, and to verify planted curves).

    h is a length-k array with h[i-1] = value at slot i.
    True iff there are intervals I1 < I2 < I3, each with >= ceil(eps*k) slots,
    such that max over I2 <= min over I1 and I3 - tau.
    It is enough to try intervals of length exactly L = ceil(eps*k): shrinking an
    interval can only lower the max of I2 and raise the min of I1, I3.
    """
    h = np.asarray(h, dtype=float)
    k = len(h)
    L = math.ceil(eps * k)
    if 3 * L > k:
        return False
    n_win = k - L + 1
    win_max = np.array([h[s:s + L].max() for s in range(n_win)])
    win_min = np.array([h[s:s + L].min() for s in range(n_win)])
    for b in range(L, k - 2 * L + 1):            # start (0-indexed) of I2
        need = win_max[b] + tau                  # outer values must be >= this
        left_ok = (win_min[: b - L + 1] >= need).any()
        right_ok = (win_min[b + L:] >= need).any()
        if left_ok and right_ok:
            return True
    return False


def is_quasi_concave(h, tau=0.0):
    """True iff the full curve has no V-triple with margin tau (Exercise 1 when tau = 0,
    using '<' for tau = 0 and '<= ... - tau' for tau > 0)."""
    h = np.asarray(h, dtype=float)
    left_max = np.maximum.accumulate(h)
    right_max = np.maximum.accumulate(h[::-1])[::-1]
    for j in range(1, len(h) - 1):
        lo = min(left_max[j - 1], right_max[j + 1])
        if (tau == 0 and h[j] < lo) or (tau > 0 and h[j] <= lo - tau):
            return False
    return True
