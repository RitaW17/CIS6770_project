"""Planted curves for Part 0. Each returns a length-k array with h[i-1] = value at slot i."""

import numpy as np


def slots(k):
    return np.arange(1, k + 1)


def flat(k=100):
    return np.full(k, 0.6)


def primacy(k=100):
    return np.linspace(0.9, 0.3, k)          # falls linearly from 0.9 to 0.3


def recency(k=100):
    return np.linspace(0.3, 0.9, k)          # rises linearly from 0.3 to 0.9


def hump(k=100):
    return 0.4 + 0.4 * np.sin(np.pi * slots(k) / k)


def broad_v(k=100):
    h = np.full(k, 0.8)
    s = slots(k)
    h[(s >= 40) & (s <= 60)] = 0.5           # 0.5 on slots 40-60
    return h


def narrow_v(k=100):
    h = np.full(k, 0.8)
    h[50 - 1] = 0.4                          # 0.4 on slot 50 only
    return h


def jagged_flat(k=100, seed=0):
    rng = np.random.default_rng(seed)        # fixed seed
    return 0.6 + rng.uniform(-0.1, 0.1, size=k)


def mixture_parts(k=100):
    """The two kinds of instance in the Mixture row."""
    s = slots(k)
    a = np.where(s <= 30, 0.9, 0.3)          # 0.9 on slots 1-30, else 0.3
    b = np.where(s <= 70, 0.3, 0.9)          # 0.3 on slots 1-70, else 0.9
    return a, b


def mixture_average(k=100):
    a, b = mixture_parts(k)
    return (a + b) / 2


PLANTED = {
    "Flat": flat,
    "Primacy": primacy,
    "Recency": recency,
    "Hump": hump,
    "Broad V": broad_v,
    "Narrow V": narrow_v,
    "Jagged flat": jagged_flat,
}
