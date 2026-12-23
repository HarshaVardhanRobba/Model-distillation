"""Bootstrap helpers over per-item scores (resample items, fixed seed)."""

import random

import numpy as np


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def boot_mean(x: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    a = np.asarray(x, dtype=float)
    idx = _rng(seed).integers(0, len(a), size=(n, len(a)))
    means = a[idx].mean(axis=1)
    return float(a.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_diff(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Paired difference mean(a - b) on the same items."""
    return boot_mean([x - y for x, y in zip(a, b)], n, seed)


def boot_ratio(student: list[float], teacher: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    s, t = np.asarray(student, dtype=float), np.asarray(teacher, dtype=float)
    idx = _rng(seed).integers(0, len(s), size=(n, len(s)))
    ratios = s[idx].mean(axis=1) / t[idx].mean(axis=1)
    return float(s.mean() / t.mean()), float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))
