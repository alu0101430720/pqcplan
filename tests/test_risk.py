import math

import numpy as np
from scipy import integrate

from pqcplan.risk import OPTIMISTIC, PESSIMISTIC, Weibull, hndl_factor


def test_weibull_matches_shaw():
    # Shaw (2026), Section 3.2: optimistic (13.18; 1.433), pessimistic (17.90; 1.912).
    assert abs(OPTIMISTIC.alpha - 13.18) < 0.01 and abs(OPTIMISTIC.beta - 1.433) < 0.001
    assert abs(PESSIMISTIC.alpha - 17.90) < 0.01 and abs(PESSIMISTIC.beta - 1.912) < 0.001


def test_anchor_fit_is_exact():
    w = Weibull.from_anchors("x", 10, 0.3, 15, 0.6)
    assert abs(w.cdf(10) - 0.3) < 1e-12 and abs(w.cdf(15) - 0.6) < 1e-12


def test_t0_reduces_to_shaw_integral():
    for L in (5.0, 30.0):
        for kappa in (0.0, 0.2):
            ref, _ = integrate.quad(lambda s: OPTIMISTIC.pdf(s) * math.exp(-kappa * s), 0, L)
            assert abs(hndl_factor(OPTIMISTIC, 0.0, L, kappa, 0.0) - ref) < 1e-10


def test_monte_carlo_agreement():
    rng = np.random.default_rng(1)
    n = 200_000
    for tb, L, lam, delta in [(0.0, 10.0, 0.05, 0.0), (5.0, 5.0, 0.2, 0.03), (12.0, 20.0, 0.01, 0.05)]:
        tq = OPTIMISTIC.alpha * rng.weibull(OPTIMISTIC.beta, n)
        tc = rng.exponential(1 / lam, n)
        hit = (tq <= tb) | ((tq <= tb + L) & (tc > tq - tb))
        v = np.where(hit, np.exp(-delta * np.maximum(tq, tb)), 0.0)
        z = (v.mean() - hndl_factor(OPTIMISTIC, tb, L, lam, delta)) / (v.std() / math.sqrt(n))
        assert abs(z) < 4.0


def test_factor_is_probability_and_increasing_without_discount():
    vals = [hndl_factor(PESSIMISTIC, tb, 10.0, 0.05, 0.0) for tb in range(0, 30, 3)]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))
