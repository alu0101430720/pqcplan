"""Quantum delay cost per asset and period (Section 3.5 of the paper).

- Arrival of a CRQC: Weibull distribution fitted to two anchor points
  (Shaw 2026, Prop. 10).
- rho^K_{a,t}: confidentiality (HNDL) cost, an extension to t > 0 of Shaw's
  quantum term with competing classical risk.
- rho^F_{a,t}: authentication/signature cost, which only exists after the CRQC.
- G_a[e]: cumulative exposure if the asset is switched over at the end of period e.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import integrate


@dataclass(frozen=True)
class Weibull:
    name: str
    alpha: float  # scale (years)
    beta: float   # shape

    def cdf(self, t: float) -> float:
        if t <= 0:
            return 0.0
        return 1.0 - math.exp(-((t / self.alpha) ** self.beta))

    def pdf(self, t: float) -> float:
        if t <= 0:
            return 0.0
        z = t / self.alpha
        return (self.beta / self.alpha) * z ** (self.beta - 1.0) * math.exp(-(z ** self.beta))

    @staticmethod
    def from_anchors(name: str, t1: float, p1: float, t2: float, p2: float) -> "Weibull":
        """The only Weibull distribution through (t1, p1) and (t2, p2) (Shaw, Prop. 10)."""
        y1, y2 = -math.log(1.0 - p1), -math.log(1.0 - p2)
        beta = math.log(y2 / y1) / math.log(t2 / t1)
        alpha = t1 * y1 ** (-1.0 / beta)
        return Weibull(name, alpha, beta)


@dataclass(frozen=True)
class Mixture:
    """Weighted mixture of scenarios (e.g. 50% optimistic, 50% pessimistic)."""
    name: str
    parts: tuple[tuple[float, Weibull], ...]

    def cdf(self, t: float) -> float:
        return sum(p * w.cdf(t) for p, w in self.parts)

    def pdf(self, t: float) -> float:
        return sum(p * w.pdf(t) for p, w in self.parts)


# Anchors of Mosca and Piani (2025) as used by Shaw: P(CRQC <= 10 years) and
# P(CRQC <= 15 years); upper ends = optimistic, lower ends = pessimistic.
OPTIMISTIC = Weibull.from_anchors("optimistic", 10.0, 0.49, 15.0, 0.70)
PESSIMISTIC = Weibull.from_anchors("pessimistic", 10.0, 0.28, 15.0, 0.51)
MIXTURE = Mixture("mixture", ((0.5, OPTIMISTIC), (0.5, PESSIMISTIC)))

SCENARIOS = {"optimistic": OPTIMISTIC, "pessimistic": PESSIMISTIC, "mixture": MIXTURE}


@lru_cache(maxsize=None)
def hndl_factor(w, tb: float, L: float, lam: float, delta: float, t0: float = 0.0) -> float:
    """Discounted probability of quantum loss of the data created at time tb.

    tb : years from the start of the plan at which the data are created.
    t0 : years from the reference date of the expert survey to the start of the plan.
    Returns exp(-delta*tb) * [F(t0+tb) + int_tb^{tb+L} f(t0+s) e^{-(lam+delta)(s-tb)} ds].
    """
    if L <= 0:
        return 0.0
    kappa = lam + delta
    already = w.cdf(t0 + tb)
    val, _ = integrate.quad(
        lambda u: w.pdf(t0 + tb + u) * math.exp(-kappa * u), 0.0, L, limit=200)
    return math.exp(-delta * tb) * (already + val)


def rho_tables(asset, n_periods: int, period_years: float, discount: float,
               scenario, t0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (rho_K, rho_F) of length n_periods for periods t = 1..T.

    asset must have: kem_vulnerable, sig_vulnerable, V, tau, h, L, lam, omega.
    """
    rk = np.zeros(n_periods)
    rf = np.zeros(n_periods)
    for t in range(1, n_periods + 1):
        tb = (t - 1) * period_years
        if asset.kem_vulnerable and asset.h > 0 and asset.L > 0 and asset.tau > 0:
            rk[t - 1] = (period_years * asset.tau * asset.V * asset.h *
                         hndl_factor(scenario, tb, asset.L, asset.lam, discount, t0))
        if asset.sig_vulnerable and asset.omega > 0:
            rf[t - 1] = (period_years * asset.omega * scenario.cdf(t0 + tb) *
                         math.exp(-discount * tb))
    return rk, rf


def cumulative(rho: np.ndarray) -> np.ndarray:
    """G[e] = sum_{t=1}^{e} rho_t for e = 0..T (G[0] = 0)."""
    return np.concatenate([[0.0], np.cumsum(rho)])
