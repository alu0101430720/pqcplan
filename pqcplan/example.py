"""Minimal instance that illustrates the problem (Section 3.1 and Fig. 1 of the paper).

Seven assets (two dependency chains and an isolated asset) and two people, in
the style of the classical RCPSP example (Kolisch, Fig. 7.1): a single mode per
asset and the same duration with either person, so the staff behaves as a
resource of capacity 2. Assumed risk parameters.

    TLS library  -> API gateway -> web portal
    internal PKI -> VPN         -> backups
    ERP

Smith's rule looks at each asset separately and postpones the PKI, whose own
cost is low; the optimum brings it forward because it unblocks the VPN, the
asset with the highest delay cost per month of work.
"""
from __future__ import annotations

from .instance import Arc, Asset, Instance, Worker

# id: (name, category, duration, V, tau, h, L, lam, omega, signature)
PARAMS = {
    "tls":    ("TLS library", "lib", 3, 4.0e5, 0.5, 0.6, 5, 0.10, 0.0, False),
    "pki":    ("Internal PKI", "pki", 4, 2.0e5, 0.2, 0.3, 10, 0.05, 6.0e5, True),
    "api":    ("API gateway", "web", 2, 6.0e5, 0.8, 0.8, 2, 0.20, 0.0, False),
    "vpn":    ("VPN", "network", 2, 3.0e5, 0.5, 0.9, 10, 0.10, 0.0, False),
    "portal": ("Web portal", "web", 1, 8.0e5, 0.9, 0.7, 1, 0.30, 0.0, False),
    "backup": ("Backups", "data", 4, 2.5e5, 0.1, 1.0, 30, 0.02, 0.0, False),
    "erp":    ("ERP", "app", 3, 5.0e5, 0.3, 0.5, 10, 0.05, 0.0, False),
}
CHAINS = [("tls", "api"), ("api", "portal"), ("pki", "vpn"), ("vpn", "backup")]
WORKERS = {"ana": "Ana (security)", "luis": "Luis (systems)"}


def build(gamma: float = 1.0) -> Instance:
    assets = [Asset(a, n, c, V=V, tau=tau, h=h, L=L, lam=lam, omega=om,
                    kem_vulnerable=True, sig_vulnerable=sig, classical_criticality=lam * V)
              for a, (n, c, _, V, tau, h, L, lam, om, sig) in PARAMS.items()]
    workers = [Worker(w, n) for w, n in WORKERS.items()]
    durations = {w: {a: p[2] for a, p in PARAMS.items()} for w in WORKERS}
    arcs = [Arc(a, b, "U", strict=True, note="chain") for a, b in CHAINS]
    inst = Instance("example", assets, workers, arcs, durations, T=10**3, kappa_max=1,
                    period_years=1 / 12, discount=0.03, scenario="mixture", t0=0.5)
    from .baselines import smith_horizon
    inst.T, inst.meta["smith_makespan"] = smith_horizon(inst, gamma)
    return inst
