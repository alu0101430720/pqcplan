"""Generator of random structured instances (Section 5.1 of the paper).

Layered graph (platform -> library -> service -> application) with:
  - in-fans by preferential attachment (many applications depend on a few
    platforms or libraries; Loebenberger et al., Fig. 4b),
  - bilateral pairs among services and applications (fixed protocols, Fig. 4d),
  - some triangles (higher-order cycles, Fig. 4e),
  - negotiable arcs with some probability.
Control parameters analogous to those of ProGen:
  density  ~ network complexity (mean dependencies per asset),
  q_unqualified ~ 1 - resource factor (qualification),
  gamma    ~ resource slack (T = ceil(gamma * end of Smith's plan)).
Risk: value bands of Shaw (2026, Table 1). Durations: Section 3.4.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .instance import Arc, Asset, Instance, Worker
from .preprocess import prepare

LAYERS = [
    ("platform", 0.10, ["pki", "os_hsm"]),
    ("library", 0.20, ["crypto_library"]),
    ("service", 0.35, ["tls_web", "vpn_ipsec", "ssh", "database"]),
    ("application", 0.35, ["application", "code_signing", "email"]),
]
# Fixed order of the categories. It determines the sequence of random draws for
# workers and learning factors, so changing it changes the generated instances.
CATEGORY_ORDER = ["application", "database", "email", "code_signing", "crypto_library",
                  "pki", "os_hsm", "ssh", "tls_web", "vpn_ipsec"]
LIFETIME = {  # possible confidentiality lifetimes (years) per category
    "pki": [10], "os_hsm": [10], "crypto_library": [5], "tls_web": [1, 2, 5],
    "vpn_ipsec": [5, 10], "ssh": [2, 5], "database": [10, 20, 30],
    "application": [2, 5, 10, 20], "code_signing": [5, 10], "email": [5, 10, 20],
}
FLOW = {"tls_web", "vpn_ipsec", "ssh", "email"}               # flows: high turnover
SIGNATURE = {"pki", "code_signing", "os_hsm", "ssh"}          # signature/authentication
BASE_EFFORT = {"platform": 4.0, "library": 3.0, "service": 2.0, "application": 1.5}

V_BANDS = ([1e4, 1e5, 1e6, 1e7, 1e8], [0.20, 0.35, 0.30, 0.12, 0.03])
LAM_BANDS = ([0.01, 0.05, 0.2, 0.5, 1.0], [0.25, 0.30, 0.25, 0.15, 0.05])
H_BANDS = ([0.0, 0.1, 0.5, 0.9, 1.0], [0.10, 0.20, 0.30, 0.25, 0.15])


@dataclass
class GenParams:
    n: int = 50
    n_workers: int = 8
    density: float = 1.5          # mean dependencies per non-platform asset
    p_negotiable: float = 0.15
    p_strict: float = 0.5         # library -> rest arcs
    p_bilateral: float = 0.08
    p_triangle: float = 0.15      # closing a triangle on a bilateral pair
    p_release: float = 0.2
    release_frac: float = 0.3     # r_a <= release_frac * T
    window_every: int | None = None  # e.g. 3 -> switch-overs only every 3 periods
    p_proxy: float = 0.15
    q_unqualified: float = 0.4
    gamma: float = 1.3
    period_years: float = 1.0 / 12.0
    kappa_max: int = 2
    discount: float = 0.03
    scenario: str = "mixture"
    seed: int = 0
    extra: dict = field(default_factory=dict)


def generate(gp: GenParams) -> Instance:
    rng = np.random.default_rng(gp.seed)
    pick = lambda vals, probs: float(rng.choice(vals, p=probs))

    # ---------------------------------------------------------------- assets
    counts = [max(1, int(round(f * gp.n))) for _, f, _ in LAYERS]
    counts[-1] = gp.n - sum(counts[:-1])
    layer_of, assets = {}, []
    for (layer, _, cats), cnt in zip(LAYERS, counts):
        for _ in range(cnt):
            i = len(assets)
            cat = str(rng.choice(cats))
            V = pick(*V_BANDS)
            lam = pick(*LAM_BANDS)
            sig = cat in SIGNATURE and rng.random() < 0.8 or rng.random() < 0.05
            a = Asset(
                id=f"a{i:04d}", name=f"{layer}_{i}", category=cat,
                V=V, lam=lam, h=pick(*H_BANDS),
                tau=float(rng.uniform(0.5, 1.0) if cat in FLOW else rng.uniform(0.05, 0.3)),
                L=float(rng.choice(LIFETIME[cat])),
                omega=float(V * rng.uniform(0.05, 0.3)) if sig else 0.0,
                kem_vulnerable=bool(rng.random() < 0.9), sig_vulnerable=bool(sig),
                classical_criticality=lam * V,
                proxy_allowed=bool(layer in ("platform", "service") and rng.random() < gp.p_proxy),
                proxy_alpha=float(rng.uniform(0.2, 0.6)),
            )
            assets.append(a)
            layer_of[a.id] = LAYERS.index(next(L for L in LAYERS if L[0] == layer))
    ids = [a.id for a in assets]
    A = {a.id: a for a in assets}

    # ------------------------------------------------------------------ arcs
    arcs: list[Arc] = []
    outdeg = {a: 0 for a in ids}
    seen = set()

    def add(src, dst, typ, strict=False):
        if src == dst or (src, dst) in seen or (dst, src) in seen:
            return
        seen.add((src, dst))
        prox = A[src].proxy_allowed and typ != "N" and rng.random() < 0.7
        arcs.append(Arc(src, dst, typ, strict, prox))
        outdeg[src] += 1

    for b in ids:
        lb = layer_of[b]
        if lb == 0:
            continue
        lower = [a for a in ids if layer_of[a] < lb]
        k = max(1, int(rng.poisson(gp.density)))
        for _ in range(min(k, len(lower))):
            w = np.array([1.0 + outdeg[a] for a in lower])
            src = lower[int(rng.choice(len(lower), p=w / w.sum()))]
            if rng.random() < gp.p_negotiable:
                add(src, b, "N")
            else:
                strict = layer_of[src] == 1 and rng.random() < gp.p_strict
                add(src, b, "U", strict)
    upper = [a for a in ids if layer_of[a] >= 2]
    for a in upper:
        if rng.random() < gp.p_bilateral:
            peers = [b for b in upper if layer_of[b] == layer_of[a] and b != a]
            if not peers:
                continue
            b = str(rng.choice(peers))
            add(a, b, "B")
            if rng.random() < gp.p_triangle:
                c = str(rng.choice([x for x in peers if x != b] or [b]))
                add(b, c, "B")
                add(c, a, "B")

    # --------------------------------------------------------------- workers
    present = {a.category for a in assets}
    cats_all = [c for c in CATEGORY_ORDER if c in present]
    workers = [Worker(f"w{j:02d}", f"worker_{j}") for j in range(gp.n_workers)]
    eta: dict[str, dict[str, float]] = {}
    for w in workers:
        eta[w.id] = {}
        for c in cats_all:
            r = rng.random()
            if r < gp.q_unqualified:
                continue
            lvl = rng.random()
            eta[w.id][c] = (float(rng.uniform(1.5, 2.0)) if lvl < 0.2 else
                            1.0 if lvl < 0.7 else float(rng.uniform(0.5, 0.8)))
        eta[w.id][str(rng.choice(cats_all))] = float(rng.uniform(1.5, 2.0))
    for c in cats_all:  # every category has at least one worker
        if not any(c in eta[w.id] for w in workers):
            eta[str(rng.choice([w.id for w in workers]))][c] = 1.0

    durations, pdur, rdur = {}, {}, {}
    for w in workers:
        durations[w.id], pdur[w.id], rdur[w.id] = {}, {}, {}
    for a in assets:
        layer = LAYERS[layer_of[a.id]][0]
        E = BASE_EFFORT[layer] * float(rng.lognormal(0.0, 0.5))
        for w in workers:
            if a.category in eta[w.id]:
                t = max(1, math.ceil(E / eta[w.id][a.category] * float(rng.lognormal(0.0, 0.2))))
                durations[w.id][a.id] = t
                if a.proxy_allowed:
                    pdur[w.id][a.id] = max(1, math.ceil(0.3 * t))
                    rdur[w.id][a.id] = max(1, math.ceil(0.15 * t))

    inst = Instance(
        name=f"gen_n{gp.n}_w{gp.n_workers}_s{gp.seed}", assets=assets, workers=workers,
        arcs=arcs, durations=durations, T=10**4, period_years=gp.period_years,
        discount=gp.discount, scenario=gp.scenario, kappa_max=gp.kappa_max,
        proxy_durations=pdur, retire_durations=rdur,
        learning_theta={c: float(rng.uniform(0.6, 0.85)) for c in cats_all},
        meta={"generator": vars(gp) | {"extra": gp.extra}},
    )

    # ------------------------------------ horizon T, vendor dates and windows
    # Slack: T = ceil(gamma * M), with M the end of the plan of Smith's rule
    # (fixed point, see baselines.smith_horizon). It is deterministic and does not
    # depend on the compared methods. With gamma >= 1 the problem is feasible.
    # The lower bound is stored in meta["lb"].
    def lb(inst_):
        P = prepare(inst_, costs=False)
        return max(P.lb_struct, P.lb_cap)

    T0 = lb(inst)
    for a in assets:
        if rng.random() < gp.p_release:
            a.release = int(rng.integers(1, max(2, int(gp.release_frac * gp.gamma * T0) + 1)))
    k = gp.window_every

    def set_T(inst_, T):
        if k:
            T = k * math.ceil(T / k)
            for a in inst_.assets:
                a.windows = list(range(k, T + 1, k))
        inst_.T = T
        return inst_

    set_T(inst, max(2 * lb(inst), 4))
    from .baselines import smith_horizon  # deferred import (avoids cycles)
    T, M = smith_horizon(inst, gp.gamma, set_T)
    set_T(inst, T)
    inst.meta["lb"] = lb(inst)
    inst.meta["smith_makespan"] = M
    return inst
