"""Preprocessing (Section 3.3 of the paper) and mode generation (Section 3.4).

Produces a Prepared object with everything the CP-SAT model and the baselines
need: modes, clusters, precedences between clusters, windows [EF, LF], cost
tables rho and G, and lower bounds on the horizon T.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from .instance import Instance
from .risk import SCENARIOS, cumulative, rho_tables


@dataclass(frozen=True)
class Mode:
    team: tuple[str, ...]
    p: int            # base duration
    p_learned: int    # duration once the category has been learnt (= p without learning)


@dataclass
class Prec:
    src: str
    dst: str
    strict: bool
    proxiable: bool   # True only if the proxy extension is active and the arc admits it


@dataclass
class Prepared:
    inst: Instance
    use_proxy: bool
    use_learning: bool
    ids: list[str]
    modes: dict[str, list[Mode]]
    proxy_modes: dict[str, list[tuple[str, int]]]
    retire_modes: dict[str, list[tuple[str, int]]]
    cluster_of: dict[str, int]
    clusters: list[list[str]]
    precs: list[Prec]                       # U arcs (non-strict arcs inside a cluster are dropped)
    bilateral_proxy: list[tuple[str, str]]  # B arcs that a proxy can break
    dmin: dict[str, int]
    EFw: dict[str, int]                     # earliest end of work
    LFw: dict[str, int]                     # latest end of work
    EF: dict[str, int]                      # earliest switch-over
    LF: dict[str, int]                      # latest switch-over
    end_domain: dict[str, list[int]]        # domain of c_a (switch-over)
    rho_K: dict[str, np.ndarray]
    rho_F: dict[str, np.ndarray]
    G_K: dict[str, np.ndarray]
    G_F: dict[str, np.ndarray]
    depth: int
    lb_struct: int
    lb_cap: int
    issues: list[str] = field(default_factory=list)

    @property
    def feasible_bounds(self) -> bool:
        return not self.issues

    def G(self, a: str) -> np.ndarray:
        return self.G_K[a] + self.G_F[a]


# --------------------------------------------------------------------- modes
def generate_modes(inst: Instance, use_learning: bool) -> dict[str, list[Mode]]:
    by_cat: dict[str, int] = {}
    for a in inst.assets:
        by_cat[a.category] = by_cat.get(a.category, 0) + 1
    modes: dict[str, list[Mode]] = {}
    for a in inst.assets:
        theta = inst.learning_theta.get(a.category, 1.0) if use_learning else 1.0
        if by_cat[a.category] < 2:
            theta = 1.0  # with no other asset in the category there is nothing to learn from
        t = {w: inst.durations[w][a.id] for w in inst.qualified(a.id)}

        def mk(team, p):
            return Mode(tuple(sorted(team)), p, max(1, math.ceil(theta * p)))

        out = [mk((w,), p) for w, p in t.items()]
        best_single = min(t.values())
        cands = sorted(t, key=lambda w: t[w])[: inst.team_candidates]
        for k in range(2, inst.kappa_max + 1):
            phi = inst.phi.get(k, 1.0 + 0.25 * (k - 1))
            teams = []
            for team in itertools.combinations(cands, k):
                p = math.ceil(phi / sum(1.0 / t[w] for w in team))
                # A team that is not faster than its fastest member is dominated.
                if p < min(t[w] for w in team):
                    teams.append((p, sum(t[w] for w in team), team))
            teams.sort()
            out += [mk(team, p) for p, _, team in teams[: inst.teams_per_size]]
        if not out:
            raise ValueError(f"asset {a.id} has no modes")
        modes[a.id] = out
        assert best_single >= min(m.p for m in out)
    return modes


def generate_aux_modes(inst: Instance, table: dict[str, dict[str, int]], aid: str):
    return [(w, table[w][aid]) for w in table if aid in table[w]]


# ------------------------------------------------------------- preprocessing
def prepare(inst: Instance, use_proxy: bool = False, use_learning: bool = False,
            costs: bool = True) -> Prepared:
    """Semantics of the U arcs (a, b), with c = switch-over and e = end of work:
      non-strict:  c_a <= c_b
      strict:      c_a <= c_b  and  e_a <= s_b   (b cannot start before the work on a ends)
    With a proxy on a (extension A), c_a is replaced by y_a and e_a by the end of the proxy.
    """
    errs = inst.validate()
    if errs:
        raise ValueError("inconsistent instance:\n  " + "\n  ".join(errs))
    A = inst.asset_index()
    ids = [a.id for a in inst.assets]
    T = inst.T

    modes = generate_modes(inst, use_learning)
    dmin = {a: min(min(m.p, m.p_learned) for m in modes[a]) for a in ids}

    proxy_modes, retire_modes = {}, {}
    if use_proxy:
        for a in ids:
            if A[a].proxy_allowed:
                pm = generate_aux_modes(inst, inst.proxy_durations, a)
                rm = generate_aux_modes(inst, inst.retire_durations, a)
                if pm and rm:
                    proxy_modes[a], retire_modes[a] = pm, rm

    def proxy_active(arc) -> bool:
        return use_proxy and arc.proxiable and arc.src in proxy_modes

    # Strongly connected components over the non-proxiable arcs (clusters).
    H = nx.DiGraph()
    H.add_nodes_from(ids)
    bilateral_proxy = []
    for arc in inst.arcs:
        if arc.type == "N":
            continue
        if proxy_active(arc):
            if arc.type == "B":
                bilateral_proxy.append((arc.src, arc.dst))
            continue
        H.add_edge(arc.src, arc.dst)
        if arc.type == "B":
            H.add_edge(arc.dst, arc.src)
    cluster_of, clusters = {}, []
    for k, comp in enumerate(nx.strongly_connected_components(H)):
        members = sorted(comp, key=ids.index)
        clusters.append(members)
        for a in members:
            cluster_of[a] = k

    # Precedences.
    precs: list[Prec] = []
    for arc in inst.arcs:
        if arc.type != "U":
            continue
        pa = proxy_active(arc)
        if not pa and not arc.strict and cluster_of[arc.src] == cluster_of[arc.dst]:
            continue  # implied by the common switch-over of the cluster
        precs.append(Prec(arc.src, arc.dst, arc.strict, pa))

    issues: list[str] = []
    # Work graph (strict non-proxiable arcs): it must be acyclic.
    Wg = nx.DiGraph()
    Wg.add_nodes_from(ids)
    for p in precs:
        if p.strict and not p.proxiable:
            Wg.add_edge(p.src, p.dst)
    if not nx.is_directed_acyclic_graph(Wg):
        cyc = nx.find_cycle(Wg)
        issues.append(f"cycle of strict precedences: {cyc}")
        Wg = nx.DiGraph()
        Wg.add_nodes_from(ids)
    work_topo = list(nx.topological_sort(Wg))

    # Condensation of switch-overs (all non-proxiable precedences).
    Cg = nx.DiGraph()
    Cg.add_nodes_from(range(len(clusters)))
    for p in precs:
        if not p.proxiable and cluster_of[p.src] != cluster_of[p.dst]:
            Cg.add_edge(cluster_of[p.src], cluster_of[p.dst])
    topo = list(nx.topological_sort(Cg))
    depth = (nx.dag_longest_path_length(Cg) + 1) if len(Cg) else 0

    def cluster_windows(k):
        sets = [set(A[a].windows) for a in clusters[k] if A[a].windows is not None]
        return set.intersection(*sets) if sets else None

    windows = {k: cluster_windows(k) for k in range(len(clusters))}

    def bounds(horizon: int):
        """Forward (EFw, EFc) and backward (LFw, LFc) bounds."""
        EFw = {}
        for a in work_topo:
            es = A[a].release
            for u in Wg.predecessors(a):
                es = max(es, EFw[u])
            EFw[a] = es + dmin[a]
        EFc = {}
        for k in topo:
            v = max(EFw[a] for a in clusters[k])
            for q in Cg.predecessors(k):
                v = max(v, EFc[q])
            if windows[k] is not None:
                ok = [x for x in sorted(windows[k]) if x >= v]
                v = ok[0] if ok else horizon + 10**6
            EFc[k] = v
        LFc = {}
        for k in reversed(topo):
            v = horizon
            for a in clusters[k]:
                if A[a].deadline is not None:
                    v = min(v, A[a].deadline)
            for q in Cg.successors(k):
                v = min(v, LFc[q])
            if windows[k] is not None:
                ok = [x for x in sorted(windows[k]) if x <= v]
                v = ok[-1] if ok else -1
            LFc[k] = v
        LFw = {}
        for a in reversed(work_topo):
            v = LFc[cluster_of[a]]
            for b in Wg.successors(a):
                v = min(v, LFw[b] - dmin[b])
            LFw[a] = v
        return EFw, EFc, LFw, LFc

    EFw, EFc, LFw, LFc = bounds(T)
    EF = {a: EFc[cluster_of[a]] for a in ids}
    LF = {a: LFc[cluster_of[a]] for a in ids}
    end_domain = {}
    for a in ids:
        k = cluster_of[a]
        dom = [x for x in range(max(EF[a], 1), LF[a] + 1)
               if windows[k] is None or x in windows[k]]
        if EFw[a] > LFw[a] or not dom:
            issues.append(f"{a}: no feasible slot (work [{EFw[a]}, {LFw[a]}], switch-over "
                          f"[{EF[a]}, {LF[a]}]); the horizon T={T} cannot be met because of the "
                          f"structure, vendor dates, deadlines or windows")
            dom = []
        end_domain[a] = dom

    # Lower bounds on the horizon.
    _, EFc_inf, _, _ = bounds(10**6)
    lb_struct = max(EFc_inf.values()) if EFc_inf else 0
    min_load = sum(min(len(m.team) * min(m.p, m.p_learned) for m in modes[a]) for a in ids)
    lb_cap = math.ceil(min_load / max(1, len(inst.workers)))

    # Cost tables (Section 3.5).
    scen = SCENARIOS[inst.scenario]
    rho_K, rho_F, G_K, G_F = {}, {}, {}, {}
    for a in inst.assets:
        if costs:
            rk, rf = rho_tables(a, T, inst.period_years, inst.discount, scen, inst.t0)
        else:
            rk = rf = np.zeros(T)
        rho_K[a.id], rho_F[a.id] = rk, rf
        G_K[a.id], G_F[a.id] = cumulative(rk), cumulative(rf)

    return Prepared(inst, use_proxy, use_learning, ids, modes, proxy_modes, retire_modes,
                    cluster_of, clusters, precs, bilateral_proxy, dmin, EFw, LFw, EF, LF,
                    end_domain, rho_K, rho_F, G_K, G_F, depth, lb_struct, lb_cap, issues)
