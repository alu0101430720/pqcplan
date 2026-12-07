"""Serial SGS and baselines (Sections 4.1 and 4.2 of the paper).

- Serial schedule generation scheme (SGS) over clusters, with unary workers,
  modes, vendor dates, windows, deadlines and (team-level) learning. Clusters
  are scheduled in the order given by a priority rule; each cluster finishes as
  early as possible and all its members are switched over together.
- Priority rules: criticality (classical criticality, no quantum term), Smith's
  rule (mean rho / duration; Shaw, Prop. 11), LFT, Mosca (x + y), Mosca then
  criticality, and the quantum risk levels of the EU roadmap.
- PQC Planner (Gharote et al., COMSNETS 2026): phase-assignment ILP with risk
  V_init * e^{0.5 (j-1)}, capacity per phase, non-strict dependencies, exogenous
  learning per phase and at least one application per category in Q1. Its phase
  assignment is turned into an executable plan with the same SGS and evaluated
  with the exposure of our model (comparison in Section 6.1).
- `from_plan`: executes a plan computed for other data (a simplified model, or
  nominal durations and vendor dates) with the same SGS, keeping its order and,
  where possible, its teams (ablation and execution experiments).

Baselines do not build proxies unless asked to (`smith_proxy`).
"""
from __future__ import annotations

import dataclasses
import math
import time
from typing import Callable

from ortools.sat.python import cp_model

from .model import AssetPlan, Schedule, evaluate
from .preprocess import Prepared, prepare


def _no_proxy(P: Prepared) -> Prepared:
    return prepare(P.inst, use_proxy=False, use_learning=P.use_learning) if P.use_proxy else P


def serial_sgs(P: Prepared, key: Callable[[int], tuple], name: str,
               horizon_factor: int = 10, force_modes: dict[str, int] | None = None,
               proxies: set[str] | frozenset[str] | None = None,
               base: Prepared | None = None,
               member_rank: dict[str, int] | None = None) -> Schedule:
    """Serial SGS over clusters. `key` sets the priority among the eligible
    clusters (those whose predecessors are all scheduled), so any order yields a
    plan that respects the dependencies.
    `force_modes[a]` = index of the mode of a in P.modes[a]; without it, the mode
    that finishes earliest is chosen.

    `proxies` (requires P prepared with use_proxy=True): assets on which a proxy
    is built (extension A). Proxies are built first, each by the worker that
    finishes it earliest; the breakable U arcs leaving an asset with a proxy then
    only require the end of the proxy; each retirement is scheduled at the end,
    in the first free slot after the switch-over. Clusters are those of the model
    without proxies: breakable B arcs are treated conservatively as couplings
    (which is feasible for the proxy model)."""
    t0 = time.perf_counter()
    Pfull = P
    P = base if base is not None else _no_proxy(P)     # `base`: the same P without proxies, already prepared
    force_modes = force_modes or {}
    proxies = set(proxies or ()) & set(getattr(Pfull, "proxy_modes", {}) or {})
    inst = P.inst
    A = inst.asset_index()
    T = inst.T
    K = len(P.clusters)
    relaxed = {(arc.src, arc.dst) for arc in inst.arcs
               if arc.type == "U" and arc.proxiable and arc.src in proxies}
    preds = {k: set() for k in range(K)}
    in_precs = {a: [] for a in P.ids}
    for p in P.precs:
        if P.cluster_of[p.dst] != P.cluster_of[p.src] and (p.src, p.dst) not in relaxed:
            preds[P.cluster_of[p.dst]].add(P.cluster_of[p.src])
        in_precs[p.dst].append(p)
    busy: dict[str, list[tuple[int, int]]] = {w.id: [] for w in inst.workers}
    load = {w.id: 0 for w in inst.workers}
    max_load = {w.id: (w.max_load if w.max_load is not None else 10**9) for w in inst.workers}
    cat_first_end: dict[str, int] = {}
    plans: dict[str, AssetPlan] = {}
    done: set[int] = set()
    proxy_plan: dict[str, tuple[str, int, int]] = {}       # asset -> (worker, start, end)
    # Order inside a cluster: first the members that unblock work outside it
    # (outgoing strict arcs), then the longest. `member_rank` overrides it.
    ext_strict = {a: 0 for a in P.ids}
    for p in P.precs:
        if p.strict and P.cluster_of[p.src] != P.cluster_of[p.dst]:
            ext_strict[p.src] += 1
    member_rank = member_rank or {}

    def free(w, st, en, extra):
        for s1, e1 in busy[w] + extra.get(w, []):
            if st < e1 and s1 < en:
                return False
        return True

    horizon = horizon_factor * T

    def earliest(team, lo, p, extra):
        """First start >= lo at which the whole team is free for p periods."""
        if len(team) == 1:                      # fast path: a slot in a single agenda
            st = lo
            for s1, e1 in sorted(busy[team[0]] + extra.get(team[0], [])):
                if e1 <= st:
                    continue
                if s1 >= st + p:
                    break
                st = e1
            return st if st + p <= horizon else None
        cands = {lo}
        for w in team:
            cands.update(e1 for _, e1 in busy[w] + extra.get(w, []) if e1 > lo)
        for st in sorted(cands):
            if st + p > horizon:
                return None
            if all(free(w, st, st + p, extra) for w in team):
                return st
        return None

    def place_aux(a, modes, lo):
        """Best (end, start, worker, duration) for an auxiliary single-worker task."""
        best = None
        for w, p in modes:
            if load[w] + p > max_load[w]:
                continue
            st = earliest((w,), lo, p, {})
            if st is not None and (best is None or (st + p, st, w) < best[:3]):
                best = (st + p, st, w, p)
        return best

    # Proxies first, by the priority of the cluster of their asset.
    for a in sorted(proxies, key=lambda x: (key(P.cluster_of[x]), x)):
        b = place_aux(a, Pfull.proxy_modes[a], 0)
        if b is None:
            continue
        en, st, w, p = b
        busy[w].append((st, en))
        load[w] += p
        proxy_plan[a] = (w, st, en)
    relaxed = {(s_, d_) for s_, d_ in relaxed if s_ in proxy_plan}

    def schedule_cluster(k) -> bool:
        """Each member works as early as possible; the switch-over is joint."""
        mem = set(P.clusters[k])
        # Topological order of the internal strict arcs; ties: longest first.
        internal = {a: [p.src for p in in_precs[a] if p.src in mem and p.strict
                        and (p.src, a) not in relaxed] for a in mem}
        members, placed = [], set()
        while len(members) < len(mem):
            ready = [a for a in mem - placed if set(internal[a]) <= placed]
            a = min(ready, key=lambda x: (member_rank.get(x, 0), -ext_strict[x], -P.dmin[x], x))
            members.append(a)
            placed.add(a)
        lbC = 1
        for a in members:
            if a in proxy_plan:                                    # the proxy is ready before the switch-over
                lbC = max(lbC, proxy_plan[a][2])
            for p in in_precs[a]:
                if (p.src, a) in relaxed:                          # the proxy is enough
                    lbC = max(lbC, proxy_plan[p.src][2])
                elif p.src not in mem:
                    lbC = max(lbC, plans[p.src].cutover)
        extra: dict[str, list[tuple[int, int]]] = {}
        extra_load: dict[str, int] = {}
        tent = {}
        es = {}
        for a in members:
            es[a] = A[a].release
            for p in in_precs[a]:
                if p.strict:
                    if (p.src, a) in relaxed:
                        src_end = proxy_plan[p.src][2]
                    else:
                        src_end = tent[p.src].end if p.src in mem else plans[p.src].end
                    es[a] = max(es[a], src_end)
            c = A[a].category
            best = None
            modes = P.modes[a]
            if a in force_modes:
                md = modes[force_modes[a]]
                if all(load[w] + extra_load.get(w, 0) + md.p <= max_load[w] for w in md.team):
                    modes = [md]
            for md in modes:
                variants = [(md.p, False, es[a])]
                f = cat_first_end.get(c)
                if P.use_learning and md.p_learned < md.p and f is not None:
                    variants.append((md.p_learned, True, max(es[a], f)))
                for p, learned, lo in variants:
                    if any(load[w] + extra_load.get(w, 0) + p > max_load[w] for w in md.team):
                        continue
                    st = earliest(md.team, lo, p, extra)
                    if st is None:
                        continue
                    cand = (st + p, len(md.team) * p, md.team, learned, st, p)
                    if best is None or cand < best:
                        best = cand
            if best is None:
                return False
            en, _, team, learned, st, p = best
            tent[a] = AssetPlan(st, en, team, p, learned)
            for w in team:
                extra.setdefault(w, []).append((st, en))
                extra_load[w] = extra_load.get(w, 0) + p
        C = max(lbC, max(pl.end for pl in tent.values()))
        wins = [set(A[a].windows) for a in members if A[a].windows is not None]
        if wins:
            ok = sorted(x for x in set.intersection(*wins) if x >= C)
            if not ok:
                return False
            C = ok[0]
        for a, pl in tent.items():
            pl.cutover = C
            plans[a] = pl
            for w in pl.team:
                busy[w].append((pl.start, pl.end))
                load[w] += pl.p
            c = A[a].category
            cat_first_end[c] = min(cat_first_end.get(c, 10**9), pl.end)
        return True

    status = "FEASIBLE"
    while len(done) < K:
        eligible = [k for k in range(K) if k not in done and preds[k] <= done]
        k = min(eligible, key=key)
        if not schedule_cluster(k):
            status = "NO_SCHEDULE"
            break
        done.add(k)
    late_aux = []
    if status == "FEASIBLE":                     # retirements, in switch-over order
        for a in sorted(proxy_plan, key=lambda x: plans[x].cutover):
            pl = plans[a]
            w, st, en = proxy_plan[a]
            pl.proxy, pl.proxy_worker, pl.proxy_start, pl.proxy_end = True, w, st, en
            b = place_aux(a, Pfull.retire_modes[a], pl.cutover)
            if b is None:
                status = "NO_SCHEDULE"
                break
            en, st, w, p = b
            busy[w].append((st, en))
            load[w] += p
            pl.retire_worker, pl.retire_start, pl.retire_end = w, st, en
            if en > T:
                late_aux.append(a)
    sched = Schedule(name, plans, status=status, seconds=time.perf_counter() - t0)
    if status == "FEASIBLE":
        sched.makespan = max(pl.cutover for pl in plans.values())
        viol = [a for a, pl in plans.items()
                if pl.cutover > T or (A[a].deadline is not None and pl.cutover > A[a].deadline)]
        viol += [a for a in late_aux if a not in viol]
        if viol:
            sched.status = "EXCEEDS_T"
            sched.info["late_assets"] = viol
        # Exposure is only defined inside the horizon; beyond it, it is truncated at T.
        clipped = {}
        for a, pl in plans.items():
            q = dataclasses.replace(pl, end=min(pl.end, T), cutover=min(pl.cutover, T))
            if q.proxy:
                q.proxy_end = min(q.proxy_end, q.cutover)
            clipped[a] = q
        sched.exposure = evaluate(P, clipped)
    return sched


# ---------------------------------------------------------- priority rules
def _rate(P: Prepared, a: str) -> float:
    return float(P.G(a)[-1]) / P.inst.T


def smith(P: Prepared) -> Schedule:
    P0 = _no_proxy(P)

    def key(k):
        w = sum(_rate(P0, a) for a in P0.clusters[k])
        p = max(P0.dmin[a] for a in P0.clusters[k])
        return (-w / p, k)
    return serial_sgs(P0, key, "smith")


def smith_key(P0: Prepared):
    def key(k):
        w = sum(_rate(P0, a) for a in P0.clusters[k])
        p = max(P0.dmin[a] for a in P0.clusters[k])
        return (-w / p, k)
    return key


def smith_proxy(P: Prepared) -> Schedule:
    """Smith's rule with a proxy on every asset that admits one (extension A)."""
    P0 = _no_proxy(P)
    return serial_sgs(P, smith_key(P0), "smith_proxy", proxies=set(P.proxy_modes), base=P0)


def criticality_only(P: Prepared) -> Schedule:
    P0 = _no_proxy(P)
    A = P0.inst.asset_index()

    def key(k):
        return (-sum(A[a].classical_criticality for a in P0.clusters[k]), k)
    return serial_sgs(P0, key, "criticality")


def _crqc_median(scen) -> float:
    lo, hi = 0.0, 200.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if scen.cdf(mid) < 0.5 else (lo, mid)
    return (lo + hi) / 2


def mosca(P: Prepared, variant: str = "urgency") -> Schedule:
    """Priority from Mosca's inequality: an asset is at risk if x + y > z, with
    x the confidentiality lifetime of its data (if its key exchange is
    vulnerable), y its migration time and z the time to a CRQC (median of the
    scenario, counted from the start of the plan).

    variant="urgency": largest x + y first (ties: higher criticality).
    variant="risk_criticality": first the assets at risk according to Mosca and,
    within each group, by classical criticality, as migration guidelines
    recommend (inventory, long-lived data first, then criticality)."""
    from .risk import SCENARIOS
    P0 = _no_proxy(P)
    inst = P0.inst
    A = inst.asset_index()
    z = _crqc_median(SCENARIOS[inst.scenario]) - inst.t0

    def xy(a):
        return (A[a].L if A[a].kem_vulnerable else 0.0) + P0.dmin[a] * inst.period_years

    def crit(k):
        return sum(A[a].classical_criticality for a in P0.clusters[k])

    if variant == "urgency":
        def key(k):
            return (-max(xy(a) for a in P0.clusters[k]), -crit(k), k)
        name = "mosca"
    else:
        def key(k):
            return (-int(any(xy(a) > z for a in P0.clusters[k])), -crit(k), k)
        name = "mosca_criticality"
    return serial_sgs(P0, key, name)


def roadmap_level(P: Prepared, a: str) -> int:
    """Quantum risk level of asset a (3 high, 2 medium, 1 low) following the rough
    classification of the EU coordinated roadmap for the transition to PQC
    (NIS Cooperation Group, 2025, Section 3), for use cases protected by
    quantum-vulnerable public-key cryptography:
      - confidentiality to protect                      -> at least medium;
      - confidentiality for at least 10 years            -> high;
      - transition effort of more than 8 years           -> at least medium;
      - such an effort and a high impact (e.g. signed
        software updates)                                -> high.
    Here confidentiality is protected when the key exchange is vulnerable and the
    data have value (V_a > 0), the effort is the shortest migration time of the
    asset, and the impact is high when its signatures are vulnerable with a
    forgery loss (omega_a > 0) or its data must remain confidential 10 years."""
    A = P.inst.asset_index()[a]
    conf = A.kem_vulnerable and A.V > 0
    long_conf = conf and A.L >= 10
    high_effort = P.dmin[a] * P.inst.period_years > 8
    high_impact = long_conf or (A.sig_vulnerable and A.omega > 0)
    if long_conf or (high_effort and high_impact):
        return 3
    if conf or high_effort:
        return 2
    return 1


def eu_roadmap(P: Prepared) -> Schedule:
    """Priority by the quantum risk level of the EU roadmap (high, medium, low)
    and, within each level, by classical criticality: the order of an
    organisation that follows the roadmap. A cluster takes the highest level of
    its members."""
    P0 = _no_proxy(P)
    A = P0.inst.asset_index()
    level = {a: roadmap_level(P0, a) for a in P0.ids}

    def key(k):
        ms = P0.clusters[k]
        return (-max(level[a] for a in ms), -sum(A[a].classical_criticality for a in ms), k)
    return serial_sgs(P0, key, "roadmap")


def roadmap_deadlines(P: Prepared, start_year: float) -> dict[str, int]:
    """Deadlines of the EU roadmap, in periods from the start of the plan
    (`start_year`, e.g. 2027.0 for 1 January 2027): high-risk assets by the end
    of 2030 and medium-risk ones by the end of 2035; low-risk assets have none."""
    out = {}
    for a in P.ids:
        lev = roadmap_level(P, a)
        if lev >= 2:
            end = 2031.0 if lev == 3 else 2036.0
            out[a] = max(0, int((end - start_year) / P.inst.period_years))
    return out


def lft(P: Prepared) -> Schedule:
    """Classical RCPSP rule: latest finish time (LFT) first (Kolisch, 1996)."""
    P0 = _no_proxy(P)

    def key(k):
        return (min(P0.LF[a] for a in P0.clusters[k]), k)
    return serial_sgs(P0, key, "lft")


# Effort factor per phase from Gharote et al. (Table I: EAF_j / EAF_1).
_EAF = [9.157, 8.578, 8.066, 7.611]


def _eaf_at(x: float) -> float:
    """Effort factor at position x of the horizon measured in original phases
    (x = 0..4): the values of Table I at x = 0, 1, 2, 3, geometric interpolation
    between them and geometric extrapolation beyond 3. With 4 phases it gives
    Table I exactly; with more phases, learning progresses the same over the
    horizon instead of per phase."""
    if x >= 3:
        return _EAF[3] * (_EAF[3] / _EAF[2]) ** (x - 3)
    i = int(math.floor(x))
    return _EAF[i] * (_EAF[i + 1] / _EAF[i]) ** (x - i)


def pqc_planner(P: Prepared, n_phases: int = 4, growth: float = 0.5,
                require_category_in_q1: bool = True, time_limit: float = 30.0,
                scores: dict[str, float] | None = None, capacity: str = "phase") -> Schedule:
    """`scores`: initial risk score of each asset before scaling to [0, 11]; by
    default its mean delay cost in our model (the most favourable choice for
    PQC Planner). `growth`: growth of the risk per phase.

    `capacity`: "phase" (original): the effort of the assets of each phase fits
    in the capacity of that phase, so each asset must fit in one phase;
    "cumulative": the effort of the assets of the first j phases fits in the
    capacity of those phases, so an asset can use the slack of earlier phases
    (needed with many short phases, where long assets fit in no single phase).
    With more than 4 phases, constraint (7) applies to the first quarter of the
    horizon."""
    P0 = _no_proxy(P)
    inst = P0.inst
    A = inst.asset_index()
    ids = P0.ids
    Q = n_phases
    plen = math.ceil(inst.T / Q)
    cap = len(inst.workers) * plen
    rates = {a: _rate(P0, a) for a in ids} if scores is None else {a: float(scores[a]) for a in ids}
    rmax = max(rates.values()) or 1.0
    v_init = {a: 11.0 * rates[a] / rmax for a in ids}
    eaf = [_eaf_at(4 * j / Q) / _EAF[0] for j in range(Q)]
    effort = {a: min(len(m.team) * m.p for m in P0.modes[a]) for a in ids}

    def build(with_q1: bool):
        m = cp_model.CpModel()
        x = {(a, j): m.NewBoolVar(f"x_{a}_{j}") for a in ids for j in range(Q)}
        ph = {}
        for a in ids:
            m.AddExactlyOne(x[a, j] for j in range(Q))                       # (3)
            ph[a] = sum(j * x[a, j] for j in range(Q))
        for arc in inst.arcs:                                               # (4)
            if arc.type == "N":
                continue
            m.Add(ph[arc.dst] >= ph[arc.src])
            if arc.type == "B":
                m.Add(ph[arc.dst] == ph[arc.src])
        for j in range(Q):                                                  # (5)-(6)
            if capacity == "phase":
                m.Add(sum(math.ceil(effort[a] * eaf[j]) * x[a, j] for a in ids) <= cap)
            else:
                m.Add(sum(math.ceil(effort[a] * eaf[i]) * x[a, i] for a in ids for i in range(j + 1))
                      <= cap * (j + 1))
        if with_q1:                                                         # (7)
            first = [j for j in range(Q) if 4 * j < Q] or [0]
            cats: dict[str, list[str]] = {}
            for a in ids:
                cats.setdefault(A[a].category, []).append(a)
            for members in cats.values():
                if first == [0]:
                    m.Add(sum(x[a, 0] for a in members) >= 1)
                else:
                    m.Add(sum(x[a, j] for a in members for j in first) >= 1)
        m.Minimize(sum(int(round(1000 * v_init[a] * math.exp(growth * j))) * x[a, j]
                       for a in ids for j in range(Q)))                     # (1)-(2)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit
        solver.parameters.num_search_workers = 1          # deterministic (ties among optimal phase assignments)
        st = solver.Solve(m)
        ilp.update(status=solver.StatusName(st), seconds=solver.WallTime(), q1=with_q1)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None
        return {a: next(j for j in range(Q) if solver.Value(x[a, j])) for a in ids}

    t0 = time.perf_counter()
    ilp = {}                                   # status of the last phase-assignment model solved
    phase = build(require_category_in_q1) or build(False)
    if phase is None:
        return Schedule("pqc_planner", {}, status="INFEASIBLE_PHASES",
                        seconds=time.perf_counter() - t0)

    def key(k):
        members = P0.clusters[k]
        return (min(phase[a] for a in members), -sum(v_init[a] for a in members), k)
    sched = serial_sgs(P0, key, "pqc_planner")
    sched.seconds += time.perf_counter() - t0
    sched.info["phases"] = phase
    sched.info["ilp_status"] = ilp.get("status")
    sched.info["ilp_seconds"] = ilp.get("seconds")
    sched.info["ilp_q1_constraint"] = ilp.get("q1")
    return sched


def random_plan(P: Prepared, seed: int = 0) -> Schedule:
    """Plan with no information: serial SGS in a random order compatible with the
    precedences (each eligible cluster gets a random priority) and the mode that
    finishes earliest. Starting point of the SA in the experiment without rules."""
    import random
    P0 = _no_proxy(P)
    rng = random.Random(seed)
    pri = [rng.random() for _ in P0.clusters]
    return serial_sgs(P0, lambda k: (pri[k], k), "random")


def from_plan(P: Prepared, plans: dict[str, AssetPlan], name: str,
              keep_modes: bool = True) -> Schedule:
    """Execute on P a plan computed for other data: serial SGS in the order of its
    switch-overs (ties: its starts) and, with `keep_modes`, with the same team for
    each asset when that team is still a mode of P (otherwise the SGS chooses).
    Each activity starts as early as P allows, so the plan is shifted to the
    right when durations grow or vendor dates slip, and never violates P."""
    P0 = _no_proxy(P)

    def key(k):
        m = P0.clusters[k]
        return (min(plans[a].cutover for a in m), min(plans[a].start for a in m), k)
    force = {}
    if keep_modes:
        for a, pl in plans.items():
            for i, md in enumerate(P0.modes.get(a, [])):
                if tuple(md.team) == tuple(pl.team):
                    force[a] = i
                    break
    rank = {a: i for k in range(len(P0.clusters))
            for i, a in enumerate(sorted(P0.clusters[k], key=lambda a: (plans[a].start, a)))}
    return serial_sgs(P0, key, name, force_modes=force, member_rank=rank)


def smith_horizon(inst, gamma: float, set_T=None, max_iter: int = 30) -> tuple[int, int]:
    """T = ceil(gamma * end of Smith's plan), solved as a fixed point.

    Smith's order uses the mean cost per period within the horizon, which
    depends on T; T <- ceil(gamma * M(T)) is iterated until it repeats. If the
    process oscillates, the largest visited T in which Smith's plan fits is
    returned. It is deterministic and independent of the compared methods.
    `set_T(inst, T)` applies T to the instance (e.g. recomputing windows).
    Returns (T, M) with M the end of Smith's plan for that T."""
    import copy
    set_T = set_T or (lambda i, T: setattr(i, "T", T) or i)
    work = copy.deepcopy(inst)
    work = set_T(work, max(work.T, 4))
    seen: dict[int, int] = {}
    for _ in range(max_iter):
        P = prepare(work)
        if P.issues:
            work = set_T(work, 2 * work.T)
            continue
        s = smith(P)
        if not s.plans or s.status == "NO_SCHEDULE":
            work = set_T(work, 2 * work.T)
            continue
        M = s.makespan
        seen[work.T] = M
        T_new = max(1, math.ceil(gamma * M))
        if T_new == work.T and M <= work.T:
            return work.T, M
        if T_new in seen:                       # cycle: the largest visited T in which it fits
            ok = [T for T, m in seen.items() if m <= T]
            if ok:
                T = max(ok)
                return T, seen[T]
        work = set_T(work, T_new)
        if work.T != T_new and work.T in seen and seen[work.T] <= work.T:
            return work.T, seen[work.T]         # set_T rounds (windows) and it was already visited
    raise RuntimeError("no T compatible with Smith's plan was found")


def heuristic_makespan(inst) -> int:
    """Largest end among three baselines, ignoring the horizon T of the instance.

    Kept for completeness (the generator uses `smith_horizon`). If a heuristic
    finds no plan, the provisional horizon is enlarged and the call is retried.
    """
    import copy
    work = copy.deepcopy(inst)
    for _ in range(6):
        P = prepare(work)
        if P.issues:
            work.T *= 2
            continue
        scheds = [smith(P), criticality_only(P), pqc_planner(P, time_limit=10)]
        if all(s.plans and s.status in ("FEASIBLE", "EXCEEDS_T") for s in scheds):
            return max(s.makespan for s in scheds)
        work.T *= 2
    raise RuntimeError("no heuristic plan was found")
