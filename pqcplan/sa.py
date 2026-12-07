"""Simulated annealing (SA) over cluster lists and modes (Section 4.3 of the paper).

It follows the classical scheme for the multi-mode RCPSP (Bouleimen and
Lecocq, EJOR 2003): a solution is an activity list compatible with the
precedences plus one mode per activity, and each candidate is decoded with the
serial SGS. Here the activities are the clusters (their members are switched
over together) and the mode is the team of each asset.

Moves
  - insertion: a cluster is moved to another position between its last
    predecessor and its first successor, so the list stays compatible;
  - mode: another team is fixed for an asset, or the SGS is again allowed to
    choose the one that finishes earliest;
  - proxy (if the instance admits it): the proxy of a candidate asset is added
    or removed;
  - internal order: the order of the members of a cluster is changed, which
    decides which member releases its dependants first.

Cost: exposure of the plan; if the plan exceeds T or a deadline, a penalty
proportional to the delay is added. Geometric cooling as a function of the
elapsed time, with the initial temperature calibrated to accept with
probability 0.5 a typical worsening of the first moves. It never returns a plan
worse than the starting one.
"""
from __future__ import annotations

import math
import random
import time

from .baselines import _no_proxy, _rate, serial_sgs
from .model import Schedule
from .preprocess import Prepared


def _cluster_graph(P: Prepared):
    K = len(P.clusters)
    preds = {k: set() for k in range(K)}
    succs = {k: set() for k in range(K)}
    for p in P.precs:
        a, b = P.cluster_of[p.src], P.cluster_of[p.dst]
        if a != b:
            preds[b].add(a)
            succs[a].add(b)
    return preds, succs


def _decode(P: Prepared, P0: Prepared, order: list[int], force: dict[str, int],
            prox: frozenset[str], rank: dict[str, int] | None = None) -> Schedule:
    pos = {k: i for i, k in enumerate(order)}
    return serial_sgs(P, lambda k: pos[k], "sa", force_modes=force, proxies=prox, base=P0,
                      member_rank=rank)


def initial_state(P0: Prepared, init: Schedule, preds: dict, cand_proxy: list[str]):
    """Solution (cluster list, fixed modes, proxies, order inside the clusters)
    that reproduces the plan `init` when decoded by the serial SGS."""
    K = len(P0.clusters)
    # Compatible list: clusters by start in the initial solution (with its modes
    # fixed, the serial SGS reproduces it or brings it forward) and, on ties, in
    # topological order.
    S = {k: (min(init.plans[a].start for a in P0.clusters[k]),
             max(init.plans[a].cutover for a in P0.clusters[k])) for k in range(K)}
    order, done = [], set()
    while len(order) < K:
        k = min((k for k in range(K) if k not in done and preds[k] <= done), key=lambda k: (S[k], k))
        order.append(k)
        done.add(k)
    force: dict[str, int] = {}
    for a, pl in init.plans.items():
        for i, md in enumerate(P0.modes[a]):
            if tuple(md.team) == tuple(pl.team) and pl.p in (md.p, md.p_learned):
                force[a] = i
                break
    prox = frozenset(a for a, pl in init.plans.items() if pl.proxy and a in cand_proxy)
    # Order inside each cluster: by start in the initial solution.
    rank = {a: i for k in range(K) for i, a in
            enumerate(sorted(P0.clusters[k], key=lambda a: (init.plans[a].start, a)))}
    return order, force, prox, rank


def _cost(P0: Prepared, s: Schedule, penalty: float) -> float:
    if s.status == "FEASIBLE":
        return s.exposure
    if s.status == "EXCEEDS_T":
        A = P0.inst.asset_index()
        late = 0
        for a, pl in s.plans.items():
            lim = P0.inst.T if A[a].deadline is None else min(P0.inst.T, A[a].deadline)
            late += max(0, pl.cutover - lim)
        return s.exposure + penalty * late
    return math.inf


def simulated_annealing(P: Prepared, time_limit: float = 60.0, seed: int = 0,
                        init: Schedule | None = None, checkpoints: tuple[float, ...] = (),
                        final_temp_ratio: float = 1e-3, p_mode: float = 0.3,
                        p_proxy: float = 0.15, p_rank: float = 0.1,
                        calib_feasible: bool = False, max_evals: int | None = None,
                        stall_window: float | None = None, stall_tol: float = 0.0) -> Schedule:
    """Return the best plan found. `checkpoints` (seconds) stores in
    info["checkpoints"][t] the best plan available at that moment, so that it
    can be used as a CP-SAT hint with the same total budget.

    `stall_window` (optional, off by default): also stop when the best cost has
    improved by less than the relative `stall_tol` over the last `stall_window`
    seconds (info["stalled"] = True). The temperature still follows `time_limit`.

    `max_evals`: also stop after this number of decoded plans (schedules), the
    machine-independent budget of Kolisch and Hartmann; the temperature then
    decreases with the larger of the shares of time and of evaluations used.

    `init`: starting plan (the experiments pass the best priority rule; without
    it, Smith's rule is used).

    `calib_feasible`: calibrate the initial temperature only with neighbours
    that meet T and the deadlines. With a tight deadline many neighbours violate
    it and their penalty would make the temperature explode: the search would
    wander among late plans and might not improve the starting point."""
    t0 = time.perf_counter()
    P0 = _no_proxy(P)
    cand_proxy = sorted(P.proxy_modes) if P.use_proxy else []
    rng = random.Random(seed)
    preds, succs = _cluster_graph(P0)
    K = len(P0.clusters)

    # Initial order: the given plan (or, without one, Smith's rule).
    if init is None:
        def key(k):
            w = sum(_rate(P0, a) for a in P0.clusters[k])
            p = max(P0.dmin[a] for a in P0.clusters[k])
            return (-w / p, k)
        init = serial_sgs(P0, key, "smith")
    if not init.plans or init.status == "NO_SCHEDULE":
        return Schedule("sa", {}, status="NO_SCHEDULE", seconds=time.perf_counter() - t0)
    order, force, prox, rank = initial_state(P0, init, preds, cand_proxy)
    big = [k for k in range(K) if len(P0.clusters[k]) > 1]
    multi = [a for a in P0.ids if len(P0.modes[a]) > 1]
    penalty = max(float(P0.G(a)[-1]) for a in P0.ids) or 1.0

    state = (order, force, prox, rank)
    cur = _decode(P, P0, *state)
    cur_cost = _cost(P0, cur, penalty)
    best, best_cost = cur, cur_cost
    init_cost = _cost(P0, init, penalty)
    if init_cost < best_cost:                   # never return something worse than the starting point
        best, best_cost = init, init_cost
    evals, accepted = 1, 0
    trace = [(time.perf_counter() - t0, best_cost)]   # (seconds, best cost) at each improvement
    pending = sorted(checkpoints)
    snaps: dict[float, Schedule] = {}

    def neighbour():
        o, f, x, rk = state
        r = rng.random()
        if cand_proxy and r < p_proxy:              # add or remove a proxy
            return o, f, x ^ {rng.choice(cand_proxy)}, rk
        r -= p_proxy if cand_proxy else 0
        if big and r < p_rank:                      # another order inside a cluster
            mem = list(P0.clusters[rng.choice(big)])
            rng.shuffle(mem)
            rk = dict(rk)
            rk.update({a: i for i, a in enumerate(mem)})
            return o, f, x, rk
        r -= p_rank if big else 0
        if multi and r < p_mode:
            a = rng.choice(multi)
            f = dict(f)
            choice = rng.randrange(-1, len(P0.modes[a]))
            if choice < 0:
                f.pop(a, None)
            else:
                f[a] = choice
            return o, f, x, rk
        if K < 2:
            return o, f, x, rk
        i = rng.randrange(K)
        k = o[i]
        o = o[:i] + o[i + 1:]
        where = {c: j for j, c in enumerate(o)}
        lo = max((where[c] + 1 for c in preds[k]), default=0)
        hi = min((where[c] for c in succs[k]), default=len(o))
        j = rng.randint(lo, hi)
        o.insert(j, k)
        return o, f, x, rk

    # Calibration: mean worsening over a few moves.
    deltas = []
    for _ in range(min(30, 5 + K)):
        cs = _decode(P, P0, *neighbour())
        c = _cost(P0, cs, penalty)
        evals += 1
        if calib_feasible and cs.status != "FEASIBLE":
            continue
        if math.isfinite(c) and c > cur_cost:
            deltas.append(c - cur_cost)
    temp0 = (sum(deltas) / len(deltas) / math.log(2)) if deltas else max(1.0, 0.01 * cur_cost)
    temp = temp0

    stalled, next_check = False, stall_window or 0.0
    while True:
        elapsed = time.perf_counter() - t0
        if stall_window and elapsed >= next_check:   # optional stop when the best plan stalls
            next_check = elapsed + 1.0
            then = [v for t, v in trace if t <= elapsed - stall_window]
            if then and then[-1] - best_cost < stall_tol * then[-1]:
                stalled = True
                break
        while pending and elapsed >= pending[0]:
            snaps[pending.pop(0)] = best
        progress = elapsed / time_limit
        if max_evals:
            progress = max(progress, evals / max_evals)
        if progress >= 1:
            break
        temp = temp0 * final_temp_ratio ** progress
        nb = neighbour()
        cand = _decode(P, P0, *nb)
        evals += 1
        c = _cost(P0, cand, penalty)
        if not math.isfinite(c):
            continue
        if c <= cur_cost or rng.random() < math.exp(-(c - cur_cost) / temp):
            state, cur, cur_cost = nb, cand, c
            accepted += 1
            if c < best_cost:
                best, best_cost = cand, c
                trace.append((time.perf_counter() - t0, c))
    for t in pending:
        snaps[t] = best
    out = Schedule("sa", best.plans, status=best.status, exposure=best.exposure,
                   seconds=time.perf_counter() - t0, makespan=best.makespan)
    out.info.update(evaluations=evals, accepted=accepted, temp0=temp0,
                    checkpoints=snaps, cost=best_cost, trace=trace, stalled=stalled)
    if best.status == "EXCEEDS_T":
        out.info["late_assets"] = best.info.get("late_assets")
    return out
