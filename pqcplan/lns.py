"""Large neighbourhood search (LNS) with CP-SAT subproblems.

Starting from a feasible plan, each iteration frees a subset of the assets
(the neighbourhood), fixes the start, end, switch-over, mode and proxy of all
the others at their values in the incumbent, and re-optimises the freed assets
with CP-SAT for a few seconds, warm-started from the incumbent. The new plan is
kept if it lowers the exposure. This is the fix-and-optimise scheme of Shaw
(1998) and Pisinger and Ropke (2010), with three problem-specific
neighbourhoods chosen adaptively (Ropke and Pisinger, 2006):

  - time: the assets whose work or switch-over is closest to a random date,
    so that the plan can be reordered locally in time;
  - workers: the assets migrated by a random group of workers, so that work
    can be exchanged between them;
  - graph: a random asset and its neighbours in the dependency graph, so that
    a chain of dependent assets can be moved together.

Every neighbourhood is closed under clusters (their members are switched over
together). The size of the neighbourhood adapts: it grows when CP-SAT proves
the subproblem optimal and shrinks when it does not, as in the LNS workers of
CP-SAT itself. The incumbent is always feasible, so every subproblem has a
solution (its hint).
"""
from __future__ import annotations

import math
import random
import threading
import time

from ortools.sat.python import cp_model

from .model import (AssetPlan, Schedule, build_model, evaluate, extract_plans, hint_values,
                    set_hint, tidy_retirement)
from .preprocess import Prepared

OPERATORS = ("time", "workers", "graph")


def _fix(mm: cp_model.CpModel, ctx, a: str, pl: AssetPlan) -> None:
    """Fix asset a of the clone mm at its plan pl."""
    iv = mm.get_int_var_from_proto_index
    mm.Add(iv(ctx.s[a].Index()) == pl.start)
    mm.Add(iv(ctx.e[a].Index()) == pl.end)
    mm.Add(iv(ctx.c[a].Index()) == pl.cutover)
    for x, md, learned in ctx.mode_vars[a]:
        mm.Add(iv(x.Index()) == int(md.team == pl.team and learned == pl.learned))
    if a in ctx.proxy_vars:
        u, sP, eP, sR, eR, xp_list, xr_list = ctx.proxy_vars[a]
        used = bool(pl.proxy)
        mm.Add(iv(u.Index()) == int(used))
        if used:
            mm.Add(iv(sP.Index()) == pl.proxy_start)
            mm.Add(iv(eP.Index()) == pl.proxy_end)
            mm.Add(iv(sR.Index()) == pl.retire_start)
            mm.Add(iv(eR.Index()) == pl.retire_end)
            for x, w, _ in xp_list:
                mm.Add(iv(x.Index()) == int(w == pl.proxy_worker))
            for x, w, _ in xr_list:
                mm.Add(iv(x.Index()) == int(w == pl.retire_worker))


def large_neighbourhood_search(P: Prepared, init: Schedule, time_limit: float = 60.0,
                               seed: int = 0, sub_time: float = 5.0, num_workers: int = 2,
                               size0: int = 30, min_size: int = 8,
                               reaction: float = 0.2, max_memory_mb: int | None = None,
                               stall_window: float | None = None, stall_tol: float = 0.0) -> Schedule:
    """Improve the feasible plan `init` by LNS for `time_limit` seconds.

    `sub_time`: time limit of each CP-SAT subproblem; `size0`: initial number of
    freed assets; `reaction`: weight of the last scores in the adaptive choice of
    the neighbourhood. Returns the best plan, with info["trace"] = [(seconds,
    exposure)] at each improvement and statistics per neighbourhood.

    `stall_window` (optional, off by default): also stop when the exposure has
    improved by less than the relative `stall_tol` over the last `stall_window`
    seconds (info["stalled"] = True)."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    if not init.plans or init.status not in ("FEASIBLE", "OPTIMAL"):
        return Schedule("lns", {}, status="NO_SCHEDULE")
    ctx = build_model(P)
    n = len(P.ids)
    cl_of = P.cluster_of
    members = {k: list(ms) for k, ms in enumerate(P.clusters)}
    nbrs: dict[str, set[str]] = {a: set() for a in P.ids}
    for p in P.precs:
        nbrs[p.src].add(p.dst)
        nbrs[p.dst].add(p.src)

    inc = {a: pl for a, pl in init.plans.items()}
    inc_obj = evaluate(P, inc)
    trace = [(time.perf_counter() - t0, inc_obj)]
    weight = {o: 1.0 for o in OPERATORS}
    stats = {o: {"used": 0, "improved": 0} for o in OPERATORS}
    size = min(size0, n)
    it = 0
    proven = False
    slow: list = []

    def close(chosen: set[str]) -> set[str]:
        out = set()
        for a in chosen:
            out.update(members[cl_of[a]])
        return out

    def neighbourhood(op: str) -> set[str]:
        if op == "time":
            t = rng.uniform(0, max(pl.cutover for pl in inc.values()))
            dist = sorted(P.ids, key=lambda a: (max(0.0, inc[a].start - t, t - inc[a].cutover),
                                                rng.random()))
            return close(set(dist[:size]))
        if op == "workers":
            ws = [w.id for w in P.inst.workers]
            rng.shuffle(ws)
            chosen: set[str] = set()
            for w in ws:
                chosen |= {a for a, pl in inc.items() if w in pl.team}
                if len(chosen) >= size:
                    break
            if len(chosen) > size:
                chosen = set(rng.sample(sorted(chosen), size))
            return close(chosen)
        # graph: breadth-first search from a random asset
        start = rng.choice(P.ids)
        chosen, frontier = {start}, [start]
        while frontier and len(chosen) < size:
            a = frontier.pop(0)
            nb = sorted(nbrs[a] - chosen)
            rng.shuffle(nb)
            for b in nb:
                if len(chosen) >= size:
                    break
                chosen.add(b)
                frontier.append(b)
        if len(chosen) < size:                    # small component: complete at random
            rest = sorted(set(P.ids) - chosen)
            chosen |= set(rng.sample(rest, min(size - len(chosen), len(rest))))
        return close(chosen)

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = num_workers
    if max_memory_mb:
        solver.parameters.max_memory_in_mb = max_memory_mb
    stalled = False
    while True:
        elapsed = time.perf_counter() - t0
        left = time_limit - elapsed
        if left <= 0.5:
            break
        if stall_window and elapsed >= stall_window:
            then = [v for t, v in trace if t <= elapsed - stall_window]
            obj_then = then[-1] if then else trace[0][1]
            if obj_then - inc_obj < stall_tol * obj_then:
                stalled = True
                break
        it += 1
        tot = sum(weight.values())
        r, op = rng.random() * tot, OPERATORS[-1]
        for o in OPERATORS:
            r -= weight[o]
            if r <= 0:
                op = o
                break
        free = neighbourhood(op)
        stats[op]["used"] += 1
        mm = ctx.m.Clone()
        for a in P.ids:
            if a not in free:
                _fix(mm, ctx, a, inc[a])
        set_hint(mm, hint_values(ctx, Schedule("lns", inc)))
        solver.parameters.max_time_in_seconds = min(sub_time, left)
        solver.parameters.random_seed = seed + it
        t_it = time.perf_counter()
        # Watchdog: CP-SAT normally honours its time limit, but on a loaded machine
        # some subproblems overran it by up to hours; stop them from outside.
        watchdog = threading.Timer(min(sub_time, left) + 2.0, solver.stop_search)
        watchdog.daemon = True
        watchdog.start()
        st = solver.Solve(mm)
        watchdog.cancel()
        dt = time.perf_counter() - t_it
        if dt > 2 * sub_time + 5:                     # diagnostic: subproblem far over its limit
            slow.append((it, op, len(free), solver.StatusName(st), round(dt, 1),
                         round(solver.WallTime(), 1)))
        score = 0.0
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            plans = extract_plans(ctx, P, solver.Value)
            obj = evaluate(P, plans)
            if obj < inc_obj * (1 - 1e-9):
                inc, inc_obj = plans, obj
                trace.append((time.perf_counter() - t0, obj))
                stats[op]["improved"] += 1
                score = 3.0
        weight[op] = (1 - reaction) * weight[op] + reaction * max(score, 0.1)
        if st == cp_model.OPTIMAL and len(free) == n:
            proven = True                         # the whole problem was solved to optimality
            break
        if st == cp_model.OPTIMAL:
            size = min(n, max(size + 1, int(math.ceil(size * 1.1))))
        else:
            size = max(min_size, int(size * 0.9))

    tidy_retirement(P, inc)
    out = Schedule("lns", inc, status="FEASIBLE", exposure=evaluate(P, inc),
                   seconds=time.perf_counter() - t0,
                   makespan=max(pl.cutover for pl in inc.values()))
    out.info.update(trace=trace, iterations=it, final_size=size, operators=stats,
                    weights=weight, proven_optimal=proven, slow_iterations=slow, stalled=stalled)
    return out
