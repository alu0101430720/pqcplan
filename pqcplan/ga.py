"""Genetic algorithm (GA) over cluster lists and modes.

It follows the activity-list GA of Hartmann (1998; 2001 for the multi-mode
RCPSP), which, with scatter search, is among the best heuristics for the RCPSP
in the comparisons of Kolisch and Hartmann (2006). A solution is the same as in
the SA (pqcplan/sa.py): a list of clusters compatible with the precedences,
the mode fixed for some assets, the set of assets with a proxy and the order of
the assets inside each cluster; it is decoded with the same serial SGS.

  - initial population: the priority rules given, mutated copies of the best
    of them and random lists compatible with the precedences;
  - parents: binary tournament;
  - crossover: the two-point crossover of Hartmann for the list, which keeps it
    compatible with the precedences, and uniform crossover for the modes, the
    proxies and the order inside each cluster;
  - mutation: the moves of the SA (insertion, mode, proxy, internal order);
  - replacement: elitist, the best `pop_size` of parents and children.

It stops on time or, with `max_evals`, after that number of decoded plans.
The defaults (population of 20, mutation probability 0.5) come from the tuning
of Section 6.5 (experiments/compare_methods.py --tune ga, ga2).
It never returns a plan worse than the best initial one.
"""
from __future__ import annotations

import math
import random
import time

from .baselines import _no_proxy
from .model import Schedule
from .preprocess import Prepared
from .sa import _cluster_graph, _cost, _decode, initial_state


def genetic_algorithm(P: Prepared, time_limit: float = 60.0, seed: int = 0,
                      inits: list[Schedule] | None = None, pop_size: int = 20,
                      p_mutation: float = 0.5, p_mode: float = 0.3, p_proxy: float = 0.15,
                      p_rank: float = 0.1, max_evals: int | None = None) -> Schedule:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    P0 = _no_proxy(P)
    cand_proxy = sorted(P.proxy_modes) if P.use_proxy else []
    preds, succs = _cluster_graph(P0)
    K = len(P0.clusters)
    big = [k for k in range(K) if len(P0.clusters[k]) > 1]
    multi = [a for a in P0.ids if len(P0.modes[a]) > 1]
    penalty = max(float(P0.G(a)[-1]) for a in P0.ids) or 1.0
    inits = [s for s in (inits or []) if s is not None and s.plans and s.status == "FEASIBLE"]
    if not inits:
        return Schedule("ga", {}, status="NO_SCHEDULE", seconds=time.perf_counter() - t0)
    evals = 0
    best_init = min(inits, key=lambda s: _cost(P0, s, penalty))

    def evaluate(ind):
        nonlocal evals
        evals += 1
        s = _decode(P, P0, *ind)
        return _cost(P0, s, penalty), s

    def random_order():
        order, done = [], set()
        ready = [k for k in range(K) if not preds[k]]
        while ready:
            k = ready.pop(rng.randrange(len(ready)))
            order.append(k)
            done.add(k)
            ready += [j for j in succs[k] if j not in done and j not in ready and preds[j] <= done]
        return order

    def mutate(ind):
        o, f, x, rk = ind
        r = rng.random()
        if cand_proxy and r < p_proxy:
            return o, f, x ^ {rng.choice(cand_proxy)}, rk
        r -= p_proxy if cand_proxy else 0
        if big and r < p_rank:
            mem = list(P0.clusters[rng.choice(big)])
            rng.shuffle(mem)
            rk = dict(rk)
            rk.update({a: i for i, a in enumerate(mem)})
            return o, f, x, rk
        r -= p_rank if big else 0
        if multi and r < p_mode:
            a = rng.choice(multi)
            f = dict(f)
            c = rng.randrange(-1, len(P0.modes[a]))
            if c < 0:
                f.pop(a, None)
            else:
                f[a] = c
            return o, f, x, rk
        if K < 2:
            return ind
        i = rng.randrange(K)
        k = o[i]
        o = o[:i] + o[i + 1:]
        where = {c: j for j, c in enumerate(o)}
        lo = max((where[c] + 1 for c in preds[k]), default=0)
        hi = min((where[c] for c in succs[k]), default=len(o))
        o.insert(rng.randint(lo, hi), k)
        return o, f, x, rk

    def crossover(fa, mo):
        """Two-point crossover of Hartmann for the list; uniform for the rest."""
        q1, q2 = sorted(rng.sample(range(K + 1), 2)) if K > 1 else (0, K)
        head = fa[0][:q1]
        taken = set(head)
        mid = [k for k in mo[0] if k not in taken][:q2 - q1]
        taken |= set(mid)
        order = head + mid + [k for k in fa[0] if k not in taken]
        force = {}
        for a in multi:
            src = fa[1] if rng.random() < 0.5 else mo[1]
            if a in src:
                force[a] = src[a]
        prox = frozenset(a for a in cand_proxy if a in (fa[2] if rng.random() < 0.5 else mo[2]))
        rank = {}
        for k in range(K):
            src = fa[3] if rng.random() < 0.5 else mo[3]
            rank.update({a: src[a] for a in P0.clusters[k]})
        return order, force, prox, rank

    def out_of_budget():
        return (time.perf_counter() - t0 >= time_limit) or (max_evals is not None and evals >= max_evals)

    # Initial population
    pop = []
    for s in inits:
        ind = initial_state(P0, s, preds, cand_proxy)
        pop.append((*evaluate(ind), ind))
    base = initial_state(P0, best_init, preds, cand_proxy)
    while len(pop) < pop_size and not out_of_budget():
        if len(pop) % 2:
            ind = base
            for _ in range(1 + rng.randrange(3)):
                ind = mutate(ind)
        else:
            ind = (random_order(), {}, frozenset(), base[3])
        pop.append((*evaluate(ind), ind))
    pop.sort(key=lambda t: t[0])
    feas = [t for t in pop if t[1].status == "FEASIBLE"]
    best_cost, best = (feas[0][0], feas[0][1]) if feas else (math.inf, best_init)
    init_cost = _cost(P0, best_init, penalty)
    if init_cost <= best_cost:
        best_cost, best = init_cost, best_init
    trace = [(time.perf_counter() - t0, best_cost)]
    gens = 0

    def tournament():
        a, b = rng.randrange(len(pop)), rng.randrange(len(pop))
        return pop[min(a, b)][2]                     # pop is sorted by cost

    while not out_of_budget():
        gens += 1
        children = []
        while len(children) < pop_size and not out_of_budget():
            fa, mo = tournament(), tournament()
            for ch in (crossover(fa, mo), crossover(mo, fa)):
                if rng.random() < p_mutation:
                    ch = mutate(ch)
                c, s = evaluate(ch)
                if math.isfinite(c):
                    children.append((c, s, ch))
                    if c < best_cost and s.status == "FEASIBLE":     # only feasible plans are returned
                        best_cost, best = c, s
                        trace.append((time.perf_counter() - t0, c))
        pop = sorted(pop + children, key=lambda t: t[0])[:pop_size]

    out = Schedule("ga", best.plans, status=best.status, exposure=best.exposure,
                   seconds=time.perf_counter() - t0, makespan=best.makespan)
    out.info.update(evaluations=evals, generations=gens, cost=best_cost, trace=trace)
    return out
