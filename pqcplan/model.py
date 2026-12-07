"""CP-SAT model (Section 3.6 of the paper; extensions in Sections 3.7 and 3.8).

Base model: non-preemptive modes, AddNoOverlap per worker and, per asset, the
cost of its switch-over read from the table of cumulative exposure (by default
with the "literals" order encoding). Extension A (proxy) and extension B
(learning, team level) are enabled with
`prepare(..., use_proxy=..., use_learning=...)`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from ortools.sat.python import cp_model

from .preprocess import Prepared


@dataclass
class AssetPlan:
    start: int
    end: int
    team: tuple[str, ...]
    p: int
    learned: bool = False
    proxy: bool = False
    proxy_worker: Optional[str] = None
    proxy_start: Optional[int] = None
    proxy_end: Optional[int] = None
    retire_worker: Optional[str] = None
    retire_start: Optional[int] = None
    retire_end: Optional[int] = None
    cutover: Optional[int] = None   # c_a: switch-over (>= end); None = end

    def __post_init__(self):
        if self.cutover is None:
            self.cutover = self.end

    @property
    def unblock(self) -> int:
        return self.proxy_end if self.proxy else self.cutover


@dataclass
class Schedule:
    method: str
    plans: dict[str, AssetPlan]
    status: str = "FEASIBLE"
    exposure: float = float("nan")      # EUR, evaluated with the unscaled tables
    bound: Optional[float] = None       # CP-SAT lower bound (EUR)
    seconds: float = 0.0
    makespan: int = 0
    info: dict = field(default_factory=dict)

    @property
    def gap(self) -> Optional[float]:
        if self.bound is None or self.exposure != self.exposure or self.exposure <= 0:
            return None
        return max(0.0, (self.exposure - self.bound) / self.exposure)


def tidy_retirement(P: Prepared, plans: dict[str, AssetPlan]) -> int:
    """Move each proxy retirement to the first free slot after the switch-over.

    The retirement has no cost in the objective, so the solver may leave it in
    any later slot; this pass moves it to the earliest one (among the workers
    qualified to retire it, respecting their maximum load). It changes neither
    the exposure nor any other activity. Returns the number of retirements moved."""
    inst = P.inst
    max_load = {w.id: (w.max_load if w.max_load is not None else 10**9) for w in inst.workers}
    busy = {w.id: [] for w in inst.workers}
    load = {w.id: 0 for w in inst.workers}
    for a, pl in plans.items():
        for w in pl.team:
            busy[w].append((pl.start, pl.end, a, "work"))
            load[w] += pl.p
        if pl.proxy:
            busy[pl.proxy_worker].append((pl.proxy_start, pl.proxy_end, a, "proxy"))
            busy[pl.retire_worker].append((pl.retire_start, pl.retire_end, a, "retire"))
            load[pl.proxy_worker] += pl.proxy_end - pl.proxy_start
            load[pl.retire_worker] += pl.retire_end - pl.retire_start
    moved = 0
    for a, pl in sorted(plans.items(), key=lambda kv: kv[1].cutover):
        if not pl.proxy:
            continue
        old = (pl.retire_start, pl.retire_end, a, "retire")
        busy[pl.retire_worker].remove(old)
        load[pl.retire_worker] -= pl.retire_end - pl.retire_start
        best = (pl.retire_end, pl.retire_start, pl.retire_worker, pl.retire_end - pl.retire_start)
        for w, p in P.retire_modes.get(a, []):
            if load[w] + p > max_load[w]:
                continue
            st = pl.cutover
            for s1, e1, _, _ in sorted(busy[w]):
                if e1 <= st:
                    continue
                if s1 >= st + p:
                    break
                st = e1
            if st + p <= inst.T and (st + p, st) < best[:2]:
                best = (st + p, st, w, p)
        en, st, w, p = best
        if (st, w) != (pl.retire_start, pl.retire_worker):
            moved += 1
        pl.retire_start, pl.retire_end, pl.retire_worker = st, en, w
        busy[w].append((st, en, a, "retire"))
        load[w] += p
    return moved


def evaluate(P: Prepared, plans: dict[str, AssetPlan]) -> float:
    """Total exposure in EUR with the unscaled tables. The exposure is only
    defined up to T: a plan that ends later is truncated at T."""
    inst_assets = P.inst.asset_index()
    total = 0.0
    for a, pl in plans.items():
        GK, GF = P.G_K[a], P.G_F[a]
        last = len(GK) - 1
        c = min(pl.cutover, last)
        if pl.proxy:
            alpha = inst_assets[a].proxy_alpha
            total += (1 - alpha) * GK[min(pl.unblock, c)] + alpha * GK[c] + GF[c]
        else:
            total += GK[c] + GF[c]
    return float(total)


@dataclass
class CpCtx:
    """CP-SAT model of an instance and the variables needed to hint, fix and
    read a plan (used by `solve` and by the large neighbourhood search)."""
    m: cp_model.CpModel
    s: dict
    e: dict
    c: dict
    y: dict
    wk: dict
    mode_vars: dict
    proxy_vars: dict
    learn_f: list
    links: list
    objective: object
    unit: float


def build_model(P: Prepared, redundant_cumulative: bool = True,
                objective_resolution: float = 1e6, cost_encoding: str = "literals",
                mode_encoding: str = "separate") -> CpCtx:
    """Build the CP-SAT model of Section 3.6 (and its extensions) for P."""
    inst = P.inst
    A = inst.asset_index()
    T = inst.T
    m = cp_model.CpModel()

    s, e, c, y, wk, g = {}, {}, {}, {}, {}, {}
    mode_vars: dict[str, list[tuple[cp_model.IntVar, object, bool]]] = {}
    proxy_vars = {}
    worker_intervals: dict[str, list] = {w.id: [] for w in inst.workers}
    worker_load: dict[str, list] = {w.id: [] for w in inst.workers}
    all_intervals, all_demands = [], []
    links = []        # (child, parent, operation, k): derived value used to complete hints
    learn_f = []      # (f_c, members) of extension B

    def optional_interval(st, en, p, lit, name):
        """Optional interval of size p linked to (st, en) only if lit is true.

        With mode_encoding="shared" all modes share st and en (the usual pattern);
        with "separate" (default) each mode has its own start variable.
        """
        if mode_encoding == "shared":
            return m.NewOptionalIntervalVar(st, p, en, lit, name)
        sm = m.NewIntVar(0, T, f"{name}_s")
        links.append((sm, st, "eq", 0))
        iv = m.NewOptionalFixedSizeIntervalVar(sm, p, lit, name)
        m.Add(sm == st).OnlyEnforceIf(lit)
        m.Add(sm + p == en).OnlyEnforceIf(lit)
        return iv

    # ---------------------------------------------------------- times and modes
    for a in P.ids:
        dom = P.end_domain[a]
        c[a] = m.NewIntVarFromDomain(cp_model.Domain.FromValues(dom), f"c_{a}")   # C3, C8, C10
        e[a] = m.NewIntVar(P.EFw[a], min(P.LFw[a], max(dom)), f"e_{a}")
        s[a] = m.NewIntVar(A[a].release, min(P.LFw[a], max(dom)) - P.dmin[a], f"s_{a}")  # C9
        m.Add(e[a] <= c[a])                                                        # C2b
        lits = []
        mode_vars[a] = []
        for i, md in enumerate(P.modes[a]):
            variants = [(md.p, False)]
            if P.use_learning and md.p_learned < md.p:
                variants.append((md.p_learned, True))
            for p, learned in variants:
                x = m.NewBoolVar(f"x_{a}_{i}_{int(learned)}")
                iv = optional_interval(s[a], e[a], p, x, f"I_{a}_{i}_{int(learned)}")
                lits.append(x)
                mode_vars[a].append((x, md, learned))
                for w in md.team:
                    worker_intervals[w].append(iv)
                    worker_load[w].append((p, x))
                all_intervals.append(iv)
                all_demands.append(len(md.team))
        m.AddExactlyOne(lits)                                              # C1, C2

    # ------------------------------------------------- extension B (learning)
    if P.use_learning:
        cats: dict[str, list[str]] = {}
        for a in P.ids:
            cats.setdefault(A[a].category, []).append(a)
        for cat, members in cats.items():
            if len(members) < 2:
                continue
            f = m.NewIntVar(0, T, f"f_{cat}")
            learn_f.append((f, members))
            m.AddMinEquality(f, [e[b] for b in members])
            for a in members:
                for x, md, learned in mode_vars[a]:
                    if learned:
                        m.Add(f <= s[a]).OnlyEnforceIf(x)

    # ---------------------------------------------------- extension A (proxy)
    for a in P.ids:
        if a not in P.proxy_modes:
            y[a], wk[a] = c[a], e[a]
            continue
        u = m.NewBoolVar(f"u_{a}")
        sP, eP = m.NewIntVar(0, T, f"sP_{a}"), m.NewIntVar(0, T, f"eP_{a}")
        sR, eR = m.NewIntVar(0, T, f"sR_{a}"), m.NewIntVar(0, T, f"eR_{a}")
        xp_list, xr_list = [], []
        for w, p in P.proxy_modes[a]:
            x = m.NewBoolVar(f"xP_{a}_{w}")
            iv = optional_interval(sP, eP, p, x, f"IP_{a}_{w}")
            worker_intervals[w].append(iv)
            worker_load[w].append((p, x))
            all_intervals.append(iv)
            all_demands.append(1)
            xp_list.append((x, w, p))
        for w, p in P.retire_modes[a]:
            x = m.NewBoolVar(f"xR_{a}_{w}")
            iv = optional_interval(sR, eR, p, x, f"IR_{a}_{w}")
            worker_intervals[w].append(iv)
            worker_load[w].append((p, x))
            all_intervals.append(iv)
            all_demands.append(1)
            xr_list.append((x, w, p))
        m.Add(sum(x for x, _, _ in xp_list) == u)                          # X1
        m.Add(sum(x for x, _, _ in xr_list) == u)
        ya = m.NewIntVar(0, T, f"y_{a}")
        m.Add(eP <= c[a]).OnlyEnforceIf(u)                                 # X2
        m.Add(sR >= c[a]).OnlyEnforceIf(u)
        m.Add(ya == eP).OnlyEnforceIf(u)
        m.Add(ya == c[a]).OnlyEnforceIf(u.Not())
        wa = m.NewIntVar(0, T, f"wk_{a}")          # when the work of the dependants is unblocked
        m.Add(wa == eP).OnlyEnforceIf(u)
        m.Add(wa == e[a]).OnlyEnforceIf(u.Not())
        wk[a] = wa
        for v in (sP, eP, sR, eR):                                          # symmetry breaking
            m.Add(v == 0).OnlyEnforceIf(u.Not())
        y[a] = ya
        proxy_vars[a] = (u, sP, eP, sR, eR, xp_list, xr_list)

    # ------------------------------------------------ precedences and clusters
    for p in P.precs:                                                      # C5, X4
        cut_src = y[p.src] if p.proxiable else c[p.src]
        work_src = wk[p.src] if p.proxiable else e[p.src]
        m.Add(cut_src <= c[p.dst])
        if p.strict:
            m.Add(work_src <= s[p.dst])
    for members in P.clusters:                                             # C6
        for a, b in zip(members, members[1:]):
            m.Add(c[a] == c[b])
    for a, b in P.bilateral_proxy:                                         # X5
        m.Add(y[b] <= c[a])
        m.Add(y[a] <= c[b])

    # ------------------------------------------------------------ resources
    for w in inst.workers:                                                 # C4, X3
        if len(worker_intervals[w.id]) > 1:
            m.AddNoOverlap(worker_intervals[w.id])
        if w.max_load is not None and w.max_load < T:                      # C7
            m.Add(sum(p * x for p, x in worker_load[w.id]) <= w.max_load)
    if redundant_cumulative and all_intervals:
        m.AddCumulative(all_intervals, all_demands, len(inst.workers))

    # ------------------------------------------------------------- objective
    total_max = sum(float(P.G(a)[-1]) for a in P.ids) or 1.0
    unit = max(total_max / objective_resolution, 1e-9)

    def table(vals):
        return [int(round(v / unit)) for v in vals]

    def cost_term(var, lo, hi, G_vals, name):
        """Cost G[var] of a non-decreasing table.

        "literals": sum_t (G[t]-G[t-1]) * [var >= t], linear in Boolean literals.
        "element":  AddElement(var, G, g).
        """
        tab = table(G_vals)
        if cost_encoding == "element":
            gv = m.NewIntVar(0, max(tab), name)
            m.AddElement(var, tab, gv)
            return gv
        expr = tab[max(lo, 0)]                       # periods that are always exposed
        for t in range(max(lo, 0) + 1, hi + 1):
            d = tab[t] - tab[t - 1]
            if d == 0:
                continue
            b = m.NewBoolVar(f"{name}_ge{t}")
            links.append((b, var, "ge", t))
            m.Add(var >= t).OnlyEnforceIf(b)
            m.Add(var <= t - 1).OnlyEnforceIf(b.Not())
            expr = expr + d * b
        return expr

    for a in P.ids:
        if a in proxy_vars:
            alpha = A[a].proxy_alpha
            dom = P.end_domain[a]
            g[a] = (cost_term(y[a], 0, max(dom), (1 - alpha) * P.G_K[a], f"g1_{a}")
                    + cost_term(c[a], dom[0], dom[-1], alpha * P.G_K[a] + P.G_F[a], f"g2_{a}"))
        else:
            dom = P.end_domain[a]
            g[a] = cost_term(c[a], dom[0], dom[-1], P.G(a), f"g_{a}")
    objective = sum(g.values())
    m.Minimize(objective)

    return CpCtx(m, s, e, c, y, wk, mode_vars, proxy_vars, learn_f, links, objective, unit)


def hint_values(ctx: CpCtx, hint: Schedule) -> dict[int, int]:
    """Complete hint for `hint`: the main variables and the auxiliary ones
    (per-mode starts, proxy, learning, cost literals), by variable index, so that
    CP-SAT starts from a full solution."""
    val: dict[int, int] = {}

    def H(var, v):
        val[var.Index()] = int(v)

    s, e, c, y, wk = ctx.s, ctx.e, ctx.c, ctx.y, ctx.wk
    for a, pl in hint.plans.items():
        if a not in s:
            continue
        H(s[a], pl.start)
        H(e[a], pl.end)
        H(c[a], pl.cutover)
        for x, md, learned in ctx.mode_vars[a]:
            H(x, md.team == pl.team and learned == pl.learned)
        if a in ctx.proxy_vars:
            u, sP, eP, sR, eR, xp_list, xr_list = ctx.proxy_vars[a]
            used = bool(pl.proxy)
            H(u, used)
            H(sP, pl.proxy_start if used else 0)
            H(eP, pl.proxy_end if used else 0)
            H(sR, pl.retire_start if used else 0)
            H(eR, pl.retire_end if used else 0)
            for x, w, _ in xp_list:
                H(x, used and w == pl.proxy_worker)
            for x, w, _ in xr_list:
                H(x, used and w == pl.retire_worker)
            H(y[a], pl.proxy_end if used else pl.cutover)
            H(wk[a], pl.proxy_end if used else pl.end)
    for f, members in ctx.learn_f:
        H(f, min(hint.plans[b].end for b in members))
    for child, parent, op, k in ctx.links:
        pv = val.get(parent.Index())
        if pv is not None:
            H(child, pv if op == "eq" else pv >= k)
    return val


def set_hint(m: cp_model.CpModel, val: dict[int, int]) -> None:
    """Replace the hint of model m (or of a clone of it) by the values `val`."""
    m.ClearHints()
    h = m.Proto().solution_hint
    h.vars.extend(val.keys())
    h.values.extend(val.values())


def extract_plans(ctx: CpCtx, P: Prepared, value) -> dict[str, AssetPlan]:
    """Plans of a CP-SAT solution; `value` maps a variable to its value."""
    plans = {}
    for a in P.ids:
        chosen = [(md, learned) for x, md, learned in ctx.mode_vars[a] if value(x)]
        md, learned = chosen[0]
        pl = AssetPlan(value(ctx.s[a]), value(ctx.e[a]), md.team,
                       md.p_learned if learned else md.p, learned, cutover=value(ctx.c[a]))
        if a in ctx.proxy_vars:
            u, sP, eP, sR, eR, xp_list, xr_list = ctx.proxy_vars[a]
            if value(u):
                pl.proxy = True
                pl.proxy_worker = next(w for x, w, _ in xp_list if value(x))
                pl.proxy_start, pl.proxy_end = value(sP), value(eP)
                pl.retire_worker = next(w for x, w, _ in xr_list if value(x))
                pl.retire_start, pl.retire_end = value(sR), value(eR)
        plans[a] = pl
    return plans


def solve(P: Prepared, time_limit: float = 60.0, num_workers: int = 8,
          lexicographic: bool = False, hint: Optional[Schedule] = None,
          redundant_cumulative: bool = True, seed: int = 0, log: bool = False,
          objective_resolution: float = 1e6, cost_encoding: str = "literals",
          presolve: bool = True, mode_encoding: str = "separate",
          record_trace: bool = False, max_memory_mb: Optional[int] = None) -> Schedule:
    """Solve the model with CP-SAT. With `record_trace`, info["trace"] stores
    (seconds, objective in EUR) at each improving solution."""
    if P.issues:
        return Schedule("cpsat", {}, status="INFEASIBLE_BOUNDS", info={"issues": P.issues})
    ctx = build_model(P, redundant_cumulative, objective_resolution, cost_encoding, mode_encoding)
    m, s, e, c, objective, unit = ctx.m, ctx.s, ctx.e, ctx.c, ctx.objective, ctx.unit
    proxy_vars, T = ctx.proxy_vars, P.inst.T
    if hint is not None and hint.plans:
        set_hint(m, hint_values(ctx, hint))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = num_workers
    if max_memory_mb:
        solver.parameters.max_memory_in_mb = max_memory_mb   # CP-SAT stops cleanly at this size
    solver.parameters.random_seed = seed
    solver.parameters.log_search_progress = log
    solver.parameters.cp_model_presolve = presolve
    t_start = time.perf_counter()
    trace: list[tuple[float, float]] = []
    if record_trace:
        class _Trace(cp_model.CpSolverSolutionCallback):
            def on_solution_callback(self):
                trace.append((time.perf_counter() - t_start, self.ObjectiveValue() * unit))
        st = solver.Solve(m, _Trace())
    else:
        st = solver.Solve(m)
    status = solver.StatusName(st)
    ok_first = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    bound = solver.BestObjectiveBound() * unit if ok_first else None
    obj_first = solver.ObjectiveValue() if ok_first else float("nan")

    def extract() -> dict[str, AssetPlan]:
        return extract_plans(ctx, P, solver.Value)

    plans = extract() if ok_first else {}
    if ok_first and lexicographic:
        best = int(round(solver.ObjectiveValue()))
        m.Add(objective <= best)
        mk = m.NewIntVar(0, T, "makespan")
        m.AddMaxEquality(mk, list(c.values()))
        # Second level: last switch-over; third: no unnecessary proxies.
        n_px = len(proxy_vars)
        m.Minimize(mk * (n_px + 1) + sum(v[0] for v in proxy_vars.values()))
        for v in list(s.values()) + list(e.values()) + list(c.values()):
            m.AddHint(v, solver.Value(v))
        rest = max(5.0, time_limit - (time.perf_counter() - t_start))
        solver.parameters.max_time_in_seconds = rest
        st2 = solver.Solve(m)
        if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            plans = extract()               # if the second phase finds nothing, keep the first
    seconds = time.perf_counter() - t_start

    if not ok_first:
        return Schedule("cpsat", {}, status=status, seconds=seconds)
    sched = Schedule("cpsat", plans, status=status, bound=bound, seconds=seconds)
    sched.info["retirements_moved"] = tidy_retirement(P, plans)
    sched.info["cp_objective"] = obj_first * unit
    if record_trace:
        sched.info["trace"] = trace
    sched.exposure = evaluate(P, plans)
    sched.makespan = max(pl.cutover for pl in plans.values())
    return sched
