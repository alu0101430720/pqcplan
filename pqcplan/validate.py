"""Independent plan validator.

Checks a Schedule against the original instance (not against the CP-SAT model)
to detect errors in the formulation or in the heuristics. Returns the list of
violations; empty = correct plan.
"""
from __future__ import annotations

import math

from .model import Schedule
from .preprocess import Prepared


def check(P: Prepared, sched: Schedule) -> list[str]:
    inst = P.inst
    A = inst.asset_index()
    T = inst.T
    out = []
    plans = sched.plans
    missing = set(P.ids) - set(plans)
    if missing:
        return [f"assets missing from the plan: {sorted(missing)}"]

    busy: dict[str, list[tuple[int, int, str]]] = {w.id: [] for w in inst.workers}
    load: dict[str, int] = {w.id: 0 for w in inst.workers}

    cat_ends: dict[str, list[tuple[int, str]]] = {}
    for a, pl in plans.items():
        cat_ends.setdefault(A[a].category, []).append((pl.end, a))

    for a, pl in plans.items():
        asset = A[a]
        md = next((m for m in P.modes[a] if m.team == pl.team), None)
        if md is None:
            out.append(f"{a}: team {pl.team} is not a valid mode")
            continue
        if pl.learned:
            if not P.use_learning or pl.p != md.p_learned:
                out.append(f"{a}: invalid learnt variant")
            others = [e for e, b in cat_ends[asset.category] if b != a]
            if not others or min(others) > pl.start:
                out.append(f"{a}: learnt variant without another asset of the category finished before")
        elif pl.p != md.p:
            out.append(f"{a}: duration {pl.p} differs from that of the mode {md.p}")
        if pl.end != pl.start + pl.p:
            out.append(f"{a}: end {pl.end} != start {pl.start} + duration {pl.p}")
        if pl.start < asset.release:
            out.append(f"{a}: starts at {pl.start}, before the vendor date {asset.release}")
        if pl.cutover < pl.end:
            out.append(f"{a}: switch-over {pl.cutover} before the end of work {pl.end}")
        if pl.cutover > T:
            out.append(f"{a}: switched over at {pl.cutover} > T={T}")
        if asset.deadline is not None and pl.cutover > asset.deadline:
            out.append(f"{a}: misses the deadline {asset.deadline}")
        if asset.windows is not None and pl.cutover not in asset.windows:
            out.append(f"{a}: switch-over {pl.cutover} outside the change windows")
        for w in pl.team:
            busy[w].append((pl.start, pl.end, a))
            load[w] += pl.p
        if pl.proxy:
            if a not in P.proxy_modes:
                out.append(f"{a}: uses a proxy that is not allowed")
            else:
                pp = dict(P.proxy_modes[a]).get(pl.proxy_worker)
                pr = dict(P.retire_modes[a]).get(pl.retire_worker)
                if pp is None or pl.proxy_end - pl.proxy_start != pp:
                    out.append(f"{a}: proxy with a wrong duration or worker")
                if pr is None or pl.retire_end - pl.retire_start != pr:
                    out.append(f"{a}: retirement with a wrong duration or worker")
                if pl.proxy_end > pl.cutover:
                    out.append(f"{a}: the proxy ends after the switch-over")
                if pl.retire_start < pl.cutover or pl.retire_end > T:
                    out.append(f"{a}: misplaced retirement")
                busy[pl.proxy_worker].append((pl.proxy_start, pl.proxy_end, a + "/proxy"))
                busy[pl.retire_worker].append((pl.retire_start, pl.retire_end, a + "/retire"))
                load[pl.proxy_worker] += pp or 0
                load[pl.retire_worker] += pr or 0

    for w, ivs in busy.items():
        ivs.sort()
        for (s1, e1, a1), (s2, e2, a2) in zip(ivs, ivs[1:]):
            if s2 < e1:
                out.append(f"worker {w}: overlaps {a1} [{s1},{e1}) and {a2} [{s2},{e2})")
    for wk in inst.workers:
        if wk.max_load is not None and load[wk.id] > wk.max_load:
            out.append(f"worker {wk.id}: load {load[wk.id]} > {wk.max_load}")

    # Dependencies, on the original arcs.
    for arc in inst.arcs:
        if arc.type == "N":
            continue
        pa, pb = plans[arc.src], plans[arc.dst]
        proxied = P.use_proxy and arc.proxiable and arc.src in P.proxy_modes
        if arc.type == "B":
            if proxied:
                if pb.unblock > pa.cutover or pa.unblock > pb.cutover:
                    out.append(f"B arc {arc.src}-{arc.dst}: no end may go first without a proxy")
            elif pa.cutover != pb.cutover:
                out.append(f"B arc {arc.src}-{arc.dst}: different switch-overs "
                           f"({pa.cutover} and {pb.cutover})")
            continue
        cut_src = pa.unblock if proxied else pa.cutover
        work_src = pa.proxy_end if (proxied and pa.proxy) else pa.end
        if cut_src > pb.cutover:
            out.append(f"U arc {arc.src}->{arc.dst}: switch-over {cut_src} > switch-over of "
                       f"{arc.dst} {pb.cutover}")
        if arc.strict and work_src > pb.start:
            out.append(f"strict U arc {arc.src}->{arc.dst}: work {work_src} > start {pb.start}")

    if not math.isnan(sched.exposure) and all(pl.cutover <= T for pl in plans.values()):
        from .model import evaluate
        ev = evaluate(P, plans)
        if abs(ev - sched.exposure) > 1e-6 * max(1.0, abs(ev)):
            out.append(f"reported exposure {sched.exposure} != evaluated {ev}")
    return out
