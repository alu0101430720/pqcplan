"""Experiments of the paper (Sections 5-7).

Subcommands (each writes one CSV to results/; see experiments/reproduce.sh)
  practice     current practice (priority rules, in particular criticality) against
               the plan of the model, on generated instances and on GitLab (Section 6.1)
  imopse       iMOPSE benchmark (.def files) with random risk data (Section 6.1)
  quality      quality of the SA against CP-SAT on small generated instances (Section 6.4)
  error        planning with misestimated risk parameters (Section 6.2)
  scenario     cost of planning with the wrong CRQC arrival scenario (Section 6.2)
  deadline     deadline: finish no later than the criticality plan (Section 6.3)
  large        500-asset inventories with a deadline, SA only (Section 6.4)
  proxy        effect of temporary proxies on GitLab and generated instances (Section 7.4)
  sensitivity  stability of the GitLab plan under perturbed parameters (Section 7.4)
  gitlab       GitLab plan, with the lexicographic tie-break (Sections 6.1, 7.4)
  hospital     hospital case: team size, parameter error and vendor dates (Sections 7.1, 7.2)
  ablation     value of each element of the model (plans of simplified models executed
               on the full instance) and metrics other than the exposure (Sections 6.2, 6.3)
  execution    plans executed with longer durations and delayed vendor dates (Section 6.3)
  training     hospital: value of training a worker in a new category or of raising the
               efficiency of an existing one (Section 7.3)
  cold         the model without starting from any rule: SA from a random plan, CP-SAT
               with that plan as its only hint and CP-SAT with no hint (Section 6.4)

Methods (--methods)
  rules   serial SGS with the priority rules (criticality, Smith, LFT, Mosca,
          Mosca then criticality; with proxies, also Smith with all proxies)
  sa      simulated annealing from the best rule
  cpsat   CP-SAT warm-started from the best plan found by the rules and the SA

Examples
  python experiments/run_experiments.py practice --n 40 --workers 5 --gamma 1.2 --p-proxy 0.3 \\
      --seeds 25 --time-limit 60 --methods sa cpsat --threads 2 --out practice.csv
  python experiments/run_experiments.py imopse data/imopse/d36/*.def --gamma 1.2 \\
      --methods rules sa cpsat --out imopse_s0.csv
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pqcplan import gitlab, hospital  # noqa: E402
from pqcplan.baselines import (_rate, criticality_only, eu_roadmap, from_plan, lft, mosca, pqc_planner,  # noqa: E402
                               random_plan, roadmap_deadlines, smith, smith_horizon, smith_proxy)
from pqcplan.benchmarks import imopse_to_instance  # noqa: E402
from pqcplan.generator import GenParams, generate  # noqa: E402
from pqcplan.model import evaluate, solve  # noqa: E402
from pqcplan.preprocess import prepare  # noqa: E402
from pqcplan.lns import large_neighbourhood_search  # noqa: E402
from pqcplan.sa import simulated_annealing  # noqa: E402
from pqcplan.validate import check  # noqa: E402

OUT = ROOT / "results"
SCENARIOS = ["optimistic", "mixture", "pessimistic"]


# --------------------------------------------------------------------- methods
def all_rules(P) -> dict:
    """Priority rules (serial SGS), keyed by the names used in the CSV files."""
    return {"criticality": criticality_only(P), "smith": smith(P), "lft": lft(P),
            "mosca": mosca(P), "mosca_criticality": mosca(P, "risk_criticality"),
            "roadmap": eu_roadmap(P)}


def own_rules(P):
    """Priority rules in the order used to pick the starting plan of the SA; with
    proxies enabled, also Smith's rule with a proxy on every candidate asset."""
    rules = [smith(P), lft(P), criticality_only(P), mosca(P), mosca(P, "risk_criticality"),
             eu_roadmap(P)]
    if P.use_proxy and P.proxy_modes:
        rules.append(smith_proxy(P))
    return rules


def best_feasible(scheds):
    feas = [r for r in scheds if r is not None and r.status == "FEASIBLE" and r.plans]
    return min(feas, key=lambda r: r.exposure) if feas else None


def improve(P, args, init, time_limit=None, seed=None, calib_feasible=False):
    """Improvement method of the model, chosen in Section 6.5: SA for half of the
    budget and then the LNS from its plan (--improver sa_lns, the default), or the
    SA with the whole budget (--improver sa). The plan keeps the name "sa" in the
    result files, where it stands for the improvement method."""
    B = args.time_limit if time_limit is None else time_limit
    seed = args.seed if seed is None else seed
    if getattr(args, "improver", "sa_lns") == "sa":
        return simulated_annealing(P, time_limit=B, seed=seed, init=init, calib_feasible=calib_feasible)
    sa = simulated_annealing(P, time_limit=0.5 * B, seed=seed, init=init, calib_feasible=calib_feasible)
    start = best_feasible([s for s in (init, sa) if s is not None])
    if start is None:
        return sa
    out = large_neighbourhood_search(P, start, time_limit=0.5 * B, seed=seed, num_workers=1,
                                     max_memory_mb=3000)
    out.method = "sa"
    out.info.update(improver="sa_lns", sa_exposure=sa.exposure, evaluations=sa.info.get("evaluations"),
                    trace=sa.info.get("trace", []) + [(0.5 * B + t, v) for t, v in out.info["trace"]])
    return out


def solve_main(P, args, rules=None):
    """Plan of the model: the improvement method from the best rule with the whole
    budget. With 'cpsat' in --methods, CP-SAT continues from the best plan (its own
    budget) to prove its optimality or bound its gap, and its plan is returned."""
    rules = rules if rules is not None else own_rules(P)
    sa = improve(P, args, best_feasible(rules))
    if "cpsat" not in args.methods:
        return sa
    return cpsat_from(P, args, best_feasible(rules + [sa]))


def cpsat_from(P, args, hint):
    cp = solve(P, time_limit=args.time_limit, num_workers=args.threads, hint=hint)
    cp.info["hint"] = hint.method if hint else None
    cp.info["hint_exposure"] = hint.exposure if hint else None
    return cp


def run_all(inst, args, extra: dict) -> list[dict]:
    """Solve an instance with the methods in --methods; one row per method.
    The excess is measured against the SA and, if CP-SAT runs,
    gap_sa = (SA exposure - CP-SAT bound) / SA exposure."""
    P = prepare(inst)
    base = {"instance": inst.name, "n": len(inst.assets), "workers": len(inst.workers),
            "T": inst.T, "lb": max(P.lb_struct, P.lb_cap), "clusters": len(P.clusters),
            "depth": P.depth, "arcs": len(inst.arcs)} | extra
    if P.issues:
        return [base | {"method": "preprocessing", "status": "T_UNREACHABLE"}]
    M = set(args.methods)
    runs = []
    rules = own_rules(P) if M & {"rules", "sa", "cpsat"} else []
    if "rules" in M:
        runs += rules
    sa = None
    if M & {"sa", "cpsat"}:
        sa = improve(P, args, best_feasible(rules))
        if "sa" in M:
            runs.append(sa)
    if "cpsat" in M:
        runs.append(cpsat_from(P, args, best_feasible(rules + [sa])))
    rows = []
    for sch in runs:
        viol = check(P, sch) if sch.plans else ["no plan"]
        rows.append(base | {
            "method": sch.method, "status": sch.status, "exposure": sch.exposure,
            "cpsat_bound": sch.bound, "gap": sch.gap, "seconds": round(sch.seconds, 3),
            "hint": sch.info.get("hint"), "hint_exposure": sch.info.get("hint_exposure"),
            "sa_evaluations": sch.info.get("evaluations"),
            "last_switchover": sch.makespan,
            "violations": (None if not sch.plans else
                           sum("> T=" not in v for v in viol) if sch.status == "EXCEEDS_T"
                           else len(viol)),
            "proxies": sum(pl.proxy for pl in sch.plans.values())})
    z = sa.exposure if sa is not None and sa.status == "FEASIBLE" else None
    cp = next((r for r in rows if r["method"] == "cpsat"), None)
    for r in rows:
        e = r.get("exposure")
        r["excess_vs_sa"] = (e / z - 1) if z and e is not None and e == e else None
        if cp and z and cp.get("cpsat_bound") not in (None, "") and cp["cpsat_bound"] == cp["cpsat_bound"]:
            r["gap_sa"] = max(0.0, (z - cp["cpsat_bound"]) / z)
    return rows


# ------------------------------------------------------------------- helpers
def write_csv(rows, path, quiet=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    if not quiet:
        print(f"-> {path} ({len(rows)} rows)")


def _num(x):
    try:
        v = float(x)
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def summarize(rows):
    by = {}
    for r in rows:
        v = _num(r.get("excess_vs_sa"))
        if v is None or r["method"] == "sa":
            continue
        by.setdefault(r["method"], []).append(v)
    for mth, v in by.items():
        v = np.array(v)
        print(f"  {mth:18s} mean excess over the SA {100 * v.mean():6.1f}%  "
              f"(median {100 * np.median(v):5.1f}%, max {100 * v.max():5.1f}%)")
    gaps = {(r["instance"], r.get("gamma"), r.get("seed"), r.get("file")): _num(r.get("gap_sa"))
            for r in rows if _num(r.get("gap_sa")) is not None}
    if gaps:
        g = np.array(list(gaps.values()))
        print(f"  gap of the SA to the CP-SAT bound: mean {100 * g.mean():.1f}%, "
              f"max {100 * g.max():.1f}% ({len(g)} instances)")
    for mth in ("sa", "cpsat"):
        sub = [r for r in rows if r["method"] == mth]
        if sub:
            viol = sum(int(_num(r.get("violations")) or 0) for r in sub)
            no_plan = sum(r.get("violations") in (None, "") for r in sub)
            print(f"  {mth}: {sum(r['status'] == 'OPTIMAL' for r in sub)}/{len(sub)} proven optimal, "
                  f"{no_plan} without a plan; violations in returned plans {viol}")
    late = [r for r in rows if r["status"] == "EXCEEDS_T"]
    if late:
        print(f"  plans that exceed T: {len(late)}")


def _previous(path):
    """Rows already written (to resume after an interruption)."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def kendall_tau(order_a, order_b) -> float:
    from scipy.stats import kendalltau
    keys = sorted(order_a)
    return float(kendalltau([order_a[k] for k in keys], [order_b[k] for k in keys]).statistic)


def _order(plans):
    return {a: pl.cutover for a, pl in plans.items()}


def _top(order, k):
    return set(sorted(order, key=lambda a: (order[a], a))[:k])


def _instances_for(args, with_gitlab=True):
    """GitLab (if requested) and the generated instances of --n, --workers, --gamma, --seeds."""
    out = [("gitlab", None, gitlab.build())] if with_gitlab else []
    for seed in range(args.seeds):
        out.append(("generated", seed, generate(GenParams(
            n=args.n[0], n_workers=args.workers[0], gamma=args.gamma[0], p_proxy=args.p_proxy,
            seed=seed))))
    return out


def _with_deadline(inst, d):
    inst = copy.deepcopy(inst)
    for a in inst.assets:
        a.deadline = d if a.deadline is None else min(a.deadline, d)
    inst.name += f"_deadline{d}"
    return inst


def _with_asset_deadlines(inst, dl: dict):
    inst = copy.deepcopy(inst)
    for a in inst.assets:
        if a.id in dl:
            a.deadline = dl[a.id] if a.deadline is None else min(a.deadline, dl[a.id])
    inst.name += "_roadmap"
    return inst


def perturb(inst, rng):
    """Perturbation bands of Shaw plus a perturbation of the durations t_wa."""
    inst = copy.deepcopy(inst)
    for a in inst.assets:
        a.V *= float(rng.choice([0.5, 1.0, 2.0]))
        a.lam *= float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        a.L *= float(np.exp(rng.uniform(np.log(1 / 1.5), np.log(1.5))))
        a.tau *= float(np.exp(rng.uniform(np.log(1 / 3), np.log(3.0))))
        a.h = float(np.clip(a.h + rng.uniform(-0.1, 0.1), 0.0, 1.0))
    inst.scenario = str(rng.choice(["optimistic", "pessimistic"]))
    inst.discount = float(rng.uniform(0.0, 0.07))
    for w in inst.durations:
        for a in inst.durations[w]:
            inst.durations[w][a] = max(1, round(inst.durations[w][a] * float(rng.lognormal(0, 0.2))))
    return inst


def perturb_risk(inst, rng, s: float):
    """Estimation error in the risk parameters, with Shaw's bands scaled by s (on a
    log scale): with s = 1, V and lambda between half and double, L between /1.5
    and x1.5, tau between /3 and x3, h +-0.1; also a random CRQC scenario and a
    discount rate in [0%, 7%]. The classical criticality (lambda * V) is estimated
    with the same error. Durations do not change, so the plan remains executable
    with the true data."""
    inst = copy.deepcopy(inst)
    u = lambda w: float(np.exp(rng.uniform(-s * np.log(w), s * np.log(w))))
    for a in inst.assets:
        fv, fl = u(2.0), u(2.0)
        a.V *= fv
        a.lam *= fl
        a.classical_criticality *= fv * fl
        a.omega *= fv
        a.L *= u(1.5)
        a.tau *= u(3.0)
        a.h = float(np.clip(a.h + rng.uniform(-0.1 * s, 0.1 * s), 0.0, 1.0))
    inst.scenario = str(rng.choice(SCENARIOS))
    inst.discount = float(rng.uniform(0.0, 0.07))
    return inst


# ------------------------------------------------------------------ commands
def cmd_practice(args):
    """Current practice against the plan of the model (Section 6.1).

    For each instance: plans of the priority rules (SGS) and of the model (SA and,
    with 'cpsat' in --methods, CP-SAT from the SA), in the base model and, for
    GitLab, also with proxies and learning. Measures the exposure and how much
    the switch-over order changes (Kendall's tau, overlap of the first 25% of
    assets switched over)."""
    rows = []
    for kind, seed, inst in _instances_for(args):
        variants = [("base", False, False)] + ([("extended", True, True)] if kind == "gitlab" else [])
        for var, prx, lrn in variants:
            P = prepare(inst, use_proxy=prx, use_learning=lrn)
            crit, sm = criticality_only(P), smith(P)
            mo, mc = mosca(P), mosca(P, "risk_criticality")
            rm = eu_roadmap(P)
            opt = solve_main(P, args)
            # Independent check of every plan against the instance (validate.py); the rules may
            # exceed T, which is reported in their status, so "> T" is not counted for them.
            viol_model = check(P, opt) if opt.plans else ["no plan"]
            viol_rules = sum(len([v for v in check(P, s) if "> T=" not in v])
                             for s in (crit, sm, mo, mc, rm) if s.plans)
            # Plan of the model, so that it can be checked again without solving.
            pdir = OUT / "practice_plans"
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / f"{inst.name}_{var}.json").write_text(json.dumps(
                {"instance": inst.name, "variant": var, "T": inst.T, "method": opt.method,
                 "status": opt.status, "exposure": opt.exposure,
                 "plan": {a: vars(pl) for a, pl in sorted(opt.plans.items())}},
                indent=1, ensure_ascii=False, default=str), encoding="utf-8")
            o_opt, o_crit = _order(opt.plans), _order(crit.plans)
            k = max(1, round(0.25 * len(o_opt)))
            rows.append({"instance": inst.name, "kind": kind, "seed": seed, "variant": var,
                         "n": len(inst.assets), "T": inst.T,
                         "criticality": crit.exposure, "status_criticality": crit.status,
                         "smith": sm.exposure, "status_smith": sm.status,
                         "mosca": mo.exposure, "status_mosca": mo.status,
                         "mosca_criticality": mc.exposure, "status_mosca_criticality": mc.status,
                         "roadmap": rm.exposure, "status_roadmap": rm.status,
                         "tau_mosca": kendall_tau(o_opt, _order(mo.plans)),
                         "tau_roadmap": kendall_tau(o_opt, _order(rm.plans)),
                         "model": opt.exposure, "method_model": opt.method, "status_model": opt.status,
                         "gap_model": opt.gap, "tau_criticality": kendall_tau(o_opt, o_crit),
                         "overlap_criticality": len(_top(o_opt, k) & _top(o_crit, k)) / k,
                         "proxies": sum(pl.proxy for pl in opt.plans.values()),
                         "violations_model": len(viol_model), "violations_rules": viol_rules})
            r = rows[-1]
            print(f"{inst.name} {var}: criticality {r['criticality']:,.0f}  model {r['model']:,.0f} "
                  f"({r['status_model']})  tau {r['tau_criticality']:.2f}  "
                  f"violations {r['violations_model']}", flush=True)
            if viol_model:
                print("   " + "; ".join(map(str, viol_model[:5])), flush=True)
    write_csv(rows, OUT / args.out)


def cmd_imopse(args):
    """iMOPSE files with risk data drawn with seed --seed (Section 6.1)."""
    path = OUT / args.out
    rows = _previous(path) if args.resume else []
    done = {r["file"] for r in rows}
    if not args.files:
        print("give the .def files, e.g. data/imopse/d36/*.def")
        return
    for f in args.files:
        if f in done:
            continue
        inst = imopse_to_instance(f, seed=args.seed, gamma=args.gamma[0])
        new = run_all(inst, args, {"file": f})
        rows += new
        write_csv(rows, path, quiet=True)
        print(f"{f}: " + ", ".join(f"{r['method']}={float(r.get('exposure', 'nan')):,.0f}" for r in new),
              flush=True)
    write_csv(rows, path)
    summarize(rows)


def cmd_quality(args):
    """Factorial design on generated instances (Section 6.4)."""
    path = OUT / args.out
    rows = _previous(path) if args.resume else []
    key = lambda r: (r["n"], r["workers"], r["gamma"], r["seed"])
    done = {key(r) for r in rows}
    for n, nw, g, seed in itertools.product(args.n, args.workers, args.gamma, range(args.seeds)):
        if tuple(str(x) for x in (n, nw, g, seed)) in done:
            continue
        gp = GenParams(n=n, n_workers=nw, gamma=g, seed=seed, p_proxy=args.p_proxy)
        t = time.perf_counter()
        inst = generate(gp)
        new = run_all(inst, args, {"gamma": g, "seed": seed,
                                   "generation_seconds": round(time.perf_counter() - t, 2)})
        rows += new
        write_csv(rows, path, quiet=True)          # save after each instance
        print(f"n={n} w={nw} gamma={g} seed={seed}: "
              + ", ".join(f"{r['method']}={float(r.get('exposure', 'nan')):,.0f}" for r in new),
              flush=True)
    write_csv(rows, path)
    summarize(rows)


def cmd_error(args):
    """Planning with misestimated risk parameters (Section 6.2). For each instance,
    error level s (--levels) and draw (--draws): plans of the model and of the five
    priority rules with the wrong parameters, evaluated with the true ones. Extra
    cost against the plan of the model with the true parameters.

    With --rules-only, the model rows of an existing --out file are kept and only the
    rule rows are recomputed. The perturbations are drawn from the same random
    stream in the same order, so they are identical; the rows of criticality and
    Mosca already in the file are used to check this."""
    path = OUT / args.out
    old = {}
    if args.rules_only:
        prev = _previous(path)
        if not prev:
            sys.exit(f"--rules-only needs an existing {path}")
        for r in prev:
            lev = float(r["level"])
            draw = None if r["draw"] in ("", None) else int(float(r["draw"]))
            old[(r["instance"], lev, draw, r["plan"])] = r
        path.with_suffix(".csv.bak").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    rows = []
    rng = np.random.default_rng(args.seed)
    done = {}                                  # --resume: rows of the instances already finished
    if args.resume and not args.rules_only:
        for r in _previous(path):
            done.setdefault(r["instance"], []).append(r)

    def model_row(inst, seed, lev, draw, P_eval, Pi, z_ref, ref):
        if args.rules_only:
            r = dict(old[(inst.name, lev, draw, "model")])
            return r, None
        sol = solve_main(Pi, args) if Pi is not P_eval else ref
        z = evaluate(P_eval, sol.plans)
        r = {"instance": inst.name, "seed": seed, "level": lev, "draw": draw, "plan": "model",
             "status": sol.status, "gap": sol.gap, "exposure": z,
             "extra_cost": z / z_ref - 1 if z_ref else 0.0}
        if draw is not None:
            r["tau"] = kendall_tau(_order(ref.plans), _order(sol.plans))
        return r, sol

    def check_same(inst, lev, draw, nm, z):
        o = old.get((inst.name, lev, draw, nm))
        if o is not None and abs(float(o["exposure"]) - z) > 1e-6 * max(1.0, abs(z)):
            sys.exit(f"{inst.name} s={lev} #{draw} {nm}: {z} differs from {o['exposure']} in {path}; "
                     "the perturbations are not the same as in the original run")

    for kind, seed, inst in _instances_for(args, with_gitlab=False):
        P = prepare(inst)
        per_plan = 1 + len(all_rules(P))
        if len(done.get(inst.name, [])) == per_plan * (1 + len(args.levels) * args.draws):
            # Finished before the interruption: keep its rows, and draw its perturbations
            # anyway so that the random stream of the next instances is unchanged.
            rows += done[inst.name]
            for lev in args.levels:
                for i in range(args.draws):
                    perturb_risk(inst, rng, lev)
            print(f"{inst.name}: already in {path.name}, skipped", flush=True)
            continue
        if args.rules_only:
            ref = None
            z_ref = float(old[(inst.name, 0.0, None, "model")]["exposure"])
            rows.append(dict(old[(inst.name, 0.0, None, "model")]))
        else:
            ref = solve_main(P, args)
            z_ref = ref.exposure
            r, _ = model_row(inst, seed, 0.0, None, P, P, z_ref, ref)
            rows.append(r)
        for nm, sc in all_rules(P).items():
            z = evaluate(P, sc.plans)
            check_same(inst, 0.0, None, nm, z)
            rows.append({"instance": inst.name, "seed": seed, "level": 0.0, "draw": None,
                         "plan": nm, "status": sc.status, "exposure": z, "extra_cost": z / z_ref - 1})
        for lev in args.levels:
            for i in range(args.draws):
                Pi = prepare(perturb_risk(inst, rng, lev))
                r, _ = model_row(inst, seed, lev, i, P, Pi, z_ref, ref)
                rows.append(r)
                for nm, sc in all_rules(Pi).items():
                    z = evaluate(P, sc.plans)
                    check_same(inst, lev, i, nm, z)
                    rr = {"instance": inst.name, "seed": seed, "level": lev, "draw": i, "plan": nm,
                          "status": sc.status, "gap": None, "exposure": z, "extra_cost": z / z_ref - 1}
                    if ref is not None:
                        rr["tau"] = kendall_tau(_order(ref.plans), _order(sc.plans))
                    rows.append(rr)
                print(f"{inst.name} s={lev} #{i}: " + ", ".join(
                    f"{x['plan']} {float(x['extra_cost']):+.1%}" for x in rows[-6:]), flush=True)
        write_csv(rows, path, quiet=True)
    write_csv(rows, path)


def cmd_scenario(args):
    """CRQC arrival scenario (optimistic, mixture, pessimistic), Section 6.2.

    Each instance is solved with each scenario and each plan is evaluated with the
    three: the extra cost of planning with the wrong scenario measures whether the
    CRQC date changes the decision. The criticality plan (independent of the
    scenario) is included. GitLab with proxies and learning; generated, base model."""
    rows = []
    for kind, seed, inst in _instances_for(args):
        prx = lrn = kind == "gitlab"
        Ps, plans = {}, {}
        for sc in SCENARIOS:
            i2 = copy.deepcopy(inst)
            i2.scenario = sc
            Ps[sc] = prepare(i2, use_proxy=prx, use_learning=lrn)
            sol = solve_main(Ps[sc], args)
            plans[sc] = (sol.plans, sol.status, sol.gap)
        plans["criticality"] = (criticality_only(Ps["mixture"]).plans, "FEASIBLE", None)
        for truth in SCENARIOS:
            best = evaluate(Ps[truth], plans[truth][0])
            for pl_name, (pl, status, gap) in plans.items():
                z = evaluate(Ps[truth], pl)
                rows.append({"instance": inst.name, "kind": kind, "seed": seed, "truth": truth,
                             "plan": pl_name, "status": status, "gap": gap, "exposure": z,
                             "beyond_T": sum(p.cutover > Ps[truth].inst.T for p in pl.values()),
                             "extra_cost": z / best - 1,
                             "tau": kendall_tau(_order(plans[truth][0]), _order(pl))})
        print(f"{inst.name}: " + ", ".join(
            f"{r['truth'][:4]}/{r['plan'][:4]} {r['extra_cost']:+.1%}" for r in rows
            if r["instance"] == inst.name and r["plan"] != r["truth"]), flush=True)
    write_csv(rows, OUT / args.out)


def cmd_deadline(args):
    """Regulatory deadline (Section 6.3): the model must switch over every asset
    no later than the criticality plan. Compares the exposure of the model with
    and without that deadline and that of the criticality plan. It also applies
    the tiered deadlines of the EU roadmap (high-risk assets by the end of 2030,
    medium-risk ones by the end of 2035, for a plan starting in --roadmap-start)
    to the model and to the roadmap rule."""
    rows = []
    for kind, seed, inst in _instances_for(args, with_gitlab=False):
        P = prepare(inst)
        crit = criticality_only(P)
        if crit.status != "FEASIBLE":
            print(f"{inst.name}: the criticality plan does not finish within T; skipped", flush=True)
            continue
        d = max(pl.cutover for pl in crit.plans.values())
        free = solve_main(P, args)
        Pd = prepare(_with_deadline(inst, d))
        if Pd.issues:
            print(f"{inst.name}: deadline {d} unreachable according to the preprocessing", flush=True)
            continue
        dl_plan = solve_main(Pd, args)
        rd = roadmap_deadlines(P, args.roadmap_start)
        binding = sum(v < inst.T for v in rd.values())
        Pr = prepare(_with_asset_deadlines(inst, rd))
        road_rule = eu_roadmap(Pr)
        road_plan = solve_main(Pr, args) if not Pr.issues else None
        roadmap_cols = {
            "roadmap_start": args.roadmap_start, "roadmap_binding": binding,
            "roadmap_issues": "; ".join(Pr.issues) if Pr.issues else None,
            "roadmap_rule": road_rule.exposure, "roadmap_rule_status": road_rule.status,
            "model_roadmap": road_plan.exposure if road_plan else None,
            "status_roadmap": road_plan.status if road_plan else None,
            "gap_roadmap": road_plan.gap if road_plan else None,
            "violations_roadmap": (len(check(Pr, road_plan)) if road_plan and road_plan.plans else None)}
        rows.append(roadmap_cols | {"instance": inst.name, "seed": seed, "n": len(inst.assets), "T": inst.T,
                     "deadline": d, "criticality": crit.exposure, "model": free.exposure,
                     "status_model": free.status, "gap_model": free.gap,
                     "end_model": max(pl.cutover for pl in free.plans.values()),
                     "model_deadline": dl_plan.exposure, "status_deadline": dl_plan.status,
                     "gap_deadline": dl_plan.gap,
                     "end_deadline": max(pl.cutover for pl in dl_plan.plans.values()) if dl_plan.plans else None,
                     "violations_deadline": len(check(Pd, dl_plan)) if dl_plan.plans else None})
        r = rows[-1]
        print(f"{inst.name}: deadline {d}; criticality {r['criticality']:,.0f}, model {r['model']:,.0f} "
              f"(end {r['end_model']}), with deadline {r['model_deadline']:,.0f} ({r['status_deadline']})",
              flush=True)
        write_csv(rows, OUT / args.out, quiet=True)
    write_csv(rows, OUT / args.out)


def cmd_large(args):
    """Large inventories, heuristics only (Section 6.4): all priority rules and the
    SA forced to finish no later than the criticality plan."""
    rows = []
    for seed in range(args.seeds):
        inst = generate(GenParams(n=args.n[0], n_workers=args.workers[0], gamma=args.gamma[0], seed=seed))
        P = prepare(inst)
        rules = all_rules(P)
        d = max(pl.cutover for pl in rules["criticality"].plans.values())
        Pd = prepare(_with_deadline(inst, d))
        rules_d = all_rules(Pd)
        sa = simulated_annealing(Pd, time_limit=args.time_limit, seed=seed,
                                 init=best_feasible(list(rules_d.values())),
                                 calib_feasible=args.calib_feasible)
        for m, sc in rules.items():
            rows.append({"instance": inst.name, "seed": seed, "method": m, "deadline": None,
                         "status": sc.status, "exposure": sc.exposure,
                         "last_switchover": max(pl.cutover for pl in sc.plans.values())})
        rows.append({"instance": inst.name, "seed": seed, "method": "sa_deadline", "deadline": d,
                     "status": sa.status, "exposure": sa.exposure,
                     "last_switchover": max(pl.cutover for pl in sa.plans.values()),
                     "violations": len(check(Pd, sa)), "sa_evaluations": sa.info.get("evaluations")})
        print(f"{inst.name}: deadline {d}; " + ", ".join(f"{r['method']} {r['exposure'] / 1e6:,.1f} M"
                                                         for r in rows[-6:]), flush=True)
        write_csv(rows, OUT / args.out, quiet=True)
    write_csv(rows, OUT / args.out)


def _with_proxies(inst, keep: set[str], alpha: float | None):
    """Copy of the instance in which only the assets in `keep` admit a proxy (the
    arcs leaving the others are no longer breakable) and, if given, with the
    same alpha for all of them."""
    inst = copy.deepcopy(inst)
    for a in inst.assets:
        a.proxy_allowed = a.proxy_allowed and a.id in keep
        if alpha is not None and a.proxy_allowed:
            a.proxy_alpha = alpha
    allowed = {a.id for a in inst.assets if a.proxy_allowed}
    for arc in inst.arcs:
        arc.proxiable = arc.proxiable and arc.src in allowed
    return inst


def _with_start(P, sched):
    """Priority rules of P plus `sched` (a plan of the model without proxies, which
    is feasible in P), re-evaluated on P, as candidate starting plans."""
    rules = own_rules(P)
    if sched is None or not sched.plans or sched.status not in ("OPTIMAL", "FEASIBLE"):
        return rules
    start = copy.copy(sched)
    start.method, start.status = "model_without_proxies", "FEASIBLE"
    start.exposure = evaluate(P, sched.plans)
    return rules + [start]


def cmd_proxy(args):
    """Effect of proxies as a function of alpha and of which assets admit one (Section 7.4).

    GitLab: alpha in --alphas and sets {none, each asset alone, all}.
    Generated instances: alpha in --alphas for all the assets that admit a proxy,
    against the same model without proxies. alpha = 1 isolates the effect of
    unblocking dependants (no HNDL protection).

    The plan of the model without proxies is also feasible with them (no proxy is
    built), so it is added to the candidate starting plans of the model with
    proxies: the SA starts from the best of it and the rules, and CP-SAT from the
    best of those and the SA. The model with proxies is therefore never worse
    than the model without them."""
    rows = []
    path = OUT / args.out
    base = gitlab.build()
    cands = sorted(a.id for a in base.assets if a.proxy_allowed)
    sets = [("none", set())] + [(a, {a}) for a in cands] + [("all", set(cands))]
    no_proxy = None
    done = {}                                  # --resume: rows of the parts already finished
    if args.resume:
        for r in _previous(path):
            done.setdefault(r["instance"], []).append(r)
    n_gitlab = 1 + (len(sets) - 1) * len(args.alphas)
    if len(done.get("gitlab", [])) == n_gitlab:
        rows += done["gitlab"]
        print(f"gitlab: already in {path.name}, skipped", flush=True)
    for alpha in (args.alphas if len(rows) == 0 else []):
        for label, keep in sets:
            if label == "none" and alpha != args.alphas[0]:
                continue
            inst = _with_proxies(base, keep, alpha)
            P = prepare(inst, use_proxy=bool(keep), use_learning=False)
            cp = solve_main(P, args, _with_start(P, no_proxy))
            if not keep:
                no_proxy = cp
            rows.append({"instance": "gitlab", "set": label, "alpha": alpha if keep else None,
                         "status": cp.status, "exposure": cp.exposure, "gap": cp.gap,
                         "proxies": sum(pl.proxy for pl in cp.plans.values())})
            print(f"gitlab {label:10s} alpha={alpha}: {cp.exposure:,.0f} ({cp.status})", flush=True)
            write_csv(rows, path, quiet=True)
    for seed in range(args.seeds):
        inst = generate(GenParams(n=args.n[0], n_workers=args.workers[0], gamma=args.gamma[0],
                                  p_proxy=args.p_proxy, seed=seed))
        if len(done.get(inst.name, [])) == 1 + len(args.alphas):
            rows += done[inst.name]
            print(f"{inst.name}: already in {path.name}, skipped", flush=True)
            continue
        P = prepare(inst, use_proxy=False, use_learning=False)
        cp = solve_main(P, args)
        rows.append({"instance": inst.name, "set": "none", "alpha": None, "seed": seed,
                     "status": cp.status, "exposure": cp.exposure, "gap": cp.gap, "proxies": 0,
                     "candidates": sum(a.proxy_allowed for a in inst.assets)})
        for alpha in args.alphas:
            Pi = prepare(_with_proxies(inst, {a.id for a in inst.assets}, alpha),
                         use_proxy=True, use_learning=False)
            cpi = solve_main(Pi, args, _with_start(Pi, cp))
            rows.append({"instance": inst.name, "set": "all", "alpha": alpha, "seed": seed,
                         "status": cpi.status, "exposure": cpi.exposure, "gap": cpi.gap,
                         "proxies": sum(pl.proxy for pl in cpi.plans.values()),
                         "candidates": sum(a.proxy_allowed for a in inst.assets)})
            print(f"{inst.name} alpha={alpha}: {cpi.exposure:,.0f} against {cp.exposure:,.0f} without proxy",
                  flush=True)
        write_csv(rows, path, quiet=True)
    write_csv(rows, path)


def cmd_sensitivity(args):
    """Stability of the GitLab plan under perturbed risk parameters and durations (Section 7.4)."""
    inst = gitlab.build()
    P = prepare(inst)
    ref = solve_main(P, args)
    ref_order = {a: pl.cutover for a, pl in ref.plans.items()}
    k = max(1, round(0.25 * len(ref_order)))
    ref_top = set(sorted(ref_order, key=ref_order.get)[:k])
    rng = np.random.default_rng(args.seed)
    rows, top_count = [], {a: 0 for a in ref_order}
    for i in range(args.draws):
        pi = perturb(inst, rng)
        Pi = prepare(pi)
        if Pi.issues:
            rows.append({"draw": i, "status": "T_UNREACHABLE"})
            continue
        sol = solve_main(Pi, args)
        if not sol.plans:
            rows.append({"draw": i, "status": sol.status})
            continue
        order = {a: pl.cutover for a, pl in sol.plans.items()}
        top = set(sorted(order, key=order.get)[:k])
        for a in top:
            top_count[a] += 1
        viol = check(Pi, sol)          # independent check against the perturbed instance (validate.py)
        rows.append({"draw": i, "status": sol.status, "kendall_tau": kendall_tau(ref_order, order),
                     "top_overlap": len(top & ref_top) / k, "exposure": sol.exposure,
                     "gap": sol.gap, "violations": len(viol)})
        print(f"draw {i}: tau={rows[-1]['kendall_tau']:.2f} top-{k} overlap={rows[-1]['top_overlap']:.2f} "
              f"violations={len(viol)}" + (f" ({'; '.join(map(str, viol[:3]))})" if viol else ""))
    write_csv(rows, OUT / args.out)
    ok = [r for r in rows if "kendall_tau" in r]
    if ok:
        print(f"mean tau {np.mean([r['kendall_tau'] for r in ok]):.2f}; "
              f"mean top-{k} overlap {np.mean([r['top_overlap'] for r in ok]):.2f}")
        print("P(asset among the first):",
              {a: round(c / len(ok), 2) for a, c in sorted(top_count.items(), key=lambda kv: -kv[1])})


def cmd_gitlab(args):
    """GitLab plan (Sections 6.1 and 7.4). With 'cpsat' in --methods the plan is exact and
    ties are broken by the lexicographic second phase (last switch-over, then no
    unnecessary proxies). Writes results/gitlab_plan.json."""
    inst = gitlab.build()
    rows = run_all(inst, args, {})
    write_csv(rows, OUT / args.out)
    P = prepare(inst)
    if "cpsat" in args.methods:
        cp = solve(P, time_limit=args.time_limit, num_workers=args.threads, lexicographic=True,
                   hint=solve_main(P, argparse.Namespace(**(vars(args) | {"methods": ["sa"]}))))
    else:
        cp = solve_main(P, args)
    plan = {a: vars(pl) for a, pl in sorted(cp.plans.items(), key=lambda kv: kv[1].cutover)}
    (OUT / "gitlab_plan.json").write_text(json.dumps(
        {"T": inst.T, "method": cp.method, "status": cp.status, "exposure_eur": cp.exposure,
         "plan": plan}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"T={inst.T} months, {cp.method}, status {cp.status}, exposure {cp.exposure:,.0f} EUR")
    for a, pl in plan.items():
        extra = (f"  proxy by {pl['proxy_worker']} [{pl['proxy_start']},{pl['proxy_end']})"
                 if pl["proxy"] else "")
        print(f"  {a:12s} work [{pl['start']:2d},{pl['end']:2d})  switch-over {pl['cutover']:2d}  "
              f"{'+'.join(pl['team']):10s}{' (learnt)' if pl['learned'] else ''}{extra}")
    summarize(rows)


# Fixed staff subsets of the hospital (team size -> worker ids; None = all nine).
HOSPITAL_TEAMS = {9: None, 5: ["pki", "rnet1", "integ", "clin1", "sys"],
                  4: ["pki", "rnet1", "integ", "sys"], 3: ["rnet1", "integ", "sys"]}


def _hospital(team: int, gamma: float = 1.3):
    """Hospital case with a staff of `team` people (fixed subset)."""
    inst = hospital.build()
    keep = HOSPITAL_TEAMS[team]
    if keep:
        inst.workers = [w for w in inst.workers if w.id in keep]
        for d in (inst.durations, inst.proxy_durations, inst.retire_durations):
            for w in list(d):
                if w not in keep:
                    del d[w]
        P0 = prepare(inst, costs=False)
        inst.T = math.ceil(gamma * max(P0.lb_struct, P0.lb_cap))
    inst.name = f"hospital_{team}p"
    return inst


def _exposure_lb(P):
    """Unavoidable exposure: each asset is switched over at its earliest possible
    period (vendor dates, dependencies, shortest duration), with an unlimited team."""
    return float(sum(P.G(a)[P.EF[a]] for a in P.ids))


def cmd_hospital(args):
    """Hospital case (Sections 7.1 and 7.2): (1) staff of 9, 5, 4 and 3 people, base and
    extended model; (2) error in the risk parameters with --ref-team people;
    (3) value of each vendor releasing its PQC version --advance months earlier."""
    rows = []
    for team in args.teams:
        for var, prx, lrn in (("base", False, False), ("extended", True, True)):
            inst = _hospital(team)
            P = prepare(inst, use_proxy=prx, use_learning=lrn)
            rules = all_rules(P)
            opt = solve_main(P, args)
            lb = _exposure_lb(prepare(inst))
            r = {"experiment": "team", "team": team, "variant": var, "T": inst.T,
                 "unavoidable": lb, "model": opt.exposure, "status_model": opt.status,
                 "gap_model": opt.gap, "proxies": sum(pl.proxy for pl in opt.plans.values()),
                 "end_model": max(pl.cutover for pl in opt.plans.values()),
                 "violations": len(check(P, opt))}
            for k, sc in rules.items():
                r[k], r[f"status_{k}"] = sc.exposure, sc.status
            r["end_criticality"] = max(pl.cutover for pl in rules["criticality"].plans.values())
            # EU roadmap: high-risk assets by the end of 2030, medium-risk ones by 2035
            rd = roadmap_deadlines(P, args.roadmap_start)
            Pr = prepare(_with_asset_deadlines(inst, rd), use_proxy=prx, use_learning=lrn)
            r["roadmap_binding"] = sum(v < inst.T for v in rd.values())
            if Pr.issues:
                r["status_model_roadmap"] = "DEADLINES_UNREACHABLE"
            else:
                rr = eu_roadmap(Pr)
                mr = solve_main(Pr, args)
                r |= {"roadmap_rule_deadlines": rr.exposure, "status_roadmap_rule_deadlines": rr.status,
                      "model_roadmap": mr.exposure, "status_model_roadmap": mr.status,
                      "violations_roadmap": len(check(Pr, mr)) if mr.plans else None}
            rows.append(r)
            print(f"{inst.name} {var}: unavoidable {lb / 1e6:.2f}, criticality {r['criticality'] / 1e6:.2f}, "
                  f"model {opt.exposure / 1e6:.2f} M ({opt.status})", flush=True)
            write_csv(rows, OUT / args.out, quiet=True)
    team = args.ref_team
    inst = _hospital(team)
    P = prepare(inst)
    ref = solve_main(P, args)
    rng = np.random.default_rng(args.seed)
    for lev in args.levels:
        for i in range(args.draws):
            Pi = prepare(perturb_risk(inst, rng, lev))
            plans = {"model": solve_main(Pi, args), "criticality": criticality_only(Pi),
                     "mosca": mosca(Pi), "mosca_criticality": mosca(Pi, "risk_criticality"),
                     "smith": smith(Pi), "roadmap": eu_roadmap(Pi)}
            for nm, sc in plans.items():
                z = evaluate(P, sc.plans)
                rows.append({"experiment": "error", "team": team, "level": lev, "draw": i,
                             "plan": nm, "status": sc.status, "exposure": z,
                             "model": ref.exposure, "extra_cost": z / ref.exposure - 1})
            print(f"hospital error s={lev} #{i}: " + ", ".join(
                f"{r['plan']} {r['extra_cost']:+.1%}" for r in rows[-len(plans):]), flush=True)
            write_csv(rows, OUT / args.out, quiet=True)
    # Value of bringing each vendor date forward
    late = [a for a in inst.assets if a.release > 0]
    cases = [(a.id, [a.id]) for a in late] + [("all", [a.id for a in late])]
    for label, ids in cases:
        i2 = copy.deepcopy(inst)
        for a in i2.assets:
            if a.id in ids:
                a.release = max(0, a.release - args.advance)
        P2 = prepare(i2)
        sol = solve_main(P2, args)
        rows.append({"experiment": "vendor", "team": team, "asset": label,
                     "advance": args.advance, "exposure": sol.exposure, "status": sol.status,
                     "gap": sol.gap, "model": ref.exposure, "saving": ref.exposure - sol.exposure,
                     "unavoidable": _exposure_lb(P2)})
        print(f"hospital vendor {label} -{args.advance}: saving "
              f"{(ref.exposure - sol.exposure) / 1e6:.2f} M ({sol.status})", flush=True)
        write_csv(rows, OUT / args.out, quiet=True)
    write_csv(rows, OUT / args.out)


# ---------------------------------------------- ablation and execution (rev.)
def plan_metrics(P, sch) -> dict:
    """Metrics of a plan other than the exposure: last switch-over (end), mean
    switch-over, and share of the assets and of the total classical criticality
    (lambda * V) switched over within the first and second years."""
    if not sch.plans:
        return {}
    A = P.inst.asset_index()
    year = round(1 / P.inst.period_years)
    c = {a: pl.cutover for a, pl in sch.plans.items()}
    tot = sum(A[a].classical_criticality for a in c) or 1.0
    out = {"end": max(c.values()), "mean_switchover": float(np.mean(list(c.values())))}
    for y in (1, 2):
        done = [a for a in c if c[a] <= y * year]
        out[f"assets_y{y}"] = len(done) / len(c)
        out[f"criticality_y{y}"] = sum(A[a].classical_criticality for a in done) / tot
    return out


def _sa_times(sa) -> dict:
    """Seconds until the SA was within 1% and within 0.1% of the exposure it ends with."""
    tr = sa.info.get("trace") or []
    if not tr:
        return {}
    final = tr[-1][1]
    return {f"sa_seconds_within_{lab}": next(t for t, c in tr if c <= final * (1 + eps))
            for lab, eps in (("1pct", 0.01), ("0.1pct", 0.001))}


def _model_with_trace(P, args, rules):
    """As solve_main (improvement method from the best rule, then CP-SAT), also
    returning the plan of the improvement method."""
    sa = improve(P, args, best_feasible(rules))
    if "cpsat" not in args.methods:
        return sa, sa
    return cpsat_from(P, args, best_feasible(rules + [sa])), sa


def _no_skills(inst):
    """Every worker can migrate every asset, in the mean time of the qualified ones.
    With mean instead of specific times the migration may no longer fit in T; the
    horizon of the simplified instance is then widened as the generator sets it
    (Smith's plan fits), since that planner does not know the real times."""
    inst = copy.deepcopy(inst)
    for a in inst.assets:
        ts = [inst.durations[w][a.id] for w in inst.durations if a.id in inst.durations[w]]
        t = max(1, round(float(np.mean(ts))))
        for w in inst.workers:
            inst.durations.setdefault(w.id, {})[a.id] = t
    return _fit_horizon(inst)


def _fit_horizon(inst):
    """Widen T (never shorten it) until Smith's plan fits, with the same rule and
    review windows as the generator."""
    P = prepare(inst)
    if not P.issues and smith(P).status == "FEASIBLE":
        return inst
    gen = inst.meta.get("generator", {})
    k = gen.get("window_every")

    def set_T(i, T):
        if k:
            T = k * math.ceil(T / k)
            for a in i.assets:
                a.windows = list(range(k, T + 1, k))
        i.T = T
        return i
    T, _ = smith_horizon(inst, gen.get("gamma", 1.0), set_T)
    if T > inst.T:
        inst.meta["T_original"] = inst.T
        set_T(inst, T)
    return inst


def _no_dependencies(inst):
    inst = copy.deepcopy(inst)
    inst.arcs = []
    return inst


def _no_vendor_dates(inst):
    inst = copy.deepcopy(inst)
    for a in inst.assets:
        a.release = 0
    return inst


def _linear_cost(P, rate):
    """The same prepared instance with a cost that grows linearly with the
    switch-over period: rate[a] per period (no shape over time)."""
    P2 = copy.copy(P)
    P2.G_K = {a: rate[a] * np.arange(len(P.G_K[a]), dtype=float) for a in P.ids}
    P2.G_F = {a: np.zeros(len(P.G_F[a])) for a in P.ids}
    return P2


ABLATIONS = ("full", "no_skills", "no_dependencies", "no_vendor_dates", "linear_cost", "classical_cost")


def cmd_ablation(args):
    """Value of each element of the model and metrics other than the exposure (Sections 6.2 and 6.3).

    For each generated instance (the same as `practice`), the full model and the
    variants in --variants are solved (`full` also records the priority rules
    and PQC Planner; the variants can run in separate processes with separate
    --out files, which the analysis merges) with the same methods and budget; the plan
    of each variant is executed on the full instance with the same SGS (its
    order and, where possible, its teams) and evaluated with the true exposure:
      no_skills        every worker migrates every asset in the mean time (aggregate capacity)
      no_dependencies  without the U and B arcs
      no_vendor_dates  without the vendor dates r_a
      linear_cost      cost linear in time with the mean delay cost of each asset
                       (optimised Smith: no CRQC timing)
      classical_cost   cost linear in time with the classical criticality lambda*V
                       (optimised criticality: no quantum risk)
    The priority rules and PQC Planner are also recorded, with the same metrics
    (end, share of assets and of criticality switched over in years 1 and 2), and
    the time the SA takes to come within 1% of its final exposure."""
    path = OUT / args.out
    rows = _previous(path) if args.resume else []
    done = {(r["seed"], r["plan"]) for r in rows}
    for kind, seed, inst in _instances_for(args, with_gitlab=False):
        P = prepare(inst)
        rules = own_rules(P)

        def add(plan, sch, extra=None):
            rows.append({"instance": inst.name, "seed": seed, "plan": plan, "status": sch.status,
                         "exposure": evaluate(P, sch.plans) if sch.plans else None,
                         "gap": getattr(sch, "gap", None), "seconds": round(sch.seconds, 3),
                         "violations": len([v for v in check(P, sch) if "> T=" not in v]) if sch.plans else None}
                        | plan_metrics(P, sch) | (extra or {}))

        if "full" in args.variants and (str(seed), "model") not in done:
            for nm, sc in all_rules(P).items():
                add(nm, sc)
            add("pqc_planner", pqc_planner(P))
            opt, sa = _model_with_trace(P, args, rules)
            add("model", opt, _sa_times(sa) | {"sa_exposure": sa.exposure,
                                               "best_rule_exposure": best_feasible(rules).exposure})
            add("model_sgs", from_plan(P, opt.plans, "model_sgs"))
        for var in args.variants:
            if var == "full" or (str(seed), var) in done:
                continue
            if var in ("linear_cost", "classical_cost"):
                A = inst.asset_index()
                rate = ({a: _rate(P, a) for a in P.ids} if var == "linear_cost"
                        else {a: A[a].classical_criticality for a in P.ids})
                Pv = _linear_cost(P, rate)
            else:
                Pv = prepare({"no_skills": _no_skills, "no_dependencies": _no_dependencies,
                              "no_vendor_dates": _no_vendor_dates}[var](inst))
            rules_v = own_rules(Pv)
            sol = solve_main(Pv, args, rules_v)
            if not sol.plans:                   # CP-SAT without a plan: the best one found
                sol = min((s for s in rules_v + [sol] if s.plans), key=lambda s: s.exposure)
            ex = from_plan(P, sol.plans, var, keep_modes=var != "no_skills")
            add(var, ex, {"status_variant": sol.status, "gap_variant": sol.gap})
        write_csv(rows, path, quiet=True)
        z = {r["plan"]: _num(r["exposure"]) for r in rows if str(r["seed"]) == str(seed)}
        ref = z.get("model")
        print(f"{inst.name}: " + ", ".join(
            (f"{k} {v / ref - 1:+.1%}" if ref else f"{k} {v / 1e6:.3f} M") for k, v in z.items()
            if v is not None), flush=True)
    write_csv(rows, path)


DISRUPTIONS = ("durations", "vendors", "both")


def disrupt(inst, rng, kind: str, s: float):
    """Realised data: with `durations`, every duration of each asset is multiplied
    by a factor U[1, 1 + 2s] (mean overrun s); with `vendors`, each vendor date
    r_a > 0 slips by U{0, ..., 12s} months; `both` applies the two. The horizon is
    widened so that every plan still fits and no exposure is truncated."""
    inst = copy.deepcopy(inst)
    if kind in ("durations", "both"):
        for a in inst.assets:
            u = float(rng.uniform(1.0, 1.0 + 2 * s))
            for w in inst.durations:
                if a.id in inst.durations[w]:
                    inst.durations[w][a.id] = max(1, math.ceil(inst.durations[w][a.id] * u))
    if kind in ("vendors", "both"):
        for a in inst.assets:
            if a.release > 0:
                a.release += int(rng.integers(0, round(12 * s) + 1))
    inst.T = math.ceil(inst.T * (1 + 2 * s)) + round(12 * s)
    return inst


def cmd_execution(args):
    """Plans executed with longer durations and delayed vendor dates (Section 6.3).

    Each plan (model, priority rules, PQC Planner) is computed with the nominal
    data and executed on realised data with the same order and teams (serial SGS:
    each activity starts as soon as the realised data allow). For each kind of
    disruption (--disruptions), level s (--levels) and draw (--draws), all plans
    are executed on the same realised instance. With --replan-time > 0 and kind
    `both`, the SA is also run on the realised data (from the best of the rules
    and of the executed plan of the model): the plan one would have made knowing
    the realised data, which measures the cost of not knowing them."""
    path = OUT / args.out
    rows = _previous(path) if args.resume else []
    done = {r["seed"] for r in rows}
    for kind_, seed, inst in _instances_for(args, with_gitlab=False):
        if str(seed) in done:
            continue
        P = prepare(inst)
        nominal = all_rules(P)
        nominal["pqc_planner"] = pqc_planner(P)
        nominal["model"] = solve_main(P, args)
        for nm, sc in nominal.items():
            rows.append({"instance": inst.name, "seed": seed, "disruption": "none", "level": 0.0,
                         "draw": None, "plan": nm, "status": sc.status, "exposure": sc.exposure,
                         "gap": getattr(sc, "gap", None)})
        for kind in args.disruptions:
            for li, lev in enumerate(args.levels):
                for d in range(args.draws):
                    rng = np.random.default_rng([args.seed, seed, DISRUPTIONS.index(kind), li, d])
                    real = disrupt(inst, rng, kind, lev)
                    Pr = prepare(real)
                    ex = {nm: from_plan(Pr, sc.plans, nm) for nm, sc in nominal.items() if sc.plans}
                    if args.replan_time > 0 and kind == "both":
                        rp = improve(Pr, args, best_feasible(own_rules(Pr) + [ex["model"]]),
                                     time_limit=args.replan_time)
                        ex["replanned"] = rp
                    for nm, sc in ex.items():
                        rows.append({"instance": inst.name, "seed": seed, "disruption": kind,
                                     "level": lev, "draw": d, "plan": nm, "status": sc.status,
                                     "exposure": sc.exposure, "end": sc.makespan,
                                     "violations": len(check(Pr, sc)) if sc.plans else None})
                    zm = ex["model"].exposure
                    best = min(v.exposure for k, v in ex.items() if k not in ("model", "replanned", "pqc_planner"))
                    print(f"{inst.name} {kind} s={lev} #{d}: model avoids {1 - zm / best:.1%} of the best rule"
                          + (f", {zm / ex['replanned'].exposure - 1:+.1%} over replanning"
                             if "replanned" in ex else ""), flush=True)
        write_csv(rows, path, quiet=True)
    write_csv(rows, path)


def _hospital_skill(team: int, worker: str, category: str, eta: float):
    """Hospital with `team` people in which `worker` migrates the assets of `category`
    with efficiency `eta` (a new skill, or a different efficiency for an existing one)."""
    inst = _hospital(team)
    for aid, p in hospital.PARAMS.items():
        if p[1] != category:
            continue
        t = max(1, math.ceil(p[2] / eta))
        inst.durations[worker][aid] = t
        if p[12]:
            inst.proxy_durations[worker][aid] = max(1, math.ceil(0.3 * t))
            inst.retire_durations[worker][aid] = max(1, math.ceil(0.15 * t))
    inst.name += f"_{worker}_{category}_{eta:g}"
    return inst


def cmd_training(args):
    """Value of training each worker of the hospital (Section 7.3), with --ref-team people.

    breadth: each worker learns each category it does not master, with efficiency
             --train-eta (a novice: below the standard efficiency 1.0);
    depth:   each worker raises its efficiency in each category it masters by
             --depth-gain (up to the maximum of the case, 1.8).
    Each variant is solved like the reference (SA from the best of the rules and
    of the reference plan executed on the new data, then CP-SAT); the saving is the
    exposure of the reference minus that of the variant. Base model, as in the
    vendor-date experiment."""
    path = OUT / args.out
    rows = _previous(path) if args.resume else []
    done = {(r["kind"], r["worker"], r["category"]) for r in rows}
    team = args.ref_team
    inst = _hospital(team)
    P = prepare(inst)
    ref = solve_main(P, args)
    lb = _exposure_lb(P)
    if ("reference", "", "") not in done:
        rows.append({"kind": "reference", "worker": "", "category": "", "team": team, "T": inst.T,
                     "exposure": ref.exposure, "status": ref.status, "gap": ref.gap, "unavoidable": lb})
    cats = sorted({p[1] for p in hospital.PARAMS.values()})
    workers = [w.id for w in inst.workers]
    cases = []
    for w in workers:
        eta = hospital.WORKERS[w][1]
        cases += [("breadth", w, c, None, args.train_eta) for c in cats if c not in eta]
        cases += [("depth", w, c, eta[c], min(1.8, eta[c] + args.depth_gain)) for c in cats
                  if c in eta and eta[c] < 1.8]
    for kind, w, c, before, after in cases:
        if (kind, w, c) in done:
            continue
        i2 = _hospital_skill(team, w, c, after)
        P2 = prepare(i2)
        cand = own_rules(P2) + [from_plan(P2, ref.plans, "reference")]
        sol = solve_main(P2, args, cand)
        n_cat = sum(1 for a, pl in sol.plans.items() if hospital.PARAMS[a][1] == c and w in pl.team)
        rows.append({"kind": kind, "worker": w, "category": c, "team": team, "T": inst.T,
                     "eta_before": before, "eta_after": after,
                     "assets_in_category": sum(p[1] == c for p in hospital.PARAMS.values()),
                     "assets_done_by_worker": n_cat, "exposure": sol.exposure, "status": sol.status,
                     "gap": sol.gap, "reference": ref.exposure, "saving": ref.exposure - sol.exposure,
                     "unavoidable": lb, "violations": len(check(P2, sol))})
        r = rows[-1]
        print(f"{kind} {w} {c} ({before} -> {after}): saving {r['saving'] / 1e6:.2f} M "
              f"({r['saving'] / ref.exposure:.1%}), {n_cat} assets by {w} ({sol.status})", flush=True)
        write_csv(rows, path, quiet=True)
    write_csv(rows, path)


def cmd_cold(args):
    """The model without any priority rule (Section 6.4).

    In the other experiments the SA starts from the best rule and CP-SAT from the
    best of the rules and the SA, so the model can never be worse than the best
    rule. Here the SA starts from a random plan (random_plan) and CP-SAT receives
    only the plan of that SA as a hint (`cpsat_cold`); with 'pure' in --cold-methods,
    CP-SAT also runs with no hint at all (`cpsat_nohint`). The rules are recorded
    only for the comparison.
      --cold-set generated  the 25 instances of `practice` (SA and CP-SAT)
      --cold-set imopse     the iMOPSE files given, risk draw --seed (SA and CP-SAT)
      --cold-set large      the 500-asset instances of `large`, with the same deadline
                            (finish no later than criticality), SA only"""
    path = OUT / args.out
    rows = _previous(path) if args.resume else []
    done = {r["instance"] for r in rows}
    if args.cold_set == "generated":
        insts = [(str(s), i) for _, s, i in _instances_for(args, with_gitlab=False)]
    elif args.cold_set == "imopse":
        insts = [(f, imopse_to_instance(f, seed=args.seed, gamma=args.gamma[0])) for f in args.files]
    else:
        insts = [(str(s), generate(GenParams(n=args.n[0], n_workers=args.workers[0], gamma=args.gamma[0],
                                             seed=s))) for s in range(args.seeds)]
    for key, inst in insts:
        if inst.name in done:
            continue
        P = prepare(inst)
        rules = all_rules(P)
        extra = {"set": args.cold_set, "key": key, "instance": inst.name, "seed_risk": args.seed}
        if args.cold_set == "large":
            d = max(pl.cutover for pl in rules["criticality"].plans.values())
            P = prepare(_with_deadline(inst, d))
            extra["deadline"] = d
        new = []

        def add(plan, sch, more=None):
            new.append(extra | {"plan": plan, "status": sch.status, "exposure": sch.exposure,
                                "gap": getattr(sch, "gap", None), "seconds": round(sch.seconds, 3),
                                "end": max((pl.cutover for pl in sch.plans.values()), default=None),
                                "violations": (len(check(P, sch)) if sch.plans and plan not in rules
                                               else None)} | (more or {}))

        for nm, sc in rules.items():
            add(nm, sc)
        start = random_plan(P, seed=args.seed)
        add("random_start", start)
        sa = improve(P, args, start, calib_feasible=args.cold_set == "large")
        add("sa_cold", sa, _sa_times(sa))
        if args.cold_set != "large" and "cpsat" in args.cold_methods:
            cp = solve(P, time_limit=args.time_limit, num_workers=args.threads, hint=sa)
            add("cpsat_cold", cp)
        if args.cold_set != "large" and "pure" in args.cold_methods:
            cp = solve(P, time_limit=args.time_limit, num_workers=args.threads)
            add("cpsat_nohint", cp)
        rows += new
        write_csv(rows, path, quiet=True)
        zb = min(r["exposure"] for r in new if r["plan"] in rules)
        print(f"{inst.name}: " + ", ".join(f"{r['plan']} {r['exposure'] / zb - 1:+.1%}" for r in new
                                           if r["plan"] not in rules and r["exposure"] == r["exposure"])
              + " against the best rule", flush=True)
    write_csv(rows, path)


# ---------------------------------------------------------------------- main
COMMANDS = {"practice": cmd_practice, "imopse": cmd_imopse, "quality": cmd_quality,
            "error": cmd_error, "scenario": cmd_scenario, "deadline": cmd_deadline,
            "large": cmd_large, "proxy": cmd_proxy, "sensitivity": cmd_sensitivity,
            "gitlab": cmd_gitlab, "hospital": cmd_hospital,
            "ablation": cmd_ablation, "execution": cmd_execution, "cold": cmd_cold,
            "training": cmd_training}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(COMMANDS))
    ap.add_argument("files", nargs="*", help="imopse: .def files")
    ap.add_argument("--n", type=int, nargs="+", default=[40], help="number of assets")
    ap.add_argument("--workers", type=int, nargs="+", default=[5], help="number of workers")
    ap.add_argument("--gamma", type=float, nargs="+", default=[1.2],
                    help="slack: T = ceil(gamma * end of Smith's plan)")
    ap.add_argument("--p-proxy", type=float, default=0.15,
                    help="probability that a platform or service asset admits a proxy")
    ap.add_argument("--seeds", type=int, default=10, help="number of generated instances (seeds 0..)")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed of the SA, of the perturbations and of the iMOPSE risk data")
    ap.add_argument("--draws", type=int, default=30, help="error, sensitivity, hospital: draws")
    ap.add_argument("--levels", type=float, nargs="+", default=[0.5, 1.0, 2.0],
                    help="error, hospital: scale of Shaw's bands")
    ap.add_argument("--teams", type=int, nargs="+", default=[9, 5, 4, 3], help="hospital: team sizes")
    ap.add_argument("--ref-team", type=int, default=4, help="hospital: team size for error and vendors")
    ap.add_argument("--advance", type=int, default=6, help="hospital: months a vendor date is brought forward")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0],
                    help="proxy: values of alpha")
    ap.add_argument("--variants", nargs="+", default=list(ABLATIONS), choices=list(ABLATIONS),
                    help="ablation: simplified models to compare with the full one")
    ap.add_argument("--disruptions", nargs="+", default=list(DISRUPTIONS), choices=list(DISRUPTIONS),
                    help="execution: what deviates from the nominal data")
    ap.add_argument("--replan-time", type=float, default=0.0,
                    help="execution: seconds of SA on the realised data (kind 'both'); 0 = no replanning")
    ap.add_argument("--train-eta", type=float, default=0.6,
                    help="training: efficiency of a worker in a newly learnt category")
    ap.add_argument("--depth-gain", type=float, default=0.5,
                    help="training: increase of the efficiency in a category already mastered")
    ap.add_argument("--cold-set", default="generated", choices=["generated", "imopse", "large"],
                    help="cold: instances")
    ap.add_argument("--cold-methods", nargs="+", default=["cpsat", "pure"], choices=["cpsat", "pure"],
                    help="cold: CP-SAT with the cold SA as hint (cpsat) and with no hint (pure)")
    ap.add_argument("--calib-feasible", action="store_true",
                    help="large: calibrate the SA temperature only with neighbours that meet the deadline")
    ap.add_argument("--improver", choices=["sa_lns", "sa"], default="sa_lns",
                    help="improvement method of the model: SA then LNS (Section 6.5) or SA alone")
    ap.add_argument("--roadmap-start", type=float, default=2027.0,
                    help="deadline: start of the plan (year) for the deadlines of the EU roadmap")
    ap.add_argument("--time-limit", type=float, default=60.0, help="seconds per SA and per CP-SAT run")
    ap.add_argument("--threads", type=int, default=2, help="CP-SAT search threads")
    ap.add_argument("--methods", nargs="+", default=["rules", "sa"], choices=["rules", "sa", "cpsat"],
                    help="methods to run (default: rules and SA)")
    ap.add_argument("--rules-only", action="store_true",
                    help="error: keep the model rows of --out and recompute only the rules")
    ap.add_argument("--resume", action="store_true",
                    help="imopse, quality, error, proxy, ablation, execution, cold, training: keep the rows of the output CSV and skip what is solved")
    ap.add_argument("--out", required=True, help="output CSV, relative to results/")
    args = ap.parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
