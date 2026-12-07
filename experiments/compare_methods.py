"""Comparison of solution methods and tuning of their parameters (Section 6.5).

Each run solves one instance with one method, one configuration and one
repetition seed, within a time budget that grows with the size of the
instance, B(n) = max(--budget-min, --budget-per-asset * n) seconds. All runs
use one CPU core (CP-SAT with a single search worker), so that the methods are
compared with the same computing resources. Runs are independent and can be
executed in parallel with --jobs.

Sets of instances (--set)
  tune     tuning instances, disjoint from all the others (seeds 1000..)
  quality  the 36 instances of the quality experiment (20-40 assets)
  imopse   the 36 instances of the iMOPSE d36 set (first risk draw)
  scale    generated instances of --n assets (default 100, 200, 500, 1000), with
           n/25 workers and the deadline of the criticality plan

Methods (--methods)
  sa        simulated annealing from the best rule (whole budget)
  ga        genetic algorithm seeded with the priority rules (whole budget)
  lns       large neighbourhood search from the best rule (whole budget)
  sa_lns    SA for --split of the budget, then LNS from its plan
  sa_cpsat  SA for --split of the budget, then CP-SAT on the whole model from its
            plan (the combination used in the experiments of Sections 6.1-7.4)
  cpsat     CP-SAT on the whole model, warm-started from the best rule

With --max-evals N, the SGS-based methods (sa, ga) stop after N decoded plans
instead of on time, the machine-independent budget of Kolisch and Hartmann (2006).

Each row stores the final exposure, the validator result and the trajectory of
the best exposure over time (JSON), from which experiments/analyze_methods.py
builds the convergence profiles and the statistical tests.

Examples
  python experiments/compare_methods.py --set quality --methods sa lns sa_lns cpsat \\
      --reps 3 --jobs 4 --out methods_quality.csv
  python experiments/compare_methods.py --set tune --tune sa --reps 2 --jobs 4 \\
      --out tune_sa.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from pqcplan.benchmarks import imopse_to_instance  # noqa: E402
from pqcplan.ga import genetic_algorithm  # noqa: E402
from pqcplan.generator import GenParams, generate  # noqa: E402
from pqcplan.lns import large_neighbourhood_search  # noqa: E402
from pqcplan.model import solve  # noqa: E402
from pqcplan.preprocess import prepare  # noqa: E402
from pqcplan.sa import simulated_annealing  # noqa: E402
from pqcplan.validate import check  # noqa: E402

OUT = ROOT / "results"

# Configurations explored by --tune (the first one of each list is the default).
SA_GRID = {"final_temp_ratio": [1e-3, 1e-2, 1e-4], "p_mode": [0.3, 0.15, 0.45],
           "p_rank": [0.1, 0.05, 0.2]}
LNS_GRID = {"sub_time": [5.0, 2.0, 10.0], "size0": [40, 20, 80], "split": [0.5, 0.75]}
GA_GRID = {"pop_size": [40, 20, 80], "p_mutation": [0.3, 0.1, 0.5]}
# Second GA grid around the best configuration of the first one, which lay on its
# border (largest mutation, smallest population); its first values are the new defaults.
GA_GRID2 = {"pop_size": [20, 10], "p_mutation": [0.5, 0.7, 0.9]}


CP_MEMORY_MB = 3000          # memory cap of each CP-SAT solve (overridden by --cp-memory-mb)


def budget(n: int, args) -> float:
    return max(args.budget_min, args.budget_per_asset * n)


# ------------------------------------------------------------------ instances
def instances(args):
    """(name, builder, extra) for the chosen set; the builder returns the
    Prepared instance (with a deadline in the scale set)."""
    out = []
    if args.set == "tune":
        for n, s in itertools.product(args.n or [40, 200], range(1000, 1000 + args.instances)):
            out.append((f"tune_n{n}_s{s}", ("gen", n, max(5, n // 25) if n > 40 else 5, 1.2, s, True), {}))
    elif args.set == "quality":
        for n, w, g, s in itertools.product([20, 30, 40], [3, 5], [1.0, 1.3], range(3)):
            out.append((f"gen_n{n}_w{w}_g{g}_s{s}", ("gen", n, w, g, s, False), {}))
    elif args.set == "imopse":
        for f in sorted((ROOT / "data/imopse/d36").glob("*.def")):
            out.append((f.stem, ("imopse", str(f)), {}))
    elif args.set == "scale":
        for n, s in itertools.product(args.n or [100, 200, 500, 1000], range(args.instances)):
            out.append((f"gen_n{n}_w{max(5, n // 25)}_s{s}", ("gen", n, max(5, n // 25), 1.2, s, True), {}))
    return out


def build(spec, with_rules: bool = False):
    """Prepared instance of `spec`. In the instances with a deadline (scale set),
    every asset must be switched over no later than the end of the criticality
    plan, as in Section 6.4. With `with_rules`, also returns the exposure of
    each priority rule on the instance without that deadline (the baselines of
    the comparison with current practice)."""
    from run_experiments import _with_deadline, all_rules
    if spec[0] == "imopse":
        P = prepare(imopse_to_instance(spec[1], gamma=1.2, seed=0))
        return (P, {}) if with_rules else P
    _, n, w, g, s, deadline = spec
    inst = generate(GenParams(n=n, n_workers=w, gamma=g, seed=s))   # as in quality and large
    if not deadline:
        P = prepare(inst)
        return (P, {}) if with_rules else P
    P = prepare(inst)
    free_rules = all_rules(P)
    d = max(pl.cutover for pl in free_rules["criticality"].plans.values())
    Pd = prepare(_with_deadline(inst, d))
    info = {f"rule_{k}": r.exposure for k, r in free_rules.items()} | {"deadline": d}
    return (Pd, info) if with_rules else Pd


# --------------------------------------------------------------------- one run
def run_one(task):
    name, spec, method, conf, rep, B, split, max_evals = task[:8]
    mem = task[8] if len(task) > 8 else CP_MEMORY_MB
    from run_experiments import all_rules, best_feasible
    t0 = time.perf_counter()
    P, rule_info = build(spec, with_rules=True)
    rules = list(all_rules(P).values())
    start = best_feasible(rules)
    setup = time.perf_counter() - t0
    row = {"instance": name, "n": len(P.ids), "workers": len(P.inst.workers),
           "method": f"{method}@{max_evals}" if max_evals else method, "max_evals": max_evals,
           "config": json.dumps(conf, sort_keys=True), "rep": rep, "budget": B,
           "setup_seconds": round(setup, 2), "start_method": start.method if start else None,
           "start_exposure": start.exposure if start else None} | rule_info
    if start is None:
        return row | {"status": "NO_START"}
    calib = spec[0] == "gen" and spec[-1]           # deadline instances: feasible calibration
    sa_conf = {k: v for k, v in conf.items() if k in SA_GRID}
    lns_conf = {k: v for k, v in conf.items() if k in LNS_GRID and k != "split"}
    ga_conf = {k: v for k, v in conf.items() if k in GA_GRID or k in GA_GRID2}
    if max_evals:
        B = 10 * 3600.0                              # the limit on evaluations binds
    split = conf.get("split", split)
    trace = []
    if method == "sa":
        s = simulated_annealing(P, time_limit=B, seed=rep, init=start, calib_feasible=calib,
                                max_evals=max_evals, **sa_conf)
        trace = s.info["trace"]
    elif method == "ga":
        s = genetic_algorithm(P, time_limit=B, seed=rep, inits=rules, max_evals=max_evals, **ga_conf)
        trace = s.info["trace"]
    elif method == "lns":
        s = large_neighbourhood_search(P, start, time_limit=B, seed=rep, num_workers=1,
                                       max_memory_mb=mem, **lns_conf)
        trace = s.info["trace"]
    elif method == "sa_lns":
        a = simulated_annealing(P, time_limit=split * B, seed=rep, init=start, calib_feasible=calib,
                                **sa_conf)
        s = large_neighbourhood_search(P, a, time_limit=(1 - split) * B, seed=rep, num_workers=1,
                                       max_memory_mb=mem, **lns_conf)
        trace = a.info["trace"] + [(split * B + t, v) for t, v in s.info["trace"]]
    elif method == "sa_cpsat":
        a = simulated_annealing(P, time_limit=split * B, seed=rep, init=start, calib_feasible=calib,
                                **sa_conf)
        s = solve(P, time_limit=(1 - split) * B, num_workers=1, hint=best_of(start, a), seed=rep,
                  record_trace=True, max_memory_mb=mem)
        if not s.plans or s.exposure > a.exposure:   # CP-SAT keeps at least the plan of the SA
            s.plans, s.exposure = a.plans, a.exposure
        trace = a.info["trace"] + [(split * B + t, v) for t, v in s.info.get("trace", [])]
    elif method == "cpsat":
        s = solve(P, time_limit=B, num_workers=1, hint=start, seed=rep, record_trace=True,
                  max_memory_mb=mem)
        trace = s.info.get("trace", [])
    else:
        raise ValueError(method)
    returned_start = False
    if not s.plans:                                  # CP-SAT found no plan within the budget:
        s.plans, s.exposure, returned_start = start.plans, start.exposure, True   # a user keeps the hint
    viol = check(P, s) if s.plans else ["no plan"]
    row |= {"status": s.status, "exposure": s.exposure, "bound": s.bound, "returned_start": returned_start,
            "violations": len(viol), "seconds": round(time.perf_counter() - t0 - setup, 1),
            "evaluations": s.info.get("evaluations"), "iterations": s.info.get("iterations"),
            "proven_optimal": s.info.get("proven_optimal", s.status == "OPTIMAL"),
            "lns_slow_iterations": len(s.info.get("slow_iterations", [])) if "lns" in method else None,
            "trace": json.dumps([(round(t, 2), v) for t, v in trace])}
    return row


def best_of(*scheds):
    ok = [s for s in scheds if s is not None and s.plans and s.status in ("FEASIBLE", "OPTIMAL")]
    return min(ok, key=lambda s: s.exposure) if ok else None


def configs(args):
    if not args.tune:
        return [{}]
    grid = {"sa": SA_GRID, "lns": LNS_GRID, "ga": GA_GRID, "ga2": GA_GRID2}[args.tune]
    keys = sorted(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def write_csv(rows, path):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=["tune", "quality", "imopse", "scale"])
    ap.add_argument("--methods", nargs="+", default=["sa", "ga", "lns", "sa_lns", "sa_cpsat", "cpsat"],
                    choices=["sa", "ga", "lns", "sa_lns", "sa_cpsat", "cpsat"])
    ap.add_argument("--tune", choices=["sa", "lns", "ga", "ga2"], help="explore the grid of this method")
    ap.add_argument("--max-evals", type=int, help="sa, ga: stop after this number of decoded plans")
    ap.add_argument("--n", type=int, nargs="+", help="tune, scale: sizes")
    ap.add_argument("--instances", type=int, default=5, help="tune, scale: instances per size")
    ap.add_argument("--reps", type=int, default=3, help="repetitions (seeds) per instance and method")
    ap.add_argument("--budget-per-asset", type=float, default=1.5)
    ap.add_argument("--budget-min", type=float, default=60.0)
    ap.add_argument("--split", type=float, default=0.5, help="sa_lns: share of the budget for the SA")
    ap.add_argument("--jobs", type=int, default=1, help="runs in parallel")
    ap.add_argument("--limit", type=int, help="only the first instances of the set (smoke tests)")
    ap.add_argument("--heavy-n", type=int, default=500,
                    help="runs with CP-SAT (cpsat, sa_cpsat, lns, sa_lns) on at least this many assets ...")
    ap.add_argument("--heavy-jobs", type=int, default=2, help="... run with this many jobs, after the others")
    ap.add_argument("--cp-memory-mb", type=int, default=CP_MEMORY_MB,
                    help="memory cap of each CP-SAT solve (CP-SAT stops cleanly when it reaches it)")
    ap.add_argument("--task", help=argparse.SUPPRESS)     # internal: run one task and print its row
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.task:                                    # child process: one run
        t = json.loads(args.task)
        import os
        if os.environ.get("PQCPLAN_TEST_KILL") == t[2]:   # test hook: simulate a killed run
            os._exit(137)
        print("ROW " + json.dumps(run_one(t)), flush=True)
        return

    path = OUT / args.out
    OUT.mkdir(exist_ok=True)
    rows = []
    if args.resume and path.exists():
        rows = list(csv.DictReader(open(path)))
    done = {(r["instance"], r["method"], r["config"], str(r["rep"])) for r in rows}
    methods = (args.methods if not args.tune else
               {"sa": ["sa"], "lns": ["sa_lns"], "ga": ["ga"], "ga2": ["ga"]}[args.tune])
    if args.max_evals:
        methods = [m for m in methods if m in ("sa", "ga")]
    tasks = []
    insts = instances(args)[:args.limit] if args.limit else instances(args)
    for (name, spec, _), method, conf, rep in itertools.product(insts, methods,
                                                                configs(args), range(args.reps)):
        if method == "cpsat" and rep > 0:
            continue                                # deterministic enough: one run
        label = f"{method}@{args.max_evals}" if args.max_evals else method
        key = (name, label, json.dumps(conf, sort_keys=True), str(rep))
        if key in done:
            continue
        n = spec[1] if spec[0] == "gen" else None
        tasks.append((name, spec, method, conf, rep, None, args.split, n))
    # budget needs n: for iMOPSE it is read when the instance is built
    def finalise(t):
        name, spec, method, conf, rep, _, split, n = t
        if n is None:
            n = len(build(spec).ids)
        return (name, spec, method, conf, rep, budget(n, args), split, args.max_evals, args.cp_memory_mb, n)
    tasks = [finalise(t) for t in tasks]
    tasks.sort(key=lambda t: -t[5])                 # longest first, for a better packing
    if args.max_evals:
        print(f"{len(tasks)} runs limited to {args.max_evals} decoded plans each", flush=True)
    print(f"{len(tasks)} runs, {sum(t[5] for t in tasks) / 3600:.1f} h of budget", flush=True)
    # Each run is a separate process, so that a run killed by the operating system
    # (for example, out of memory) is detected and retried alone without stopping
    # the others. Runs that use CP-SAT on large instances, the most demanding in
    # memory, run after the others with fewer jobs.
    heavy = [t for t in tasks if t[9] >= args.heavy_n and t[2] in ("cpsat", "sa_cpsat", "lns", "sa_lns")]
    light = [t for t in tasks if t not in heavy]
    failed = []

    def child(t):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--set", args.set, "--out", args.out,
               "--task", json.dumps(t[:9])]
        p = subprocess.run(cmd, capture_output=True, text=True)
        line = next((ln for ln in p.stdout.splitlines()[::-1] if ln.startswith("ROW ")), None)
        return t, (json.loads(line[4:]) if p.returncode == 0 and line else None), p

    def run(batch, jobs, retry):
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            for f in as_completed([ex.submit(child, t) for t in batch]):
                t, r, p = f.result()
                if r is None:
                    print(f"!! {t[0]} {t[2]} rep {t[4]} stopped abnormally (code {p.returncode}); "
                          f"{'retrying it alone at the end' if retry else 'recorded as CRASHED'}\n"
                          f"{p.stderr[-800:]}", flush=True)
                    if retry:
                        failed.append(t)
                        continue
                    r = {"instance": t[0], "method": t[2], "config": json.dumps(t[3], sort_keys=True),
                         "rep": t[4], "budget": t[5], "status": "CRASHED", "n": t[9]}
                rows.append(r)
                write_csv(rows, path)
                print(f"{r['instance']} {r['method']} {r['config']} rep {r['rep']}: "
                      f"{float(r.get('exposure') or 'nan'):,.0f} ({r.get('status')}, "
                      f"{r.get('violations')} violations)", flush=True)

    run(light, args.jobs, retry=True)
    if heavy:
        print(f"{len(heavy)} runs with CP-SAT on >= {args.heavy_n} assets, {args.heavy_jobs} at a time", flush=True)
        run(heavy, args.heavy_jobs, retry=True)
    if failed:
        print(f"retrying {len(failed)} runs one at a time", flush=True)
        retry_list, failed[:] = list(failed), []
        run(retry_list, 1, retry=False)
    write_csv(rows, path)


if __name__ == "__main__":
    main()
