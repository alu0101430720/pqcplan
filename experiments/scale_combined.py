"""Combined use of PQC Planner and the model on the 1,000-asset inventories.

Exploratory, and not part of the comparison with the same time limit: the model
starts from the plan of PQC Planner, so that it can only improve on it. On each of
the five 1,000-asset instances of compare_methods.py (--set scale: same generator,
parameters and seeds, 40 workers), without the deadline of the criticality plan,
which the plan of PQC Planner does not meet:

  1. PQC Planner (pqcplan.baselines.pqc_planner, base configuration) with its
     phase-assignment model limited to B(n) = 1,500 s, as in scale_pqc_planner.py;
  2. the starting plan is the best feasible plan among the priority rules and
     PQC Planner (the start of the model alone is the best rule);
  3. SA for B/2 and then the LNS for B/2 from the plan of the SA, as `sa_lns` in
     compare_methods.py (same settings, one core, seed = run), --reps runs.

The combined use therefore takes 2B = 3,000 s per run (B for PQC Planner and B
for the search). As a reference, PQC Planner alone with 6,000 s is read from
results/scale_pqc_planner_t6000.csv (experiments/scale_pqc_planner.py
--sizes 1000 --time-limit 6000), and the model alone from results/methods_scale.csv
(mean of its three runs, with the deadline). Plans are checked with validate.py.

The phase-assignment models of the five instances run first, and then the runs of
the search, each step in --jobs processes (one core and up to 3 GB of memory each).

Output: results/scale_combined.csv and a summary on screen.

Usage: python3 experiments/scale_combined.py [--seeds 0 1 2 3 4] [--reps 3] [--jobs 1]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from pqcplan.baselines import pqc_planner  # noqa: E402
from pqcplan.lns import large_neighbourhood_search  # noqa: E402
from pqcplan.sa import simulated_annealing  # noqa: E402
from pqcplan.validate import check  # noqa: E402
from compare_methods import build  # noqa: E402
from run_experiments import all_rules, best_feasible  # noqa: E402

RES = ROOT / "results"
GAMMA = 1.2


def spec(n, s):
    return ("gen", n, max(5, n // 25), GAMMA, s, False)        # without the deadline


def name_of(n, s):
    return f"gen_n{n}_w{max(5, n // 25)}_s{s}"


def run_pqc(task):
    n, s, B = task
    P, _ = build(spec(n, s), with_rules=True)
    pq = pqc_planner(P, time_limit=B)
    return s, pq


def run_search(task):
    n, s, rep, B, pq = task
    P, _ = build(spec(n, s), with_rules=True)
    rules = all_rules(P)
    best_rule = best_feasible(list(rules.values()))
    start = best_feasible(list(rules.values()) + [pq])
    t0 = time.perf_counter()
    a = simulated_annealing(P, time_limit=0.5 * B, seed=rep, init=start, calib_feasible=False)
    z = large_neighbourhood_search(P, a, time_limit=0.5 * B, seed=rep, num_workers=1, max_memory_mb=3000)
    viol = [v for v in check(P, z) if "> T=" not in v]
    return {"instance": name_of(n, s), "seed": s, "rep": rep, "budget": B,
            "pqc_planner": pq.exposure, "pqc_ilp_status": pq.info.get("ilp_status"),
            "pqc_ilp_seconds": pq.info.get("ilp_seconds"), "best_rule": best_rule.exposure,
            "best_rule_name": best_rule.method, "start": start.method, "start_exposure": start.exposure,
            "sa_exposure": a.exposure, "combined": z.exposure,
            "search_seconds": round(time.perf_counter() - t0, 1),
            "improvement_vs_start": 1 - z.exposure / start.exposure, "violations": len(viol)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="assets (1,000 in the paper; smaller for a test)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--budget", type=float, default=None, help="B in seconds (default max(60, 1.5 n))")
    ap.add_argument("--out", default="scale_combined.csv")
    args = ap.parse_args()
    n, B = args.n, args.budget or max(60.0, 1.5 * args.n)
    ref6000, alone = {}, defaultdict(list)
    if (RES / "scale_pqc_planner_t6000.csv").exists():
        ref6000 = {r["instance"]: float(r["pqc_planner"])
                   for r in csv.DictReader(open(RES / "scale_pqc_planner_t6000.csv", encoding="utf-8"))}
    if (RES / "methods_scale.csv").exists():
        for r in csv.DictReader(open(RES / "methods_scale.csv", encoding="utf-8")):
            if r["method"] == "sa_lns" and r["exposure"]:
                alone[r["instance"]].append(float(r["exposure"]))

    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        pqcs = dict(ex.map(run_pqc, [(n, s, B) for s in args.seeds]))
        for s in args.seeds:
            pq = pqcs[s]
            print(f"{name_of(n, s)}: PQC Planner {pq.exposure:,.0f} (ILP {pq.info.get('ilp_status')} "
                  f"in {pq.info.get('ilp_seconds', 0):.0f} s)", flush=True)
        tasks = [(n, s, rep, B, pqcs[s]) for s in args.seeds for rep in range(args.reps)]
        rows = []
        for r in ex.map(run_search, tasks):
            k = r["instance"]
            r["pqc_planner_t6000"] = ref6000.get(k)
            r["avoided_vs_pqc_t6000"] = 1 - r["combined"] / ref6000[k] if k in ref6000 else None
            r["model_alone_mean"] = float(np.mean(alone[k])) if alone.get(k) else None
            rows.append(r)
            print(f"{k} run {r['rep']}: start {r['start']} {r['start_exposure']:,.0f}, combined "
                  f"{r['combined']:,.0f} ({r['improvement_vs_start']:.1%} below the start"
                  + (f", {r['avoided_vs_pqc_t6000']:+.1%} vs PQC Planner with 6,000 s"
                     if r["avoided_vs_pqc_t6000"] is not None else "")
                  + f"), violations {r['violations']}", flush=True)
            with open(RES / args.out, "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)

    print("\nPer instance (mean of the runs):")
    imp, av = [], []
    for s in args.seeds:
        rs = [r for r in rows if r["seed"] == s]
        i = float(np.mean([r["improvement_vs_start"] for r in rs]))
        imp.append(i)
        line = f"  {name_of(n, s)}: start {rs[0]['start']}, {i:.1%} below the start"
        if rs[0]["avoided_vs_pqc_t6000"] is not None:
            a = float(np.mean([r["avoided_vs_pqc_t6000"] for r in rs]))
            av.append(a)
            line += f", {a:+.1%} vs PQC Planner with 6,000 s"
        print(line)
    print(f"mean improvement on the starting plan: {np.mean(imp):.1%}"
          + (f"; against PQC Planner with 6,000 s: mean {np.mean(av):+.1%}, better in "
             f"{sum(x > 0 for x in av)}/{len(av)}" if av else ""))


if __name__ == "__main__":
    main()
