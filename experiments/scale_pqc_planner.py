"""PQC Planner on the large inventories (Section 6.4).

Adds PQC Planner (pqcplan.baselines.pqc_planner, base configuration: 4 phases, mean
delay cost of our model as initial scores, capacity per phase) to the comparison on
the 20 large inventories of the `methods_scale` step (100, 200, 500 and 1,000 assets,
five instances per size, one worker for every 25 assets and at least five), without
running the model again.

The instances are those of compare_methods.py (--set scale): the same generator,
parameters and seeds, which is checked against the exposure of the criticality rule
already in results/methods_scale.csv. As the priority rules in that comparison,
PQC Planner plans the instance without the deadline of the criticality plan, which
the model must meet, so the comparison favours PQC Planner. Its phase-assignment
model receives the same time limit as SA + LNS, B(n) = max(60, 1.5 n) s, and its
status (OPTIMAL or FEASIBLE) is recorded. The plan of the model is the mean exposure
of the three SA + LNS runs in methods_scale.csv.

Output: results/scale_pqc_planner.csv and a summary on screen.

Exploratory option: with --time-limit the phase-assignment model receives that many
seconds instead of B(n), for instance the longest run of experiments/scale_long.py
(--sa-time plus --max-lns), and --sizes and --seeds select the instances. The output
is then results/scale_pqc_planner_t<seconds>.csv, which experiments/compare_long.py
compares with the run of scale_long.py; the comparison at the standard time limit
stays in scale_pqc_planner.csv.

Usage: python3 experiments/scale_pqc_planner.py [--sizes 1000] [--seeds 1] [--time-limit 10500]
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from pqcplan.baselines import criticality_only, pqc_planner  # noqa: E402
from pqcplan.generator import GenParams, generate  # noqa: E402
from pqcplan.preprocess import prepare  # noqa: E402
from pqcplan.validate import check  # noqa: E402

RES = ROOT / "results"
SIZES, SEEDS, GAMMA = (100, 200, 500, 1000), range(5), 1.2      # as compare_methods.py --set scale
RULES = ("criticality", "smith", "lft", "mosca", "mosca_criticality", "roadmap")


def budget(n: int) -> float:
    return max(60.0, 1.5 * n)                                   # B(n), as in compare_methods.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--time-limit", type=float, default=None, help="seconds for the ILP (default B(n))")
    args = ap.parse_args()
    out = RES / (f"scale_pqc_planner_t{int(args.time_limit)}.csv" if args.time_limit else "scale_pqc_planner.csv")
    src = RES / "methods_scale.csv"
    if not src.exists():
        sys.exit(f"missing {src}: run the `methods_scale` step of reproduce.sh first")
    model, rules = defaultdict(list), {}
    for r in csv.DictReader(open(src, encoding="utf-8")):
        if r["method"] == "sa_lns" and r["exposure"]:
            model[r["instance"]].append(float(r["exposure"]))
            rules[r["instance"]] = {k: float(r[f"rule_{k}"]) for k in RULES}
    rows = []
    for n in args.sizes:
        w = max(5, n // 25)
        for s in args.seeds:
            name = f"gen_n{n}_w{w}_s{s}"
            inst = generate(GenParams(n=n, n_workers=w, gamma=GAMMA, seed=s))
            P = prepare(inst)
            crit = criticality_only(P).exposure
            if abs(crit - rules[name]["criticality"]) > 1e-6 * crit:
                sys.exit(f"{name}: criticality {crit} differs from {rules[name]['criticality']} "
                         "in methods_scale.csv; the instance is not the same")
            limit = args.time_limit or budget(n)
            pq = pqc_planner(P, time_limit=limit)
            viol = [v for v in check(P, pq) if "> T=" not in v] if pq.plans else ["no plan"]
            z = float(np.mean(model[name]))
            best = min(rules[name].values())
            rows.append({"instance": name, "n": n, "workers": w, "seed": s, "budget": limit,
                         "pqc_planner": pq.exposure, "status": pq.status,
                         "ilp_status": pq.info.get("ilp_status"), "ilp_seconds": pq.info.get("ilp_seconds"),
                         "ilp_q1_constraint": pq.info.get("ilp_q1_constraint"), "violations": len(viol),
                         "model": z, "criticality": crit, "best_rule": best,
                         "reduction_vs_pqc": 1 - z / pq.exposure})
            r = rows[-1]
            print(f"{name}: PQC Planner {pq.exposure:,.0f} ({pq.status}, ILP {r['ilp_status']} in "
                  f"{r['ilp_seconds']:.1f} s), model {z:,.0f}, avoided {r['reduction_vs_pqc']:.1%}, "
                  f"violations {len(viol)}", flush=True)
            with open(out, "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
    print("\nExposure avoided by the model (with the deadline) against PQC Planner (without it):")
    for n in args.sizes:
        v = [r["reduction_vs_pqc"] for r in rows if r["n"] == n]
        print(f"  {n:5d} assets: mean {np.mean(v):.1%}, min {min(v):.1%}, better in {sum(x > 0 for x in v)}/{len(v)}")


if __name__ == "__main__":
    main()
