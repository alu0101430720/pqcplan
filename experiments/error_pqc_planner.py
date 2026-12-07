"""PQC Planner with misestimated risk parameters (Section 6.2, Table of the error experiment).

Adds PQC Planner (pqcplan.baselines.pqc_planner, base configuration: 4 phases, mean
delay cost of our model as initial scores, capacity per phase) to the `error`
experiment of run_experiments.py, without running the model again.

The instances and the perturbations are those of the `error` step of reproduce.sh
(--n 40 --workers 5 --gamma 1.2 --p-proxy 0.3 --seeds 25 --levels 0.5 1 2 --draws 3,
--seed 0): the perturbations are drawn from the same random stream in the same order,
so they are identical. This is checked against the rows of the criticality and Mosca
rules already in results/error.csv. PQC Planner plans with the perturbed parameters;
its plan is evaluated with the true ones, and its extra cost is measured against the
plan of the model with the true parameters (the `model` row with level 0 in error.csv).

Output: results/error_pqc_planner.csv, with the columns of error.csv (plan = pqc_planner),
which analyze.py and figures.py read together with error.csv.

Usage: python3 experiments/error_pqc_planner.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from pqcplan.baselines import criticality_only, mosca, pqc_planner  # noqa: E402
from pqcplan.generator import GenParams, generate  # noqa: E402
from pqcplan.model import evaluate  # noqa: E402
from pqcplan.preprocess import prepare  # noqa: E402
from pqcplan.validate import check  # noqa: E402
import run_experiments as R  # noqa: E402

RES = ROOT / "results"
SEEDS, LEVELS, DRAWS, SEED = 25, [0.5, 1.0, 2.0], 3, 0     # as in the `error` step of reproduce.sh
GEN = dict(n=40, n_workers=5, gamma=1.2, p_proxy=0.3)


def main():
    src = RES / "error.csv"
    if not src.exists():
        sys.exit(f"missing {src}: run the `error` step of reproduce.sh first")
    old = {}
    for r in csv.DictReader(open(src, encoding="utf-8")):
        draw = None if r["draw"] in ("", None) else int(float(r["draw"]))
        old[(r["instance"], float(r["level"]), draw, r["plan"])] = float(r["exposure"])

    def same(name, lev, draw, plan, z):
        o = old[(name, lev, draw, plan)]
        if abs(o - z) > 1e-6 * max(1.0, abs(z)):
            sys.exit(f"{name} s={lev} #{draw} {plan}: {z} differs from {o} in error.csv; "
                     "the perturbations are not the same as in the original run")

    def row(inst, seed, lev, draw, P, sc, z_ref):
        z = evaluate(P, sc.plans)
        viol = [v for v in check(P, sc) if "> T=" not in v and "reported exposure" not in v]
        return {"instance": inst.name, "seed": seed, "level": lev, "draw": draw, "plan": "pqc_planner",
                "status": sc.status, "gap": None, "exposure": z, "extra_cost": z / z_ref - 1,
                "violations": len(viol)}

    rows = []
    rng = np.random.default_rng(SEED)
    for seed in range(SEEDS):
        inst = generate(GenParams(seed=seed, **GEN))
        P = prepare(inst)
        z_ref = old[(inst.name, 0.0, None, "model")]
        rows.append(row(inst, seed, 0.0, None, P, pqc_planner(P), z_ref))
        for lev in LEVELS:
            for i in range(DRAWS):
                Pi = prepare(R.perturb_risk(inst, rng, lev))
                same(inst.name, lev, i, "criticality", evaluate(P, criticality_only(Pi).plans))
                same(inst.name, lev, i, "mosca", evaluate(P, mosca(Pi).plans))
                rows.append(row(inst, seed, lev, i, P, pqc_planner(Pi), z_ref))
        print(f"{inst.name}: " + ", ".join(f"{r['extra_cost']:+.1%}" for r in rows[-1 - len(LEVELS) * DRAWS:]),
              flush=True)
    out = RES / "error_pqc_planner.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out} ({len(rows)} rows; plans with violations: {sum(r['violations'] > 0 for r in rows)})")


if __name__ == "__main__":
    main()
