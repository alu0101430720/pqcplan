"""Compare the plans of PQC Planner (Gharote et al., COMSNETS 2026) with those of the model.

Runs the reimplementation of PQC Planner (pqcplan.baselines.pqc_planner) on the same
instances as the experiments of the paper and compares its exposure with that of the
model, read from the CSV files already in results/ (no SA or CP-SAT is run again):

  practice   the 25 generated instances and GitLab   (results/practice.csv)
  imopse     the 36 iMOPSE instances, 3 risk draws    (results/imopse_s0.csv, _s1, _s2)
  hospital   the hospital with 9, 5, 4 and 3 workers  (results/hospital.csv, base variant)

Output: results/pqc_planner.csv (or --out) and a summary on screen.

Sensitivity of the reimplementation (--phases, --scores, --capacity): number of phases into
which the horizon is divided (4 in the original; the growth of the risk per phase
and the learning factors are scaled so that they progress the same over the whole
horizon; 0 = one phase per period) and initial risk
scores (`delay_cost`: mean delay cost of our model, the default and most
favourable choice; `criticality`: classical criticality lambda*V, closer to the
expert scores of the original) and capacity constraint (`phase`: per phase, as in
the original; `cumulative`: over the first j phases, needed with many short phases).

Usage: python3 experiments/compare_pqc_planner.py [--sets practice imopse hospital]
           [--phases 4] [--scores delay_cost] [--out pqc_planner.csv]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from pqcplan import gitlab  # noqa: E402
from pqcplan.baselines import pqc_planner  # noqa: E402
from pqcplan.benchmarks import imopse_to_instance  # noqa: E402
from pqcplan.generator import GenParams, generate  # noqa: E402
from pqcplan.preprocess import prepare  # noqa: E402
from pqcplan.validate import check  # noqa: E402
import run_experiments as R  # noqa: E402
from analyze import ci, pct, pfmt, pval  # noqa: E402

RES = ROOT / "results"


def load(name):
    p = RES / name
    if not p.exists():
        sys.exit(f"missing {p}: run the corresponding step of reproduce.sh first")
    return list(csv.DictReader(open(p, encoding="utf-8")))


CFG = {"n_phases": 4, "scores": "delay_cost", "capacity": "phase"}   # set by main() for each configuration


def run_planner(inst):
    P = prepare(inst)
    q = CFG["n_phases"] or inst.T          # 0: one phase per period
    sc = ({a.id: a.classical_criticality for a in inst.assets} if CFG["scores"] == "criticality" else None)
    s = pqc_planner(P, n_phases=q, growth=0.5 * 4 / q, scores=sc, capacity=CFG["capacity"])
    viol = [v for v in check(P, s) if "> T=" not in v] if s.plans else ["no plan"]
    return s, len(viol)


def practice(rows):
    # Same instances and parameters as the `practice` step of reproduce.sh
    model = {(r["kind"], r["seed"]): float(r["model"]) for r in load("practice.csv") if r["variant"] == "base"}
    crit = {(r["kind"], r["seed"]): float(r["criticality"]) for r in load("practice.csv") if r["variant"] == "base"}
    insts = [("gitlab", "", gitlab.build())]
    insts += [("generated", str(s), generate(GenParams(n=40, n_workers=5, gamma=1.2, p_proxy=0.3, seed=s)))
              for s in range(25)]
    for kind, seed, inst in insts:
        s, viol = run_planner(inst)
        rows.append({"set": "practice", "instance": inst.name, "kind": kind, "draw": seed,
                     "pqc_planner": s.exposure, "status": s.status, "violations": viol,
                     "model": model[(kind, seed)], "criticality": crit[(kind, seed)]})
        print(f"{inst.name}: PQC Planner {s.exposure:,.0f} ({s.status}), model {model[(kind, seed)]:,.0f}",
              flush=True)


def imopse(rows):
    # Same instances and risk draws as the `imopse_s0..2` steps of reproduce.sh
    for sd in (0, 1, 2):
        by = defaultdict(dict)
        for r in load(f"imopse_s{sd}.csv"):
            by[r["file"]][r["method"]] = r
        for f, d in sorted(by.items()):
            inst = imopse_to_instance(ROOT / f, seed=sd, gamma=1.2)
            s, viol = run_planner(inst)
            z = min(float(d["cpsat"]["exposure"]), float(d["sa"]["exposure"]))
            rows.append({"set": "imopse", "instance": inst.name, "kind": "imopse", "draw": sd,
                         "pqc_planner": s.exposure, "status": s.status, "violations": viol,
                         "model": z, "criticality": float(d["criticality"]["exposure"])})
            print(f"{inst.name} draw {sd}: PQC Planner {s.exposure:,.0f} ({s.status}), model {z:,.0f}", flush=True)


def hospital(rows):
    # Same staff subsets as the `hospital` step of reproduce.sh (base variant)
    ref = {r["team"]: r for r in load("hospital.csv") if r["experiment"] == "team" and r["variant"] == "base"}
    for team in (9, 5, 4, 3):
        inst = R._hospital(team)
        s, viol = run_planner(inst)
        r = ref[str(team)]
        rows.append({"set": "hospital", "instance": inst.name, "kind": "hospital", "draw": "",
                     "pqc_planner": s.exposure, "status": s.status, "violations": viol,
                     "model": float(r["model"]), "criticality": float(r["criticality"]),
                     "unavoidable": float(r["unavoidable"])})
        print(f"{inst.name}: PQC Planner {s.exposure / 1e6:.2f} M ({s.status}), "
              f"model {float(r['model']) / 1e6:.2f} M", flush=True)


def summary(rows):
    print("\nExposure avoided by the model with respect to PQC Planner:")
    bad = [r for r in rows if not r["pqc_planner"] == r["pqc_planner"]]
    if bad:
        print(f"  PQC Planner found no phase assignment in {len(bad)} cases "
              f"({', '.join(sorted({r['kind'] for r in bad}))}); they are left out")
        rows = [r for r in rows if r["pqc_planner"] == r["pqc_planner"]]
    gen = [r for r in rows if r["kind"] == "generated"]
    if gen:
        z, q = np.array([r["model"] for r in gen]), np.array([r["pqc_planner"] for r in gen])
        red = 1 - z / q
        lo, hi = ci(red)
        late = sum(r["status"] == "EXCEEDS_T" for r in gen)
        print(f"  generated ({len(gen)}): {pct(red.mean())} [{pct(lo)}; {pct(hi)}], median "
              f"{pct(float(np.median(red)))}, min {pct(red.min())}, max {pct(red.max())}; "
              f"p (Wilcoxon) {pfmt(pval(z, q))}; PQC Planner plans beyond T: {late}")
        cr = np.array([1 - r["pqc_planner"] / r["criticality"] for r in gen])
        print(f"  PQC Planner against criticality (generated): {pct(cr.mean())} of exposure avoided")
    for r in rows:
        if r["kind"] == "gitlab":
            print(f"  GitLab: PQC Planner {r['pqc_planner'] / 1e6:.3f} M EUR, model {r['model'] / 1e6:.3f} M EUR "
                  f"({pct(1 - r['model'] / r['pqc_planner'])})")
    im = [r for r in rows if r["kind"] == "imopse"]
    if im:
        per = defaultdict(list)
        for r in im:
            per[r["instance"]].append(r)
        z = np.array([np.mean([r["model"] for r in v]) for v in per.values()])
        q = np.array([np.mean([r["pqc_planner"] for r in v]) for v in per.values()])
        red = np.array([np.mean([1 - r["model"] / r["pqc_planner"] for r in v]) for v in per.values()])
        lo, hi = ci(red)
        late = sum(r["status"] == "EXCEEDS_T" for r in im)
        print(f"  iMOPSE ({len(per)} instances x 3 draws): {pct(red.mean())} [{pct(lo)}; {pct(hi)}]; "
              f"p (Wilcoxon, per instance) {pfmt(pval(z, q))}; PQC Planner plans beyond T: {late}")
    for r in rows:
        if r["kind"] == "hospital":
            lb = r["unavoidable"]
            avoid = (r["pqc_planner"] - r["model"]) / (r["pqc_planner"] - lb) if r["pqc_planner"] > lb else None
            print(f"  {r['instance']}: total {pct(1 - r['model'] / r['pqc_planner'])}, "
                  f"avoidable exposure removed {pct(avoid)}")
    viol = sum(r["violations"] for r in rows)
    print(f"  Violations in the PQC Planner plans (other than exceeding T): {viol}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["practice", "imopse", "hospital"],
                    choices=["practice", "imopse", "hospital"])
    ap.add_argument("--phases", type=int, nargs="+", default=[4], help="number of phases (4 in the original; 0 = one per period)")
    ap.add_argument("--scores", nargs="+", default=["delay_cost"], choices=["delay_cost", "criticality"],
                    help="initial risk scores")
    ap.add_argument("--capacity", nargs="+", default=["phase"], choices=["phase", "cumulative"],
                    help="capacity per phase (original) or cumulative over the first phases")
    ap.add_argument("--out", default="pqc_planner.csv", help="output CSV, relative to results/")
    args = ap.parse_args()
    rows = []
    for q, sc, capa in itertools.product(args.phases, args.scores, args.capacity):
        CFG.update(n_phases=q, scores=sc, capacity=capa)
        print(f"\n== PQC Planner with {q or 'T'} phases, scores {sc}, capacity {capa}", flush=True)
        part = []
        for name in args.sets:
            {"practice": practice, "imopse": imopse, "hospital": hospital}[name](part)
        for r in part:
            r.update(n_phases=q or "T", scores=sc, capacity=capa)
        summary(part)
        rows += part
        R.write_csv(rows, RES / args.out, quiet=True)
    R.write_csv(rows, RES / args.out)


if __name__ == "__main__":
    main()
