"""Exploratory: the model and PQC Planner with the same longer time limit on the
1,000-asset inventories.

Reads a run of experiments/scale_long.py (the model: SA, then LNS, each with its own
time limit and the stall stop) and a run of experiments/scale_pqc_planner.py with
--time-limit (PQC Planner, whose phase-assignment model stops at that limit or when
it proves optimality), and compares the final exposure of both on the instances
present in the two files. The time used by the model is checked against the limit
of PQC Planner, so that the model never receives more time. Both use one core.

Usage: python3 experiments/compare_long.py results/scale_long_nodeadline_sa3000_sastall.csv
           results/scale_pqc_planner_t6000.csv
"""
from __future__ import annotations

import csv
import sys

import numpy as np


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    model = {r["instance"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
    pqc = {r["instance"]: r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))}
    common = [k for k in model if k in pqc]
    if not common:
        sys.exit("no instance in both files")
    avoided = []
    for k in common:
        m, p = model[k], pqc[k]
        zm, zp, limit = float(m["exposure_end"]), float(p["pqc_planner"]), float(p["budget"])
        t = float(m["seconds_end"])
        if t > limit * 1.01:
            print(f"warning: {k}: the model used {t:.0f} s, more than the {limit:.0f} s of PQC Planner")
        a = 1 - zm / zp
        avoided.append(a)
        print(f"{k}: model {zm:,.0f} in {t:.0f} s (violations {m['violations']}), PQC Planner {zp:,.0f} "
              f"(ILP {p['ilp_status']} in {float(p['ilp_seconds']):.0f} s, violations {p['violations']}), "
              f"avoided {a:+.1%}")
    print(f"\nexposure avoided against PQC Planner with the same time limit: mean {np.mean(avoided):+.1%}, "
          f"min {min(avoided):+.1%}, max {max(avoided):+.1%}, better in {sum(x > 0 for x in avoided)}/{len(avoided)}")


if __name__ == "__main__":
    main()
