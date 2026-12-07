"""Exploratory: SA + LNS with more time on the 1,000-asset inventories (not part of the
comparison with the same time limit).

Same instances as compare_methods.py --set scale with 1,000 assets (40 workers, the
deadline of the criticality plan) and the same start as `sa_lns` there: the best
priority rule, the SA for B/2 = 750 s with its feasible calibration, and then the LNS
from the plan of the SA. Here the LNS runs until it stalls, that is, until the
exposure improves by less than --stall-tol (relative) over the last --stall-window
seconds, or until --max-lns seconds. One run (seed 0) per instance, one core.

The exposure is recorded at the standard time limit B(n) = 1,500 s and at the end,
together with PQC Planner (results/scale_pqc_planner.csv) and the mean of the three
standard SA + LNS runs (results/methods_scale.csv). Plans are checked with validate.py.

Output: results/scale_long.csv.

With --no-deadline the model plans, like PQC Planner and the priority rules, without
the deadline of the criticality plan (the start is then the best rule without it), and
with --standard the LNS runs for B/2 as in compare_methods.py, without the stall rule.
The output file is then results/scale_long_nodeadline.csv (or _standard).

With --sa-time the SA runs for that many seconds instead of B/2 (its temperature
follows that limit), and with --sa-stall it also stops when it stalls under the same
window and tolerance as the LNS. Both are added to the name of the output file.

Usage: python3 experiments/scale_long.py [--seeds 0 1 2 3 4] [--stall-window 600]
           [--stall-tol 0.005] [--max-lns 4500] [--no-deadline] [--standard]
           [--sa-time 6000] [--sa-stall] [--pqc-csv results/scale_pqc_planner_t10500.csv]

The value at B is compared with PQC Planner at B(n) (results/scale_pqc_planner.csv) and
the value at the end with --pqc-csv, which defaults to the same file and can be another
output of scale_pqc_planner.py, for instance one run with --time-limit equal to the
longest run here (--sa-time plus --max-lns).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from pqcplan.lns import large_neighbourhood_search  # noqa: E402
from pqcplan.sa import simulated_annealing  # noqa: E402
from pqcplan.validate import check  # noqa: E402
from compare_methods import build  # noqa: E402
from run_experiments import all_rules, best_feasible  # noqa: E402

RES = ROOT / "results"
N, W, GAMMA = 1000, 40, 1.2
B = max(60.0, 1.5 * N)                       # standard time limit, 1,500 s


def best_at(trace, t):
    v = [z for s, z in trace if s <= t]
    return v[-1] if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--stall-window", type=float, default=600.0)
    ap.add_argument("--stall-tol", type=float, default=0.005)
    ap.add_argument("--max-lns", type=float, default=4500.0)
    ap.add_argument("--no-deadline", action="store_true", help="plan without the deadline of the criticality plan")
    ap.add_argument("--standard", action="store_true", help="LNS for B/2 only, without the stall rule")
    ap.add_argument("--sa-time", type=float, default=None, help="time limit of the SA (default B/2)")
    ap.add_argument("--sa-stall", action="store_true", help="also stop the SA when it stalls")
    ap.add_argument("--pqc-csv", default=str(RES / "scale_pqc_planner.csv"), help="PQC Planner results to compare with")
    args = ap.parse_args()
    read = lambda f: {r["instance"]: float(r["pqc_planner"]) for r in csv.DictReader(open(f))}
    pqc = read(RES / "scale_pqc_planner.csv")                  # PQC Planner with B(n), for the value at B
    pqc_end = read(args.pqc_csv) if Path(args.pqc_csv).exists() else {}   # for the value at the end
    std = defaultdict(list)
    for r in csv.DictReader(open(RES / "methods_scale.csv", encoding="utf-8")):
        if r["method"] == "sa_lns" and r["exposure"]:
            std[r["instance"]].append(float(r["exposure"]))
    out = RES / ("scale_long" + ("_nodeadline" if args.no_deadline else "")
                 + ("_standard" if args.standard else "")
                 + (f"_sa{int(args.sa_time)}" if args.sa_time else "") + ("_sastall" if args.sa_stall else "")
                 + ".csv")
    sa_time = args.sa_time or 0.5 * B
    deadline = not args.no_deadline
    rows = []
    for s in args.seeds:
        name = f"gen_n{N}_w{W}_s{s}"
        P, _ = build(("gen", N, W, GAMMA, s, deadline), with_rules=True)
        start = best_feasible(list(all_rules(P).values()))
        t0 = time.perf_counter()
        a = simulated_annealing(P, time_limit=sa_time, seed=0, init=start, calib_feasible=deadline,
                                stall_window=args.stall_window if args.sa_stall else None,
                                stall_tol=args.stall_tol)
        sa_time_used = time.perf_counter() - t0
        lns = large_neighbourhood_search(P, a, time_limit=0.5 * B if args.standard else args.max_lns,
                                         seed=0, num_workers=1, max_memory_mb=3000,
                                         stall_window=None if args.standard else args.stall_window,
                                         stall_tol=args.stall_tol)
        trace = a.info["trace"] + [(sa_time_used + t, v) for t, v in lns.info["trace"]]
        viol = [v for v in check(P, lns) if "> T=" not in v]
        z_b, z_end = best_at(trace, B), lns.exposure
        rows.append({"instance": name, "seed": s, "deadline": deadline, "start_rule": start.method,
                     "sa_seconds": round(sa_time_used, 1), "sa_stalled": a.info["stalled"],
                     "exposure_at_B": z_b, "exposure_end": z_end,
                     "seconds_end": round(sa_time_used + lns.seconds, 1), "stalled": lns.info["stalled"],
                     "lns_iterations": lns.info["iterations"], "violations": len(viol),
                     "standard_sa_lns_mean": float(np.mean(std[name])), "pqc_planner": pqc[name],
                     "pqc_planner_end": pqc_end.get(name), "pqc_csv_end": Path(args.pqc_csv).name,
                     "avoided_vs_pqc_at_B": 1 - z_b / pqc[name],
                     "avoided_vs_pqc_end": 1 - z_end / pqc_end[name] if name in pqc_end else None,
                     "trace": json.dumps([(round(t, 1), round(v)) for t, v in trace])})
        r = rows[-1]
        print(f"{name}: start {start.method}, SA {sa_time_used:.0f} s"
              f"{' (stalled)' if a.info['stalled'] else ''}, SA end {a.exposure:,.0f}", flush=True)
        print(f"{name}: at B {z_b:,.0f} ({r['avoided_vs_pqc_at_B']:+.1%} vs PQC Planner), end {z_end:,.0f} "
              f"({'n/a' if r['avoided_vs_pqc_end'] is None else format(r['avoided_vs_pqc_end'], '+.1%')} vs "
              f"{r['pqc_csv_end']}) after {r['seconds_end']:.0f} s, "
              f"{'stalled' if r['stalled'] else 'time cap'}, violations {len(viol)}", flush=True)
        with open(out, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    end = [r["avoided_vs_pqc_end"] for r in rows if r["avoided_vs_pqc_end"] is not None]
    print(f"\nmean exposure avoided against PQC Planner: at B {np.mean([r['avoided_vs_pqc_at_B'] for r in rows]):.1%}"
          + (f", at the end {np.mean(end):.1%}; better at the end in {sum(x > 0 for x in end)}/{len(end)}" if end else
             f"; {Path(args.pqc_csv).name} has none of these instances yet"))


if __name__ == "__main__":
    main()
