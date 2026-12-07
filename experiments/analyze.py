"""Summarise the CSV files of results/ into results/summary.md, in the order of the paper.

Reductions are reported with a 95% confidence interval (percentile bootstrap,
10,000 replicates, seed 0) and a one-sided paired Wilcoxon signed-rank test
(the model gives less exposure than the rule). For iMOPSE, the interval and
the test use the mean over the three risk draws of each instance.

Usage: python experiments/analyze.py
"""
from __future__ import annotations

import csv
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RULES = [("criticality", "Criticality"), ("smith", "Smith"), ("mosca", "Mosca (x + y)"),
         ("mosca_criticality", "Mosca then criticality"), ("roadmap", "EU roadmap levels")]
IMOPSE_RULES = [("criticality", "Criticality"), ("smith", "Smith"), ("lft", "LFT"),
                ("mosca", "Mosca (x + y)"), ("mosca_criticality", "Mosca then criticality"),
                ("roadmap", "EU roadmap levels")]
QUALITY_RULES = ("smith", "lft", "criticality")
# rules of the parameter-error experiment (Section 6.2); older CSV files only have the
# first, third and fourth, and the best rule is then chosen among those present
ERR_RULES = [("criticality", "Criticality"), ("smith", "Smith"), ("mosca", "Mosca (x + y)"),
             ("mosca_criticality", "Mosca then criticality"), ("lft", "LFT"),
             ("roadmap", "EU roadmap levels")]   # rules compared with the SA in Section 6.2


# ------------------------------------------------------------------- helpers
def load(name):
    p = RES / name
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def f(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def pct(v, d=1):
    if v is None:
        return "-"
    v = 0.0 if abs(v) < 0.5 * 10 ** -(d + 2) else v      # no "-0.0%"
    return f"{100 * v:.{d}f}%"


def num(v, d=2):
    return f"{v:.{d}f}"


def meur(v, d=3):
    return num(v / 1e6, d)


def ci(v, reps=10_000, seed=0):
    """95% percentile bootstrap interval of the mean."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(v, size=(reps, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pval(model, rule):
    """One-sided paired Wilcoxon signed-rank test: rule exposure > model exposure."""
    d = np.asarray(rule) - np.asarray(model)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(rule, model, alternative="greater").pvalue)


def holm(pvals: dict) -> dict:
    """Holm's step-down adjustment of a family of p-values (dict key -> p)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def pfmt(p):
    return "< 0.001" if p < 1e-3 else num(p, 3)


def status_note(rows, ks="status", kg="gap"):
    n = len(rows)
    opt = sum(r.get(ks) == "OPTIMAL" for r in rows)
    gaps = [f(r.get(kg)) for r in rows if r.get(ks) != "OPTIMAL" and f(r.get(kg)) is not None]
    s = f"{opt}/{n} proven optimal"
    if gaps:
        s += f"; mean gap of the others {pct(st.mean(gaps))} (max. {pct(max(gaps))})"
    return s


# ------------------------------------------------------------- Section 6.1
def practice():
    allrows = load("practice.csv")
    rows = [r for r in allrows if r["kind"] != "gitlab"]
    if not rows:
        return []
    z = np.array([f(r["model"]) for r in rows])
    out = ["## 6.1 Current practice against the model (generated instances)", "",
           f"{len(rows)} generated instances of {rows[0]['n']} assets. Model: "
           f"{status_note(rows, 'status_model', 'gap_model')}.", "",
           "| Rule | Exposure avoided by the model, mean [95% CI] | Median | Min. | Max. | "
           "Instances where the rule is the best | p (Wilcoxon, Holm) |", "|" + " --- |" * 7]
    zr = {k: np.array([f(r[k]) for r in rows]) for k, _ in RULES}
    best = np.argmin(np.vstack([zr[k] for k, _ in RULES]), axis=0)
    zb = np.min(np.vstack([zr[k] for k, _ in RULES]), axis=0)
    padj = holm({k: pval(z, zr[k]) for k, _ in RULES} | {"best": pval(z, zb)})
    for i, (k, lab) in enumerate(RULES):
        red = 1 - z / zr[k]
        lo, hi = ci(red)
        out.append(f"| {lab} | {pct(red.mean())} [{pct(lo)}; {pct(hi)}] | {pct(float(np.median(red)))} | "
                   f"{pct(red.min())} | {pct(red.max())} | {int((best == i).sum())} | {pfmt(padj[k])} |")
    red = 1 - z / zb
    lo, hi = ci(red)
    out.append(f"| Best rule of each instance | {pct(red.mean())} [{pct(lo)}; {pct(hi)}] | "
               f"{pct(float(np.median(red)))} | {pct(red.min())} | {pct(red.max())} | - | {pfmt(padj['best'])} |")
    late = {k: sum(r.get(f"status_{k}") == "EXCEEDS_T" for r in rows) for k, _ in RULES}
    out += ["", "Mean Kendall's tau against the order of the model: criticality "
            f"{num(st.mean(f(r['tau_criticality']) for r in rows))}, Mosca "
            f"{num(st.mean(f(r['tau_mosca']) for r in rows))}. Mean overlap of the first 25% of "
            f"switch-overs with criticality: {num(st.mean(f(r['overlap_criticality']) for r in rows))}. "
            "Rule plans that do not finish within T (exposure truncated at T, underestimated): "
            + ", ".join(f"{lab} {late[k]}" for k, lab in RULES) + "."]
    for r in (r for r in allrows if r["kind"] == "gitlab"):
        out.append(f"GitLab ({r['variant']}): criticality {meur(f(r['criticality']))}, Smith "
                   f"{meur(f(r['smith']))}, Mosca {meur(f(r['mosca']))}, Mosca then criticality "
                   f"{meur(f(r['mosca_criticality']))}, model {meur(f(r['model']))} M EUR "
                   f"({r['status_model']}); tau against criticality {num(f(r['tau_criticality']))}.")
    return out + [""]


def imopse():
    files = [("0", "imopse_s0.csv"), ("1", "imopse_s1.csv"), ("2", "imopse_s2.csv")]
    by = defaultdict(dict)
    for sd, fn in files:
        for r in load(fn):
            by[(r["instance"], sd)][r["method"]] = r
    if not by:
        return []
    keys = IMOPSE_RULES
    ok = {k: d for k, d in by.items() if "cpsat" in d and "sa" in d and all(r in d for r, _ in keys)}
    seeds = sorted({sd for _, sd in ok})
    insts = sorted({i for i, _ in ok})
    zm = lambda d: min(f(d["cpsat"]["exposure"]), f(d["sa"]["exposure"]))
    # Reduction per (instance, risk draw); CI and Wilcoxon on the mean per instance
    red = {}
    for k, _ in keys + [("best", "")]:
        red[k] = defaultdict(list)
        for (i, sd), d in ok.items():
            ref = min(f(d[r]["exposure"]) for r, _ in keys) if k == "best" else f(d[k]["exposure"])
            red[k][i].append(1 - zm(d) / ref)
    cp = [d["cpsat"] for d in ok.values()]
    fam = {i: i.split("_")[1] for i in insts}
    out = ["## 6.1 iMOPSE (public MS-RCPSP benchmark, random risk data from Shaw's bands)", "",
           f"{len(insts)} instances of the d36 subset (100 and 200 tasks), {len(seeds)} risk draw(s) per "
           f"instance ({len(ok)} cases). Model: {status_note(cp)}. CI and Wilcoxon on the mean of "
           "each instance.", "",
           "| Against | Tasks | Exposure avoided, mean [95% CI] | Median | Min. | Max. |",
           "|" + " --- |" * 6]
    for k, lab in keys + [("best", "Best rule of each case")]:
        for fm in ("100", "200", "all"):
            sel = [i for i in insts if fm == "all" or fam[i] == fm]
            if not sel:
                continue
            v = np.array([np.mean(red[k][i]) for i in sel])
            allv = np.array([x for i in sel for x in red[k][i]])
            lo, hi = ci(v)
            out.append(f"| {lab} | {fm} | {pct(v.mean())} [{pct(lo)}; {pct(hi)}] | {pct(float(np.median(allv)))} | "
                       f"{pct(allv.min())} | {pct(allv.max())} |")
    pv = []
    for k, lab in keys + [("best", "best rule")]:
        zz = np.array([np.mean([zm(ok[(i, sd)]) for sd in seeds if (i, sd) in ok]) for i in insts])
        rr = np.array([np.mean([(min(f(ok[(i, sd)][r]["exposure"]) for r, _ in keys) if k == "best"
                                 else f(ok[(i, sd)][k]["exposure"])) for sd in seeds if (i, sd) in ok])
                       for i in insts])
        pv.append(f"{lab} {pfmt(pval(zz, rr))}")
    if len(seeds) > 1:
        sdv = [np.std(red["best"][i], ddof=1) for i in insts if len(red["best"][i]) > 1]
        out += ["", "Variation between risk draws of the same instance (against the best rule): "
                f"mean standard deviation {pct(float(np.mean(sdv)))}."]
    gaps = [f(d["cpsat"].get("gap_sa")) for d in ok.values() if f(d["cpsat"].get("gap_sa")) is not None]
    if gaps:
        out += [f"Gap of the SA to the CP-SAT bound: mean {pct(st.mean(gaps))}, max. {pct(max(gaps))}."]
    late = {k: sum(d[k]["status"] == "EXCEEDS_T" for d in ok.values()) for k, _ in keys}
    out += ["", "p (Wilcoxon, per instance): " + "; ".join(pv) + ". Rule plans that do not finish within "
            "T (exposure truncated): " + ", ".join(f"{lab} {late[k]}" for k, lab in keys) + ".", ""]
    return out


# ------------------------------------------------------------- Section 6.2
def quality():
    rows = load("quality.csv")
    if not rows:
        return []
    by = defaultdict(dict)
    for r in rows:
        by[(r["instance"], r.get("gamma"), r.get("seed"))][r["method"]] = r
    groups = defaultdict(list)
    for d in by.values():
        if "sa" in d and "cpsat" in d:
            r = d["sa"]
            groups[(int(r["n"]), int(r["workers"]))].append(d)
    mean_med = lambda xs: f"{pct(st.mean(xs))} (med. {pct(st.median(xs))})" if xs else "-"
    out = ["## 6.4 Quality of the SA (small instances, CP-SAT as exact reference)", "",
           "| Assets | Workers | Instances | Optimal (CP-SAT) | SA above the optimum, mean (max.) "
           "| SA = optimum | Gap of the SA to the bound, mean (max.) | Best rule above the SA |",
           "|" + " --- |" * 8]
    for (n, w) in sorted(groups):
        ds = groups[(n, w)]
        opt = [d for d in ds if d["cpsat"]["status"] == "OPTIMAL"]
        over = [f(d["sa"]["exposure"]) / f(d["cpsat"]["exposure"]) - 1 for d in opt]
        exact = sum(o < 1e-4 for o in over)
        gaps = [f(d["sa"].get("gap_sa")) for d in ds if f(d["sa"].get("gap_sa")) is not None]
        rule = []
        for d in ds:
            rs = [f(d[m]["exposure"]) for m in QUALITY_RULES if m in d and d[m]["status"] == "FEASIBLE"]
            if rs:
                rule.append(min(rs) / f(d["sa"]["exposure"]) - 1)
        out.append(f"| {n} | {w} | {len(ds)} | {len(opt)} | "
                   f"{pct(st.mean(over)) if over else '-'} ({pct(max(over)) if over else '-'}) | "
                   f"{exact}/{len(opt)} | {pct(st.mean(gaps)) if gaps else '-'} "
                   f"({pct(max(gaps)) if gaps else '-'}) | {mean_med(rule)} |")
    viol = sum(int(r["violations"]) for r in rows if r.get("violations") not in ("", None))
    out += ["", f"Violations in the returned plans (independent validator): {viol}.", ""]
    return out


# ------------------------------------------------------------- Section 6.3
def error(name="error.csv"):
    rows = load(name)
    if not rows:
        return []
    rows += load("error_pqc_planner.csv") if name == "error.csv" else []   # PQC Planner (not a rule)
    has_pqc = any(r["plan"] == "pqc_planner" for r in rows)
    n_inst = len({r["instance"] for r in rows})
    out = [f"## 6.2 Planning with misestimated risk parameters ({n_inst} instances, {name})", "",
           "Extra cost, evaluated with the true parameters, against the plan of the model with the true "
           "parameters. Level 0 = no error.", "",
           "| Error (Shaw's bands x) | Model | " + " | ".join(lab for _, lab in ERR_RULES) + " | Best rule | "
           + ("PQC Planner | " if has_pqc else "")
           + "Draws where the model with error beats the best rule with error |"
           + (" Draws where it beats PQC Planner with error |" if has_pqc else ""),
           "|" + " --- |" * (len(ERR_RULES) + 4 + 2 * has_pqc)]
    rk = [k for k, _ in ERR_RULES if any(r["plan"] == k for r in rows)]
    by = defaultdict(lambda: defaultdict(list))
    wins = defaultdict(lambda: [0, 0])
    wins_pqc = defaultdict(lambda: [0, 0])
    groups = defaultdict(dict)
    for r in rows:
        lev = f(r["level"])
        by[lev][r["plan"]].append(f(r["extra_cost"]))
        groups[(r["instance"], lev, r["draw"])][r["plan"]] = f(r["extra_cost"])
    for (inst, lev, m), d in groups.items():
        if lev and "model" in d:
            wins[lev][1] += 1
            wins[lev][0] += d["model"] < min(d[k] for k in rk if k in d)
            if "pqc_planner" in d:
                wins_pqc[lev][1] += 1
                wins_pqc[lev][0] += d["model"] < d["pqc_planner"]
    for lev in sorted(by):
        cells = []
        for k in ["model"] + [k for k, _ in ERR_RULES]:
            v = by[lev][k]
            cells.append(f"{pct(st.mean(v))} (max. {pct(max(v))})" if v else "-")
        bv = [min(d[k] for k in rk if k in d) for (_, l2, _), d in groups.items() if l2 == lev and "model" in d]
        cells.append(f"{pct(st.mean(bv))} (max. {pct(max(bv))})" if bv else "-")
        if has_pqc:
            v = by[lev]["pqc_planner"]
            cells.append(f"{pct(st.mean(v))} (max. {pct(max(v))})" if v else "-")
        w = f"{wins[lev][0]}/{wins[lev][1]}" if lev else "-"
        if has_pqc:
            w += " | " + (f"{wins_pqc[lev][0]}/{wins_pqc[lev][1]}" if lev else "-")
        out.append(f"| {num(lev, 1)} | " + " | ".join(cells) + f" | {w} |")
    # Exposure avoided by the model with error (Fig. 7b)
    grp = defaultdict(dict)
    for r in rows:
        grp[(f(r["level"]), r["instance"], r["draw"])][r["plan"]] = f(r["exposure"])
    red = defaultdict(lambda: {"crit": [], "best": [], "pqc": []})
    for (lev, _, _), d in grp.items():
        if "model" in d and all(k in d for k in rk):
            red[lev]["crit"].append(1 - d["model"] / d["criticality"])
            red[lev]["best"].append(1 - d["model"] / min(d[k] for k in rk))
            if "pqc_planner" in d:
                red[lev]["pqc"].append(1 - d["model"] / d["pqc_planner"])
    out += ["", "| Error (x) | Exposure avoided against criticality, mean [95% CI] | "
            "against the best rule, mean [95% CI] |" + (" against PQC Planner, mean [95% CI] |" if has_pqc else ""),
            "|" + " --- |" * (3 + has_pqc)]
    for lev in sorted(red):
        c = [f"{pct(np.mean(v))} [{pct(ci(v)[0])}; {pct(ci(v)[1])}]"
             for v in (red[lev]["crit"], red[lev]["best"]) + ((red[lev]["pqc"],) if has_pqc else ())]
        out.append(f"| {num(lev, 1)} | " + " | ".join(c) + " |")
    ref = [r for r in rows if f(r["level"]) == 0 and r["plan"] == "model"]
    pert = [r for r in rows if f(r["level"]) and r["plan"] == "model"]
    taus = defaultdict(list)
    for r in rows:
        if f(r["level"]) and r["plan"] == "model" and f(r.get("tau")) is not None:
            taus[f(r["level"])].append(f(r["tau"]))
    out += ["", "Mean Kendall's tau of the plan with error against the plan with the true parameters: "
            + "; ".join(f"x{num(l, 1)}: {num(st.mean(v))}" for l, v in sorted(taus.items())) + ".",
            f"Reference plans: {status_note(ref)}. Plans with error: {status_note(pert)}.", ""]
    return out


def scenario():
    rows = load("scenario.csv")
    if not rows:
        return []
    out = ["## 6.2 CRQC arrival scenario", "",
           "Extra cost of applying the plan of one scenario when the true scenario is another.", "",
           "| True | Plan | Instances | Mean extra cost | Max. | Mean tau against the plan of the true scenario |",
           "| --- | --- | --- | --- | --- | --- |"]
    by = defaultdict(list)
    for r in rows:
        if r["plan"] != r["truth"]:
            by[(r["truth"], r["plan"])].append(r)
    late = {(r["instance"], r["plan"]) for r in rows if f(r.get("beyond_T")) not in (None, 0)}
    for (t, p), rs in sorted(by.items()):
        sc = [f(r["extra_cost"]) for r in rs]
        out.append(f"| {t} | {p} | {len(rs)} | {pct(st.mean(sc), 2)} | {pct(max(sc), 2)} | "
                   f"{num(st.mean(f(r['tau']) for r in rs))} |")
    own = [r for r in rows if r["plan"] == r["truth"]]
    expo = defaultdict(dict)
    for r in own:
        expo[r["instance"]][r["truth"]] = f(r["exposure"])
    ratios = [d["optimistic"] / d["pessimistic"] for d in expo.values()
              if "optimistic" in d and "pessimistic" in d]
    out += ["", f"Optimal exposure, optimistic / pessimistic: mean {num(st.mean(ratios))}. "
            f"Plans per scenario: {status_note(own)}."]
    if late:
        out.append("Plans that do not finish within T (exposure truncated at T): "
                   + ", ".join(f"{i} ({p})" for i, p in sorted(late)) + ".")
    return out + [""]


def deadline():
    rows = load("deadline.csv")
    if not rows:
        return []
    rc = np.array([1 - f(r["model"]) / f(r["criticality"]) for r in rows])
    rp = np.array([1 - f(r["model_deadline"]) / f(r["criticality"]) for r in rows])
    cost = np.array([f(r["model_deadline"]) / f(r["model"]) - 1 for r in rows])
    later = sum(f(r["end_model"]) > f(r["deadline"]) for r in rows)
    lo, hi = ci(rp)
    viol = sum(int(f(r["violations_deadline"]) or 0) for r in rows)
    return ["## 6.3 Deadline: finish no later than the criticality plan", "",
            f"{len(rows)} generated instances. Without the deadline, the model finishes after criticality in "
            f"{later} of {len(rows)}.", "",
            "| | Exposure avoided against criticality, mean [95% CI] | Min. | Max. |",
            "| --- | --- | --- | --- |",
            f"| Model without deadline | {pct(rc.mean())} | {pct(rc.min())} | {pct(rc.max())} |",
            f"| Model with deadline | {pct(rp.mean())} [{pct(lo)}; {pct(hi)}] | {pct(rp.min())} | {pct(rp.max())} |",
            "", f"Cost of the deadline for the model: mean {pct(cost.mean())}, max. {pct(cost.max())}. "
            f"With deadline: {status_note(rows, 'status_deadline', 'gap_deadline')}; without deadline: "
            f"{status_note(rows, 'status_model', 'gap_model')}. Violations: {viol}.", ""] + roadmap_deadline(rows)


def roadmap_deadline(rows):
    """Tiered deadlines of the EU roadmap (2030 high risk, 2035 medium risk)."""
    rr = [r for r in rows if r.get("model_roadmap") not in (None, "")]
    if not rr:
        return []
    start = rr[0].get("roadmap_start")
    cost = np.array([f(r["model_roadmap"]) / f(r["model"]) - 1 for r in rr])
    vs_rule = np.array([1 - f(r["model_roadmap"]) / f(r["roadmap_rule"]) for r in rr])
    binding = sum(int(f(r["roadmap_binding"]) or 0) > 0 for r in rr)
    lo, hi = ci(vs_rule)
    viol = sum(int(f(r["violations_roadmap"]) or 0) for r in rr)
    return ["### EU roadmap deadlines (plan starting in " + str(start) + ")", "",
            f"{len(rr)} instances; some deadline falls within the horizon in {binding}. "
            f"Cost of the roadmap deadlines for the model: mean {pct(cost.mean())}, max. {pct(cost.max())}. "
            f"Exposure avoided by the model with the roadmap deadlines against the roadmap rule with the same "
            f"deadlines: mean {pct(vs_rule.mean())} [{pct(lo)}; {pct(hi)}], min. {pct(vs_rule.min())}, "
            f"max. {pct(vs_rule.max())}; p (Wilcoxon) {pfmt(pval(np.array([f(r['model_roadmap']) for r in rr]), np.array([f(r['roadmap_rule']) for r in rr])))}. "
            f"Status: {status_note(rr, 'status_roadmap', 'gap_roadmap')}. Violations: {viol}.", ""]


# ------------------------------------------------------------- Section 6.4
def large():
    rows = load("large.csv")
    if not rows:
        return []
    by = defaultdict(dict)
    for r in rows:
        by[r["seed"]][r["method"]] = r
    cols = ["criticality", "smith", "lft", "mosca", "mosca_criticality", "roadmap", "sa_deadline"]
    out = ["## 6.4 Large inventories with a deadline (SA only)", "",
           "| Seed | Deadline | " + " | ".join(cols) + " | SA with deadline against criticality | "
           "against the best rule |", "|" + " --- |" * (len(cols) + 4)]
    for s, d in sorted(by.items()):
        z = {m: f(d[m]["exposure"]) for m in cols if m in d}
        if "sa_deadline" not in z:
            continue
        best = min(z[m] for m in cols[:-1])
        out.append(f"| {s} | {d['sa_deadline']['deadline']} | " + " | ".join(
            num(z[m] / 1e6, 1) + (" †" if d[m]["status"] == "EXCEEDS_T" else "") for m in cols)
            + f" | {pct(z['sa_deadline'] / z['criticality'] - 1)} | {pct(z['sa_deadline'] / best - 1)} |")
    viol = sum(int(f(r.get("violations")) or 0) for r in rows)
    out += ["", f"Exposure in M EUR. Initial temperature of the SA calibrated only with neighbours that "
            f"meet the deadline (--calib-feasible). SA violations: {viol}. † does not finish within T.", ""]
    dflt = load("large_default.csv")
    if dflt:
        bd = defaultdict(dict)
        for r in dflt:
            bd[r["seed"]][r["method"]] = r
        out += ["Default calibration of the initial temperature against --calib-feasible (SA with deadline):", "",
                "| Seed | Start (best rule with deadline) | Default calibration | against criticality | "
                "--calib-feasible | against criticality |", "| --- | --- | --- | --- | --- | --- |"]
        for s, d in sorted(bd.items()):
            if "sa_deadline" not in d or s not in by or "sa_deadline" not in by[s]:
                continue
            zc = f(d["criticality"]["exposure"])
            za, zb = f(d["sa_deadline"]["exposure"]), f(by[s]["sa_deadline"]["exposure"])
            start = min(f(d[m]["exposure"]) for m in cols[:-1] if d[m]["status"] == "FEASIBLE"
                        and f(d[m]["last_switchover"]) <= f(d["sa_deadline"]["deadline"]))
            out.append(f"| {s} | {num(start / 1e6, 1)} | {num(za / 1e6, 1)} | {pct(za / zc - 1)} | "
                       f"{num(zb / 1e6, 1)} | {pct(zb / zc - 1)} |")
        out.append("")
    return out


# ------------------------------------------------------------- Section 7.1
def proxy():
    rows = load("proxy.csv")
    if not rows:
        return []
    gl = [r for r in rows if r["instance"] == "gitlab"]
    base = next(f(r["exposure"]) for r in gl if r["set"] == "none")
    alphas = sorted({f(r["alpha"]) for r in gl if r["set"] != "none"})
    out = ["## 7.4 GitLab: proxies", "", f"GitLab without proxies: {meur(base)} M EUR.", "",
           "| Assets with a proxy | " + " | ".join(f"alpha = {a:g}" for a in alphas) + " |",
           "|" + " --- |" * (len(alphas) + 1)]
    sets = defaultdict(dict)
    for r in gl:
        if r["set"] != "none":
            sets[r["set"]][f(r["alpha"])] = f(r["exposure"])
    for c, d in sets.items():
        out.append(f"| {c} | " + " | ".join(f"{meur(d[a])} ({pct(d[a] / base - 1)})" for a in sorted(d)) + " |")
    out += ["", f"GitLab: {status_note(gl)}.", ""]
    gen = [r for r in rows if r["instance"] != "gitlab"]
    if gen:
        zb = {r["seed"]: f(r["exposure"]) for r in gen if r["set"] == "none"}
        by = defaultdict(list)
        worse = 0
        for r in gen:
            if r["set"] == "all":
                red = 1 - f(r["exposure"]) / zb[r["seed"]]
                worse += red < -1e-5          # below 0.001%: rounding of the objective
                by[f(r["alpha"])].append(red)
        out += ["Generated instances, proxy allowed on all candidates (the model with proxies starts "
                "from the plan of the model without them, which remains feasible). Cases where the "
                f"model with proxies is worse than without them by more than 0.001%: {worse}.", "",
                "| alpha | Mean reduction | Min. | Max. |", "| --- | --- | --- | --- |"]
        out += [f"| {num(a, 2)} | {pct(st.mean(v))} | {pct(min(v))} | {pct(max(v))} |" for a, v in sorted(by.items())]
        out += ["", f"Generated: {status_note(gen)}; proxies used per instance with alpha = 0: "
                f"{num(st.mean(f(r['proxies']) for r in gen if r['set'] == 'all' and f(r['alpha']) == 0), 1)} "
                f"of {num(st.mean(f(r['candidates']) for r in gen if r['set'] == 'all'), 1)} candidates.", ""]
    return out


def sensitivity():
    rows = [r for r in load("sensitivity_gitlab.csv") if f(r.get("kendall_tau")) is not None]
    if not rows:
        return []
    return ["## 7.4 GitLab: sensitivity of the plan", "",
            f"Draws: {len(rows)}. Mean Kendall's tau {num(st.mean(f(r['kendall_tau']) for r in rows))} "
            f"(min. {num(min(f(r['kendall_tau']) for r in rows))}); mean overlap of the first 25% "
            f"{num(st.mean(f(r['top_overlap']) for r in rows))}. {status_note(rows)}.", ""]


def gitlab_plan():
    import json
    p = RES / "gitlab_plan.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text(encoding="utf-8"))
    out = ["## 6.1 and 7.4 GitLab: plan (lexicographic tie-break)", "",
           f"T = {d['T']} months, {d['method']}, {d['status']}, exposure {meur(d['exposure_eur'])} M EUR.", "",
           "| Asset | Work | Switch-over | Team | Proxy |", "| --- | --- | --- | --- | --- |"]
    for a, pl in d["plan"].items():
        px = f"[{pl['proxy_start']}, {pl['proxy_end']}) by {pl['proxy_worker']}" if pl["proxy"] else "-"
        out.append(f"| {a} | [{pl['start']}, {pl['end']}) | {pl['cutover']} | {'+'.join(pl['team'])} | {px} |")
    return out + [""]


# ------------------------------------------------------------- Section 7.2
def hospital():
    rows = load("hospital.csv")
    if not rows:
        return []
    sys.path.insert(0, str(ROOT))
    from pqcplan import hospital as H
    out = ["## 7.1-7.2 Hospital (ENISA 2026 guidelines: 34 assets, 51 dependencies)", ""]
    pl = [r for r in rows if r["experiment"] == "team"]
    if pl:
        out += ["Exposure in M EUR. Unavoidable = each asset at its earliest period (vendor, dependencies, "
                "shortest duration) with an unlimited team. Avoidable = exposure - unavoidable. Extended "
                "variant = proxies and learning (its exposure may fall below the bound, which ignores "
                "proxies).", "",
                "| Team | Variant | T | Unavoidable | Criticality | Smith | LFT | Mosca | Mosca then criticality "
                "| EU roadmap | Model | Status | Reduction against criticality | Avoidable exposure removed "
                "against criticality | against the best rule |", "|" + " --- |" * 15]
        allrules = [(k, lab) for k, lab in RULES + [("lft", "LFT")] if k in pl[0]]
        for r in pl:
            lb, z = f(r["unavoidable"]), f(r["model"])
            zr = {k: f(r[k]) for k, _ in allrules}
            best = min(zr.values())
            base = r["variant"] == "base"
            ev = lambda x: (x - z) / (x - lb) if base and x - lb > 1e-9 else None
            mark = lambda k: num(zr[k] / 1e6) + (" †" if r[f"status_{k}"] == "EXCEEDS_T" else "")
            out.append(f"| {r['team']} | {r['variant']} | {r['T']} | {num(lb / 1e6)} | {mark('criticality')} | "
                       f"{mark('smith')} | {mark('lft')} | {mark('mosca')} | {mark('mosca_criticality')} | "
                       f"{mark('roadmap') if 'roadmap' in zr else '-'} | {num(z / 1e6)} | {r['status_model']} | {pct(1 - z / zr['criticality'])} | "
                       f"{pct(ev(zr['criticality']))} | {pct(ev(best))} |")
        out += ["", "† does not finish within T.", ""]
        if "status_model_roadmap" in pl[0]:
            out += [f"EU roadmap deadlines (plan starting in {pl[0].get('roadmap_start', '2027')}; high risk by "
                    "2030, medium risk by 2035): can the hospital meet them, and at what cost?", "",
                    "| Team | Variant | Deadlines within T | Roadmap rule with deadlines | Model with deadlines "
                    "| Status | Cost of the deadlines for the model |", "|" + " --- |" * 7]
            for r in pl:
                mr = r.get("model_roadmap")
                cost = pct(f(mr) / f(r["model"]) - 1) if mr not in (None, "") else "-"
                rr = r.get("roadmap_rule_deadlines")
                rr_txt = (num(f(rr) / 1e6) + (" †" if r.get("status_roadmap_rule_deadlines") == "EXCEEDS_T" else "")
                          if rr not in (None, "") else "-")
                out.append(f"| {r['team']} | {r['variant']} | {r.get('roadmap_binding')} | {rr_txt} | "
                           f"{num(f(mr) / 1e6) if mr not in (None, '') else '-'} | "
                           f"{r.get('status_model_roadmap')} | {cost} |")
            out += ["", "DEADLINES_UNREACHABLE: the preprocessing proves that no plan meets the deadlines "
                    "with that team. † the rule misses some deadline.", ""]
    er = [r for r in rows if r["experiment"] == "error"]
    if er:
        by = defaultdict(lambda: defaultdict(list))
        for r in er:
            by[f(r["level"])][r["plan"]].append(f(r["extra_cost"]))
        plans = [p for p in ["model", "criticality", "smith", "mosca", "mosca_criticality", "roadmap"]
                 if p in by[next(iter(by))]]
        out += [f"Error in the risk parameters (team of {er[0]['team']}): extra cost against the plan of "
                "the model with the true parameters, mean (max.).", "",
                "| Error (bands x) | " + " | ".join(plans) + " |", "|" + " --- |" * (len(plans) + 1)]
        for lev in sorted(by):
            out.append(f"| {num(lev, 1)} | " + " | ".join(
                f"{pct(st.mean(by[lev][p]))} ({pct(max(by[lev][p]))})" if by[lev][p] else "-"
                for p in plans) + " |")
        out.append("")
    pv = [r for r in rows if r["experiment"] == "vendor"]
    if pv:
        rel = {a: p[11] for a, p in H.PARAMS.items()}
        pv.sort(key=lambda r: -f(r["saving"]))
        z0 = f(pv[0]["model"])
        out += [f"Value of each vendor releasing its PQC version {pv[0]['advance']} months earlier (team of "
                f"{pv[0]['team']}; reference exposure {num(z0 / 1e6)} M EUR). {status_note(pv)}; if not "
                "all are optimal, small or negative savings may be search noise.", "",
                "| Asset | Current date (month) | Saving (M EUR) | Saving (%) | Status |",
                "| --- | --- | --- | --- | --- |"]
        for r in pv:
            a = r["asset"]
            out.append(f"| {a} | {rel.get(a, '-')} | {num(f(r['saving']) / 1e6)} | "
                       f"{pct(f(r['saving']) / z0)} | {r['status']} |")
        out.append("")
    return out


# ------------------------------------------- euros, ablation, execution, cold start, training
def euros():
    """Absolute exposure (EUR) behind the relative reductions of Section 6.1."""
    rows = [r for r in load("practice.csv") if r["kind"] != "gitlab"]
    if not rows:
        return []
    z = np.array([f(r["model"]) for r in rows])
    zc = np.array([f(r["criticality"]) for r in rows])
    zb = np.min(np.vstack([[f(r[k]) for r in rows] for k, _ in RULES]), axis=0)
    out = ["## 6.1 Absolute exposure in the generated instances", "",
           "| | Mean (M EUR) | Median (M EUR) | Min. | Max. |", "| --- | --- | --- | --- | --- |"]
    for lab, v in (("Exposure of the criticality order", zc), ("Exposure of the best rule", zb),
                   ("Exposure of the model", z), ("Avoided against criticality", zc - z),
                   ("Avoided against the best rule", zb - z)):
        out.append(f"| {lab} | {meur(v.mean())} | {meur(float(np.median(v)))} | {meur(v.min())} | "
                   f"{meur(v.max())} |")
    return out + [""]


ABL = [("no_skills", "Without specific workers (aggregate capacity, mean durations)"),
       ("no_dependencies", "Without dependencies"), ("no_vendor_dates", "Without vendor dates"),
       ("linear_cost", "Cost linear in time (mean delay cost; no CRQC timing)"),
       ("classical_cost", "Cost linear in time with classical criticality (no quantum risk)")]
METRIC_PLANS = [("criticality", "Criticality"), ("smith", "Smith"), ("mosca", "Mosca (x + y)"),
                ("mosca_criticality", "Mosca then criticality"), ("roadmap", "EU roadmap levels"),
                ("pqc_planner", "PQC Planner"),
                ("model_sgs", "Model (compacted)")]


def ablation():
    rows = [r for fn in sorted(RES.glob("ablation*.csv")) for r in load(fn.name)]
    if not rows:
        return []
    by = defaultdict(dict)
    for r in rows:
        by[r["seed"]][r["plan"]] = r
    seeds = [k for k, d in by.items() if "model" in d]
    mod = [by[k]["model"] for k in seeds]
    out = ["## 6.2 Ablation: value of each element of the model (Table 4; metrics other than the exposure: 6.3; computation times: 6.4)", "",
           f"{len(seeds)} generated instances. Full model: {status_note(mod)}. Each simplified model is solved "
           "with the same methods and budget and its plan is executed on the full instance with the same SGS "
           "(its order and, except without specific workers, its teams).", "",
           "| Simplified model | Extra exposure over the full model, mean [95% CI] | Median | Max. | "
           "Share of the advantage over the best rule that is lost | p (Wilcoxon, Holm) |", "|" + " --- |" * 6]
    pv = {}
    for k, _ in ABL:
        ss = [x for x in seeds if k in by[x]]
        if ss:
            pv[k] = pval(np.array([f(by[x]["model"]["exposure"]) for x in ss]),
                         np.array([f(by[x][k]["exposure"]) for x in ss]))
    padj = holm(pv)
    for k, lab in ABL:
        ss = [x for x in seeds if k in by[x]]
        if not ss:
            continue
        z = np.array([f(by[x]["model"]["exposure"]) for x in ss])
        zv = np.array([f(by[x][k]["exposure"]) for x in ss])
        zb = np.array([min(f(by[x][r]["exposure"]) for r, _ in RULES) for x in ss])
        ex = zv / z - 1
        lost = (zv - z) / (zb - z)
        lo, hi = ci(ex)
        out.append(f"| {lab} | {pct(ex.mean())} [{pct(lo)}; {pct(hi)}] | {pct(float(np.median(ex)))} | "
                   f"{pct(ex.max())} | {pct(float(np.mean(lost)))} | {pfmt(padj[k])} |")
    late = {k: sum(by[x][k]["status"] == "EXCEEDS_T" for x in seeds if k in by[x]) for k, _ in ABL}
    out += ["", "Executed plans of the simplified models that do not finish within T: "
            + ", ".join(f"{k} {v}" for k, v in late.items()) + ".", ""]
    # Metrics other than the exposure
    out += ["Metrics other than the exposure (mean over the instances). The model's plan is shown "
            "compacted (executed with the SGS in its switch-over order and with its teams), without the idle "
            "periods that CP-SAT may leave before switch-overs that cost nothing. Its exposure is usually the "
            "same, but can be higher: a cluster that CP-SAT starts early but switches over late is scheduled "
            "after the clusters that switch over before it.", "",
            "| Plan | Exposure against the model | End (months) | Mean switch-over (months) | Assets by month 12 | "
            "Criticality by month 12 | Assets by month 24 | Criticality by month 24 |", "|" + " --- |" * 8]
    for k, lab in METRIC_PLANS:
        ss = [x for x in seeds if k in by[x]]
        if not ss:
            continue
        g = lambda c: np.mean([f(by[x][k][c]) for x in ss])
        ex = np.mean([f(by[x][k]["exposure"]) / f(by[x]["model"]["exposure"]) - 1 for x in ss])
        out.append(f"| {lab} | {pct(ex)} | {num(g('end'), 1)} | {num(g('mean_switchover'), 1)} | "
                   f"{pct(g('assets_y1'))} | {pct(g('criticality_y1'))} | {pct(g('assets_y2'))} | "
                   f"{pct(g('criticality_y2'))} |")
    e_cp = [f(by[x]["model"]["end"]) for x in seeds]
    e_sg = [f(by[x]["model_sgs"]["end"]) for x in seeds if "model_sgs" in by[x]]
    d_sg = [f(by[x]["model_sgs"]["exposure"]) / f(by[x]["model"]["exposure"]) - 1 for x in seeds if "model_sgs" in by[x]]
    e_cr = [f(by[x]["criticality"]["end"]) for x in seeds]
    out += ["", f"End of the plan of the model as returned by CP-SAT: mean {num(st.mean(e_cp), 1)} months; "
            f"compacted: {num(st.mean(e_sg), 1)} (exposure higher in {sum(v > 1e-4 for v in d_sg)}/{len(d_sg)} "
            f"instances, by {pct(st.mean(d_sg))} on average and {pct(max(d_sg))} at most); criticality: "
            f"{num(st.mean(e_cr), 1)}. Compacted plans of the model that end later than criticality: "
            f"{sum(f(by[x]['model_sgs']['end']) > f(by[x]['criticality']['end']) for x in seeds if 'model_sgs' in by[x])}"
            f"/{len(seeds)}.", ""]
    # Computation times
    t1 = [f(r.get("sa_seconds_within_1pct")) for r in mod if f(r.get("sa_seconds_within_1pct")) is not None]
    t01 = [f(r.get("sa_seconds_within_0.1pct")) for r in mod if f(r.get("sa_seconds_within_0.1pct")) is not None]
    tr = [f(r["seconds"]) for x in seeds for k, r in by[x].items() if k in dict(RULES)]
    tq = [f(by[x]["pqc_planner"]["seconds"]) for x in seeds if "pqc_planner" in by[x]]
    gain = [1 - f(r["sa_exposure"]) / f(r["best_rule_exposure"]) for r in mod if f(r.get("sa_exposure"))]
    gain_cp = [1 - f(r["exposure"]) / f(r["sa_exposure"]) for r in mod if f(r.get("sa_exposure"))]
    out += ["Computation times (40 assets, 5 workers): priority rules "
            f"{num(1000 * st.mean(tr), 1)} ms on average; PQC Planner {num(st.mean(tq), 2)} s; the SA comes within "
            f"1% of the exposure it ends with after {num(st.mean(t1), 1)} s on average (median "
            f"{num(st.median(t1), 1)}, max. {num(max(t1), 1)}) and within 0.1% after {num(st.mean(t01), 1)} s "
            f"(max. {num(max(t01), 1)}). The SA alone avoids {pct(st.mean(gain))} of the exposure of the best rule; "
            f"CP-SAT then lowers the exposure of the SA by {pct(st.mean(gain_cp))} on average "
            f"(max. {pct(max(gain_cp))}).", ""]
    return out


EXEC_RULES = ["criticality", "smith", "lft", "mosca", "mosca_criticality", "roadmap"]


def execution():
    rows = load("execution.csv")
    if not rows:
        return []
    grp = defaultdict(dict)
    for r in rows:
        grp[(r["disruption"], f(r["level"]), r["seed"], r["draw"])][r["plan"]] = f(r["exposure"])
    out = ["## 6.3 Executing the plans with longer durations and delayed vendor dates", "",
           "Each plan is computed with the nominal data and executed on the realised data with its order and teams "
           "(serial SGS). Durations: each asset x U[1, 1 + 2s] (mean overrun s); vendors: each date slips "
           "U{0, ..., 12s} months. Reductions per instance are the mean over the draws; intervals over instances.",
           "", "| Disruption | s | Exposure avoided against the best rule, mean [95% CI] | against criticality | "
           "against PQC Planner | Samples where the model beats the best rule | Extra exposure over replanning "
           "with the realised data, mean (max.) |", "|" + " --- |" * 7]
    keys = sorted({(d, l) for (d, l, _, _) in grp if d != "none"},
                  key=lambda x: (["durations", "vendors", "both"].index(x[0]), x[1]))
    for d, l in keys:
        per = defaultdict(lambda: defaultdict(list))
        wins = n = 0
        rep = []
        for (d2, l2, sd, dr), z in grp.items():
            if (d2, l2) != (d, l) or "model" not in z:
                continue
            zb = min(z[k] for k in EXEC_RULES if k in z)
            per[sd]["best"].append(1 - z["model"] / zb)
            per[sd]["crit"].append(1 - z["model"] / z["criticality"])
            if "pqc_planner" in z:
                per[sd]["pqc"].append(1 - z["model"] / z["pqc_planner"])
            wins += z["model"] < zb
            n += 1
            if "replanned" in z:
                rep.append(z["model"] / z["replanned"] - 1)
        cells = []
        for k in ("best", "crit", "pqc"):
            v = [np.mean(x[k]) for x in per.values() if x[k]]
            cells.append(f"{pct(np.mean(v))} [{pct(ci(v)[0])}; {pct(ci(v)[1])}]" if v else "-")
        cells[1] = cells[1].split(" [")[0]
        cells[2] = cells[2].split(" [")[0]
        out.append(f"| {d} | {num(l, 2)} | " + " | ".join(cells) + f" | {wins}/{n} | "
                   + (f"{pct(st.mean(rep))} ({pct(max(rep))})" if rep else "-") + " |")
    nom = [z for (d, _, _, _), z in grp.items() if d == "none" and "model" in z]
    if nom:
        v = [1 - z["model"] / min(z[k] for k in EXEC_RULES) for z in nom]
        out += ["", f"Without disruptions (same instances): the model avoids {pct(st.mean(v))} of the exposure of the "
                "best rule.", ""]
    return out + [""]


def pqc_planner_base():
    """Table 3, last row: PQC Planner as in its paper (4 quarterly phases, capacity per phase)."""
    rows = [r for r in load("pqc_planner.csv") if f(r["pqc_planner"]) is not None]
    if not rows:
        return []
    out = ["## 6.1 PQC Planner (reimplementation: 4 quarterly phases, capacity per phase, "
           "mean delay costs as initial scores)", ""]
    gen = [r for r in rows if r["kind"] == "generated"]
    if gen:
        z = np.array([f(r["model"]) for r in gen]); q = np.array([f(r["pqc_planner"]) for r in gen])
        red = 1 - z / q; lo, hi = ci(red)
        cr = np.mean([1 - f(r["pqc_planner"]) / f(r["criticality"]) for r in gen])
        out.append(f"Generated ({len(gen)}): the model avoids {pct(red.mean())} [{pct(lo)}; {pct(hi)}] of the "
                   f"exposure of PQC Planner (median {pct(float(np.median(red)))}, min. {pct(red.min())}, "
                   f"max. {pct(red.max())}; p (Wilcoxon) {pfmt(pval(z, q))}); PQC Planner itself avoids "
                   f"{pct(cr)} of the exposure of the criticality order.")
    im = [r for r in rows if r["kind"] == "imopse"]
    if im:
        per = defaultdict(list)
        for r in im:
            per[r["instance"]].append(r)
        z = np.array([np.mean([f(r["model"]) for r in v]) for v in per.values()])
        q = np.array([np.mean([f(r["pqc_planner"]) for r in v]) for v in per.values()])
        red = np.array([np.mean([1 - f(r["model"]) / f(r["pqc_planner"]) for r in v]) for v in per.values()])
        lo, hi = ci(red)
        out.append(f"iMOPSE ({len(per)} instances x 3 draws): {pct(red.mean())} [{pct(lo)}; {pct(hi)}]; "
                   f"p (Wilcoxon, per instance) {pfmt(pval(z, q))}.")
    for r in rows:
        if r["kind"] == "gitlab":
            out.append(f"GitLab: PQC Planner {meur(f(r['pqc_planner']))}, model {meur(f(r['model']))} M EUR.")
    hos = [r for r in rows if r["kind"] == "hospital"]
    if hos:
        out.append("Hospital (total exposure avoided, " + "/".join(r["instance"].split("_")[-1] for r in hos)
                   + "): " + "/".join(pct(1 - f(r["model"]) / f(r["pqc_planner"])) for r in hos) + ".")
    return out + [""]


def pqc_sensitivity():
    rows = load("pqc_planner_sensitivity.csv")
    if not rows:
        return []
    cfg = defaultdict(list)
    for r in rows:
        cfg[(r["n_phases"], r["scores"], r["capacity"])].append(r)
    out = ["## 6.1 Sensitivity of the reimplementation of PQC Planner", "",
           "Phases: number of phases into which the horizon is divided (T = one per period); the growth of the "
           "risk and the learning factors are scaled to progress the same over the horizon. Scores: initial "
           "risk scores (mean delay cost of our model, or classical criticality).", "",
           "| Phases | Scores | Capacity | Exposure avoided by the model, generated, mean [95% CI] | "
           "PQC Planner against criticality | Hospital (total, 9/5/4/3 people) | Without a phase assignment |",
           "|" + " --- |" * 7]
    for (q, sc, cap), rs in cfg.items():
        gen = [r for r in rs if r["kind"] == "generated" and f(r["pqc_planner"]) is not None]
        bad = sum(f(r["pqc_planner"]) is None for r in rs)
        red = [1 - f(r["model"]) / f(r["pqc_planner"]) for r in gen]
        cr = [1 - f(r["pqc_planner"]) / f(r["criticality"]) for r in gen]
        hos = [r for r in rs if r["kind"] == "hospital"]
        h = "/".join(pct(1 - f(r["model"]) / f(r["pqc_planner"])) if f(r["pqc_planner"]) else "-" for r in hos)
        cell = f"{pct(np.mean(red))} [{pct(ci(red)[0])}; {pct(ci(red)[1])}] (n = {len(red)})" if red else "-"
        out.append(f"| {q} | {sc} | {cap} | {cell} | {pct(np.mean(cr)) if cr else '-'} | {h or '-'} | {bad} |")
    return out + [""]


COLD_RULES = ["criticality", "smith", "lft", "mosca", "mosca_criticality", "roadmap"]


def _warm(set_, rows):
    """Exposure of the model warm-started from the best rule, from the CSVs of the paper."""
    if set_ == "generated":
        return {r["seed"]: f(r["model"]) for r in load("practice.csv")
                if r["kind"] == "generated" and r["variant"] == "base"}
    if set_ == "imopse":
        sd = rows[0].get("seed_risk", "0")
        by = defaultdict(dict)
        for r in load(f"imopse_s{sd}.csv"):
            by[r["file"]][r["method"]] = f(r["exposure"])
        return {k: min(v for m, v in d.items() if m in ("sa", "cpsat") and v is not None)
                for k, d in by.items() if "sa" in d}
    old = {r["seed"]: f(r["exposure"]) for r in load("large.csv") if r["method"] == "sa_deadline"}
    if old:
        return old
    # SA + LNS (the improvement method of cold_large) from the best rule with the same
    # budget and seed, from the comparison of methods
    return {r["instance"].rsplit("_s", 1)[1]: f(r["exposure"]) for r in load("methods_scale.csv")
            if r["method"] == "sa_lns" and r["rep"] == "0" and r["n"] == "500"}


def cold():
    out = []
    for set_, title in (("generated", "25 generated instances"), ("imopse", "iMOPSE, first risk draw"),
                        ("large", "500 assets, with the deadline, SA + LNS without CP-SAT")):
        rows = load(f"cold_{set_}.csv")
        if not rows:
            continue
        by = defaultdict(dict)
        for r in rows:
            by[r["key"]][r["plan"]] = r
        warm = _warm(set_, rows)
        if not out:
            out += ["## 6.4 The model without starting from any rule", "",
                    "In the rest of the paper the SA starts from the best rule and CP-SAT from the best of the rules "
                    "and the SA, so the model cannot be worse than the best rule. Here the SA starts from a random "
                    "plan (random order compatible with the precedences), CP-SAT receives only that SA as hint "
                    "(cold model = best of the two), and CP-SAT also runs with no hint. Best rule = the best of "
                    + ", ".join(COLD_RULES) + ", chosen afterwards.", ""]
        out += [f"### {title} ({len(by)} instances)", "",
                "| Plan | Exposure avoided against the best rule, mean [95% CI] | Median | Min. | "
                "Instances better / equal / worse than the best rule | p (Wilcoxon) | Against the warm-started model |",
                "|" + " --- |" * 7]
        plans = [("random_start", "Random starting plan"), ("sa_cold", "SA from the random plan"),
                 ("cold", "Cold model (best of SA and CP-SAT with that SA as hint)"),
                 ("cpsat_nohint", "CP-SAT with no hint")]
        for k, lab in plans:
            zs, zb, zw, nosol = [], [], [], 0
            for key, d in by.items():
                if k == "cold":
                    vals = [f(d[m]["exposure"]) for m in ("sa_cold", "cpsat_cold") if m in d]
                    vals = [v for v in vals if v is not None]
                    z = min(vals) if vals else None
                else:
                    z = f(d[k]["exposure"]) if k in d else None
                    if k in d and z is None:
                        nosol += 1
                if z is None:
                    continue
                zs.append(z)
                zb.append(min(f(d[m]["exposure"]) for m in COLD_RULES if m in d))
                zw.append(warm.get(key))
            if not zs:
                continue
            zs, zb = np.array(zs), np.array(zb)
            red = 1 - zs / zb
            lo, hi = ci(red)
            tol = 1e-6
            b, e = int((red > tol).sum()), int((abs(red) <= tol).sum())
            ww = [z / w - 1 for z, w in zip(zs, zw) if w]
            out.append(f"| {lab} | {pct(red.mean())} [{pct(lo)}; {pct(hi)}] | {pct(float(np.median(red)))} | "
                       f"{pct(red.min())} | {b} / {e} / {len(red) - b - e} | {pfmt(pval(zs, zb))} | "
                       + (f"{pct(st.mean(ww))} (max. {pct(max(ww))})" if ww else "-")
                       + (f"; no solution in {nosol}" if nosol else "") + " |")
        st_cp = [d["cpsat_cold"] for d in by.values() if "cpsat_cold" in d]
        st_nh = [d["cpsat_nohint"] for d in by.values() if "cpsat_nohint" in d]
        notes = []
        if st_cp:
            notes.append(f"CP-SAT with the cold SA as hint: {status_note(st_cp)}")
        if st_nh:
            notes.append(f"CP-SAT with no hint: {status_note(st_nh)}")
        if set_ == "large":
            late = sum(d["sa_cold"]["status"] != "FEASIBLE" for d in by.values() if "sa_cold" in d)
            notes.append(f"cold SA plans that miss the deadline or T: {late}")
        t1 = [f(d["sa_cold"].get("sa_seconds_within_1pct")) for d in by.values()
              if "sa_cold" in d and f(d["sa_cold"].get("sa_seconds_within_1pct")) is not None]
        if t1:
            notes.append(f"the cold SA comes within 1% of its final exposure after {num(st.mean(t1), 1)} s on average "
                         f"(max. {num(max(t1), 1)})")
        out += ["", ". ".join(n[0].upper() + n[1:] for n in notes) + ".", ""]
    return out


def training():
    rows = load("training.csv")
    if not rows:
        return []
    ref = next((r for r in rows if r["kind"] == "reference"), None)
    cases = [r for r in rows if r["kind"] != "reference"]
    if not ref or not cases:
        return []
    z0, lb = f(ref["exposure"]), f(ref["unavoidable"])
    cases.sort(key=lambda r: -f(r["saving"]))
    out = [f"## 7.3 Hospital: value of training each worker (team of {ref['team']})", "",
           f"Reference exposure {num(z0 / 1e6)} M EUR ({ref['status']}); unavoidable {num(lb / 1e6)} M EUR. "
           "Breadth: the worker learns a new category with a novice efficiency; depth: the worker becomes more "
           f"efficient in a category it masters. Variants: {status_note(cases)}; if not all are optimal, small "
           "savings may be search noise.", "",
           "| Change | Worker | Category | Efficiency | Saving (M EUR) | Saving (%) | Share of the avoidable "
           "exposure | Assets of the category done by the worker | Status |", "|" + " --- |" * 9]
    names = {}
    try:
        sys.path.insert(0, str(ROOT))
        from pqcplan.hospital import WORKERS
        names = {k: v[0] for k, v in WORKERS.items()}
    except Exception:
        pass
    for r in cases:
        sv = f(r["saving"])
        eff = (f"{r['eta_before']} -> {r['eta_after']}" if r["eta_before"] not in ("", None)
               else f"new, {r['eta_after']}")
        out.append(f"| {r['kind']} | {names.get(r['worker'], r['worker'])} | {r['category']} | {eff} | "
                   f"{num(sv / 1e6)} | {pct(sv / z0)} | {pct(sv / (z0 - lb)) if z0 > lb else '-'} | "
                   f"{r['assets_done_by_worker']}/{r['assets_in_category']} | {r['status']} |")
    zero = sum(f(r["saving"]) <= 1e-6 * z0 for r in cases)
    out += ["", f"{zero} of {len(cases)} changes save nothing (or less than one millionth of the exposure).", ""]
    return out


def main():
    md = ["# Results of the paper", "",
          "Generated by experiments/analyze.py from the CSV files in results/.", ""]
    error25 = lambda: error("error_25.csv")
    # in the order of the paper: 6.1, 6.2, 6.3, 6.4, 7.1-7.3, 7.4
    for part in (practice, euros, imopse, pqc_planner_base, pqc_sensitivity,
                 ablation, error, error25, scenario,
                 deadline, execution,
                 quality, cold, large,
                 hospital, training,
                 proxy, sensitivity, gitlab_plan):
        md += part()
    (RES / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
