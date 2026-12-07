"""Analysis of the method comparison and of the tuning runs (Section 6.5).

For each instance, the reference is the best exposure found by any run on it
(the best known solution). The relative percentage deviation (RPD) of a run is
100 * (exposure - best) / best. Per instance, the RPD of a method is averaged
over its repetitions, and the methods are compared on the instances with the
Friedman test followed by pairwise Wilcoxon signed-rank tests against the best
method, with Holm's correction for multiple comparisons (Demsar, 2006; Garcia
and Herrera, 2008). Convergence profiles give the mean RPD reached at each
fraction of the budget, computed from the stored trajectories.

Usage
  python experiments/analyze_methods.py results/methods_quality.csv results/methods_imopse.csv \\
      results/methods_scale.csv [--tune results/tune_sa.csv results/tune_lns.csv]
Writes results/methods_summary.md and results/figures/convergence.pdf/.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
FRACTIONS = [0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
NAMES = {"sa": "SA", "ga": "GA", "lns": "LNS", "sa_lns": "SA + LNS", "sa_cpsat": "SA + CP-SAT",
         "cpsat": "CP-SAT"}


def load(paths):
    frames = []
    for p in paths:
        if not Path(p).exists():
            print(f"{p} not found, skipped")
            continue
        d = pd.read_csv(p)
        d["file"] = Path(p).stem
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d[d["exposure"].notna()].copy()
    bad = d[d["violations"] > 0]
    if len(bad):
        print(f"WARNING: {len(bad)} runs with violations are excluded")
    d = d[d["violations"] == 0]
    best = d.groupby("instance")["exposure"].transform("min")
    d["rpd"] = 100 * (d["exposure"] - best) / best
    d["best"] = best
    return d


def holm(pvals: dict) -> dict:
    """Holm's step-down adjustment of a dict of p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def compare(d: pd.DataFrame, key: str = "method") -> tuple[pd.DataFrame, str]:
    """Per-instance mean RPD by `key`, Friedman test and Holm-corrected Wilcoxon
    tests of every alternative against the best one."""
    per = d.groupby(["instance", key])["rpd"].mean().unstack(key).dropna()
    if per.shape[1] < 2 or per.shape[0] < 3:
        return per, "too few instances or alternatives for the tests"
    ranks = per.rank(axis=1)
    lines = []
    if per.shape[1] >= 3:
        fr = stats.friedmanchisquare(*[per[c] for c in per.columns])
        lines.append(f"Friedman chi2 = {fr.statistic:.2f}, p = {fr.pvalue:.2g} ({per.shape[0]} instances)")
    best = ranks.mean().idxmin()
    pv = {}
    for c in per.columns:
        if c == best:
            continue
        diff = per[c] - per[best]
        pv[c] = 1.0 if (diff == 0).all() else stats.wilcoxon(per[c], per[best], alternative="greater").pvalue
    adj = holm(pv)
    lines.append(f"best mean rank: {best}; Holm-adjusted one-sided Wilcoxon p against it: "
                 + ", ".join(f"{c} {adj[c]:.2g}" for c in sorted(adj, key=adj.get)))
    return per, "\n".join(lines)


def profile(d: pd.DataFrame) -> pd.DataFrame:
    """Mean RPD (against the best final exposure) reached at each fraction of
    the budget, by method."""
    rows = []
    for _, r in d.iterrows():
        tr = json.loads(r["trace"]) if isinstance(r["trace"], str) and r["trace"] else []
        start = r["start_exposure"]
        for f in FRACTIONS:
            t = f * r["budget"]
            vals = [v for s, v in tr if s <= t]
            v = min(vals) if vals else start
            if r["method"] == "cpsat" and not vals:
                v = start
            rows.append({"method": r["method"], "n": r["n"], "file": r["file"], "fraction": f,
                         "rpd": 100 * (min(v, start) - r["best"]) / r["best"]})
    return pd.DataFrame(rows).groupby(["file", "method", "fraction"])["rpd"].mean().unstack("fraction")


def default_config(path) -> str:
    """Configuration with the first value of every parameter of the grid."""
    sys.path.insert(0, str(ROOT / "experiments"))
    from compare_methods import GA_GRID, GA_GRID2, LNS_GRID, SA_GRID
    name = Path(path).stem
    grid = (GA_GRID2 if "ga2" in name else GA_GRID if "ga" in name else LNS_GRID if "lns" in name
            else SA_GRID)
    return json.dumps({k: v[0] for k, v in grid.items()}, sort_keys=True)


def size_class(n):
    return f"{int(n)} assets" if n >= 100 else "20-40 assets"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--tune", nargs="*", default=[])
    ap.add_argument("--out", default="methods_summary.md")
    args = ap.parse_args()
    out = []
    files = [p for p in args.files if Path(p).exists()]
    if files:
        d = load(files)
        out.append("# Comparison of solution methods\n")
        groups = [(f, g) for f, g in d.groupby("file")]
        if "methods_scale" in d["file"].unique():
            s = d[d["file"] == "methods_scale"]
            groups = [(f, g) for f, g in groups if f != "methods_scale"]
            groups += [(f"methods_scale, n = {n}", g) for n, g in s.groupby("n")]
        for name, g in groups:
            per, txt = compare(g)
            tab = g.groupby("method").agg(mean_rpd=("rpd", "mean"), sd_rpd=("rpd", "std"),
                                          worst_rpd=("rpd", "max"),
                                          best_found=("rpd", lambda x: (x < 1e-6).mean()),
                                          runs=("rpd", "size"))
            tab.index = [NAMES.get(i, i) for i in tab.index]
            out += [f"## {name}\n", tab.round(3).to_markdown(), "", txt, ""]
            if "proven_optimal" in g:
                cp = g[g["method"] == "cpsat"]
                if len(cp):
                    kept = int(cp["returned_start"].astype(str).eq("True").sum()) if "returned_start" in cp else 0
                    out.append(f"CP-SAT proves optimality in {int((cp['status'] == 'OPTIMAL').sum())} "
                               f"of {len(cp)} instances and finds no plan in {kept} (its starting plan "
                               "is then kept).\n")
        if "rule_criticality" in d and d["rule_criticality"].notna().any():
            s = d[d["rule_criticality"].notna()].copy()
            rules = [c for c in s.columns if c.startswith("rule_") and c != "rule_info"]
            s["best_rule"] = s[rules].min(axis=1)
            s["vs_criticality"] = 100 * (1 - s["exposure"] / s["rule_criticality"])
            s["vs_best_rule"] = 100 * (1 - s["exposure"] / s["best_rule"])
            tab = s.groupby(["n", "method"])[["vs_criticality", "vs_best_rule"]].agg(["mean", "min", "max"])
            out += ["## Large inventories: exposure avoided (%) with the deadline of the criticality "
                    "plan, against the rules without it\n", tab.round(1).to_markdown(), ""]
        prof = profile(d)
        out += ["## Convergence profiles (mean RPD at each fraction of the budget)\n",
                prof.round(3).to_markdown(), ""]
        try:
            # Same style, fonts and palette as the other figures of the paper (figures.py).
            sys.path.insert(0, str(ROOT / "experiments"))
            import figures as F
            from matplotlib.lines import Line2D
            plt = F.plt
            # Same colour and marker for each method in every panel; one legend for the figure.
            style = {"sa": (F.S1, "o"), "ga": (F.S4, "s"), "lns": (F.S3, "^"), "sa_lns": (F.S2, "D"),
                     "sa_cpsat": ("#8e5cc7", "v"), "cpsat": (F.INK2, "X")}
            titles = {"methods_quality": "Generated, 20–40 assets", "methods_imopse": "iMOPSE, 100–200 tasks",
                      "methods_scale": "Generated, 100–1000 assets"}
            present = list(prof.index.get_level_values(0).unique())
            files = [f for f in titles if f in present] + [f for f in present if f not in titles]
            fig, axes = plt.subplots(1, len(files), figsize=(F.TWO_COL, 55 * F.MM), squeeze=False)
            used = []
            for ax, f in zip(axes[0], files):
                for m in [m for m in style if m in prof.loc[f].index] + \
                         [m for m in prof.loc[f].index if m not in style]:
                    row = prof.loc[f].loc[m]
                    col, mk = style.get(m, (F.INK, "o"))
                    ax.plot([100 * x for x in row.index], row.values, color=col, marker=mk, ms=3.2,
                            lw=1.1, label=NAMES.get(m, m), zorder=3 if m == "sa_lns" else 2)
                    if m not in used:
                        used.append(m)
                ax.set_title(titles.get(f, f.replace("methods_", "")), fontsize=8, color=F.INK)
                ax.set_xlabel("Share of the time budget (%)")
                ax.set_yscale("symlog", linthresh=0.1)
                ax.set_xticks([0, 25, 50, 75, 100])
                ax.grid(color=F.GRID, lw=0.5)
            axes[0][0].set_ylabel("Mean RPD (%)")
            handles = [Line2D([], [], color=style[m][0], marker=style[m][1], ms=3.2, lw=1.1,
                              label=NAMES.get(m, m)) for m in style if m in used]
            fig.tight_layout(w_pad=1.5)
            fig.legend(handles=handles, loc="upper center", ncol=len(handles),
                       bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.6)
            F.save(fig, "convergence")
        except Exception as ex:                           # figures are optional
            print("figure not produced:", ex)
    for t in args.tune:
        if not Path(t).exists():
            print(f"{t} not found, skipped")
            continue
        d = load([t])
        per, txt = compare(d, key="config")
        mean = per.mean().sort_values()
        default = default_config(t)
        out += [f"# Tuning: {Path(t).stem}\n", mean.round(3).to_frame("mean RPD").to_markdown(), "",
                txt, ""]
        if default in per and per.shape[1] >= 2:
            best_rank = per.rank(axis=1).mean().idxmin()
            pv = {c: (1.0 if (per[c] == per[best_rank]).all() else
                      stats.wilcoxon(per[c], per[best_rank], alternative="greater").pvalue)
                  for c in per.columns if c != best_rank}
            adj = holm(pv)
            keep = default == best_rank or adj.get(default, 1.0) >= 0.05
            out.append(f"Selection rule (keep the default unless it is significantly worse than the "
                       f"configuration with the best mean rank, Holm 5%): default {default}, best mean rank "
                       f"{best_rank}, Holm p = {adj.get(default, 1.0):.2g} -> "
                       f"{'keep the default' if keep else 'use ' + best_rank}\n")
        if default in per:
            dd = per[default] - per[mean.index[0]]
            p = 1.0 if (dd == 0).all() or default == mean.index[0] else stats.wilcoxon(
                per[default], per[mean.index[0]], alternative="greater").pvalue
            out.append(f"Default {default}: mean RPD {per[default].mean():.3f}; "
                       f"best {mean.index[0]}: {mean.iloc[0]:.3f}; one-sided Wilcoxon p = {p:.2g}\n")
    path = ROOT / "results" / args.out
    path.write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
