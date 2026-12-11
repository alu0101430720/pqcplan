"""Figures of the paper, in journal format (Elsevier, Decision Support Systems).

  fig1a_example_graph   Fig. 1a: dependency graph of the 7-asset example
  fig1b_example_plans   Fig. 1b: staff usage with the criticality order and
                        with the plan of the model
  fig7a_rules           Fig. 2: exposure avoided by the model against each rule
                        (generated instances; results/practice.csv)
  fig7b_error           Fig. 3: the same with misestimated risk parameters
                        (results/error.csv)
  fig8a_team_size       Fig. 4a: hospital, avoidable exposure by team size
                        (results/hospital.csv)
  fig8b_vendors         Fig. 4b: hospital, exposure saved if each vendor releases its
                        PQC version six months earlier (results/hospital.csv)

Format: sans-serif type of 7-8 pt (TeX Gyre Heros, equivalent to Helvetica, if
installed; DejaVu Sans otherwise), no titles inside the figures, vector PDF with
embedded fonts and PNG at 600 dpi. Output: results/figures/.

Usage: python experiments/figures.py [--only fig7a_rules ...]
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pqcplan import example, hospital  # noqa: E402
from pqcplan.baselines import _rate, criticality_only  # noqa: E402
from pqcplan.model import solve  # noqa: E402
from pqcplan.preprocess import prepare  # noqa: E402

RES = ROOT / "results"
OUTDIR = RES / "figures"

MM = 1 / 25.4
ONE_COL, TWO_COL = 90 * MM, 190 * MM

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, PANEL = "#e1e0d9", "#c3c2b7", "#f0efec"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
PROXY_FILL, RETIRE_FILL = "#f9ece7", "#e5f4e4"

# -------------------------------------------------------------------- style
_HEROS = Path("/usr/share/texmf/fonts/opentype/public/tex-gyre")
for _f in _HEROS.glob("texgyreheros-*.otf"):
    font_manager.fontManager.addfont(str(_f))
FAMILY = "TeX Gyre Heros" if any("Heros" in f.name for f in font_manager.fontManager.ttflist) \
    else "DejaVu Sans"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FAMILY, "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": FAMILY, "mathtext.it": f"{FAMILY}:italic",
    "mathtext.bf": f"{FAMILY}:bold",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.unicode_minus": True,
})

L = {
    # Fig. 1
    "months": "Period (months)", "level": "Level {}",
    "U": "U: $b$ depends on $a$ ($a \\rightarrow b$)",
    "S": "Strict U: $b$ starts after the work on $a$",
    "B": "B: joint cutover", "N": "N: negotiable, no constraint",
    "breakable": "Arc broken by a proxy", "proxy_node": "Asset that admits a proxy",
    "cluster": "Cluster (strongly connected component)",
    "release": "$r$ = vendor release date (month)",
    "dl": "$d$ / $\\bar\\rho$: duration (months) /\nmean delay cost (k€ per month)",
    "practice": "Criticality order: exposure {} k€",
    "model_plan": "Model (optimal plan): exposure {} k€",
    # Fig. 7
    "rules": {"criticality": "Criticality", "smith": "Smith", "mosca": "Mosca\n($x+y$)",
              "mosca_criticality": "Mosca\nand\ncriticality", "roadmap": "EU\nroadmap",
              "best": "Best\nrule", "pqc": "PQC\nPlanner"},
    "red": "Exposure avoided by the model (%)", "inst": "instance",
    "err": "Width of the error in the risk parameters",
    "vs_crit": "vs criticality", "vs_road": "vs EU roadmap", "vs_best3": "vs best rule", "vs_pqc": "vs PQC Planner", "median": "median", "mean": "mean",
    "none": "none",
    # Fig. 8
    "model": "Model", "crit": "Criticality", "roadmap_rule": "EU roadmap", "best_rule": "Best rule",
    "team": "Team size (people)", "avoid": "Avoidable exposure (M€)",
    "save": "Exposure saved (M€)", "all": "All vendors", "rel": "month {}",
    "assets": {"ad": "Active Directory", "hsm": "HSM", "his": "EHR (HIS)", "hl7": "HL7/FHIR engine",
               "lis": "Laboratory (LIS)", "ris": "Radiology (RIS)", "pacs": "PACS", "vna": "Image archive",
               "cpoe": "Order entry", "pharmacy": "Pharmacy", "eprescription": "e-Prescription",
               "national_ehr": "National HIE", "signing": "Signing platform", "backup": "Off-site backup",
               "telemed": "Telemedicine", "remote_monitoring": "Remote monitoring",
               "modalities": "CT/MRI scanners", "monitors": "ICU monitors", "pumps": "Infusion pumps",
               "wifi": "Wi-Fi 802.1X", "fw": "Firewall", "email": "E-mail", "erp": "ERP/billing",
               "hr": "Payroll/HR", "building": "Building systems", "ident": "Staff ID readers",
               "pki": "Internal PKI", "mfa": "MFA", "cloud": "Cloud storage", "vpn": "Remote-access VPN"},
}


def dec(x: str) -> str:
    return x


def save(fig, name):
    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTDIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTDIR / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"-> {OUTDIR / name}.pdf")


def load(name):
    p = RES / name
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def fnum(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


f = fnum
pctfmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")


# ---------------------------------------------------------- symbols a_i, w_j
def levels(P):
    preds = defaultdict(set)
    for p in P.precs:
        ka, kb = P.cluster_of[p.src], P.cluster_of[p.dst]
        if ka != kb:
            preds[kb].add(ka)
    lev = {}

    def f(k):
        if k not in lev:
            lev[k] = 1 + max((f(q) for q in preds[k]), default=0)
        return lev[k]
    for k in range(len(P.clusters)):
        f(k)
    return lev


def symbols(inst):
    """Assets numbered by level of the condensation and then by instance order;
    workers in instance order."""
    P = prepare(inst, costs=False)
    lev = levels(P)
    idx = {a.id: i for i, a in enumerate(inst.assets)}
    order = sorted(idx, key=lambda a: (lev[P.cluster_of[a]], idx[a]))
    return {a: i + 1 for i, a in enumerate(order)}, {w.id: j + 1 for j, w in enumerate(inst.workers)}


def A_(amap, a):
    return f"$a_{{{amap[a]}}}$"


def W_(wmap, w):
    return f"$w_{{{wmap[w]}}}$"


# --------------------------------------------------------------------- graph
def draw_graph(ax, inst, node_note=None, legend_ax=None, legend_cols=1, legend_items=None,
               legend_below=False):
    """Columns = level in the condensation; boxes = clusters; line style = arc type;
    orange = asset that admits a proxy and arcs that the proxy can break."""
    P = prepare(inst, costs=False)
    A = inst.asset_index()
    amap, _ = symbols(inst)
    lev = levels(P)
    cols = defaultdict(list)
    for k, l in lev.items():
        cols[l].append(k)
    colw, rowh, pad, gap = 3.0, 0.62, 0.26, 0.5
    pos, box, max_h = {}, {}, 0.0
    for l in sorted(cols):
        ks = sorted(cols[l], key=lambda k: (-len(P.clusters[k]), min(amap[a] for a in P.clusters[k])))
        y = 0.0
        for k in ks:
            members = sorted(P.clusters[k], key=lambda a: amap[a])
            for i, a in enumerate(members):
                pos[a] = ((l - 1) * colw, -(y + i * rowh))
            box[k] = ((l - 1) * colw, -y + rowh / 2 + pad / 2, len(members) * rowh + pad)
            y += len(members) * rowh + gap + (0.3 if node_note else 0)
        max_h = max(max_h, y)
    multi = sorted((c for c in P.clusters if len(c) > 1), key=lambda c: min(amap[a] for a in c))
    hw, hh = 0.8, 0.2
    for k, (x, ytop, h) in box.items():
        members = P.clusters[k]
        if len(members) > 1:
            ax.add_patch(FancyBboxPatch((x - hw - 0.17, ytop - h), 2 * hw + 0.34, h,
                                        boxstyle="round,pad=0.02,rounding_size=0.1",
                                        fc=PANEL, ec=AXIS, lw=0.6, zorder=0))
            ci = [set(c) for c in multi].index(set(members)) + 1
            ax.text(x - hw - 0.12, ytop + 0.04, f"$C_{{{ci}}}$", ha="left", va="bottom",
                    fontsize=7, color=INK2)
    style = {"N": dict(ls=(0, (1, 1.5)), lw=0.7), "U": dict(ls="-", lw=0.7),
             "S": dict(ls="-", lw=1.6), "B": dict(ls=(0, (3, 1.5)), lw=0.9)}

    def anchors(a, b):
        (x1, y1), (x2, y2) = pos[a], pos[b]
        if abs(x1 - x2) > 1e-6:
            sx = 1 if x2 > x1 else -1
            span = round(abs(x2 - x1) / colw)
            return (x1 + sx * hw, y1), (x2 - sx * hw, y2), (0.05 if span == 1 else 0.25) * sx
        if abs(abs(y1 - y2) - rowh) < 1e-6:
            sy = 1 if y2 > y1 else -1
            return (x1, y1 + sy * hh), (x2, y2 - sy * hh), 0.0
        return (x1 - hw, y1), (x2 - hw, y2), 0.3 if y2 < y1 else -0.3   # outside, on the left

    for arc in inst.arcs:
        typ = "S" if (arc.type == "U" and arc.strict) else arc.type
        color = S2 if arc.proxiable else (MUTED if typ == "N" else INK2)
        p1, p2, rad = anchors(arc.src, arc.dst)
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-" if typ == "B" else "-|>",
                                     mutation_scale=7, connectionstyle=f"arc3,rad={rad}",
                                     color=color, shrinkA=0, shrinkB=0.5, zorder=1, **style[typ]))
    for a, (x, y) in pos.items():
        asset = A[a]
        ax.add_patch(FancyBboxPatch((x - hw, y - hh), 2 * hw, 2 * hh,
                                    boxstyle="round,pad=0.02,rounding_size=0.08", fc="white",
                                    ec=S2 if asset.proxy_allowed else INK2,
                                    lw=1.4 if asset.proxy_allowed else 0.6, zorder=2))
        lab = A_(amap, a) + (f"  $r={asset.release}$" if asset.release else "")
        ax.text(x, y, lab, ha="center", va="center", fontsize=7.5, color=INK, zorder=3)
        if node_note and a in node_note:
            ax.text(x, y - hh - 0.05, node_note[a], ha="center", va="top", fontsize=6.5,
                    color=INK2, zorder=3)
    n_levels = max(cols)
    for l in sorted(cols):
        ax.text((l - 1) * colw, 0.62, L["level"].format(l), ha="center", va="bottom", fontsize=7,
                color=MUTED)
    ax.set_xlim(-hw - 0.5, (n_levels - 1) * colw + hw + 0.5)
    ax.set_ylim(-max_h + gap - 0.15, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    handles = {
        "U": Line2D([], [], color=INK2, lw=0.7, label=L["U"]),
        "S": Line2D([], [], color=INK2, lw=1.6, label=L["S"]),
        "B": Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 1.5)), label=L["B"]),
        "N": Line2D([], [], color=MUTED, lw=0.7, ls=(0, (1, 1.5)), label=L["N"]),
        "breakable": Line2D([], [], color=S2, lw=1.0, label=L["breakable"]),
        "proxy_node": Patch(fc="white", ec=S2, lw=1.4, label=L["proxy_node"]),
        "cluster": Patch(fc=PANEL, ec=AXIS, lw=0.6, label=L["cluster"]),
        "release": Line2D([], [], lw=0, label=L["release"]),
        "dl": Line2D([], [], lw=0, label=L["dl"]),
    }
    used = {("S" if (a.type == "U" and a.strict) else a.type) for a in inst.arcs}
    keys = legend_items or ([t for t in ("U", "S", "B", "N") if t in used]
                            + (["breakable", "proxy_node"] if any(a.proxiable for a in inst.arcs) else [])
                            + (["cluster"] if multi else [])
                            + (["release"] if any(a.release for a in inst.assets) else []))
    anchor = (0, 1) if legend_ax else ((0, 0) if legend_below else (1.0, 1.0))
    (legend_ax or ax).legend(handles=[handles[k] for k in keys],
                             loc="upper left" if not legend_below else "upper left",
                             ncol=legend_cols, handlelength=2.2, columnspacing=1.2,
                             bbox_to_anchor=anchor)
    return (n_levels - 1) * colw + 2 * hw + 1.0, max_h


# ------------------------------------------------------ staff usage profile
def draw_profile(ax, inst, plans, horizon, wmap, amap, show_T=True):
    W = [w.id for w in inst.workers]
    get = lambda pl, k: pl[k] if isinstance(pl, dict) else getattr(pl, k)
    row = {w: len(W) - 1 - i for i, w in enumerate(W)}

    def block(w, s, e, a, fc):
        ax.add_patch(Rectangle((s, row[w] + 0.06), e - s, 0.88, fc=fc, ec=INK, lw=0.6, zorder=2))
        ax.text((s + e) / 2, row[w] + 0.5, A_(amap, a), ha="center", va="center",
                fontsize=7 if e - s >= 1 else 6, color=INK, zorder=3)
    for a, pl in plans.items():
        for w in get(pl, "team"):
            block(w, get(pl, "start"), get(pl, "end"), a, "white")
        if get(pl, "proxy"):
            block(get(pl, "proxy_worker"), get(pl, "proxy_start"), get(pl, "proxy_end"), a, PROXY_FILL)
            block(get(pl, "retire_worker"), get(pl, "retire_start"), get(pl, "retire_end"), a,
                  RETIRE_FILL)
    if show_T:
        ax.axvline(inst.T, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.text(inst.T + 0.1, len(W) - 0.02, "$T$", color=INK2, fontsize=7, va="top", ha="left")
    ax.set_xlim(0, horizon)
    ax.set_ylim(0, len(W))
    ax.set_yticks([row[w] + 0.5 for w in W])
    ax.set_yticklabels([W_(wmap, w) for w in W])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(0, horizon + 1, 1 if horizon <= 16 else 2))
    ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------- Fig. 1
def fig1a_example_graph():
    """Fig. 1a: dependency graph of the example (one column)."""
    inst = example.build()
    P = prepare(inst)
    note = {a: dec(f"{P.dmin[a]} / {_rate(P, a) / 1e3:.1f}") for a in P.ids}
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.6))
    draw_graph(ax, inst, node_note=note, legend_cols=1, legend_items=["S", "dl"],
               legend_below=True)
    save(fig, "fig1a_example_graph")


def fig1b_example_plans():
    """Fig. 1b: staff usage with criticality and with the optimal plan (140 mm)."""
    inst = example.build()
    P = prepare(inst)
    amap, wmap = symbols(inst)
    crit = criticality_only(P)
    opt = solve(P, time_limit=30, num_workers=1)
    assert opt.status == "OPTIMAL"
    horizon = max(inst.T, max(pl.cutover for pl in crit.plans.values())) + 1
    fmt = lambda z: dec(f"{z / 1e3:.1f}")
    fig, axes = plt.subplots(2, 1, figsize=(140 * MM, 2.5), sharex=True,
                             gridspec_kw={"hspace": 0.6})
    for ax, (sched, key) in zip(axes, ((crit, "practice"), (opt, "model_plan"))):
        draw_profile(ax, inst, sched.plans, horizon, wmap, amap)
        ax.set_title(L[key].format(fmt(sched.exposure)), loc="left", fontsize=7.5, pad=3, color=INK)
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel(L["months"])
    save(fig, "fig1b_example_plans")


# ------------------------------------------------------------------- Fig. 7
def _style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.4)
    ax.set_axisbelow(True)


def _box(ax, data, pos, col, width=0.5, jitter=0.12, rng=None, show_mean=True):
    """Box (median, quartiles, whiskers at 1.5 IQR) with the points on top and the mean."""
    bp = ax.boxplot([data], positions=[pos], widths=width, whis=1.5, showfliers=False,
                    patch_artist=True, manage_ticks=False, zorder=1,
                    boxprops=dict(facecolor="white", edgecolor=col, lw=0.9),
                    medianprops=dict(color=col, lw=1.6), whiskerprops=dict(color=col, lw=0.8),
                    capprops=dict(color=col, lw=0.8))
    ax.scatter(pos + rng.uniform(-jitter, jitter, len(data)), data, s=6, color=MUTED, alpha=0.75, lw=0,
               zorder=2)
    if show_mean:
        ax.scatter([pos], [np.mean(data)], marker="D", s=14, facecolor="white", edgecolor=INK, lw=0.8,
                   zorder=3)
    return bp


def fig7_rules_error(width_a=ONE_COL, width_b=90 * MM):
    """Fig. 7a (exposure avoided against each rule) and Fig. 7b (with misestimated
    risk parameters: model and rules plan with the same wrong data and are
    evaluated with the true ones)."""
    rows = [r for r in load("practice.csv") if r["kind"] != "gitlab"]
    er = load("error.csv")
    if not rows or not er:
        print("missing results/practice.csv or results/error.csv")
        return
    rng = np.random.default_rng(1)
    h_med = Line2D([], [], color=INK2, lw=1.6, label=L["median"])
    h_mean = Line2D([], [], marker="D", ls="", ms=3.5, mfc="white", mec=INK, mew=0.8, label=L["mean"])
    h_pt = Line2D([], [], marker="o", ls="", ms=2.5, color=MUTED, label=L["inst"])
    # (a) exposure avoided against each rule
    fig, a = plt.subplots(figsize=(width_a, 2.6))
    keys = [k for k in ["criticality", "smith", "mosca", "mosca_criticality", "roadmap"] if k in rows[0]]
    z = np.array([f(r["model"]) for r in rows])
    zr = {k: np.array([f(r[k]) for r in rows]) for k in keys}
    zr["best"] = np.min(np.vstack([zr[k] for k in keys]), axis=0)
    for i, k in enumerate(keys + ["best"]):
        red = 100 * (1 - z / zr[k])
        _box(a, red, i, S1 if k != "best" else S2, width=0.5, rng=rng)
        a.text(i + 0.3, np.median(red), dec(f"{np.median(red):.0f}"), va="center", fontsize=6.5, color=INK)
    labels = [L["rules"][k] for k in keys + ["best"]]
    # PQC Planner: not a priority rule, so it is separated by a dashed line
    pq = [r for r in load("pqc_planner.csv") if r["kind"] == "generated"]
    if pq:
        j = len(labels)
        red = 100 * (1 - np.array([f(r["model"]) for r in pq]) / np.array([f(r["pqc_planner"]) for r in pq]))
        a.axvline(j - 0.5, color=AXIS, lw=0.6, ls="--", zorder=0)
        _box(a, red, j, S3, width=0.5, rng=rng)
        a.text(j + 0.3, np.median(red), dec(f"{np.median(red):.0f}"), va="center", fontsize=6.5, color=INK)
        labels.append(L["rules"]["pqc"])
    a.set_xticks(range(len(labels)), labels)
    a.set_xlim(-0.5, len(labels) - 0.4)
    a.set_ylim(-5, 95)
    a.set_yticks(range(0, 81, 20))
    a.yaxis.set_major_formatter(pctfmt)
    _style(a)
    a.set_ylabel(L["red"])
    a.legend(handles=[h_pt, h_med, h_mean], loc="upper left", ncol=3, handletextpad=0.6, handlelength=1.6,
             bbox_to_anchor=(0, 1.04))
    save(fig, "fig7a_rules")
    # (b) with error in the parameters
    grp = defaultdict(dict)
    for r in er + load("error_pqc_planner.csv"):             # PQC Planner: not a rule, not in rk
        grp[(f(r["level"]), r["instance"], r["draw"])][r["plan"]] = f(r["exposure"])
    rk = [k for k in ("criticality", "smith", "lft", "mosca", "mosca_criticality", "roadmap")
          if any(r["plan"] == k for r in er)]
    red = defaultdict(lambda: {"road": [], "best": [], "pqc": []})
    for (lev, _, _), d in grp.items():
        if "model" in d and all(k in d for k in rk):
            red[lev]["road"].append(100 * (1 - d["model"] / d["roadmap"]))
            red[lev]["best"].append(100 * (1 - d["model"] / min(d[k] for k in rk)))
            if "pqc_planner" in d:
                red[lev]["pqc"].append(100 * (1 - d["model"] / d["pqc_planner"]))
    levs = sorted(red)
    series = [("road", S1), ("best", S2)] + ([("pqc", S3)] if all(red[l]["pqc"] for l in levs) else [])
    offs = [-0.19, 0.19] if len(series) == 2 else [-0.27, 0.0, 0.27]
    fig, b = plt.subplots(figsize=(width_b, 2.6))
    for i, lev in enumerate(levs):
        for (k, col), off in zip(series, offs):
            _box(b, np.array(red[lev][k]), i + off, col, width=0.32 if len(series) == 2 else 0.22,
                 jitter=0.08 if len(series) == 2 else 0.05, rng=rng)
    b.set_xticks(range(len(levs)), [L["none"] if l == 0 else "×" + dec(f"{l:g}") for l in levs])
    b.set_xlim(-0.55, len(levs) - 0.45)
    b.set_xlabel(L["err"])
    lo = min(min(min(v[k]) for k, _ in series) for v in red.values())
    b.set_ylim(min(-5, lo - 3), 95)                       # the worst draw stays visible
    b.set_yticks(range(min(0, int(np.ceil(lo / 20)) * 20), 81, 20))
    b.yaxis.set_major_formatter(pctfmt)
    _style(b)
    b.set_ylabel(L["red"])
    h_c = Line2D([], [], color=S1, lw=1.6, label=L["vs_road"])
    h_b = Line2D([], [], color=S2, lw=1.6, label=L["vs_best3"])
    h_p = Line2D([], [], color=S3, lw=1.6, label=L["vs_pqc"])
    hs = [h_c, h_b] + ([h_p] if len(series) == 3 else []) + [h_mean]
    b.legend(handles=hs, loc="upper left", ncol=len(hs) if len(hs) == 3 else 2, handletextpad=0.5,
             handlelength=1.4, columnspacing=0.9, bbox_to_anchor=(0, 1.04))
    save(fig, "fig7b_error")


# ------------------------------------------------------------------- Fig. 8
def fig8_hospital():
    """Fig. 8a (avoidable exposure by team size, against the EU roadmap rule and the best rule)
    and Fig. 8b (value of each vendor date)."""
    rows = load("hospital.csv")
    pl = [r for r in rows if r["experiment"] == "team" and r["variant"] == "base"]
    pv = [r for r in rows if r["experiment"] == "vendor"]
    if not pl or not pv:
        print("missing results/hospital.csv")
        return
    # (a) avoidable exposure by team size
    fig, a = plt.subplots(figsize=(90 * MM, 2.6))
    pl.sort(key=lambda r: -int(r["team"]))
    xs = np.arange(len(pl))
    keys = [k for k in ["criticality", "smith", "lft", "mosca", "mosca_criticality", "roadmap"] if k in pl[0]]
    road = [(f(r["roadmap"]) - f(r["unavoidable"])) / 1e6 for r in pl]
    best = [(min(f(r[k]) for k in keys) - f(r["unavoidable"])) / 1e6 for r in pl]
    mod = [(f(r["model"]) - f(r["unavoidable"])) / 1e6 for r in pl]
    w = 0.29
    for off, vals, col, lab in ((-w, road, S2, L["roadmap_rule"]), (0, best, S4, L["best_rule"]), (w, mod, S1, L["model"])):
        a.bar(xs + off, vals, w * 0.92, color=col, label=lab, zorder=2)
        for x, v in zip(xs + off, vals):
            a.text(x, v + 0.04, dec(f"{v:.2f}"), ha="center", va="bottom", fontsize=5.5, color=INK)
    a.set_xticks(xs, [r["team"] for r in pl])
    a.set_xlabel(L["team"])
    a.set_ylabel(L["avoid"])
    a.yaxis.set_major_formatter(pctfmt)
    _style(a)
    a.legend(loc="upper left")
    save(fig, "fig8a_team_size")
    # (b) value of each vendor date
    fig, b = plt.subplots(figsize=(100 * MM, 2.6))
    rel = {k: p[11] for k, p in hospital.PARAMS.items()}
    pv = sorted(pv, key=lambda r: f(r["saving"]))
    pv = [r for r in pv if r["asset"] == "all"] + [r for r in pv if r["asset"] != "all"][-10:]
    pv = pv[1:] + pv[:1]  # "all" on top
    ys = np.arange(len(pv))
    vals = [f(r["saving"]) / 1e6 for r in pv]
    cols = [MUTED if r["asset"] == "all" else S1 for r in pv]
    b.barh(ys, vals, 0.7, color=cols, zorder=2)
    labs = [L["all"] if r["asset"] == "all" else
            f"{L['assets'].get(r['asset'], r['asset'])} ({L['rel'].format(rel[r['asset']])})" for r in pv]
    b.set_yticks(ys, labs)
    for y, v in zip(ys, vals):
        b.text(v + 0.03, y, dec(f"{v:.2f}"), va="center", fontsize=6.5, color=INK)
    b.set_xlabel(L["save"])
    b.set_xlim(0, max(vals) * 1.18)
    b.xaxis.set_major_formatter(pctfmt)
    _style(b, "x")
    b.tick_params(axis="y", length=0)
    save(fig, "fig8b_vendors")


FIGURES = {"fig1a_example_graph": fig1a_example_graph, "fig1b_example_plans": fig1b_example_plans,
           "fig7_rules_error": fig7_rules_error, "fig8_hospital": fig8_hospital}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(FIGURES), help="figures to draw (default: all)")
    args = ap.parse_args()
    for name, fn in FIGURES.items():
        if not args.only or name in args.only:
            fn()


if __name__ == "__main__":
    main()
