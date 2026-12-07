"""iMOPSE reader and conversion into migration instances (Section 5.1 of the paper).

The 36 files of the d36 subset are in data/imopse/d36. The benchmark has no
risk data: it is added with the value bands of Shaw (2026) through
`sample_risk`, with a fixed seed.

iMOPSE (Myszkowski et al.), .def format of the MS-RCPSP
  - Tasks -> assets; each task requires a skill Q<k> with a minimum level; a
    resource is qualified if it has that skill at a sufficient level.
    Durations do not depend on the resource, as in iMOPSE. Precedences ->
    strict U arcs. kappa_max = 1 (one person per task).
  - The reader was checked against the 300 .def files of the official
    repository (github.com/imopse/iMOPSE, configurations/problems/MSRCPSP): the
    number of tasks, resources and precedences matches the header in 299 of
    300; the exception, NoConstr/200_20_0_0.def, declares 1 precedence and has
    none.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .generator import H_BANDS, LAM_BANDS, V_BANDS
from .instance import Arc, Asset, Instance, Worker
from .preprocess import prepare


def sample_risk(rng: np.random.Generator) -> dict:
    """Risk parameters drawn from the value bands of Shaw (2026, Table 1)."""
    pick = lambda vals, probs: float(rng.choice(vals, p=probs))
    V = pick(*V_BANDS)
    lam = pick(*LAM_BANDS)
    sig = bool(rng.random() < 0.2)
    return dict(V=V, lam=lam, h=pick(*H_BANDS), tau=float(rng.uniform(0.05, 1.0)),
                L=float(rng.choice([1, 2, 5, 10, 20, 30])),
                omega=float(V * rng.uniform(0.05, 0.3)) if sig else 0.0,
                kem_vulnerable=bool(rng.random() < 0.9), sig_vulnerable=sig,
                classical_criticality=lam * V)


def _finish(inst: Instance, gamma: float) -> Instance:
    """T = ceil(gamma * end of Smith's plan), as in the generator."""
    from .baselines import smith_horizon
    P = prepare(inst, costs=False)
    inst.meta["lb"] = max(P.lb_struct, P.lb_cap)
    inst.T = max(4, 2 * inst.meta["lb"])
    inst.T, inst.meta["smith_makespan"] = smith_horizon(inst, gamma)
    return inst


# ------------------------------------------------------------------- iMOPSE
_SKILL = re.compile(r"Q(\d+)\s*:\s*(\d+)")


def read_imopse_def(path: str | Path) -> dict:
    """Read an iMOPSE .def file: resources with skills, and tasks with
    duration, required skill and predecessors."""
    text = Path(path).read_text(errors="replace").splitlines()
    resources, tasks = {}, {}
    mode = None
    for ln in text:
        low = ln.strip().lower()
        if low.startswith("resourceid"):
            mode = "res"
            continue
        if low.startswith("taskid"):
            mode = "task"
            continue
        if low.startswith("=") or not ln.strip():
            continue
        tok = ln.split()
        if not tok[0].isdigit():
            continue
        if mode == "res":
            resources[int(tok[0])] = {int(q): int(l) for q, l in _SKILL.findall(ln)}
        elif mode == "task":
            skills = _SKILL.findall(ln)
            if not skills:
                continue
            q, lvl = int(skills[0][0]), int(skills[0][1])
            tail = _SKILL.split(ln)[-1]
            preds = [int(x) for x in tail.split() if x.isdigit()]
            tasks[int(tok[0])] = {"dur": int(tok[1]), "skill": q, "level": lvl, "preds": preds}
    if not resources or not tasks:
        raise ValueError(f"no resources or tasks found in {path}")
    return {"resources": resources, "tasks": tasks}


def imopse_to_instance(path: str | Path, seed: int = 0, gamma: float = 1.3,
                       periods_per_unit: float | None = None,
                       period_years: float = 1 / 12) -> Instance:
    d = read_imopse_def(path)
    rng = np.random.default_rng(seed)
    durs = [t["dur"] for t in d["tasks"].values()]
    # Default scale: the median iMOPSE duration becomes 2 periods.
    scale = periods_per_unit or (2.0 / max(1.0, float(np.median(durs))))
    workers = [Worker(f"r{r}", f"resource_{r}") for r in d["resources"]]
    durations = {w.id: {} for w in workers}
    assets = []
    for tid, t in d["tasks"].items():
        aid = f"t{tid}"
        assets.append(Asset(id=aid, name=f"task_{tid}", category=f"Q{t['skill']}",
                            **sample_risk(rng)))
        p = max(1, math.ceil(t["dur"] * scale))
        for r, skills in d["resources"].items():
            if skills.get(t["skill"], -1) >= t["level"]:
                durations[f"r{r}"][aid] = p
    arcs = [Arc(f"t{p}", f"t{tid}", "U", strict=True, note="iMOPSE")
            for tid, t in d["tasks"].items() for p in t["preds"] if p in d["tasks"]]
    inst = Instance(f"imopse_{Path(path).stem}", assets, workers, arcs, durations, T=10**4,
                    period_years=period_years, kappa_max=1,
                    learning_theta={a.category: 0.75 for a in assets},
                    meta={"source": str(path), "risk_seed": seed, "scale": scale})
    return _finish(inst, gamma)
