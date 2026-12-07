"""Data structures of an instance and JSON input/output.

Arc convention: Arc(src=a, dst=b) means that *b depends on a* (a must be
switched over before b or, if the precedence is not strict, at the same time).

Arc types (Loebenberger et al., Section V-B):
  "N"  negotiable           -> no constraint
  "U"  unilateral/extensible -> precedence (strict if strict=True)
  "B"  bilateral, fixed      -> coupling: same switch-over period
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Asset:
    id: str
    name: str
    category: str
    # Risk (Section 3.5)
    V: float = 0.0              # loss if a full retention period is revealed (EUR)
    tau: float = 0.0            # annual turnover
    h: float = 0.0              # recordable share of the data flow
    L: float = 0.0              # confidentiality lifetime (years)
    lam: float = 0.0            # classical disclosure rate (1/year)
    omega: float = 0.0          # annual forgery loss after the CRQC (EUR/year)
    kem_vulnerable: bool = True
    sig_vulnerable: bool = False
    classical_criticality: float = 0.0  # only for the "criticality" rule
    # Calendar
    release: int = 0                    # r_a: cannot start earlier (s_a >= r_a)
    deadline: Optional[int] = None      # d_a: optional hard deadline (c_a <= d_a)
    windows: Optional[list[int]] = None  # E_a: admissible switch-over periods
    # Extension A (proxy)
    proxy_allowed: bool = False
    # alpha_a = 1 - q_a: share of the HNDL risk that the proxy does NOT cover. q_a is
    # the share of the recordable material of the asset that crosses the proxy
    # (traffic in transit through that channel). Data at rest and channels that do
    # not cross the proxy stay in alpha_a. The proxy never reduces signature risk.
    proxy_alpha: float = 1.0


@dataclass
class Worker:
    id: str
    name: str
    max_load: Optional[int] = None  # Lambda_w in periods; None = no limit


@dataclass
class Arc:
    src: str
    dst: str
    type: str = "U"        # "N" | "U" | "B"
    strict: bool = False
    proxiable: bool = False
    note: str = ""


@dataclass
class Instance:
    name: str
    assets: list[Asset]
    workers: list[Worker]
    arcs: list[Arc]
    # t[w][a] = periods that w needs to migrate a alone (only if qualified)
    durations: dict[str, dict[str, int]]
    T: int
    period_years: float = 1.0 / 12.0
    discount: float = 0.03
    scenario: str = "mixture"
    t0: float = 0.5           # years from the reference date of the survey to the start of the plan
    # Modes (Section 3.4)
    kappa_max: int = 2
    phi: dict[int, float] = field(default_factory=lambda: {1: 1.0, 2: 1.2, 3: 1.5})
    teams_per_size: int = 5
    team_candidates: int = 6
    # Extension A: proxy construction/retirement durations per worker
    proxy_durations: dict[str, dict[str, int]] = field(default_factory=dict)
    retire_durations: dict[str, dict[str, int]] = field(default_factory=dict)
    # Extension B: learning factor per category
    learning_theta: dict[str, float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ util
    def asset_index(self) -> dict[str, Asset]:
        return {a.id: a for a in self.assets}

    def qualified(self, aid: str) -> list[str]:
        return [w.id for w in self.workers if aid in self.durations.get(w.id, {})]

    def validate(self) -> list[str]:
        """Basic consistency checks; return a list of errors."""
        errs = []
        ids = self.asset_index()
        wids = {w.id for w in self.workers}
        for a in self.assets:
            if not self.qualified(a.id):
                errs.append(f"asset {a.id} has no qualified workers")
            if a.windows is not None and not a.windows:
                errs.append(f"asset {a.id} has an empty E_a")
        for arc in self.arcs:
            if arc.src not in ids or arc.dst not in ids:
                errs.append(f"arc {arc.src}->{arc.dst} has an unknown end")
            if arc.type not in ("N", "U", "B"):
                errs.append(f"arc {arc.src}->{arc.dst} has type {arc.type}")
            if arc.proxiable and arc.src in ids and not ids[arc.src].proxy_allowed:
                errs.append(f"proxiable arc {arc.src}->{arc.dst} without a proxy on {arc.src}")
        for w in self.durations:
            if w not in wids:
                errs.append(f"durations for unknown worker {w}")
        return errs

    # -------------------------------------------------------------- JSON io
    def to_json(self, path: str | Path) -> None:
        d = asdict(self)
        d["phi"] = {str(k): v for k, v in self.phi.items()}
        Path(path).write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def from_json(path: str | Path) -> "Instance":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["assets"] = [Asset(**a) for a in d["assets"]]
        d["workers"] = [Worker(**w) for w in d["workers"]]
        d["arcs"] = [Arc(**a) for a in d["arcs"]]
        d["phi"] = {int(k): v for k, v in d.get("phi", {}).items()}
        return Instance(**d)
