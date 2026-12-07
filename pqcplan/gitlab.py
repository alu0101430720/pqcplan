"""Illustrative instance: distributed GitLab deployment (Sections 6.1 and 7.4 of the paper).

Graph rebuilt from Fig. 5 of Loebenberger et al. (2025): 19 components grouped
into their 8 clusters (Cnginx, Ccore, Cmon, Cid, Cds, Caux, Ccicd, Cssh).
External clients (browsers and SSH clients) are left out.

NOTE: this is a simulation that shows the model working on a plausible
architecture, not a validation.
  - The arcs were read from a simplified figure; those not shown were inferred
    from the direction of each protocol and are annotated in `note`.
  - The clusters reproduce the authors' grouping through B arcs; some pairs
    (e.g. PostgreSQL-Redis) do not communicate directly.
  - Risk, effort, vendor dates and staff are assumptions within the value
    bands of Shaw (2026), justified in `PARAMS`.

Time unit: month. Arc convention: (a, b) = b depends on a.
"""
from __future__ import annotations

import math

from .instance import Arc, Asset, Instance, Worker
from .preprocess import prepare

# id: (name, category, base effort in person-months, V, tau, h, L, lam,
#      omega, kem, sig, vendor date (month), proxy, alpha, justification)
PARAMS = {
    "nginx": ("Nginx (ingress)", "web", 1.5, 1e6, 1.0, 1.0, 10, 0.2, 0, True, False, 0, False, 1,
              "TLS exposed to the Internet: sessions and code sent over HTTPS"),
    "pages": ("GitLab Pages", "web", 1.0, 1e4, 1.0, 1.0, 1, 0.2, 0, True, False, 0, False, 1,
              "Static sites, almost all public"),
    "workhorse": ("Workhorse", "web", 1.5, 1e6, 1.0, 0.5, 10, 0.05, 0, True, False, 0, False, 1,
                  "Internal HTTP/TLS proxy to Rails"),
    "shell": ("GitLab Shell (SSH)", "backend", 1.5, 1e6, 1.0, 1.0, 10, 0.2, 1e5, True, True, 0,
              False, 1, "Exposed SSH; host keys = signature"),
    "puma": ("Puma (Rails)", "backend", 3.0, 1e6, 0.5, 0.5, 10, 0.05, 0, True, False, 0, False, 1,
             "Main application; user and issue data"),
    "sidekiq": ("Sidekiq (jobs)", "backend", 2.0, 1e5, 0.5, 0.5, 5, 0.05, 0, True, False, 0, False,
                1, "Background jobs"),
    "gitaly": ("Gitaly (+Praefect)", "backend", 3.0, 1e7, 0.2, 0.5, 10, 0.05, 0, True, False, 0,
               False, 1, "All repositories; gRPC/TLS 8075"),
    "redis": ("Redis Cluster", "datastore", 1.0, 1e5, 1.0, 0.5, 1, 0.05, 0, True, False, 6, True,
              0.5, "Sessions and cache; native PQC TLS assumed after 6 months; admits stunnel"),
    "postgres": ("PostgreSQL", "datastore", 2.0, 1e6, 0.3, 0.5, 10, 0.05, 0, True, False, 9, True,
                 0.5, "Data, tokens; PQC support in the package assumed after 9 months; admits a TLS proxy"),
    "registry": ("Container Registry", "cicd", 1.5, 1e6, 0.5, 0.5, 5, 0.05, 1e5, True, True, 0,
                 False, 1, "Images; image signing"),
    "runner": ("GitLab Runner", "cicd", 2.0, 1e7, 1.0, 0.9, 2, 0.2, 0, True, False, 3, False, 1,
               "CI secrets in transit; runners outside the internal network"),
    "storage": ("Object Storage (S3/MinIO)", "datastore", 1.5, 1e7, 0.2, 0.5, 10, 0.05, 0, True,
                False, 0, False, 1, "Artefacts, LFS and backups"),
    "prometheus": ("Prometheus", "monitoring", 1.0, 1e4, 1.0, 0.5, 1, 0.05, 0, True, False, 0,
                   False, 1, "Metrics"),
    "alertmanager": ("Alertmanager", "monitoring", 0.5, 1e4, 1.0, 0.5, 1, 0.05, 0, True, False, 0,
                     False, 1, "Alerts"),
    "grafana": ("Grafana", "monitoring", 0.5, 1e4, 1.0, 0.5, 1, 0.05, 0, True, False, 0, False, 1,
                "Dashboards"),
    "ldap": ("LDAP / SAML", "identity", 1.5, 1e6, 0.3, 0.5, 5, 0.05, 1e5, True, True, 6, True, 0.5,
             "Directory and credentials; PQC support assumed after 6 months; admits stunnel"),
    "smtp": ("SMTP server", "mail", 0.5, 1e5, 1.0, 1.0, 5, 0.2, 0, True, False, 0, False, 1,
             "Notifications sent to the Internet"),
    "vault": ("Vault", "identity", 2.0, 1e7, 0.3, 0.5, 10, 0.01, 1e6, True, True, 0, False, 1,
              "Secrets and internal PKI"),
    "certmgr": ("Cert-Manager", "identity", 2.0, 1e5, 0.3, 0.5, 2, 0.05, 1e6, True, True, 0, False,
                1, "Certificate issuance = signature"),
}

# Assumed staff: efficiency per category (no entry = not qualified).
WORKERS = {
    "pki": ("PKI/identity specialist", {"identity": 1.8, "web": 1.0, "mail": 1.0}),
    "sre1": ("Platform SRE", {"web": 1.8, "monitoring": 1.8, "cicd": 1.0, "mail": 1.0}),
    "sre2": ("SRE", {"web": 1.0, "monitoring": 1.0, "cicd": 1.0, "datastore": 0.7}),
    "dev1": ("Senior backend developer", {"backend": 1.8, "cicd": 1.0, "identity": 0.7}),
    "dev2": ("Backend developer", {"backend": 1.0, "datastore": 0.6, "cicd": 0.7}),
    "dba": ("Database administrator", {"datastore": 1.8, "backend": 0.6}),
}

CLUSTERS = {  # grouping of Loebenberger et al. (table of Fig. 5)
    "Cnginx": ["nginx", "pages"],
    "Ccore": ["gitaly", "puma", "sidekiq", "workhorse"],
    "Cmon": ["alertmanager", "grafana", "prometheus"],
    "Cid": ["certmgr", "vault"],
    "Cds": ["postgres", "redis"],
    "Caux": ["ldap", "smtp"],
    "Ccicd": ["registry", "runner", "storage"],
    "Cssh": ["shell"],
}

# Arcs between clusters: (src, dst, type, strict, proxiable, note). dst depends on src.
INTER = [
    ("workhorse", "nginx", "U", False, False, "Fig. 5: Nginx -> Workhorse (HTTP/TLS)"),
    ("gitaly", "shell", "U", False, False, "Fig. 5: Shell -> Gitaly (gRPC/TLS)"),
    ("postgres", "puma", "U", False, True, "Fig. 5: PostgreSQL 5432/TLS; TLS proxy possible"),
    ("postgres", "sidekiq", "U", False, True, "Fig. 5: PostgreSQL 5432/TLS; TLS proxy possible"),
    ("redis", "puma", "U", False, True, "Fig. 5: Redis 6379/TLS; stunnel possible"),
    ("redis", "sidekiq", "U", False, True, "Fig. 5: Redis 6379/TLS; stunnel possible"),
    ("ldap", "puma", "U", False, True, "Fig. 5: LDAP 636/TLS; stunnel possible"),
    ("smtp", "sidekiq", "N", False, False, "Fig. 5: SMTP 465/TLS; opportunistic STARTTLS = negotiable"),
    ("vault", "puma", "U", True, False, "Inferred: PQC secrets and certificates before the switch-over"),
    ("certmgr", "nginx", "U", True, False, "Inferred: PQC certificates before the switch-over of the ingress"),
    ("puma", "runner", "U", False, False, "Fig. 5: Runner -> API"),
    ("puma", "registry", "U", False, False, "Inferred: registry authentication against Rails"),
    ("puma", "prometheus", "U", False, False, "Fig. 5: /metrics"),
    ("gitaly", "prometheus", "U", False, False, "Fig. 5: /metrics"),
    ("smtp", "alertmanager", "N", False, False, "Inferred: e-mail alerts, negotiable"),
]


def build(T: int | None = None, gamma: float = 1.3, t0: float = 1.0) -> Instance:
    assets = []
    for aid, p in PARAMS.items():
        (name, cat, _E, V, tau, h, L, lam, omega, kem, sig, rel, prox, alpha, note) = p
        assets.append(Asset(aid, name, cat, V=V, tau=tau, h=h, L=L, lam=lam, omega=omega,
                            kem_vulnerable=kem, sig_vulnerable=sig, classical_criticality=lam * V,
                            release=rel, proxy_allowed=prox, proxy_alpha=alpha))
    for a in assets:  # Cds is only switched over in quarterly windows
        if a.id in CLUSTERS["Cds"]:
            a.windows = None  # set once T is known
    workers = [Worker(w, name) for w, (name, _) in WORKERS.items()]
    durations, pdur, rdur = {}, {}, {}
    for w, (_, eta) in WORKERS.items():
        durations[w], pdur[w], rdur[w] = {}, {}, {}
        for aid, p in PARAMS.items():
            cat, E = p[1], p[2]
            if cat in eta:
                t = max(1, math.ceil(E / eta[cat]))
                durations[w][aid] = t
                if p[12]:
                    pdur[w][aid] = max(1, math.ceil(0.3 * t))
                    rdur[w][aid] = max(1, math.ceil(0.15 * t))
    arcs = []
    for name, members in CLUSTERS.items():
        for a, b in zip(members, members[1:]):
            arcs.append(Arc(a, b, "B", note=f"grouping {name} of Loebenberger et al."))
    for src, dst, typ, strict, prox, note in INTER:
        arcs.append(Arc(src, dst, typ, strict, prox, note))

    inst = Instance("gitlab_illustrative", assets, workers, arcs, durations, T=T or 10**3,
                    period_years=1 / 12, discount=0.03, scenario="mixture", t0=t0,
                    kappa_max=2, proxy_durations=pdur, retire_durations=rdur,
                    learning_theta={c: 0.75 for c in {p[1] for p in PARAMS.values()}},
                    meta={"source": "Loebenberger et al. (2025), Fig. 5; assumed parameters",
                          "justification": {k: v[-1] for k, v in PARAMS.items()},
                          "note": "illustrative simulation, not a validation"})
    if T is None:
        P = prepare(inst, costs=False)
        inst.T = math.ceil(gamma * max(P.lb_struct, P.lb_cap))
    inst.T = 3 * math.ceil(inst.T / 3)
    for a in assets:
        if a.id in CLUSTERS["Cds"]:
            a.windows = list(range(3, inst.T + 1, 3))
    return inst
