# pqcplan

Code, instances and experiments of the paper

> C. Yanes-Perez, P. Caballero-Gil, H. Reboso-Morales. *Scheduling the Migration
> of Cryptographic Assets to Post-Quantum Cryptography to Minimise Quantum
> Exposure.* Submitted to IEEE Transactions on Information Forensics and Security.

The paper plans the migration of cryptographic assets to post-quantum
cryptography (PQC) as a multi-mode, multi-skill resource-constrained project
scheduling problem (MS-RCPSP) whose objective is the expected quantum exposure
accumulated until each asset is switched over. This package contains the model,
the solution methods (serial SGS with priority rules, simulated annealing and
CP-SAT), the instance generator, the GitLab and hospital cases, the iMOPSE d36
benchmark files and the scripts that produce every number, table and figure of
Sections 6 and 7 from scratch.

## 1. Installation

Python 3.10 or later. The results of the paper were obtained with Python 3.14
and OR-Tools 9.15, using two cores per run of a laptop with an Intel Core i5-13420H
processor (8 cores: 4 performance and 4 efficiency, 2.1 GHz) and 16 GB of RAM.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest -q          # 55 tests; all must pass (about 30 s)
```

The figures use the TeX Gyre Heros typeface if it is installed; otherwise
DejaVu Sans.

## 2. Reproducing the paper

```bash
bash experiments/reproduce.sh
```

**Numbering.** This README, `results/summary.md`, `reproduce.sh` and the comments of
the code number the sections of the paper as 3.x to 7.x. In the paper (IEEE
format) they correspond to: 3.1 to Section III-A (illustrative example); 3.2 to 3.8
to III-B to III-H (description, dependencies, modes, delay cost, formulation and
extensions A and B); 4.1 and 4.2 to IV-A and IV-B (SGS, rules and baselines); 4.3
and 4.5 to IV-C (SA and LNS); 4.6 to IV-D (CP-SAT); 5.1 and 5.2 to V-A and V-B;
6.1 to 6.4 to VI-A to VI-D; and 7.1 to 7.4 to VII-A to VII-D. The genetic algorithm
(4.4) and the comparison of methods (6.5) are summarised in Section IV and
reported in full only in `results/methods_summary.md`.

Run sequentially, this takes about 26 hours for the experiments of Sections 6.1
to 7.4, about 37 hours more for the tuning and the comparison of methods
and about 18 hours more for the runs with PQC Planner on the large inventories
(Section 6.5), which run `JOBS=4` single-core runs in parallel (on a laptop with
performance and efficiency cores, four jobs keep every run on a core of the
same kind, so that the time budgets are comparable). It can be stopped
and resumed: each step writes `results/<step>.csv` and, when it finishes,
`results/<step>.done`, and finished steps are skipped. The log is written to
`results/reproduce.log`. At the end:

* `results/summary.md` holds every number quoted in Sections 6 and 7, with the
  section numbers of the paper (`python3 experiments/analyze.py` regenerates it);
* `results/figures/` holds the figures as PDF and PNG
  (`python3 experiments/figures.py` regenerates them).

| Step | Section of the paper | Output in `results/` | Approx. time |
| --- | --- | --- | --- |
| `tune_sa`, `tune_lns`, `tune_ga` | 6.5, tuning of the SA, the LNS and the GA on separate instances | `tune_*.csv` | 6.8 h, 4.5 h, 2.3 h (4 jobs) |
| `methods_quality`, `methods_imopse`, `methods_scale` | 6.5, SA, GA, LNS, SA + LNS, SA + CP-SAT and CP-SAT with the same budget; large inventories (100 to 1,000 assets) | `methods_*.csv` | 2.4 h, 9 h, 12.2 h (4 jobs) |
| `practice` | 6.1, Fig. 2 | `practice.csv` | 1 h |
| `imopse_s0`, `imopse_s1`, `imopse_s2` | 6.1 (iMOPSE) | `imopse_s*.csv` | 1.2 h each |
| `pqc_planner`, `pqc_planner_sensitivity` | 6.1, PQC Planner (reimplementation) and its sensitivity; need `practice`, `imopse_s*` and `hospital` | `pqc_planner.csv`, `pqc_planner_sensitivity.csv` | 15 min |
| `ablation_a`, `ablation_b`, `ablation_c` | 6.2, Table III; also the length of the plans (6.3) and the computation times (6.4) | `ablation_*.csv` | 1.7 h each |
| `error` | 6.2, Fig. 3 | `error.csv` | 4 h |
| `scenario` | 6.2, CRQC arrival scenario | `scenario.csv` | 3 h |
| `deadline` | 6.3, regulatory deadline and the tiered deadlines of the EU roadmap (2030 high risk, 2035 medium risk; `--roadmap-start`, default 2027) | `deadline.csv` | 2.5 h |
| `execution` | 6.3, plans executed with longer durations and delayed vendor dates | `execution.csv` | 2.1 h |
| `quality` | 6.4, quality of the SA | `quality.csv` | 1.2 h |
| `cold_generated`, `cold_imopse`, `cold_large` | 6.4, the model without starting from any rule | `cold_*.csv` | 1.3 h, 1.8 h, 1 h |
| `hospital` | 7.1 (team size, Fig. 4) and 7.2 (vendor dates; `fig8b_vendors`, not in the paper); also the hospital rows of 7.4 | `hospital.csv` | 1.7 h |
| `training` | 7.3, value of training each worker | `training.csv` | 1 h |
| `proxy`, `sensitivity`, `gitlab` | 7.4, proxies on GitLab and on the 25 generated instances; stability and plan of GitLab (also 6.1) | `proxy.csv`, `sensitivity_gitlab.csv`, `gitlab.csv`, `gitlab_plan.json` | 3.5 h |
| `error_pqc_planner` | 6.2, PQC Planner with the same misestimated parameters (Fig. 3); needs `error` | `error_pqc_planner.csv` | minutes |
| `scale_pqc_planner` | 6.4, PQC Planner on the 20 large inventories with the same time limit $B(n)$; needs `methods_scale` | `scale_pqc_planner.csv` | 2.1 h |
| `scale_pqc_planner_t6000` | 6.4, PQC Planner with 6,000 s on the five 1,000-asset inventories | `scale_pqc_planner_t6000.csv` | 8.3 h |
| `scale_long` | 6.4, the model with up to 6,000 s (SA and LNS for up to 3,000 s each, each stopping when it stalls) on the same inventories, without the deadline; `experiments/compare_long.py` compares it with the previous step | `scale_long_nodeadline_sa3000_sastall.csv` | about 5 h |
| `scale_combined` | 6.4, combined use: the model started from the plan of PQC Planner (three runs per inventory); needs `scale_pqc_planner_t6000` | `scale_combined.csv` | about 3 h (`JOBS=4`) |

Section 6 answers four questions: whether planning with the model pays off
(6.1), which data must be collected and how precisely (6.2), how the plan
behaves once executed (6.3) and whether the model can be used on real
inventories (6.4). Section 7 covers the decisions beyond the order of
migration: staffing (7.1), vendors (7.2), training (7.3) and proxies (7.4).
`summary.md` follows the same order.

All the experiments on generated instances of Sections 6.1 to 7.4 use the same
25 instances (seeds 0 to 24); the tuning instances (seeds 1000 to 1004) are used
for nothing else. One further step is not reported in the paper and only runs
when named: `large_default` (the 500-asset runs with the default calibration of
the SA temperature, which motivates calibrating it only with feasible
neighbours, Section 4.3).

A further optional step, `methods_evals`, compares the SA and the GA with the
machine-independent budgets of Kolisch and Hartmann (2006): 1,000, 5,000 and 50,000 decoded
plans, on the quality and iMOPSE sets (about 8 h with 4 jobs).

`compare_methods.py` runs every run in its own process: a run that the
operating system stops (for example, for lack of memory) is retried alone at the
end and, if it fails again, recorded as `CRASHED`, without stopping the others.
The runs that use CP-SAT on 500 or more assets need up to about 1.5 GB each and
run after the others, `HEAVY_JOBS=2` at a time; each CP-SAT solve is capped at
3 GB (`--cp-memory-mb`). Under WSL, check the memory available with `free -g`.

Run `tune_sa`, `tune_lns` and `tune_ga` first. `results/methods_summary.md` reports, for
each, the mean relative deviation of every configuration and a Wilcoxon test of
the default configuration against the best one; if the best one is
significantly better, set it as the default in `pqcplan/sa.py` or
`pqcplan/lns.py` or `pqcplan/ga.py` before running the other steps.

| Figure of the paper | File in `results/figures/` |
| --- | --- |
| Fig. 1 | `fig1b_example_plans` |
| Fig. 2 | `fig7a_rules` |
| Fig. 3 | `fig7b_error` |
| Fig. 4 | `fig8a_team_size` |
| Not in the paper | `fig1a_example_graph` (graph of the example), `fig8b_vendors` (saving per vendor, Section 7.2), `convergence` (comparison of methods, Section 6.5) |

The file names keep the numbering of an earlier draft; the table gives the
figure of the paper.

The plan of the model in Sections 6.1 to 7.4 is obtained with the improvement
method chosen in Section 6.5, SA for half of the budget followed by the LNS
(`--improver sa_lns`, the default; `--improver sa` uses the SA alone), and then
CP-SAT with its own budget to prove optimality or bound the gap. In the result
files these plans keep the name `sa`. After the comparison of methods,
`experiments/after_scale.sh` runs all the remaining steps unattended.

Six priority rules are compared: criticality, Smith, LFT, Mosca (x + y), Mosca
then criticality, and the quantum risk levels of the EU coordinated roadmap
(high, medium, low, following its rough classification for systems protected by
quantum-vulnerable public-key cryptography; `pqcplan/baselines.py`,
`roadmap_level`), with classical criticality within each level. The hospital
step also checks whether each team can meet the roadmap deadlines.

The `error` step plans with all the priority rules, and the best rule of Fig. 3 is chosen among them. To add Smith's rule and LFT to an `error.csv` produced by an earlier version, which only had criticality and the two Mosca rules, run the same step with `--rules-only`: it keeps the model rows, recomputes the rules on the same perturbed instances in a few seconds, checks that the rows already present are reproduced exactly and keeps a copy of the old file as `error.csv.bak`.

### Running in parallel

Each step of Sections 6.1 to 7.4 uses about two cores (CP-SAT with `TH=2`
threads, the SA with one), so a machine with eight physical cores can run four
groups at a time, one per terminal. The steps of Section 6.5 already run `JOBS`
single-core runs in parallel and should run alone. With step names, the script runs only those steps and stops; a final
run without arguments completes the comparison with PQC Planner and builds the
summary and figures. A balanced split into two rounds of about 7 hours:

```bash
# Round 1
bash experiments/reproduce.sh practice imopse_s0 imopse_s1
bash experiments/reproduce.sh imopse_s2 quality error
bash experiments/reproduce.sh scenario deadline proxy sensitivity gitlab hospital
bash experiments/reproduce.sh ablation_a ablation_b
# Round 2
bash experiments/reproduce.sh ablation_c training
bash experiments/reproduce.sh execution
bash experiments/reproduce.sh cold_generated cold_large
bash experiments/reproduce.sh cold_imopse
# Round 3 (alone): tuning and comparison of methods
bash experiments/reproduce.sh tune_sa tune_lns methods_quality methods_imopse methods_scale
# Finally: PQC Planner, summary and figures
bash experiments/reproduce.sh
```

### Variability

The instances are identical on every machine, since they are generated with
fixed seeds, and the PQC Planner reimplementation is deterministic (one thread).
The SA and CP-SAT stop on time, so on another machine or under another load
their figures may differ slightly, above all where CP-SAT does not prove
optimality and in the large inventories (100 to 1,000 assets), where the search does not converge.
The conclusions do not change.

### Statistics

Reductions are reported with a 95% confidence interval (percentile bootstrap,
10,000 replicates, seed 0) and a one-sided paired Wilcoxon signed-rank test
(baseline exposure greater than model exposure). In iMOPSE both use the mean
over the three risk draws of each instance. When one table compares the model
with several baselines (Fig. 2) or several simplified models (Table III), the
p-values are adjusted with Holm's method.

The comparison of methods (Section 6.5) measures, for each run, the relative
percentage deviation from the best exposure found on the instance by any run;
per instance, the repetitions of a method are averaged. The methods are compared
with the Friedman test and with one-sided Wilcoxon tests against the best one,
adjusted with Holm's method (Demsar, 2006; Garcia and Herrera, 2008). All runs
of Section 6.5 use one core, with a budget of max(60, 1.5 n) seconds for n assets.

## 3. Quick use

```python
from pqcplan.generator import GenParams, generate
from pqcplan.preprocess import prepare
from pqcplan.baselines import criticality_only, smith
from pqcplan.sa import simulated_annealing
from pqcplan.model import solve
from pqcplan.validate import check

inst = generate(GenParams(n=40, n_workers=5, gamma=1.2, p_proxy=0.3, seed=0))
P = prepare(inst)                                   # use_proxy / use_learning: extensions A and B
start = min((smith(P), criticality_only(P)), key=lambda s: s.exposure)
plan = simulated_annealing(P, time_limit=60, init=start)
print(plan.status, plan.exposure, check(P, plan))   # check == [] -> valid plan
exact = solve(P, time_limit=60, num_workers=2, hint=plan)   # CP-SAT: optimum or bound
```

## 4. Structure

| Module | Content | Section of the paper |
| --- | --- | --- |
| `pqcplan/risk.py` | Weibull CRQC arrival, HNDL and signature costs, cumulative tables $G_a$ | 3.5 |
| `pqcplan/instance.py` | Assets, workers, arcs, durations; JSON input and output | 3.2-3.4 |
| `pqcplan/preprocess.py` | Clusters, precedences, EF/LF bounds, modes (individual and teams) | 3.3, 3.4 |
| `pqcplan/model.py` | CP-SAT model with extensions A (proxies) and B (learning) | 3.6-3.8, 4.6 |
| `pqcplan/baselines.py` | Serial SGS, priority rules (including the EU roadmap levels and deadlines), horizon from Smith's plan, PQC Planner reimplementation | 4.1, 4.2, 6.1 |
| `pqcplan/sa.py` | Simulated annealing | 4.3 |
| `pqcplan/ga.py` | Genetic algorithm over cluster lists and modes | 4.4 |
| `pqcplan/lns.py` | Large neighbourhood search with CP-SAT subproblems | 4.5 |
| `pqcplan/validate.py` | Independent plan validator | 6 |
| `pqcplan/example.py` | Seven-asset example of Fig. 1 | 3.1 |
| `pqcplan/generator.py` | Generator of structured random instances | 5.1 |
| `pqcplan/benchmarks.py` | iMOPSE reader with random risk data | 5.1 |
| `pqcplan/gitlab.py` | Illustrative GitLab instance | 5.1, 6.1, 7.4 |
| `pqcplan/hospital.py` | Stylised hospital case (ENISA 2026 guidelines) | 5.1, 7.1-7.4 |
| `experiments/run_experiments.py` | All experiments, one subcommand per step | 6, 7 |
| `experiments/compare_pqc_planner.py` | PQC Planner on the same instances; sensitivity to phases and risk scores | 6.1 |
| `experiments/compare_methods.py` | Tuning and comparison of SA, GA, LNS, SA + LNS, SA + CP-SAT and CP-SAT (parallel runs) | 6.5 |
| `experiments/analyze_methods.py` | `results/methods_summary.md` and the convergence profiles | 6.5 |
| `experiments/analyze.py` | `results/summary.md` | 6, 7 |
| `experiments/figures.py` | Figures 1 to 4 | - |
| `experiments/reproduce.sh` | Runs everything | - |
| `data/imopse/d36/` | The 36 iMOPSE files of the d36 subset | 5.1 |
| `tests/` | 55 tests of the model, the methods, the cases and the experiments | - |

## 5. Parameters of the instance generator

Section 5.1 of the paper gives the main parameters; the full set is
`GenParams` in `pqcplan/generator.py`. The experiments use 40 assets and 5
workers (500 and 20 in the large inventories), `gamma = 1.2` and `p_proxy = 0.3`;
the rest are the defaults below. The `quality` step uses 20, 30 and 40 assets, 3 and 5
workers and `gamma` 1.0 and 1.3; it and the 500-asset instances keep the default
`p_proxy = 0.15`, which does not matter because they do not use proxies.

| Parameter | Value |
| --- | --- |
| Layers (share of assets; categories) | platforms 10% (PKI, OS/HSM); libraries 20% (cryptographic library); services 35% (TLS/web, IPsec VPN, SSH, database); applications 35% (application, code signing, e-mail) |
| Dependencies per non-platform asset | Poisson with mean 1.5 (at least one), preferential attachment to lower layers |
| Negotiable arcs | 15% |
| Strict arcs | 50% of the arcs leaving a library |
| Bilateral pairs | probability 0.08 per service or application; closed into a triangle with probability 0.15 |
| Arcs breakable by a proxy | each non-negotiable arc leaving an asset with a proxy, with probability 0.7 |
| Proxies | 30% of platforms and services; construction and retirement take 30% and 15% of the work on the asset; $\alpha_a \sim U[0.2, 0.6]$ |
| Vendor release dates | 20% of the assets, uniform between month 1 and $0.3\gamma$ times the larger of the structural and capacity bounds (roughly the first 30% of the horizon) |
| Value $V_a$ (EUR) | $10^4$, $10^5$, $10^6$, $10^7$, $10^8$ with probabilities 0.20, 0.35, 0.30, 0.12, 0.03 (Shaw, 2026, Table 1) |
| Classical disclosure rate $\lambda_a$ (per year) | 0.01, 0.05, 0.2, 0.5, 1.0 with probabilities 0.25, 0.30, 0.25, 0.15, 0.05 |
| Recordable share $h_a$ | 0, 0.1, 0.5, 0.9, 1.0 with probabilities 0.10, 0.20, 0.30, 0.25, 0.15 |
| Turnover rate $\tau_a$ (per year) | $U[0.5, 1]$ for flows (TLS, VPN, SSH, e-mail), $U[0.05, 0.3]$ otherwise |
| Confidentiality lifetime $L_a$ (years) | by category, from 1 (TLS) to 30 (databases) |
| Key-exchange vulnerability | 90% of the assets |
| Signature risk | 80% of the signature categories (PKI, OS/HSM, SSH, code signing), 5% of the rest; $\omega_a = V_a \cdot U[0.05, 0.3]$ |
| Classical criticality | $\lambda_a V_a$ |
| Effort per layer (person-months) | platforms 4, libraries 3, services 2, applications 1.5, times lognormal noise $LN(0, 0.5)$ |
| Worker efficiency per category | expert $U[1.5, 2]$, competent 1, novice $U[0.5, 0.8]$, with probabilities 0.2, 0.5, 0.3; 40% of the worker-category pairs not qualified; each worker is expert in at least one category and every category has a qualified worker |
| Duration | $\lceil$ effort / efficiency $\times LN(0, 0.2) \rceil$ periods |
| Teams | at most 2 members, $\varphi_2 = 1.2$, formed from the 6 fastest qualified workers, 5 fastest teams per asset |
| Learning factor $\theta_c$ | 0.75 in the variants with learning (GitLab and hospital); the generator also draws $U[0.6, 0.85]$ per category, which no experiment of the paper uses |
| Periods, discount, CRQC scenario | months, $\delta = 3\%$, equal-weight mixture; the plan starts half a year after the expert survey |
| Horizon | $T = \lceil \gamma M \rceil$, $M$ the end of the plan of Smith's rule |

## 6. Other settings of the experiments

| Experiment | Setting |
| --- | --- |
| iMOPSE | durations rescaled so that the median task takes 2 months; one individual mode per qualified resource; precedences as strict U arcs; no vendor dates or proxies; risk drawn with the bands of $V$, $\lambda$ and $h$ of the generator, $\tau \sim U[0.05, 1]$, $L \in \{1, 2, 5, 10, 20, 30\}$ years, 20% of the tasks with signature risk |
| Misestimated parameters (`error`) | with error width $s$: $V$ and $\lambda$ multiplied by a factor in $[2^{-s}, 2^{s}]$, $L$ in $[1.5^{-s}, 1.5^{s}]$, $\tau$ in $[3^{-s}, 3^{s}]$ (log-uniform), $h \pm 0.1s$; a random CRQC scenario and a discount rate in $[0\%, 7\%]$; classical criticality with the same error |
| Disrupted execution (`execution`) | durations $\times U[1, 1 + 2s]$ per asset; vendor dates $+ U\{0, \dots, 12s\}$ months; replanning with 15 s of SA from the best of the rules and the executed plan of the model |
| Proxies (`proxy`) | the model with proxies also starts from the plan of the model without them, which remains feasible |
| Training (`training`) | breadth: a new category with efficiency 0.6; depth: efficiency + 0.5 in a mastered category, up to 1.8 |
| PQC Planner (`pqc_planner`) | 4 phases, each a quarter of the horizon; risk growth $e^{0.5(j-1)}$ and the effort factors of its Table I; capacity per phase; if the requirement of one asset per category in the first phase is infeasible, it is dropped. Sensitivity: capacity checked cumulatively over the first phases, and growth and learning rescaled to the number of phases |

## 7. Semantics implemented by the code

- Each asset has a start of work `s`, an end of work `e` and a switch-over
  `c >= e`. Cost, clusters, change windows, deadlines and the horizon T refer to `c`.
- Non-strict U arc (a, b): `c_a <= c_b`. Strict: also `e_a <= s_b`.
- Cluster: the same `c` for all its members; each one is prepared separately.
  Clusters are computed without the arcs that a proxy can break.
- Extension A: with a proxy on a, the end of the proxy replaces `c_a` on the
  breakable arcs.
- Extension B: learning at category level; the learnt variant of a mode needs
  another asset of the same category to have finished its work, and is created
  only when it is shorter.
- Ablation without specific workers (Section 6.2): every worker takes the mean time of the
  qualified ones; when the migration then no longer fits in T, the horizon of
  that simplified instance is widened as the generator sets it (3 of the 25
  instances).
- Disrupted execution (Section 6.3): the horizon is widened so that no plan is truncated.
- The plan of the model is also reported compacted (`model_sgs`, Section 6.3): executed with
  the SGS in its switch-over order, without the idle periods that CP-SAT may
  leave before switch-overs that cost nothing.

## 8. Note on CP-SAT

With OR-Tools 9.15, the usual encoding of modes (several optional intervals
that share the start and end variables of the asset) made the CP-SAT presolve
declare non-optimal solutions optimal; the independent validator detected it.
The code gives each optional interval its own start variable, linked to that of
the asset only when its mode is active (`mode_encoding="separate"`, the default).
The cost tables are scaled to integers with a resolution of $10^{-6}$ of the total
exposure, so optimality is proven for the rounded tables; the reported exposure
is always evaluated with the exact ones.

## 9. Limitations

- GitLab and the hospital are illustrations with assumed parameters, not
  validations; the hospital follows the ENISA procurement guidelines, but its
  values, vendor dates, efforts and team are assumptions.
- The monetary values are illustrative. Since the delay cost is linear in them,
  a common scale factor changes neither the plans nor the relative reductions.
- The risk parameters of the generated instances and of iMOPSE follow the
  bands of Shaw (2026), which are themselves assumptions.
- The iMOPSE instances D1-D6 come from real project plans and have fewer tasks
  than the other instances of their family.
- The SGS treats the bilateral arcs that a proxy can break conservatively, as
  couplings; CP-SAT does break them.
- The large inventories (100 to 1,000 assets) use SA + LNS without CP-SAT; the
  initial temperature of the SA is calibrated only with neighbours that meet the
  deadline (`--calib-feasible`).

## Data

iMOPSE (Myszkowski et al.), https://github.com/imopse/iMOPSE,
`configurations/problems/MSRCPSP`, subset d36.

## Licence and citation

MIT licence (see `LICENSE`). If you use this code, please cite the paper
(`CITATION.cff`).
