"""Experiments of Sections 6.2-6.4 and 7.1-7.3: executing a plan on other data, the
simplified models of the ablation, the variants of PQC Planner, the start without
rules and the training of the hospital staff."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from pqcplan.baselines import _EAF, _eaf_at, criticality_only, from_plan, pqc_planner, random_plan, smith
from pqcplan.generator import GenParams, generate
from pqcplan.model import solve
from pqcplan.preprocess import prepare
from pqcplan.validate import check

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import run_experiments as R  # noqa: E402


@pytest.mark.parametrize("seed", [0, 1])
def test_left_shift_keeps_or_lowers_exposure(seed):
    """Executing a plan on its own instance, in its switch-over order and with its
    teams, gives a valid plan; in these small instances it is not worse. (In general
    it can be: a cluster that starts early but switches over late is scheduled after
    the clusters that switch over before it; see the ablation in analyze.py.)"""
    P = prepare(generate(GenParams(n=15, n_workers=3, seed=seed)))
    for sch in (solve(P, time_limit=20, num_workers=2, presolve=False), smith(P), criticality_only(P)):
        ex = from_plan(P, sch.plans, "x")
        assert check(P, ex) == []
        assert ex.exposure <= sch.exposure * (1 + 1e-9)


@pytest.mark.parametrize("kind", R.DISRUPTIONS)
def test_execution_on_disrupted_data_is_valid(kind):
    inst = generate(GenParams(n=20, n_workers=4, seed=2, p_release=0.5))
    P = prepare(inst)
    plan = smith(P)
    rng = np.random.default_rng(0)
    real = R.disrupt(inst, rng, kind, 1.0)
    Pr = prepare(real)
    assert not Pr.issues
    ex = from_plan(Pr, plan.plans, "x")
    assert ex.status == "FEASIBLE" and check(Pr, ex) == []
    if kind != "vendors":
        assert any(real.durations[w][a] > inst.durations[w][a]
                   for w in inst.durations for a in inst.durations[w])
    if kind != "durations":
        assert any(b.release > a.release for a, b in zip(inst.assets, real.assets))


@pytest.mark.parametrize("make", [R._no_skills, R._no_dependencies, R._no_vendor_dates])
def test_simplified_models_execute_on_the_full_instance(make):
    inst = generate(GenParams(n=15, n_workers=3, seed=1, p_release=0.4))
    P = prepare(inst)
    Pv = prepare(make(inst))
    ex = from_plan(P, smith(Pv).plans, "x", keep_modes=make is not R._no_skills)
    assert ex.plans and check(P, ex) == [] or ex.status == "EXCEEDS_T"


def test_linear_cost_is_linear_and_leaves_the_original_untouched():
    P = prepare(generate(GenParams(n=10, n_workers=3, seed=0)))
    G0 = {a: P.G(a).copy() for a in P.ids}
    Pl = R._linear_cost(P, {a: 2.0 for a in P.ids})
    a = P.ids[0]
    assert np.allclose(np.diff(Pl.G(a)), 2.0)
    assert all(np.array_equal(P.G(x), G0[x]) for x in P.ids)


def test_eaf_reproduces_table_with_four_phases():
    assert [_eaf_at(j) for j in range(4)] == pytest.approx(_EAF)
    assert _eaf_at(2.5) < _EAF[2] and _eaf_at(2.5) > _EAF[3]


@pytest.mark.parametrize("q,capacity", [(4, "phase"), (8, "cumulative"), (0, "cumulative")])
def test_pqc_planner_variants_give_valid_plans(q, capacity):
    inst = generate(GenParams(n=20, n_workers=4, seed=3))
    P = prepare(inst)
    scores = {a.id: a.classical_criticality for a in inst.assets}
    for sc in (None, scores):
        s = pqc_planner(P, n_phases=q or inst.T, growth=0.5 * 4 / (q or inst.T), scores=sc, capacity=capacity)
        assert s.plans
        assert [v for v in check(P, s) if "> T=" not in v] == []


def test_random_plan_is_valid_and_depends_on_the_seed():
    P = prepare(generate(GenParams(n=20, n_workers=4, seed=5)))
    a, b = random_plan(P, 0), random_plan(P, 1)
    assert check(P, a) == [] or a.status == "EXCEEDS_T"
    assert {k: v.cutover for k, v in a.plans.items()} != {k: v.cutover for k, v in b.plans.items()}


def test_training_adds_a_skill_and_keeps_the_rest():
    base = R._hospital(4)
    new = R._hospital_skill(4, "sys", "clinical", 0.6)
    clin = [a for a, p in R.hospital.PARAMS.items() if p[1] == "clinical"]
    assert all(a not in base.durations["sys"] for a in clin)
    assert all(a in new.durations["sys"] for a in clin)
    assert new.T == base.T
    assert {w: d for w, d in new.durations.items() if w != "sys"} == \
        {w: d for w, d in base.durations.items() if w != "sys"}


def test_training_durations_follow_the_efficiency():
    """New skill (breadth) and higher efficiency (depth): t = ceil(E / eta), only for that category."""
    base = R._hospital(4)
    for worker, cat, eta in (("sys", "clinical", 0.6), ("integ", "clinical", 1.8)):
        new = R._hospital_skill(4, worker, cat, eta)
        for aid, p in R.hospital.PARAMS.items():
            if p[1] == cat:
                assert new.durations[worker][aid] == max(1, math.ceil(p[2] / eta))
            else:
                assert new.durations[worker].get(aid) == base.durations[worker].get(aid)
    deeper = R._hospital_skill(4, "integ", "clinical", 1.8)
    assert all(deeper.durations["integ"][a] <= base.durations["integ"][a] for a in base.durations["integ"])
    assert set(deeper.durations["integ"]) == set(base.durations["integ"])


def test_training_never_increases_the_optimal_exposure():
    """Training only adds options: with both optima proven, the exposure cannot grow."""
    ref = solve(prepare(R._hospital(4)), time_limit=60, num_workers=4)
    assert ref.status == "OPTIMAL"
    for worker, cat, eta in (("sys", "clinical", 0.6), ("integ", "clinical", 1.8)):
        P = prepare(R._hospital_skill(4, worker, cat, eta))
        new = solve(P, time_limit=60, num_workers=4, hint=from_plan(P, ref.plans, "reference"))
        assert check(P, new) == []
        if new.status == "OPTIMAL":
            assert new.exposure <= ref.exposure * (1 + 1e-6)


def test_no_skills_widens_the_horizon_only_when_needed():
    """With mean durations the migration may not fit in T (seed 16): the simplified
    instance gets a longer horizon, its plan exists and executes on the real one."""
    for seed, widened in ((0, False), (16, True)):
        inst = generate(GenParams(n=40, n_workers=5, gamma=1.2, p_proxy=0.3, seed=seed))
        v = R._no_skills(inst)
        assert (v.T > inst.T) == widened and v.T >= inst.T
        Pv = prepare(v)
        s = smith(Pv)
        assert s.status == "FEASIBLE"
        P = prepare(inst)
        ex = from_plan(P, s.plans, "x", keep_modes=False)
        assert ex.plans and [x for x in check(P, ex) if "> T=" not in x] == []
