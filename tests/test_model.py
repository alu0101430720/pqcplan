"""The model returns valid plans and behaves as a relaxation where it should."""
import itertools

import pytest

from pqcplan.baselines import criticality_only, pqc_planner, smith
from pqcplan.generator import GenParams, generate
from pqcplan.model import solve
from pqcplan.preprocess import prepare
from pqcplan.validate import check

TL = 30


def opt(P, **kw):
    r = solve(P, time_limit=TL, num_workers=4, presolve=False, **kw)
    assert r.status == "OPTIMAL", r.status
    assert check(P, r) == []
    return r


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_plans_are_valid_and_extensions_relax(seed):
    inst = generate(GenParams(n=15, n_workers=3, seed=seed, p_proxy=0.4, p_bilateral=0.15))
    base = opt(prepare(inst))
    for up, ul in [(True, False), (False, True), (True, True)]:
        r = opt(prepare(inst, use_proxy=up, use_learning=ul))
        # Proxies and learning only add options: they never worsen the optimum.
        assert r.exposure <= base.exposure * (1 + 1e-6)


@pytest.mark.parametrize("seed", [0, 1])
def test_cpsat_not_worse_than_feasible_references(seed):
    inst = generate(GenParams(n=15, n_workers=3, seed=seed))
    P = prepare(inst)
    cp = opt(P)
    for ref in (smith(P), criticality_only(P), pqc_planner(P)):
        assert ref.plans
        if ref.status == "FEASIBLE":
            assert check(P, ref) == []
            assert cp.exposure <= ref.exposure * (1 + 1e-6)


def test_windows_and_releases_are_respected():
    inst = generate(GenParams(n=12, n_workers=3, seed=3, window_every=3, p_release=0.5))
    P = prepare(inst)
    r = opt(P)
    assert all(pl.cutover % 3 == 0 for pl in r.plans.values())


def test_lexicographic_keeps_exposure():
    inst = generate(GenParams(n=12, n_workers=3, seed=4))
    P = prepare(inst)
    a = opt(P)
    b = solve(P, time_limit=TL, num_workers=4, presolve=False, lexicographic=True)
    assert check(P, b) == []
    assert b.exposure <= a.exposure * (1 + 1e-6) and b.makespan <= a.makespan
