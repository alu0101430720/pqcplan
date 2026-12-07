"""Simulated annealing, LFT rule, forced modes and T from Smith's plan."""
from pqcplan.baselines import lft, serial_sgs, smith, smith_horizon
from pqcplan.generator import GenParams, generate
from pqcplan.preprocess import prepare
from pqcplan.sa import simulated_annealing
from pqcplan.validate import check


def _inst(seed=0, gamma=1.0):
    return generate(GenParams(n=20, n_workers=4, gamma=gamma, seed=seed))


def test_T_from_smith_is_fixed_point():
    for g in (1.0, 1.3):
        inst = _inst(gamma=g)
        s = smith(prepare(inst))
        assert s.status == "FEASIBLE" and s.makespan <= inst.T
        T, M = smith_horizon(inst, g)
        assert T == inst.T


def test_lft_and_forced_modes_valid():
    P = prepare(_inst(1))
    assert check(P, lft(P)) == []
    a = next(a for a in P.ids if len(P.modes[a]) > 1)
    force = {a: len(P.modes[a]) - 1}
    pos = {k: k for k in range(len(P.clusters))}
    s = serial_sgs(P, lambda k: pos[k], "forced", force_modes=force)
    assert check(P, s) == []
    if s.status == "FEASIBLE":          # the forced mode is kept if it fits the load
        assert tuple(s.plans[a].team) == tuple(P.modes[a][-1].team)


def test_sa_valid_and_not_worse_than_start():
    P = prepare(_inst(2))
    start = smith(P)
    r = simulated_annealing(P, time_limit=2, seed=0, init=start, checkpoints=(1,))
    assert r.status == "FEASIBLE" and check(P, r) == []
    assert r.exposure <= start.exposure + 1e-6
    assert 1 in r.info["checkpoints"] and r.info["evaluations"] > 10


def test_retirement_is_left_shifted_and_valid():
    from pqcplan import gitlab
    from pqcplan.model import solve, tidy_retirement
    P = prepare(gitlab.build(), use_proxy=True, use_learning=False)
    plan = solve(P, time_limit=20, num_workers=1, hint=smith(P))
    assert check(P, plan) == []
    assert any(pl.proxy for pl in plan.plans.values())
    assert tidy_retirement(P, plan.plans) == 0          # nothing left to move forward
