"""Large neighbourhood search: valid plans, never worse than the start, and
correct handling of proxies, learning and deadlines."""
from pqcplan import gitlab
from pqcplan.baselines import smith
from pqcplan.generator import GenParams, generate
from pqcplan.lns import large_neighbourhood_search
from pqcplan.model import build_model, evaluate, hint_values, set_hint, solve
from pqcplan.preprocess import prepare
from pqcplan.validate import check


def test_lns_valid_and_not_worse_than_start():
    P = prepare(generate(GenParams(n=30, n_workers=4, gamma=1.2, seed=4)))
    start = smith(P)
    r = large_neighbourhood_search(P, start, time_limit=4, seed=0, num_workers=1, size0=10)
    assert r.status == "FEASIBLE" and check(P, r) == []
    assert r.exposure <= start.exposure + 1e-6
    assert r.info["iterations"] >= 1
    assert abs(r.exposure - evaluate(P, r.plans)) < 1e-6


def test_lns_with_proxies_and_learning():
    for proxy, learning in ((True, False), (False, True), (True, True)):
        P = prepare(gitlab.build(), use_proxy=proxy, use_learning=learning)
        start = smith(P)
        r = large_neighbourhood_search(P, start, time_limit=3, seed=1, num_workers=1, size0=6)
        assert check(P, r) == [], (proxy, learning)
        assert r.exposure <= start.exposure + 1e-6


def test_lns_reaches_optimum_on_small_instance():
    P = prepare(generate(GenParams(n=12, n_workers=3, gamma=1.3, seed=0)))
    opt = solve(P, time_limit=20, num_workers=1)
    r = large_neighbourhood_search(P, smith(P), time_limit=20, seed=0, num_workers=1, size0=12)
    assert opt.status == "OPTIMAL"
    assert r.info["proven_optimal"]
    assert r.exposure <= opt.exposure * (1 + 1e-4)


def test_complete_hint_is_feasible():
    """The complete hint of a feasible plan is accepted by CP-SAT as a solution."""
    from ortools.sat.python import cp_model
    P = prepare(generate(GenParams(n=20, n_workers=4, gamma=1.2, seed=3)))
    start = smith(P)
    ctx = build_model(P)
    set_hint(ctx.m, hint_values(ctx, start))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 5
    solver.parameters.num_search_workers = 1
    solver.parameters.fix_variables_to_their_hinted_value = True
    assert solver.Solve(ctx.m) in (cp_model.OPTIMAL, cp_model.FEASIBLE)


def test_ga_valid_not_worse_and_evaluation_limit():
    from pqcplan.baselines import lft
    from pqcplan.ga import genetic_algorithm
    P = prepare(generate(GenParams(n=30, n_workers=4, gamma=1.2, seed=6)))
    rules = [smith(P), lft(P)]
    start = min(rules, key=lambda s: s.exposure)
    r = genetic_algorithm(P, time_limit=30, seed=0, inits=rules, pop_size=20, max_evals=800)
    assert r.status == "FEASIBLE" and check(P, r) == []
    assert r.exposure <= start.exposure + 1e-6
    assert 790 <= r.info["evaluations"] <= 820 and r.seconds < 30


def test_ga_with_proxies():
    from pqcplan.ga import genetic_algorithm
    P = prepare(gitlab.build(), use_proxy=True, use_learning=True)
    start = smith(P)
    r = genetic_algorithm(P, time_limit=3, seed=2, inits=[start], pop_size=10)
    assert check(P, r) == [] and r.exposure <= start.exposure + 1e-6


def test_sa_evaluation_limit():
    from pqcplan.sa import simulated_annealing
    P = prepare(generate(GenParams(n=30, n_workers=4, gamma=1.2, seed=6)))
    r = simulated_annealing(P, time_limit=30, seed=0, init=smith(P), max_evals=500)
    assert r.info["evaluations"] <= 501 and r.seconds < 30 and check(P, r) == []


def test_roadmap_levels_rule_and_deadlines():
    import copy
    from pqcplan.baselines import eu_roadmap, roadmap_deadlines, roadmap_level
    inst = generate(GenParams(n=20, n_workers=4, gamma=1.2, seed=1))
    a0 = inst.assets[0]
    cases = [(dict(kem_vulnerable=True, V=1.0, L=12.0), 3),      # long-term confidentiality
             (dict(kem_vulnerable=True, V=1.0, L=3.0), 2),       # confidentiality
             (dict(kem_vulnerable=False, V=1.0, L=12.0, sig_vulnerable=True, omega=0.0), 1)]
    for fields, level in cases:
        i2 = copy.deepcopy(inst)
        for k, v in fields.items():
            setattr(i2.assets[0], k, v)
        assert roadmap_level(prepare(i2), a0.id) == level, fields
    P = prepare(inst)
    r = eu_roadmap(P)
    assert r.method == "roadmap" and check(P, r) == []
    # deadlines: high risk by the end of 2030, medium risk by the end of 2035, low risk none
    d = roadmap_deadlines(P, 2027.0)
    for a, v in d.items():
        assert v == (48 if roadmap_level(P, a) == 3 else 108)
    assert all(roadmap_level(P, a) == 1 for a in P.ids if a not in d)
