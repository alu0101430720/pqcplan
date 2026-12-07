from pqcplan import gitlab
from pqcplan.model import solve
from pqcplan.preprocess import prepare
from pqcplan.validate import check


def test_structure_matches_loebenberger():
    inst = gitlab.build()
    P = prepare(inst, costs=False)
    assert len(inst.assets) == 19
    assert len(P.clusters) == 8          # table of Fig. 5
    assert P.depth == 3                  # observed depth (Table II)
    assert not P.issues


def test_solves_with_all_extensions():
    inst = gitlab.build()
    for up, ul in [(False, False), (True, True)]:
        P = prepare(inst, use_proxy=up, use_learning=ul)
        r = solve(P, time_limit=30, num_workers=4, presolve=False)
        assert r.status in ("OPTIMAL", "FEASIBLE")
        assert check(P, r) == []
