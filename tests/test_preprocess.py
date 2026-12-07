from pqcplan.instance import Arc, Asset, Instance, Worker
from pqcplan.preprocess import prepare


def tiny(arcs, T=12, **asset_kw):
    assets = [Asset(x, x, "c", V=1e5, tau=0.5, h=0.5, L=5, lam=0.05, **asset_kw.get(x, {}))
              for x in "abcd"]
    workers = [Worker("w1", "w1"), Worker("w2", "w2")]
    dur = {"w1": {x: 2 for x in "abcd"}, "w2": {x: 3 for x in "abcd"}}
    return Instance("tiny", assets, workers, arcs, dur, T=T, kappa_max=1)


def test_bilateral_and_cycles_form_clusters():
    P = prepare(tiny([Arc("a", "b", "B"), Arc("c", "d", "U"), Arc("d", "c", "U")]), costs=False)
    groups = sorted(sorted(c) for c in P.clusters)
    assert groups == [["a", "b"], ["c", "d"]]


def test_negotiable_arcs_are_ignored():
    P = prepare(tiny([Arc("a", "b", "N")]), costs=False)
    assert len(P.clusters) == 4 and not P.precs


def test_strict_chain_bounds():
    P = prepare(tiny([Arc("a", "b", "U", strict=True), Arc("b", "c", "U", strict=True)]), costs=False)
    assert (P.EFw["a"], P.EFw["b"], P.EFw["c"]) == (2, 4, 6)
    assert P.LFw["c"] == 12 and P.LFw["b"] == 10 and P.LFw["a"] == 8
    assert P.lb_struct == 6 and P.depth == 3


def test_release_and_windows():
    inst = tiny([], a={"release": 5}, b={"windows": [6, 12]})
    P = prepare(inst, costs=False)
    assert P.EFw["a"] == 7 and P.end_domain["a"][0] == 7
    assert P.end_domain["b"] == [6, 12]


def test_infeasible_horizon_is_detected():
    P = prepare(tiny([Arc("a", "b", "U", strict=True), Arc("b", "c", "U", strict=True)], T=5),
                costs=False)
    assert P.issues


def test_strict_arc_inside_cluster_is_kept_as_work_precedence():
    P = prepare(tiny([Arc("a", "b", "B"), Arc("a", "b", "U", strict=True)]), costs=False)
    assert any(p.src == "a" and p.dst == "b" and p.strict for p in P.precs)
    assert P.EF["a"] == P.EF["b"] == 4
