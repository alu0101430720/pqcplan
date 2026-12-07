"""Illustrative example (Fig. 1) and hospital case (Section 7)."""
from pqcplan import example, hospital
from pqcplan.baselines import criticality_only
from pqcplan.model import solve
from pqcplan.preprocess import prepare
from pqcplan.validate import check


def test_example_optimum_beats_criticality():
    inst = example.build()
    P = prepare(inst)
    crit = criticality_only(P)
    opt = solve(P, time_limit=30, num_workers=1)
    assert opt.status == "OPTIMAL" and check(P, opt) == []
    assert opt.exposure < crit.exposure


def test_hospital_structure():
    inst = hospital.build()
    assert len(inst.assets) == 34 and len(inst.arcs) == 51 and len(inst.workers) == 9
    assert not inst.validate()
    P = prepare(inst, costs=False)
    assert not P.issues
