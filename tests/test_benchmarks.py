"""iMOPSE reader on a small file with the format of the benchmark."""
from pathlib import Path

from pqcplan.benchmarks import imopse_to_instance, read_imopse_def
from pqcplan.model import solve
from pqcplan.preprocess import prepare
from pqcplan.validate import check

DATA = Path(__file__).parent / "data"
D36 = Path(__file__).resolve().parents[1] / "data" / "imopse" / "d36"


def test_read_imopse():
    d = read_imopse_def(DATA / "example.def")
    assert d["resources"][1] == {0: 2, 1: 1} and d["resources"][2] == {1: 3}
    assert d["tasks"][4] == {"dur": 25, "skill": 0, "level": 2, "preds": [2, 3]}


def test_imopse_instance_solves():
    inst = imopse_to_instance(DATA / "example.def", seed=0)
    assert not inst.validate()
    assert set(inst.qualified("t2")) == {"r2"}          # Q1 level 2: only resource 2
    P = prepare(inst)
    r = solve(P, time_limit=10, num_workers=2, presolve=False)
    assert r.status == "OPTIMAL" and check(P, r) == []


def test_d36_subset_is_complete():
    files = sorted(D36.glob("*.def"))
    assert len(files) == 36
    for f in files:
        n = len(read_imopse_def(f)["tasks"])
        if "_D" in f.stem:      # real projects: summary tasks were removed by the benchmark
            assert n < int(f.stem.split("_")[0])
        else:
            assert n == int(f.stem.split("_")[0])
