"""Native term controls and the exact symmetric decomposition of two ensembles."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def suite(monkeypatch):

    pytest.importorskip("molpy")
    here = Path(__file__).resolve()
    src = here.parents[3] / "benchmarks/general_ff"
    for k in (
        "scaling",
        "routed",
        "interactions",
        "amoeba",
        "transfer",
        "response",
        "penetration",
        "periodic",
        "matched",
        "medium",
        "",
    ):
        monkeypatch.syspath_prepend(str(src / k))
    monkeypatch.syspath_prepend(str(here.parent))

    return tuple(importlib.import_module("water_terms." + m) for m in ("cases", "aggregate"))


def test_zero_out_only_higher_local_moments(suite):
    cases, _ = suite
    text = (
        "".join(f"multipole {i} 2 3 0.5\n 1 2 3\n 4\n 5 6\n 7 8 9\n" for i in range(1, 4))
        + "polarize 1 1 1\n"
    )
    assert cases.reduce_moments(text, 2) == text
    d = cases.reduce_moments(text, 1)
    assert d.count(" 1 2 3\n") == 3 and d.count(" 0 0 0\n") == 3
    q = cases.reduce_moments(text, 0)
    assert q.count(" 0 0 0\n") == 6 and q.endswith("polarize 1 1 1\n") and q.count("0.5") == 3
    with pytest.raises(ValueError):
        cases.reduce_moments(text.replace(" 5 6\n", " 5\n"), 0)


def test_native_variants_closed_and_negative_control(suite):
    c, _ = suite

    def obs(name):
        radial = 1.0 if name[1] == "P" or name in ("P0", "P1") else 0.0
        induced = -2.0 if name.startswith("P") else 0.0
        v = radial + induced
        return dict(
            energy=v,
            pressure=v,
            force=np.array([v, 0.0, 0.0]),
            permanent=0.0,
            induction=induced,
            radial=radial,
            kinetic=0.0,
        )

    data = {k: obs(k) for k in c.VARIANTS}
    assert c.validate(data, {"SS": obs("SS")})["closure"] == [0.0, 0.0, 0.0]
    data["PS"]["force"][2] = 0.01
    with pytest.raises(ValueError):
        c.validate(data, {"SS": obs("SS")})


def test_same_geometry_term_effects_and_sample_shift(suite):
    _, a = suite
    v = dict(SS=2.0, SP=6.0, PS=-5.0, PP=-1.0, S0=1.0, S1=1.5, P0=0.25, P1=0.125)
    s = dict(v, control=2.0, kinetic=3.0, full=5.0)
    p = dict({k: x + 2 for k, x in v.items()}, control=1.0, kinetic=4.0, full=5.1)
    x = a.decomposition(dict(S=s, P=p))["contributions"]
    assert (x["field"], x["table"], x["structure"], x["kinetic"]) == (-7.0, 4.0, 2.0, 1.0)
    assert x["closure_error"] == x["rescore_error"] == x["observed"] == 0
    assert x["sampling_error"] == pytest.approx(-0.1)
    with pytest.raises(ValueError):
        a.decomposition(dict(S=s, P=dict(p, SP=8.1)))
