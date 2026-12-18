"""Static controls for exporting rigid molecules on a native periodic cell."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for d in (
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
        monkeypatch.syspath_prepend(str(src / d))
    pytest.importorskip("torch")

    pytest.importorskip("molpy")
    return importlib.import_module


def test_periodic_cutoff_and_self_pairs(api):
    fixture = api("extended_box.fixtures")
    legacy = api("rank_box.export")
    new = fixture.export
    for name, values in (("methanol", (0, 0)), ("ethanol", (0, 3)), ("butane", (9, 27))):
        r = fixture.sample(name, "P2")
        _, items, elements, velocity = new.decode(r)
        assert elements == ([1, 6, 8]) and len(items) == 2
        assert (velocity[:2] == r["velocity_A_fs"][name][0]).all()
        smiles = items[name][0]
        row = dict(new.parse(smiles), smiles=smiles)
        assert tuple(int(m.sum()) for m in new.within(row)) == values
        r.pop(new.VELOCITY)
        assert new.decode(r)[3] is None
        if name == "methanol":
            legacy.decode(r)
        else:
            with pytest.raises(ValueError, match="diameter"):
                legacy.decode(r)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"box_A": 24.0},
        {"box_A": 32.0001},
        {"box_A": True},
        {"box_A": float("nan")},
        {"steps": 4097},
        {"steps": 21, "save_every": 4},
        {"steps": False},
        {"short_range": "30A"},
        {"short_range": "off"},
        {"penetration": False},
        {"permanent_rank": 1},
        {"permanent_rank": 0, "polarization": False},
        {"permanent_rank": True},
        {"polarization": 0},
        {"velocity_A_fs": {}},
        {"foo": 17},
    ],
)
def test_reject_invalid_settings(api, kwargs):
    f = api("extended_box.fixtures")
    with pytest.raises(ValueError):
        f.export.decode(dict(f.sample("ethanol", "P2"), **kwargs))


def test_invalid_copy_or_velocity(api):
    f = api("extended_box.fixtures")
    q = f.sample("ether", "P1")
    q["templates"][0]["copies"][1][0][0] += 0.02
    with pytest.raises(ValueError, match="proper rotation"):
        f.export.decode(q)
    for bad in ([1.0, 2.0], [1.0, 2.0, float("nan")], [True, 0.0, 0.0]):
        q = f.sample("butane", "P0")
        q["velocity_A_fs"]["water"][0] = bad
        with pytest.raises(ValueError):
            f.export.decode(q)
    q = f.sample("butane", "P1")
    q["templates"][0]["copies"][1] = q["templates"][0]["copies"][0]
    with pytest.raises(ValueError, match="too close"):
        f.export.decode(q)


def test_vacuum_polarization_identity_and_force(api):
    """With the reciprocal sum off, a distinct P-field still changes the work."""
    torch = api("torch")
    check = api("extended_box.reference")
    finite = api("rank_cluster.validation")

    def tf(a):
        return torch.as_tensor(a, dtype=torch.double)

    x = tf([[0, 0, 0], [3.4, 0, 0.1], [0.2, 2.8, -0.2], [3.7, 3.4, 1]]).requires_grad_(True)
    p = tf([1, 1, 2, 2])
    inside = (p[None, :] == p[:, None]).double()
    far = torch.zeros_like(inside)
    far[0, 1] = far[1, 0] = 1.0
    q = tf([-0.12, 0.12, 0.23, -0.23])
    alpha = tf([1.1, 0.98, 0.7, 1.4])
    m = tf(np.arange(12).reshape(4, 3) / 400)
    t = torch.diag(tf([0.009, 0.002, -0.011]))[None].repeat(4, 1, 1)
    e, zero, shift, direct, work = check.electrostatic(
        x, q, m, t, 100.0, alpha, inside, far, 0.0, x.new_zeros((1, 3)), x.new_zeros(1)
    )
    cross = ~inside.bool()
    active = cross | far.bool()
    i, j = torch.triu(active, diagonal=1).nonzero(as_tuple=True)
    fixed = check.moments.permanent(x[None], q, m[None], t[None], i, j)
    polarized, _ = finite.response(x[None], q, m[None], t[None], alpha, cross, active)
    ref = check.ELECTRIC * torch.cat([fixed, polarized])
    torch.testing.assert_close(ref, e, atol=1e-11, rtol=0.0)
    (grad,) = torch.autograd.grad((ref - e).sum(), x)
    assert grad.abs().max().item() < 1e-11
    assert abs(zero.item()) > 1e-5 and abs(shift.item()) > 1e-5
    assert not torch.equal(direct[1], work[1])


def test_verify_interrupted_overlap(api, tmp_path):
    mod = api("rank_water.overlap")
    rows = [(" ".join([str(n * 64)] + ["0.0"] * 16) + "\n").encode() for n in range(1025)]
    fresh = b"".join(rows)
    older = b"".join(rows[:7])
    assert mod.same_rows(older, fresh, True)["through"] == 384
    with pytest.raises(ValueError):
        mod.same_rows(older, b"".join(rows[:20]), True)
    with pytest.raises(ValueError):
        mod.same_rows(older.replace(b"0.0", b"0.1", 1), fresh, True)
    with pytest.raises(ValueError):
        mod.same_rows(older + b"WARNING: ignored\n", fresh, False)
    record = b"ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n" + b"line\n" * 6
    a, b = tmp_path / "old", tmp_path / "new"
    a.write_bytes(record)
    b.write_bytes(record[:15])
    assert mod.same_dump(a, b, 256, 1, False)["checked"] == 15
    with pytest.raises(ValueError):
        mod.same_dump(a, b, 256, 1, True)
    b.write_bytes(record + b"ITEM")
    assert mod.same_dump(a, b, 256, 1, True)["frames"] == 1


def test_shell_development_statistics(api):
    report = api("shell_contact.score")
    col = report.coupling.METHODS
    errors = np.zeros((6, len(col)))
    errors[:, col.index("quad_cloud")] = [1.0, 3.0, 2.0, 2.0, 2.0, 5.0]
    result = report.stats(errors, np.array([0, 0, 1, 1, 1, 2]))
    assert result["scores"]["quad_cloud"]["mae"] == 3.0
    assert result["contrasts"]["quad_cloud-quad"]["delta"] == 3.0
    assert result["contrasts"]["quad_cloud-quad"]["better"] == 0.0
    fake = {"shells": {"grid": (np.ones(1), np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]]))}}
    x, y = report.coupling.components(fake, np.array([[0.0, 2.0, 1.0e3]]), "grid")
    assert x[0, 0] == y[0, 0] == 3.0
    assert 0 < x[0, 1] < y[0, 1] < 3.0
    assert x[0, -1] == y[0, -1] == 0.0
