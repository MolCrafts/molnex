"""Small regressions that need no weights, source corpus or GPU."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from axes import BISECT, LINE, NORMAL, ZX, basis, moments
from density_batches import plan
from permanent import Permanent
from predict import graph, predict, specialize
from reference import COULOMB, correct_legacy, design, oracle, physical_moments
from train import fingerprint, require_go, save_json
from verify_permanent import single_esp


def test_signed_moments():
    x = np.zeros((1, 3))
    q = np.zeros(1)
    mu, theta = physical_moments([[-1, 0, 0]], np.diag([-2.0, 1.0, 1.0])[None])
    p = np.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    a, v = design(p, x, q, mu)
    np.testing.assert_allclose(v, COULOMB * np.array([0.25, -0.25]))
    z = torch.zeros(1, dtype=torch.float64)
    total = single_esp(
        torch.from_numpy(x),
        torch.from_numpy(p),
        z,
        z[:, None],
        z[:, None] + 1,
        torch.from_numpy(mu),
        torch.from_numpy(theta),
    )
    np.testing.assert_allclose(total.numpy(), COULOMB * np.array([0.5, 0.0]))
    assert not np.allclose(-v, v)
    b, c, d = correct_legacy(a.T @ a / 2, -a.T @ v / 2, v @ v / 2, -mu.sum(0), q, x)
    np.testing.assert_allclose(b, a.T @ v / 2, atol=1e-10)
    np.testing.assert_allclose(c, v @ v / 2)
    np.testing.assert_allclose(d, mu.sum(0))


@pytest.mark.parametrize("net", [-1, 0, 1])
def test_tied_oracle(net):
    a = np.random.default_rng(4).normal(size=(25, 4))
    q = np.array([0.4, 0.4, -0.1, net - 0.7])
    p = oracle(a, a @ q, np.array([0, 0, 1, 2]), net)
    np.testing.assert_allclose(p, q, atol=1e-11)


@pytest.mark.parametrize("kind", [LINE, ZX, BISECT, NORMAL])
def test_collinear(kind):
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    rule = torch.zeros(4, 4, dtype=torch.long)
    rule[0] = torch.tensor([kind, 1, 2, 3])
    axes, mask = basis(x, rule)
    assert not mask[0, 0] and not mask[0, 3] and not mask[0, 4]
    mu, theta = moments(torch.ones(4, 5, dtype=x.dtype), axes, mask)
    (mu.sum() + theta.sum()).backward()
    assert torch.isfinite(x.grad).all()
    torch.testing.assert_close(theta[0].trace(), x.new_zeros(()), atol=1e-12, rtol=1e-12)


def test_capacity():
    sizes = np.array([[4, 3], [7, 7], [7, 7], [27, 25], [8, 9], [12, 11]])
    d = SimpleNamespace(sizes=sizes, sentinel=len(sizes))
    ids = np.arange(len(sizes))[::-1]
    slots, counts, actual, cap = plan(d, ids, 32)
    assert counts.sum() == len(ids) and (actual < cap).all()
    np.testing.assert_array_equal(slots[slots != len(ids)], ids)
    with pytest.raises(ValueError):
        plan(d, ids, 16)


def test_no_stale_signoff(tmp_path):
    config = dict(arm="e1")
    save_json(dict(key=fingerprint(config), decision="GO", evidence={}), tmp_path / "signoff.json")
    require_go(config, tmp_path)
    with pytest.raises(ValueError):
        require_go(dict(arm="e2"), tmp_path)


def test_exact_subnetwork():

    from chemistry import features, mapped_mol

    mol = mapped_mol("[H:2][O:1][H:3]")
    g = graph([8, 1, 1], features(mol))
    torch.manual_seed(137)
    model = Permanent({}).double()
    with torch.no_grad():
        model.flow[-1].weight.normal_(std=0.02)

    def forbid(*args):
        raise AssertionError("No higher-order head may run on direct path")

    model.sites.register_forward_hook(forbid)
    q = predict(model, g, None, "direct")[0]
    subset = specialize(model, [1, 8])
    torch.testing.assert_close(subset(g), q, atol=1e-12, rtol=1e-12)
    assert not any(k.startswith("sites") for k in subset.state_dict())
    assert q[1] == q[2] and q.abs().max() > 1e-5
    with pytest.raises(ValueError):
        specialize(model, [1])(g)
    with pytest.raises(ValueError):
        predict(subset, g, None, "project")


def test_request_rejections(tmp_path):

    import molpy as mp

    from native_check import fixture, rejected

    request = fixture(tmp_path)
    assert len(rejected(mp.io.read_lammps_data(tmp_path / "input.data"), request)) == 8


def test_full_style_patch_only_changes_charge_tokens():

    from overlay import patch

    data = (
        b"Title\r\n\r\n2 atoms\r\n1 bonds\r\nAtoms # full\r\n\r\n"
        b"  9 2 3  +0.4   0 1.0 4.5 # 7\r\n\t7 2 1 -0.4  7 5. 3 0 0 0\r\n"
        b"\r\nBonds\r\n\r\n1 1 9 7\r\n"
    )
    got = patch(data, {7: -0.5, 9: 0.5})
    assert got == data.replace(b"+0.4", b"0.5").replace(b"-0.4", b"-0.5")
    with pytest.raises(ValueError):
        patch(data, {7: 0.5, 10: -0.5})
    with pytest.raises(ValueError):
        patch(data.replace(b"# full", b"# atomic"), {7: -0.5, 9: 0.5})
    with pytest.raises(ValueError):
        patch(data.replace(b"1 bonds", b"2 bonds"), {7: -0.5, 9: 0.5})


def test_projection_preserves_net_and_ties():

    from chemistry import features, mapped_mol
    from predict import project

    m = mapped_mol("[H:2][O:1][H:3]")
    g = graph([8, 1, 1], features(m))
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.9273, 0.0]], dtype=torch.double
    )
    q = x.new_tensor([-0.8, 0.4, 0.4])
    params = dict(
        core=g["z"].double(),
        shell_population=(g["z"] - q)[:, None],
        shell_inverse_width=x.new_full((3, 1), 4.0),
        dipole=x.new_tensor([[0.01, 0.01, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        quadrupole=x.new_zeros(3, 3, 3),
    )
    fitted, residual = project(g, x, q, params)
    assert fitted[1] == fitted[2] and fitted.sum().abs() < 1e-10
    assert all(np.isfinite(v) and v > 0 for v in residual.values())
    torch.testing.assert_close(project(g, x + 12.0, q, params)[0], fitted, atol=1e-10, rtol=0)


def test_surface_projection_keeps_both_hands_in_the_lab_frame():
    from predict import body_frames, surface_points

    x = torch.tensor([[1, 2, 3], [3, -1, 2], [-2, 2, 0], [0, 2, -2]], dtype=torch.double)
    x -= x.mean(0)
    length = x.new_tensor([1.2, 1.4, 1.8, 1.55])
    frames = body_frames(x)
    sides = []
    for frame in frames:
        r = torch.from_numpy(frame)
        sides.append(surface_points(x @ r, length, (1.2, 2.0)) @ r.T)
    probes = surface_points(x, length, (1.2, 2.0), frames=frames)
    torch.testing.assert_close(probes, torch.cat(sides), rtol=0, atol=3e-15)
    wrong = frames.copy()
    wrong[1] = wrong[0]
    with pytest.raises(ValueError, match="Unpaired"):
        surface_points(x, length, (1.2,), frames=wrong)


def test_periodic_reference_gradient():
    pytest.importorskip("molpy")
    from periodic_check import ewald

    x = np.array([[1.0, 2.0, 3.0], [30.0, 1.0, 2.0]])
    q = np.array([1.0, -1.0])
    f = ewald(x, q, np.ones((2, 2)), 0.36, COULOMB)[1]
    dx = np.zeros_like(x)
    dx[0, 0] = 1e-5
    vals = [ewald(x + t * dx, q, np.ones((2, 2)), 0.36, COULOMB)[0] for t in (-1, 1)]
    np.testing.assert_allclose(f[0, 0], (vals[0] - vals[1]) / 2e-5, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(f[0], -f[1], rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    ("coords", "frames"),
    [
        ([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], 4),
        ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], 16),
        ([[0, 0, 0], [1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]], 24),
        ([[0, 0, 0], [1, 0, -1], [1, 0, 1], [0, 1, 0]], 4),
        ([[0, 0, 0], [1, 0, -1], [1, 0, 1.6], [0, 1, 0]], 2),
    ],
)
def test_body_projection_symmetry(coords, frames):
    from predict import body_frames, project

    x = torch.tensor(coords, dtype=torch.double)
    x -= x.mean(0)
    n = len(x)
    assert len(body_frames(x)) == frames
    g = dict(z=torch.tensor([6] + [1] * (n - 1)), equivalent=torch.arange(n))
    q = x.new_full((n,), 0.15)
    q[0] = -q[1:].sum()
    rot, _ = torch.linalg.qr(x.new_tensor([[1, 2, 3], [-4, 3, 1], [3, 0, -4]]))
    rot[:, 1] *= -1
    order = torch.arange(n - 1, -1, -1)

    def fit(y, idx):
        gg = {k: v[idx] for k, v in g.items()}
        pop = (gg["z"] - q[idx])[:, None]
        centred = y - y.mean(0)
        params = dict(
            core=gg["z"].double(),
            shell_population=pop,
            shell_inverse_width=x.new_full((n, 1), 3.0),
            dipole=0.02 * centred,
            quadrupole=x.new_zeros((n, 3, 3)),
        )
        return project(gg, y, q[idx], params, body=True)

    a, av = fit(x, torch.arange(n))
    b, bv = fit(x[order] @ rot + 2.6, order)
    torch.testing.assert_close(a[order], b, rtol=0, atol=1e-10)
    assert abs(b.sum()) < 1e-10
    np.testing.assert_allclose(list(av.values()), list(bv.values()), atol=1e-10, rtol=0)


def test_gate_and_reduced_correction():

    from chemistry import features, mapped_mol
    from ion_model import IonicPermanent

    torch.manual_seed(137)
    model = IonicPermanent({}).double()
    with torch.no_grad():
        model.correction.head[-1].weight.normal_(std=0.03)
    subset = specialize(model, [1, 6, 7, 8])
    assert subset.correction.head[0].in_features == model.correction.head[0].in_features - 8
    for smi, net in [("[H:2][O:1][H:3]", 0), ("[N+:1]([H:2])([H:3])([H:4])[H:5]", 1)]:
        mol = mapped_mol(smi)
        g = graph([a["atomic_number"] for a in mol.atoms], features(mol))
        plain = Permanent.charges(model, g, model.encoder(g))
        got = predict(model, g, None, "direct")[0]
        torch.testing.assert_close(got, subset(g), atol=1e-12, rtol=0)
        assert abs(got.sum() - net) < 1e-12
        if net == 0:
            assert torch.equal(plain, got)
        else:
            assert (plain - got).abs().max() > 1e-6
            assert torch.equal(got[1:], got[1].expand(4))


def test_template_catalogue_rejects_ambiguous_matches():

    from overlay import FULL_PROFILE
    from parameterize import expand

    # Atom rows are shuffled. Only ascending IDs within a molecule encode copy order.
    raw = b"""Water test

6 atoms
4 bonds
2 atom types
1 bond types

-1 20 xlo xhi
-1 20 ylo yhi
-1 20 zlo zhi

Masses

1 15.999
2 1.008

Atoms # full

5 18 2 0.4 11.0 0 0
1 7 1 -0.8 0 0 0
6 18 2 0.4 10 1.0 0
4 18 1 -0.8 10 0 0
3 7 2 0.4 0 1.0 0
2 7 2 0.4 1.0 0 0

Bonds

1 1 1 2
2 1 1 3
3 1 4 5
4 1 4 6
"""
    template = dict(name="water", smiles="[H:1][O:2][H:3]", reference_ids=[5, 4, 6])
    req = dict(
        profile=FULL_PROFILE,
        templates=[template],
        net_charge=0,
        mode="direct",
        atom_types={"1": 8, "2": 1},
    )
    full = expand(raw, req)
    assert [v["ids"] for v in full["components"]] == [[2, 1, 3], [5, 4, 6]]
    assert min(full["components"], key=lambda v: v["name"])["ids"] == [5, 4, 6]
    for templates, code in (
        ([], "E_TEMPLATE"),
        ([template, template], "E_AMBIGUOUS"),
        ([dict(template, reference_ids=[4, 5, 3])], "E_MAP"),
    ):
        with pytest.raises(ValueError, match=code):
            expand(raw, dict(req, templates=templates))
    with pytest.raises(ValueError, match="E_BONDS"):
        expand(raw.replace(b"4 1 4 6", b"4 1 4 3"), req)


def test_only_verified_interactions_are_exported():

    from overlay import FULL_PROFILE
    from parameterize import fixed_charge_request
    from specialize import requested_elements

    flags = dict(permanent_rank=0, penetration=False, polarization=False)
    plain = dict(
        profile=FULL_PROFILE,
        mode="direct",
        net_charge=0,
        atom_types={"1": 8, "2": 1, "3": 8},
        templates=[],
    )
    req = dict(plain, interactions=["electrostatics"], electrostatics=flags)
    assert fixed_charge_request(plain) == fixed_charge_request(req) == plain
    assert requested_elements(req) == [1, 8]
    assert req["electrostatics"] == flags
    with pytest.raises(ValueError, match="E_INTERACTIONS"):
        fixed_charge_request(dict(req, interactions=["electrostatics", "dispersion"]))
    for invalid in (
        dict(permanent_rank=0),
        dict(flags, permanent_rank=1),
        dict(flags, permanent_rank=False),
        dict(flags, polarization=True),
        dict(flags, penetration=True),
        dict(flags, invented=False),
    ):
        with pytest.raises(ValueError, match="E_ELECTROSTATICS"):
            requested_elements(dict(req, electrostatics=invalid))
    with pytest.raises(ValueError, match="only satisfy direct"):
        requested_elements(dict(req, mode="project_body"))
    for table in ({"1": True}, {"1": "6"}, {"1": 999}, {}, None):
        with pytest.raises(ValueError, match="atomic number"):
            requested_elements(dict(req, atom_types=table))


def test_ion_correction_direction_and_overshoot():

    pytest.importorskip("h5py")
    from predict import point_esp
    from transfer_report import correction

    x = torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    p = x.new_tensor([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    truth = x.new_tensor([0.25, -0.25])
    qm = {"dipole": truth @ x, "1.6": point_esp(p, x, truth)}
    for factor in (1.0, -1.0, 3.0):
        proof = correction(torch.zeros_like(truth), factor * truth, x, p, qm)
        for cross, step, change in proof.values():
            assert step > 0 and (cross < 0) == (factor > 0)
            assert (change < 0) == (factor == 1.0)
            assert abs(cross + step - change) < 1e-10


def test_native_deck_cannot_silently_override_static_terms(tmp_path):

    from parameterize import deck_files

    body = "include system.in.init\nread_data system.data\ninclude system.in.settings\n"
    header = "units real\natom_style full\nboundary p p p\n"
    (tmp_path / "system.in.init").write_text(header)

    def read(style, extra):
        (tmp_path / "system.in.settings").write_text(f"pair_style {style} 12\n")
        (tmp_path / "system.in").write_text(body + extra)
        return deck_files(tmp_path)

    short = "lj/cut/coul/cut"
    long = "lj/cut/coul/long"
    assert len(read(short, "fix f all nve\nrun 1")) == 3
    assert len(read(long, "kspace_style ewald 1e-8\nrun 0")) == 3
    for style, extra in (
        ("lj/cut", "run 0"),
        (long, "run 0"),
        (long, "kspace_style pppm 1e-4"),
        (short, "atom_style charge"),
        (short, "units metal"),
        (short, "set atom 1 charge 1"),
        (short, "include another.in"),
        (short, "fix f all qeq/point 1 10 1e-6 100 file"),
        (short, "fix f all nve\nrun 100 every 1 'set atom 1 charge 1'"),
    ):
        with pytest.raises(ValueError, match="E_NATIVE"):
            read(style, extra)
