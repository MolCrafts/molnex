"""Development-only static energies for R1 multipoles in a finite charge cloud."""

from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDict

from axes import recipes
from fixed_fit.contract import require
from mbis import valence_shell
from molpot.potentials.elec.slater_multipole import SlaterMultipole
from native_tables import inference
from nonbonded.induction import ELECTRIC
from rank_fit import terms
from reference import COULOMB

MODES = ("grid", "continuous", "full")
METHODS = (
    "mono",
    "dipole",
    "quad",
    "dipole_cloud",
    "quad_mu",
    "quad_theta",
    "quad_cloud",
    "mono_continuous",
    "quad_continuous",
    "mono_full",
    "quad_full",
)


def encode(model, s):
    with torch.no_grad():
        info, g, ties, result, h = inference.evaluate_graph(s, model)
        table = inference.describe(s, info, ties, result, h)[0]
        axis = recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
        phys = result["physical"]
        coeff = phys["coefficients"].numpy()
        table.update(recipe=axis.tolist(), coeff=coeff.tolist())
        pop = phys["shell_population"].numpy().copy()
        inv = phys["shell_inverse_width"].numpy().copy()
    z = np.asarray(table["z"], float)
    valence = np.asarray(table["core"]) - table["q"]
    shells, core, outer = valence_shell(z, table["q"], pop, inv)
    np.testing.assert_array_equal(core, table["core"])
    np.testing.assert_allclose(outer.populations[:, 0], valence, atol=1.0e-10, rtol=0)
    k = outer.inverse_widths[:, 0]
    _, rounded = shells.valence(z, step=0.025)
    np.testing.assert_array_equal(rounded.inverse_widths[:, 0], table["grid"])
    require(
        (valence > 0.0).all() and np.isfinite(inv).all() and ((inv > 0) | (pop == 0)).all(),
        "Invalid shell",
    )
    # Empty shell slots have strictly zero population. Keep finite dummy
    # widths when evaluating kernels that eagerly evaluate unused branches.
    full = np.where(pop == 0.0, 1.0, inv)
    table["shells"] = dict(
        grid=(np.asarray(table["core"]), valence[:, None], np.asarray(table["grid"])[:, None]),
        continuous=(np.asarray(table["core"]), valence[:, None], k[:, None]),
        full=(z, pop, full),
    )
    return table


def components(t, r, mode):
    _, p, k = t["shells"][mode]
    x = r[..., None] * k
    w = p * np.exp(-x)
    u = 1.0 + x + 0.5 * x * x
    return (w * u).sum(-1), (w * (u + x**3 / 6.0)).sum(-1)


def correction(a, b, d, fields, mode):
    """Effective charge increments for the first and traceless second derivative."""
    r = d.reshape(len(d), len(a["z"]), len(b["z"]))
    mu_a, q_a = components(a, r.transpose(0, 2, 1), mode)
    mu_b, q_b = components(b, r, mode)
    m = (
        mu_a.transpose(0, 2, 1).reshape(d.shape) * fields[:, :, 0]
        + mu_b.reshape(d.shape) * fields[:, :, 1]
    )
    t = q_a.transpose(0, 2, 1).reshape(d.shape) * (fields[:, :, 2] - fields[:, :, 0]) + q_b.reshape(
        d.shape
    ) * (fields[:, :, 3] - fields[:, :, 1])
    return m.sum(1), t.sum(1)


def inputs(a, b, x):
    n, m = len(a["z"]), len(b["z"])
    frames = len(x)
    require(x.shape == (frames, n + m, 3) and x.dtype == torch.double, "Bad geometry")
    i = torch.arange(n).repeat_interleave(m)
    j = torch.arange(n, n + m).repeat(n)
    local = torch.cat([torch.stack([i, j], -1), torch.stack([j, i], -1)])
    index = (local[None] + torch.arange(frames)[:, None, None] * (n + m)).reshape(-1, 2)
    pos = x.reshape(-1, 3)
    frame = TensorDict(
        dict(
            atoms=TensorDict(
                dict(pos=pos, batch=torch.arange(frames).repeat_interleave(n + m)),
                batch_size=[len(pos)],
            ),
            graphs=TensorDict({}, batch_size=[frames]),
            pairs=TensorDict(
                dict(pair_index=index, relation=torch.zeros(len(index), dtype=torch.int8)),
                batch_size=[len(index)],
            ),
        ),
        batch_size=[],
    )
    ma, qa = terms.moments(a, x[:, :n])
    mb, qb = terms.moments(b, x[:, n:])
    # terms.moments returns a Cartesian tensor already divided by three.
    # SlaterMultipole accepts the unscaled Buckingham moment.
    mu = torch.cat((ma, mb), 1).reshape(-1, 3)
    theta = torch.cat((qa, qb), 1).reshape(-1, 3, 3) * 3.0
    return frame, mu, theta


def direct(model, fixed, a, b, frames, mode, rank):
    frame, mu, theta = fixed
    ca, pa, ka = a["shells"][mode]
    cb, pb, kb = b["shells"][mode]

    def array(x, y):
        shape = (frames,) + (1,) * (x.ndim - 1)
        return torch.as_tensor(np.tile(np.concatenate([x, y]), shape), dtype=torch.double)

    _, energy = model.pair_energy(
        frame,
        core=array(ca, cb),
        shell_population=array(pa, pb),
        shell_inverse_width=array(ka, kb),
        dipole=mu if rank else torch.zeros_like(mu),
        quadrupole=theta if rank == 2 else torch.zeros_like(theta),
    )
    return energy.view(frames, -1).sum(1)


def kernel():
    return SlaterMultipole(cutoff=100.0, special=(0.0, 0.0, 0.0), coulomb=COULOMB)


@torch.no_grad()
def evaluate(model, a, b, x, r, fields, mono, delta):
    fixed = inputs(a, b, torch.from_numpy(x))
    n = len(x)
    output = dict(mono=mono, dipole=mono + delta[:, 0], quad=mono + delta[:, 1])
    parity = {}

    def verify(name, v, y):
        error = float(abs(v - y).max())
        require(error < 1.0e-7, ("Different angular coupling", name, error))
        parity[name] = error

    for mode in MODES:
        m, t = correction(a, b, r, fields, mode)
        base = direct(model, fixed, a, b, n, mode, 0).numpy()

        def independent(rank):
            total = direct(model, fixed, a, b, n, mode, rank).numpy()
            return base + (total - base) * (ELECTRIC / COULOMB)

        if mode == "grid":
            verify("grid_mono", base, mono)
            output.update(
                dipole_cloud=output["dipole"] + m,
                quad_mu=output["quad"] + m,
                quad_theta=output["quad"] + t,
                quad_cloud=output["quad"] + m + t,
            )
            verify("grid_dipole", independent(1), output["dipole_cloud"])
            verify("grid_quad", independent(2), output["quad_cloud"])
        else:
            z = base + delta[:, 1] + m + t
            verify(mode, independent(2), z)
            output["mono_" + mode] = base
            output["quad_" + mode] = z
    return np.column_stack([output[k] for k in METHODS]), parity


def verify_physics(model, a, b, pose):
    x = torch.as_tensor(pose, dtype=torch.double).reshape(1, -1, 3)
    n = len(a["z"])
    unit = torch.tensor([1.0, 2.0, -3.0], dtype=torch.double)
    unit /= unit.norm()

    def raw(l, r, y):
        return direct(model, inputs(l, r, y), l, r, 1, "full", 2)[0]

    dx = torch.tensor(0.0, requires_grad=True, dtype=torch.double)

    def shifted(s):
        return raw(a, b, torch.cat([x[:, :n], x[:, n:] + unit * s], 1))

    value = shifted(dx)
    derivative = torch.autograd.grad(value, dx)[0].item()
    h = 1.0e-4
    fd = (8 * (shifted(h) - shifted(-h)) + shifted(-2 * h) - shifted(2 * h)).item() / (12 * h)
    backward = raw(b, a, torch.cat([x[:, n:], x[:, :n]], 1))
    rotated = raw(a, b, x.roll(1, 2) + 0.75)
    check = dict(
        translation=abs(derivative - fd),
        exchange=abs(value.item() - backward.item()),
        rotation=abs(value.item() - rotated.item()),
    )
    require(
        check["translation"] < 1.0e-5 and max(check["exchange"], check["rotation"]) < 1.0e-8, check
    )
    return check
