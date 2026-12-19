"""Materialize one native gas22 input and independently check its static operator."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from local_readout import physics as p
from native_rank import export, frames, reference
from nonbonded.pair_export import geometry
from response_transfer import decompose as d

SUBSETS = {"abc": (0, 1, 2), "ab": (0, 1), "bc": (1, 2), "ca": (2, 0)}
SETTINGS = dict(
    permanent_rank=2,
    polarization=True,
    penetration=False,
    short_range="off",
    profile="gas22",
    steps=0,
)


def setup(xyz, template, subset):
    coords = np.asarray(xyz)[list(SUBSETS[subset])]
    tables = {}
    for i, x in enumerate(coords):
        row = deepcopy(template)
        row["frames"] = frames.project(row, x)
        tables[f"m{i + 1:05d}"] = row
    x = coords.reshape(-1, 3)
    export.finite.check_distances(x, 22.0)
    return tables, x


def render(folder, tables, xyz, key, branch, subset, release):
    folder.mkdir(parents=True)
    taper, cut = export.finite.gas_window(SETTINGS)
    content = {
        "system.in": export.program(SETTINGS, []),
        "system.data": geometry(tables, xyz, True, names=tuple(tables)).replace(
            "Rigid dimer", "Rigid cluster"
        ),
        "system.prm": export.parameters(tables),
        "system.key": f"cutoff {cut:g}\ntaper {taper:g}\npolarization MUTUAL\n"
        "polar-iter 250\npolar-eps 1e-10\n",
    }
    files = {}
    for name, value in content.items():
        path = folder / name
        path.write_text(value)
        files[name] = c.digest(path)
    cfg = dict(
        settings=SETTINGS,
        molecules=tables,
        initial=xyz.tolist(),
        key=key,
        arm=branch,
        subset=subset,
        calls_per_step=0,
        readout=release,
        files=files,
    )
    return files, c.save(folder / "parameters.json", cfg)


def operator(tables, x):
    n = len(tables)
    ident = torch.arange(n).repeat_interleave(3)
    cross = ident[:, None] != ident[None]
    i, j = torch.nonzero(torch.triu(cross, 1), as_tuple=True)
    first = next(iter(tables.values()))
    require(
        n in (2, 3)
        and all(
            row["z"] == [8, 1, 1]
            and row["net"] == 0
            and all(row[k] == first[k] for k in ("q", "alpha", "thole", "recipe", "coeff"))
            and abs(sum(row["q"])) < 1e-12
            for row in tables.values()
        ),
        "Inconsistent rigid water",
    )
    alpha = x.new_tensor(first["alpha"] * n)
    q = x.new_tensor(first["q"] * n)
    mu, quad = reference.moments(tables, x, False)
    permanent = reference.permanent(x, q, mu, quad, i, j) * d.ELECTRIC
    field, h = p.interaction(x, q, mu, quad, alpha, first["thole"])
    f = (field * cross[..., None]).sum(2).flatten(1)
    u = torch.linalg.solve(h, f.unsqueeze(-1)).squeeze(-1)
    polarization = -0.5 * d.ELECTRIC * (u * f).sum(-1)
    return torch.stack([permanent, polarization], 1), (h, f, u, mu, quad, alpha, q)


def check(tables, xyz, *, difference=False):
    x = torch.as_tensor(xyz[None], dtype=torch.float64).requires_grad_(True)
    pieces, details = operator(tables, x)
    force = -torch.autograd.grad(pieces.sum(), x)[0].detach().numpy()[0]
    energy = pieces.detach().numpy()[0]
    h, f, u, mu, quad, a, q = [v.detach().numpy() for v in details]
    residual = float(np.max(abs(h[0] @ u[0] - f[0])))
    low = float(np.linalg.eigvalsh(h[0]).min())
    n = len(xyz)
    ids = np.repeat(np.arange(n // 3), 3)
    frame = d.Frame(xyz, ids, q, mu[0], quad[0], np.zeros((n, n), bool))
    # A second implementation uses the default Thole law with equivalent radii.
    # Its diagonal is then restored to the desired physical inverse polarizability.
    gamma = next(iter(tables.values()))["thole"]
    radii = a * (d.THOLE / gamma)
    derived = d.build(frame, radii)
    local = derived.local + np.diag(np.repeat(1.0 / a - 1.0 / radii, 3))
    np.testing.assert_allclose(local + derived.coupling, h[0], rtol=0, atol=1.0e-11)
    np.testing.assert_allclose(derived.external, f[0], rtol=0, atol=1.0e-11)
    baseline = d.Response(local, derived.work, derived.external, derived.coupling, derived.separate)
    separate, leading, _ = d.independent(baseline)
    np.testing.assert_allclose(d.switch(baseline, baseline)[0], energy[1], atol=1.0e-9, rtol=0)
    net = float(abs(force.sum(0)).max())
    torque = float(abs(np.cross(xyz, force).sum(0)).max())
    require(
        low > 0.0
        and residual < 1.0e-10
        and max(net, torque) < 1.0e-8
        and np.isfinite(force).all()
        and np.isfinite(energy).all(),
        "Invalid polarization or forces",
    )
    err = None
    if difference:
        # Every atom and axis is checked with the frozen local-frame parameters.
        h0 = 1.0e-5
        shift = np.eye(3 * n).reshape(-1, n, 3) * h0
        sample = np.concatenate([xyz - shift, xyz + shift])
        with torch.no_grad():
            values = operator(tables, torch.as_tensor(sample))[0].sum(1).numpy()
        lo, hi = np.split(values, 2)
        numeric = (lo - hi) / (2 * h0)
        err = float(np.max(abs(numeric - force.ravel())))
        require(err < 1.0e-5, ("Independent force check failed", err))
    return dict(
        terms=energy.tolist(),
        force=force.tolist(),
        separate=separate,
        leading=leading,
        residual=residual,
        minimum=low,
        net=net,
        torque=torque,
        difference=err,
    )


def cluster(parts):
    require(set(parts) == set(SUBSETS), "Missing dimer")
    weights = np.array([1.0, -1.0, -1.0, -1.0])
    predicted = weights @ np.array([parts[k]["static"]["terms"] for k in SUBSETS])
    native = weights @ np.array([parts[k]["terms"] for k in SUBSETS])
    leading = float(weights @ np.array([parts[k]["static"]["separate"] for k in SUBSETS]))
    delta = abs(leading - parts["abc"]["static"]["leading"])
    require(
        max(abs(predicted[0]), abs(native[0])) < 1e-8
        and delta < 1e-8
        and np.max(abs(predicted - native)) < 5e-5,
        "Non-additive energy closure failure",
    )
    return dict(
        leading=leading,
        full=float(native.sum()),
        permanent=float(native[0]),
        induced=float(native[1]),
        identity=delta,
        analytic=float(predicted.sum()),
    )
