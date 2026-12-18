"""Materialize a native five-site gas22 input and independently check its static operator."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from local_readout import physics as p
from native_rank import export, frames, reference
from nonbonded.pair_export import MASS, geometry
from offsite_response.operator import positions
from response_transfer import decompose as d
from water_triples.static import SETTINGS, SUBSETS


def setup(xyz, template, subset):
    coords = np.asarray(xyz)[list(SUBSETS[subset])]
    tables = {}
    for i, real in enumerate(coords):
        row = deepcopy(template)
        # Use only the physical OH bonds as locals for the permanent moments.
        source = dict(
            z=[8, 1, 1],
            bonds=[b for b in row["bonds"] if max(b) < 3],
            recipe=row["recipe"][:3],
            coeff=row["coeff"][:3],
        )
        row["frames"] = frames.project(source, real) + [
            dict(atoms=[], mu=[0.0] * 3, theta=np.zeros((3, 3)).tolist()) for _ in range(2)
        ]
        tables[f"m{i + 1:05d}"] = row
    x = positions(coords).reshape(-1, 3)
    export.finite.check_distances(x, 22.0)
    return tables, x


def native(tables, xyz):
    # The shared serializer expects positive elements at every type. Encode two
    # slots, then set explicit element zero and mass for the two non-nuclear rows.
    atoms = {k: dict(row, z=[8, 1, 1, 1, 1]) for k, row in tables.items()}
    text = geometry(atoms, xyz, True, names=tuple(atoms)).replace(
        "Rigid dimer", "Rigid five-site cluster"
    )
    prm = export.parameters(atoms)
    for i, item in enumerate(tables.values()):
        require(
            item["z"] == [8, 1, 1, 0, 0] and item["virtual"] == [3, 4] and not any(item["q"][3:]),
            "Unexpected template",
        )
        for index in item["virtual"]:
            j = i * 5 + index + 1
            mass = item["mass_placeholder"]
            line = f'atom {j} {j} H "Site {j}" 1 {MASS[1]} 1\n'
            new = f'atom {j} {j} X "Polarization center {j}" 0 {mass} 1\n'
            old = f"\n{j} {MASS[1]}\n"
            require(prm.count(line) == text.count(old) == 1, "Wrong generated type")
            prm = prm.replace(line, new)
            text = text.replace(old, f"\n{j} {mass}\n")
    return text, prm


def render(folder, tables, xyz, key, branch, subset, release):
    folder.mkdir(parents=True)
    taper, cut = export.finite.gas_window(SETTINGS)
    data, prm = native(tables, xyz)
    content = {
        "system.in": export.program(SETTINGS, []),
        "system.data": data,
        "system.prm": prm,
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
    ident = torch.arange(n).repeat_interleave(5)
    cross = ident[:, None] != ident[None]
    i, j = torch.nonzero(torch.triu(cross, 1), as_tuple=True)
    first = next(iter(tables.values()))
    require(
        n in (2, 3)
        and all(
            row["z"] == [8, 1, 1, 0, 0]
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
    ids = np.repeat(np.arange(n // 5), 5)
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
