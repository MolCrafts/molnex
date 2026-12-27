"""One-off parameter inference. All operations here run before the MD engine starts."""

from __future__ import annotations

from pathlib import Path

import molpy as mp
import numpy as np
import torch
from torch import nn

from axes import basis, recipes
from ion_model import PARENT, IonCorrection, IonicPermanent
from network import ChargeReadout
from packed import sha, single_graph
from permanent import Permanent, PreNormEncoder, lab_parameters
from reference import COULOMB, ELEMENTS, VDW, VERSION
from train import load_weights, read_json


def graph(z, features):
    z = torch.as_tensor(z, dtype=torch.long)
    g = single_graph(features)
    if g["node"].shape != (len(z), 24) or not torch.equal(
        torch.tensor(ELEMENTS)[g["node"][:, :12].argmax(1)], z
    ):
        raise ValueError("Inconsistent element order")
    g["z"] = z
    return g


def axes_for(g):
    return torch.from_numpy(recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node"))))


def laboratory(pred, g, x):
    return lab_parameters(pred, g["z"], *basis(x, axes_for(g)))


def density_field():
    from molpot.potentials.elec.slater_multipole import SlaterMultipole

    return SlaterMultipole(cutoff=100, special=(0.0, 0.0, 0.0), coulomb=COULOMB)


def static_density(params):
    """Convert one laboratory-frame model output to a MolPy density."""

    def array(key):
        return params[key].detach().cpu().double().numpy()

    return (
        array("core"),
        mp.ff.charge.SlaterShells(array("shell_population"), array("shell_inverse_width")),
        mp.ff.charge.AtomicMultipoles(array("dipole"), array("quadrupole")),
    )


def point_esp(p, x, q):
    """Score static point charges at the validation probes."""
    grid = mp.ff.charge.EspGrid(
        p.detach().cpu().double().numpy(), x.detach().cpu().double().numpy(), coulomb=COULOMB
    )
    v = grid.potential(q.detach().cpu().double().numpy())
    return torch.as_tensor(v, dtype=q.dtype, device=q.device)


def body_frames(x):
    """Choose both hands of each tied frame around the supplied origin."""
    return mp.op.radial_frames(x.detach().cpu().double().numpy())


def surface_points(x, radii, scales, *, frames=None):
    """80 directions per atom, checking burial separately at each scaled radius."""
    grid = mp.builder.SurfaceGrid.fibonacci(80)
    centers = x.detach().cpu().double().numpy()
    lengths = radii.detach().cpu().double().numpy()

    def shells(positions):
        return np.concatenate([grid.shell(positions, lengths * s, margin=1e-9) for s in scales])

    if frames is None:
        points = shells(centers)
    else:
        # radial_frames pairs each proper basis with its reflection in local y.
        # Reflect the centres before testing burial and undo it on the probes.
        origin, normal = [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]
        layers = []
        for right, left in zip(frames[::2], frames[1::2], strict=True):
            if not np.array_equal(left, right * [1, -1, 1]):
                raise ValueError("Unpaired radial frames")
            local = mp.op.transform_points(centers, right.T, origin)
            reflected = mp.op.reflect_points(local, normal, origin)
            layers.append(mp.op.transform_points(shells(local), right, origin))
            mirror = mp.op.reflect_points(shells(reflected), normal, origin)
            layers.append(mp.op.transform_points(mirror, right, origin))
        points = np.concatenate(layers)
    return torch.as_tensor(points, dtype=x.dtype, device=x.device)


def project(g, x, prior, params, *, body=False):
    """Fit once at the reference conformer. All instances reuse this charge table."""
    positions, _ = mp.op.center_points(x.detach().cpu().double().numpy())
    x = torch.as_tensor(positions, dtype=x.dtype, device=x.device)
    radii = x.new_tensor([VDW[z] for z in g["z"].tolist()])
    density = static_density(params)
    frames = body_frames(x) if body else None

    def sample(scales):
        pts = surface_points(x, radii, scales, frames=frames)
        grid = mp.ff.charge.EspGrid(pts.detach().cpu().double().numpy(), positions, coulomb=COULOMB)
        return grid, grid.density_potential(*density)

    grid, v = sample((1.4, 1.8))
    fitted = grid.fit_charges(
        v,
        g["equivalent"].tolist(),
        float(prior.detach().sum()),
        prior=prior.detach().cpu().double().numpy(),
        restraint=1e-3,
    )
    q = torch.as_tensor(fitted, dtype=prior.dtype, device=prior.device)
    if not torch.isfinite(q).all() or (q.sum() - prior.sum()).abs() > 1e-10:
        raise ValueError("Failed constrained projection")
    errors = {}
    for s in (1.6, 2.0):
        grid, ref = sample((s,))
        errors[str(s)] = float(np.sqrt(np.mean((grid.potential(fitted) - ref) ** 2)))
    return q, errors


def subset_columns(elements):
    if not elements or not set(elements) <= set(ELEMENTS):
        raise ValueError("Invalid element set")
    return [i for i, z in enumerate(ELEMENTS) if z in elements] + list(range(len(ELEMENTS), 24))


class ChargeSubset(nn.Module):
    """Exact B5 point-charge branch with only the requested one-hot columns."""

    def __init__(self, elements, *, ionic=False):
        super().__init__()
        self.elements = tuple(sorted(set(elements)))
        cols = subset_columns(self.elements)
        self.register_buffer("columns", torch.tensor(cols), persistent=False)
        self.encoder = PreNormEncoder(4, 256)
        self.encoder.node = nn.Linear(len(cols), 256)
        self.flow = nn.Sequential(nn.Linear(518, 256), nn.SiLU(), nn.Linear(256, 1, bias=False))

        self.correction = IonCorrection() if ionic else None
        if ionic:
            self.correction.head[0] = nn.Linear(256 + len(cols) + 16 + 4 + 32, 128)

    def forward(self, g):
        if not set(g["z"].tolist()) <= set(self.elements):
            raise ValueError("Input contains an element outside this subnetwork")
        reduced = dict(g, node=g["node"].index_select(1, self.columns))
        h = self.encoder(reduced)
        q = Permanent.charges(self, reduced, h)
        return q if self.correction is None else self.correction(reduced, h, q)


def specialize(model, elements):
    if not isinstance(model, Permanent):
        raise ValueError("A full permanent network is required")
    ionic = isinstance(model, IonicPermanent)
    result = ChargeSubset(elements, ionic=ionic).double()
    selected = {
        k: v
        for k, v in model.state_dict().items()
        if k.startswith(("encoder.", "flow.", "correction."))
    }
    if ionic:
        name = "correction.head.0.weight"
        dense = selected[name]
        keep = torch.cat(
            (torch.arange(256), 256 + result.columns, torch.arange(256 + 24, dense.size(1)))
        )
        selected[name] = dense.index_select(1, keep)
    selected["encoder.node.weight"] = selected["encoder.node.weight"].index_select(
        1, result.columns
    )
    result.load_state_dict(selected)
    return result.eval()


def load_model(path):
    path = Path(path)
    info = read_json(path.with_name("complete.json"))
    if sha(path) != info["weights_sha256"]:
        raise ValueError("Checkpoint integrity failure")
    r = load_weights(path, "cpu")
    if r["arm"] in ("b7s", "b7e"):
        from routed.shards import from_state

        return from_state(r, info), r["arm"]
    if (
        r["key"] != info["key"]
        or r["step"] != info["step"]
        or r["labels"] != VERSION
        or r["arm"] not in {"b5", "b6", "e1", "e2", "b5-subset", "b6-subset"}
    ):
        raise ValueError("Unsupported checkpoint")
    if r["arm"] in ("b5", "b6"):
        if min(info["valence_min"], info["train_valence_min"]) <= 0:
            raise ValueError("Invalid training run")
        if r["arm"] == "b6":
            if r["parent"] != PARENT or info["parent"] != PARENT:
                raise ValueError("Wrong frozen model")
            model = IonicPermanent(r["prior"])
        else:
            model = Permanent(r["prior"])
    elif r["arm"] in ("b5-subset", "b6-subset"):
        model = ChargeSubset(r["elements"], ionic=r["arm"] == "b6-subset")
    else:
        model = ChargeReadout()
    model.double().load_state_dict(r["weights"])
    return model.eval(), r["arm"]


@torch.no_grad()
def predict(model, g, x, mode):
    if mode == "direct":
        if getattr(model, "arm", None) == "b7e":
            q = model(g, grouped=True)
        else:
            q = model.direct(g) if isinstance(model, Permanent) else model(g)
        errors = None
    elif mode in ("project", "project_body") and isinstance(model, Permanent):
        xyz = x.detach().to(dtype=torch.float64, device="cpu").numpy()
        if len(xyz) < 2 or xyz.shape != (len(xyz), 3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid reference geometry")
        if mp.Box(mp.core.Cell.undefined()).pair_distance_bounds(xyz)[0] < 1e-6:
            raise ValueError("Invalid reference geometry")
        pred = model(g)
        if not all(torch.isfinite(t).all() for t in pred.values()) or pred["valence"].min() <= 0:
            raise ValueError("Invalid estimated density")
        q, errors = project(
            g, x, pred["charge"], laboratory(pred, g, x), body=mode == "project_body"
        )
    else:
        raise ValueError("Unsupported electrostatics profile for this model")
    if not torch.isfinite(q).all() or abs(float(q.sum() - g["formal"].sum())) > 1e-10:
        raise ValueError("Invalid charge table")
    return q, errors
