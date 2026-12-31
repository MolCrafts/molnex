"""Local-frame derivative test and the fixed-charge error for a unit test charge.

The probe is one positive point charge. These are external field tests, not
a dimer interaction benchmark. No predicted parameter is updated here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from axes import basis
from molix.autograd import Derivative
from molix.schema import ENERGY_KEY, FORCES_KEY
from packed import sha
from permanent import lab_parameters
from predict import axes_for, density_field, graph, load_model, predict
from reference import COULOMB, oracle, points
from report import summarize
from train import PANEL, read_json, save_json


def system(x):
    n = len(x) - 1
    pair = torch.stack([torch.arange(n), torch.full((n,), n)], 1)
    pair = torch.cat((pair, pair.flip(1)))
    return TensorDict(
        {
            "atoms": TensorDict({"pos": x, "batch": torch.zeros(n + 1, dtype=torch.long)}, [n + 1]),
            "graphs": TensorDict({}, [1]),
            "pairs": TensorDict(
                {"pair_index": pair, "relation": torch.zeros(2 * n, dtype=torch.int8)}, [2 * n]
            ),
        },
        [],
    )


class Probe:
    def __init__(self, pred, g):
        self.pred = pred
        self.z = g["z"]
        self.rule = axes_for(g)
        self.field = density_field()
        self.differentiate = Derivative(self.energy, wrt=("atoms.pos",))

    def params(self, x):
        return lab_parameters(self.pred, self.z, *basis(x, self.rule))

    def energy(self, frame):
        lab = self.params(frame["atoms", "pos"][:-1])
        # An isolated nucleus of charge 1 with no shells, dipole or quadrupole.
        params = {
            k: torch.cat(
                (
                    v,
                    torch.ones_like(v[:1])
                    if k in ("core", "shell_inverse_width")
                    else torch.zeros_like(v[:1]),
                )
            )
            for k, v in lab.items()
        }
        frame[ENERGY_KEY] = self.field(frame, **params)
        return frame

    def evaluate(self, x):
        priced = self.differentiate(system(x.clone()))
        return priced[ENERGY_KEY].detach().item(), priced[FORCES_KEY].detach()

    def value(self, x):
        return self.field.potential_at(x[-1:], x[:-1], **self.params(x[:-1])).item()


def finite_differences(probe, x):
    energy, force = probe.evaluate(x)
    if not np.isclose(energy, probe.value(x), atol=1e-9, rtol=1e-11):
        raise ValueError("Pair energy and potential disagree")
    delta = torch.zeros_like(force)
    for i in range(x.numel()):
        dx = torch.zeros_like(x)
        dx.reshape(-1)[i] = 1e-4
        delta.reshape(-1)[i] = (
            probe.value(x - 2 * dx)
            - 8 * probe.value(x - dx)
            + 8 * probe.value(x + dx)
            - probe.value(x + 2 * dx)
        ) / (-12e-4)
    torch.testing.assert_close(force, delta, rtol=1e-6, atol=1e-6)
    result = dict(
        finite_difference_max=float((force - delta).abs().max()),
        net_force=float(force.sum(0).abs().max()),
        net_torque=float(torch.linalg.cross(x, force).sum(0).abs().max()),
    )
    if max(result["net_force"], result["net_torque"]) > 1e-8:
        raise ValueError("Unbalanced force or torque")
    for sign in (1, -1):
        matrix = x.new_tensor([[0.0, sign, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        e, f = probe.evaluate(x @ matrix + x.new_tensor([1.3, -2.0, 4.0]))
        torch.testing.assert_close(f, force @ matrix, rtol=1e-9, atol=1e-9)
        if abs(e - energy) > 1e-8:
            raise ValueError("Energy is not a scalar")
        result[f"rigid_force_error_{sign}"] = float((f - force @ matrix).abs().max())
    return result


def controls(x, p):
    delta = x[None] - p[:, None]
    r = np.linalg.norm(delta, axis=-1)
    a = COULOMB / r
    coeff = delta * (a / r**2)[:, :, None]
    n = len(x)
    f = np.zeros((len(p), n + 1, 3, n))
    k = np.arange(n)
    f[:, k, :, k] = coeff.transpose(1, 0, 2)
    f[:, -1] = -coeff.transpose(0, 2, 1)
    return a, f


def score(probe, g, coordinates, charges):
    samples = []
    for x in coordinates:
        z = g["z"].tolist()
        pts = points(z, x.numpy(), (1.6,), count=32, phase=0.527)
        p = pts[np.linspace(0, len(pts), 24, endpoint=False, dtype=int)]
        values = [probe.evaluate(torch.cat([x, torch.from_numpy(row[None])])) for row in p]
        samples.append(
            (
                *controls(x.numpy(), p),
                np.array([v for v, _ in values]),
                np.stack([f.numpy() for _, f in values]),
            )
        )
    a, f, e, y = (np.concatenate(v) for v in zip(*samples, strict=True))
    a = a - a.mean(0)
    e = e - e.mean()
    eq = g["equivalent"].numpy()
    net = float(g["formal"].sum())
    # These independent fits use the answer. Each is a lower bound for its column only.
    fit_e = oracle(a, e, eq, net)
    fit_f = oracle(f.reshape(-1, len(eq)), y.reshape(-1), eq, net)

    def rms_e(q):
        return float(np.mean((a @ q - e) ** 2) ** 0.5)

    def rms_f(q):
        return float(np.mean(np.sum((f @ q - y) ** 2, axis=2)) ** 0.5)

    result = {name: [rms_e(q), rms_f(q)] for name, q in charges.items()}
    result["separate_ls_floors"] = [rms_e(fit_e), rms_f(fit_f)]
    return result


def run(model, panel):
    cases = []
    for r in panel["records"]:
        if r["alt"] is None:
            continue
        g = graph(r["z"], r["graph"])
        x = torch.tensor(r["x"], dtype=torch.float64)
        other = torch.tensor(r["alt"]["x"], dtype=torch.float64)
        with torch.no_grad():
            pred = model(g)
            charges = {
                mode: predict(model, g, x, mode)[0].numpy()
                for mode in ("direct", "project", "project_body")
            }
        probe = Probe(pred, g)
        p = points(r["z"], x.numpy(), (1.6,), count=32, phase=0.527)[0]
        test = finite_differences(probe, torch.cat((x, torch.tensor(p[None]))))
        comparisons = score(probe, g, [x, other], charges)
        cases.append(dict(uid=r["uid"], net=r["net"], test=test, metrics=comparisons))
    if len(cases) != 9:
        raise ValueError("Wrong conformer subset")
    agg = {
        k: summarize(np.array([row["metrics"][k] for row in cases])) for k in cases[0]["metrics"]
    }
    worst = {k: max(r["test"][k] for r in cases) for k in cases[0]["test"]}
    return dict(
        aggregate=agg,
        worst=worst,
        cases=cases,
        columns=["centred_energy", "force_vector"],
        scope="External unit charge. 24 positions x 2 conformers. Separate LS fits.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--arm", choices=["b5", "b5x", "b6"], default="b5")
    args = p.parse_args()
    torch.set_num_threads(1)
    path = args.root / "qm/panel.json"
    if sha(path) != PANEL:
        raise ValueError("Unregistered panel")
    model, arm = load_model(args.root / "runs" / args.arm / "model.pt")
    out = run(model, read_json(path))
    save_json(out, args.root / f"forces-{args.arm}.json")
    print(out["worst"], out["aggregate"])
