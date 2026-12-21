"""The ceiling of Fugue's functional form: every parameter of a molecule fitted freely.

    python benchmarks/fugue/form_ceiling.py --data fugue-mix@2 --checkpoint best.pt \
        --free all --out ceiling-all.json

The network predicts a Class-I parameter set per molecule. How much of its error
is the network's, and how much the form's? Here the network is used only as
the starting point: every bond, angle, torsion and improper parameter, every
charge and every Lennard-Jones well of each molecule becomes a free variable,
fitted to that molecule's own conformers (even slots) with the training
objective (no prior), and scored on the odd slots. The error left is what the
functional form can reach on that molecule at best; the network cannot do
better. ``--free bonded`` / ``--free nonbonded`` frees one part and keeps the
other at the network's values, which says which part limits.

Dev molecules only, the first ``--per-source`` of each source in dev order.
Reports relative-energy and force RMSE in meV and meV/Å per source for the
network and for the free fit (fit and scored halves), with the fit's loss
trajectory so convergence can be read.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDictBase
from torch import nn

from molix.autograd import Derivative, Potential
from molix.core.losses.conformer import ConformerObjective
from molix.data.conformer_store import ConformerStore
from molix.schema import ENERGY_KEY
from molrep.encoders.covalent_graph import CovalentGraphEncoder
from molzoo.fugue import Fugue, FugueSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train import MEV_PER_KCAL_MOL, FugueData, _subset  # noqa: E402

BONDED = ("bond_k", "bond_r0", "angle_k", "angle_theta0", "proper_k", "improper_k")
NONBONDED = ("charge", "sigma", "epsilon")
#: Fitted as logarithms, so they stay positive.
POSITIVE = frozenset({"bond_k", "angle_k", "sigma", "epsilon"})


class FormCeiling(Potential):
    """One fixed batch of molecules with free per-row parameters, priced by Fugue's terms.

    Args:
        model: A trained Fugue (single term set, ``vdw = "lj"``); frozen, it
            gives the starting parameters and the energy terms.
        frame: A ``ConformerStore`` batch of the molecules; only its topology is read.
        free: The parameter names (``BONDED`` / ``NONBONDED``) to fit; the
            others stay at the network's values.
    """

    def __init__(self, model: Fugue, frame: TensorDictBase, free: tuple[str, ...]) -> None:
        super().__init__()
        if len(model.fugue_spec.modes) != 1 or not model.price_lj:
            raise ValueError("the ceiling prices a single Lennard-Jones term set")
        self.model = model.requires_grad_(False)
        start = self.predict(model, frame)
        self.free = nn.ParameterDict()
        for name, value in start.items():
            raw = value.clamp_min(1e-30).log() if name in POSITIVE else value
            if name in free:
                self.free[name] = nn.Parameter(raw.clone())
            else:
                self.register_buffer(f"fixed_{name}", raw.clone())
        topology = frame["topology"]
        self.n_molecules = topology["graphs"].batch_size[0]
        self.register_buffer("atom_mask", topology["atoms", "mask"].to(start["charge"].dtype))
        self.register_buffer("proper_keep", (~topology["propers", "linear"].bool()).unsqueeze(-1))
        centre = topology["atoms", "Z"][model.improper.index(topology).long()[0]]
        self.register_buffer("improper_keep", (centre == 6) | (centre == 7))
        self._derivative = Derivative(self.energy, wrt=("atoms.pos",))

    @staticmethod
    def predict(model: Fugue, frame: TensorDictBase) -> dict[str, torch.Tensor]:
        """The network's parameters for the batch's molecules, per topology row."""
        topology = frame["topology"]
        with torch.no_grad():
            features = CovalentGraphEncoder.forward(model, topology)
            bond = model.bond_head.predict(features, topology, model.bond)
            angle = model.angle_head.predict(features, topology, model.angle)
            proper = model.proper_head.predict(features, topology, model.proper)
            improper = model.improper_head.predict(features, topology, model.improper)
            charge = model.charge_head.predict(features, topology, model.coulomb)["charge"]
            Z = topology["atoms", "Z"].long()
            lj = model.lj_head(
                features.atom, sigma_ref=model.sigma0[Z], epsilon_ref=model.epsilon0[Z]
            )
        return {
            "bond_k": bond["k"],
            "bond_r0": bond["r0"],
            "angle_k": angle["k"],
            "angle_theta0": angle["theta0"],
            "proper_k": proper["k"],
            "improper_k": improper["k"],
            "charge": charge,
            "sigma": lj["sigma"],
            "epsilon": lj["epsilon"],
        }

    def values(self) -> dict[str, torch.Tensor]:
        """The current parameters in physical units; charges kept neutral per molecule."""
        out = {}
        for name in (*BONDED, *NONBONDED):
            raw = self.free[name] if name in self.free else getattr(self, f"fixed_{name}")
            out[name] = raw.exp() if name in POSITIVE else raw
        mask = self.atom_mask.view(self.n_molecules, -1)
        q = out["charge"].view(self.n_molecules, -1) * mask
        q = q - mask * q.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1.0)
        out["charge"] = q.reshape(-1)
        out["proper_k"] = out["proper_k"] * self.proper_keep.to(out["proper_k"].dtype)
        out["improper_k"] = out["improper_k"] * self.improper_keep.to(out["improper_k"].dtype)
        return out

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write ``graphs.energy`` ``(B·K,)`` from the current parameters."""
        m, p = self.model, self.values()
        n_conformers = frame["graphs"].batch_size[0] // self.n_molecules

        def spread(value: torch.Tensor) -> torch.Tensor:
            rows = value.shape[0] // self.n_molecules
            shaped = value.reshape(self.n_molecules, 1, rows, *value.shape[1:])
            return shaped.expand(self.n_molecules, n_conformers, rows, *value.shape[1:]).reshape(
                self.n_molecules * n_conformers * rows, *value.shape[1:]
            )

        k_proper, k_improper = spread(p["proper_k"]), spread(p["improper_k"])
        energy = (
            m.bond.graph_energy(frame, k=spread(p["bond_k"]), r0=spread(p["bond_r0"]))
            + m.angle.graph_energy(frame, k=spread(p["angle_k"]), theta0=spread(p["angle_theta0"]))
            + m.proper.graph_energy(
                frame,
                k=k_proper,
                periodicity=m.proper_head.periodicity.expand_as(k_proper),
                phase=m.proper_head.phase.expand_as(k_proper),
            )
            + m.improper.graph_energy(
                frame,
                k=k_improper,
                sign=m.improper_head.sign.expand_as(k_improper),
                periodicity=m.improper_head.periodicity.expand_as(k_improper),
            )
            + m.coulomb.graph_energy(frame, charge=spread(p["charge"]))
            + m.lj.graph_energy(frame, epsilon=spread(p["epsilon"]), sigma=spread(p["sigma"]))
        )
        frame[ENERGY_KEY] = energy
        return frame


class Errors:
    """Per-molecule squared errors of one batch over its live slots (kcal/mol, kcal/(mol·Å))."""

    @staticmethod
    def of(out: TensorDictBase, n_molecules: int) -> tuple[torch.Tensor, torch.Tensor]:
        live = out["graphs", "mask"].view(n_molecules, -1).double()
        count = live.sum(1).clamp_min(1.0)

        def centred(e: torch.Tensor) -> torch.Tensor:
            e = e.view(n_molecules, -1).double()
            return e - (e * live).sum(1, keepdim=True) / count[:, None]

        e_err = (centred(out["graphs", "energy"]) - centred(out["graphs", "energy_ref"])) * live
        sq_e = e_err.square().sum(1) / count
        mask = out["atoms", "mask"].view(n_molecules, live.shape[1], -1).double()
        f_err = (out["atoms", "forces"] - out["atoms", "forces_ref"]).double()
        per_atom = f_err.view(*mask.shape, 3).square().sum(-1) * mask
        per_slot = per_atom.sum(-1) / (3.0 * mask.sum(-1).clamp_min(1.0))
        sq_f = (per_slot * live).sum(1) / count
        return sq_e, sq_f


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", default="fugue-mix@2")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--free", choices=("all", "bonded", "nonbonded"), default="all")
    p.add_argument("--per-source", type=int, default=128)
    p.add_argument("--molecules", type=int, default=64, help="molecules fitted together")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("form_ceiling runs on a GPU only")
    device, dtype = torch.device("cuda"), torch.float32
    free = {"all": BONDED + NONBONDED, "bonded": BONDED, "nonbonded": NONBONDED}[args.free]

    data = FugueData(Path(os.environ["MOLHUB_HOME"]), args.data)
    scales = data.scales()
    arrays = data.split("dev")
    chosen = []
    for source in sorted(set(arrays["source"])):
        chosen += [m for m, s in enumerate(arrays["source"]) if s == source][: args.per_source]
    arrays = _subset(arrays, sorted(chosen))
    widest = int(np.diff(arrays["conf_ptr"]).max())
    store = ConformerStore(arrays, data.capacity(), conformers=widest, device=device, dtype=dtype)
    model = Fugue(FugueSpec(), dtype=dtype).to(device)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location=device, weights_only=True)["model"]
    )
    objective = ConformerObjective(
        energy_scale=[scales[s][0] for s in store.sources],
        force_scale=[scales[s][1] for s in store.sources],
        kT=2.5,
        prior_weight=0.0,
        prior=(),
    ).to(device)

    sums: dict[str, dict[str, float]] = {}
    trajectories: dict[str, list[list[float]]] = {}
    t0 = time.time()
    source_of = np.asarray(store.source_names)
    for source in store.sources:
        members = np.flatnonzero(source_of == source)
        acc = sums.setdefault(source, {"molecules": 0.0})
        for start in range(0, len(members), args.molecules):
            chunk = torch.as_tensor(members[start : start + args.molecules], device=device)
            B = int(chunk.shape[0])
            local = torch.arange(widest, device=device)[None].expand(B, widest)
            count = store.conformer_count[chunk][:, None]
            real = local < count
            local = torch.where(real, local, local % count)
            halves = {"fit": real & (local % 2 == 0), "scored": real & (local % 2 == 1)}

            def batch(half: str) -> TensorDictBase:
                return store.batch(chunk, local, halves[half])

            def score(potential: Potential, half: str) -> tuple[torch.Tensor, torch.Tensor]:
                frame = batch(half)
                potential.derivative.mark_leaves(frame)
                with torch.no_grad():
                    out = potential(frame)
                return Errors.of(out, B)

            net = {h: score(model, h) for h in halves}
            ceiling = FormCeiling(model, batch("fit"), free).to(device)
            optimizer = torch.optim.Adam(ceiling.free.parameters(), lr=args.lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, args.steps, eta_min=args.lr * 1e-2
            )
            trajectory = []
            for step in range(args.steps):
                frame = batch("fit")
                ceiling.derivative.mark_leaves(frame)
                loss, _ = objective(ceiling(frame))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                if step % 250 == 0 or step == args.steps - 1:
                    trajectory.append([step, float(loss)])
            trajectories.setdefault(source, []).append(trajectory)
            fitted = {h: score(ceiling, h) for h in halves}
            acc["molecules"] += B
            for arm, errors in (("net", net), ("ceiling", fitted)):
                for half, (sq_e, sq_f) in errors.items():
                    for key, sq in (("e", sq_e), ("f", sq_f)):
                        name = f"{arm}/{half}/{key}"
                        acc[name] = acc.get(name, 0.0) + float(sq.sum())
            print(
                f"{source} {start + B}/{len(members)} loss {trajectory[0][1]:.4f} -> "
                f"{trajectory[-1][1]:.4f} ({time.time() - t0:.0f} s)",
                flush=True,
            )

    report: dict = {"free": args.free, "steps": args.steps, "lr": args.lr, "sources": {}}
    for source, acc in sums.items():
        n = acc.pop("molecules")
        row = {"molecules": int(n)}
        for name, total in acc.items():
            unit = "meV" if name.endswith("/e") else "meV/A"
            row[f"{name}_rmse_{unit}"] = math.sqrt(total / n) * MEV_PER_KCAL_MOL
        report["sources"][source] = row
        report.setdefault("trajectories", {})[source] = trajectories[source]
    report["seconds"] = time.time() - t0
    args.out.write_text(json.dumps(report, indent=2))
    for source, row in report["sources"].items():
        print(source, {k: round(v, 1) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
