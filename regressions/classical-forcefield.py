"""Reference energies and maximum forces for two fixed MolNex Class-I systems.

Run with `--case butane` for the isolated four-carbon chain and its NVE
trajectory, or `--case periodic` for the Ewald water/ion box and a PME mesh
comparison. Both use the original float64 single-point reference values.
Native force-field I/O and MD engine comparisons live in interface/tests.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from molpy import Box, Frame
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from molix.autograd import Derivative
from molix.data import TotalCharge
from molix.data.collate import collate_molecules
from molix.md import MD, MDHook, MDObservables, MDRunner, VelocityVerletIntegrator
from molpot.forcefield import ForceField
from molpot.ir import ExclusionScales, NonbondedScaling

# MolNex float64, energy in kcal/mol, maximum force component in kcal/mol/Å.
REFERENCES = {
    "butane": (0.1309516320367863, 4.921673210243161),
    "periodic": (-47.23502966626038, 89.37654718130673),
}


BUTANE_XYZ = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.53, 0.0, 0.0],
        [2.05, 1.43, 0.0],
        [3.58, 1.43, 0.0],
    ],
    dtype=float,
)


BOX_A = 12.0
CUTOFF_A = 5.5
SWITCH_START_A = 4.5
SMEARING_A = 1.0
MESH_SPACING_A = 0.0625
LR_WAVELENGTH_A = 0.25
# TIP3P geometry (Å and degrees) and harmonic constants in the MolNex ½k convention.
OH_A = 0.9572
HOH_DEG = 104.52
BOND_K = 1000.0
ANGLE_K = 200.0

# Per-species Lennard-Jones ε (kcal/mol), σ (Å), charge, mass and atomic number.
SPECIES: dict[str, tuple[float, float, float, float, int]] = {
    "O": (0.1521, 3.1507, -0.834, 15.999, 8),
    "H": (0.0, 0.0, 0.417, 1.008, 1),
    "Na": (0.0028, 3.328, 1.0, 22.990, 11),
    "Cl": (0.1, 4.417, -1.0, 35.453, 17),
}

SEED = 20260908
N_WATER = 8
MIN_HEAVY_A = 2.8
MARGIN_A = 1.2
DISTORT_A = 0.03


def _forces(potentials, batch: TensorDict) -> torch.Tensor:
    """``-dE/dpos`` of a ``Potentials`` on ``batch`` (kcal/mol/Å), batch untouched."""
    return Derivative(potentials, wrt=("atoms.pos",))(batch.clone())["atoms", "forces"]


def butane_frame() -> Frame:
    """An isolated four-carbon chain with three bonds, two angles and a proper."""
    frame = Frame(meta={"total_charge": 0.0})
    frame["atoms"] = {
        "number": np.full(4, 6, dtype=np.int64),
        "x": BUTANE_XYZ[:, 0].copy(),
        "y": BUTANE_XYZ[:, 1].copy(),
        "z": BUTANE_XYZ[:, 2].copy(),
    }
    frame["atoms"]["charge"] = np.zeros(4, dtype=np.float64)
    frame["bonds"] = {
        "atomi": np.array([0, 1, 2], dtype=np.int64),
        "atomj": np.array([1, 2, 3], dtype=np.int64),
        "type_id": np.zeros(3, dtype=np.int64),
    }
    frame["angles"] = {
        "atomi": np.array([0, 1], dtype=np.int64),
        "atomj": np.array([1, 2], dtype=np.int64),
        "atomk": np.array([2, 3], dtype=np.int64),
    }
    frame["propers"] = {
        "atomi": np.array([0], dtype=np.int64),
        "atomj": np.array([1], dtype=np.int64),
        "atomk": np.array([2], dtype=np.int64),
        "atoml": np.array([3], dtype=np.int64),
    }
    return frame


def butane_batch(dtype: torch.dtype = torch.float64) -> TensorDict:
    """Prepare the neutral chain without any nonbonded terms."""
    batch = collate_molecules([butane_frame()], dtype=dtype)
    # The frame declared its net charge; this only normalises the dtype the
    # collate wrote it in — no fixture states a charge the data does not have.
    TotalCharge().execute(batch)
    return batch


def synthetic_opls_ff(dtype: torch.dtype = torch.float64) -> ForceField:
    """Bonded harmonic stretches and bends with an OPLS torsion."""
    return (
        ForceField(name="OPLS", units="real")
        .def_atomstyle("full")
        .def_bondstyle("harmonic")
        .def_anglestyle("harmonic")
        .def_dihedralstyle("opls")
        .with_params(
            bonds={
                "k": torch.tensor([200.0, 200.0, 200.0], dtype=dtype),
                "r0": torch.tensor([1.53, 1.53, 1.53], dtype=dtype),
            },
            angles={
                "k": torch.tensor([100.0, 100.0], dtype=dtype),
                "theta0": torch.tensor([math.radians(112.0), math.radians(112.0)], dtype=dtype),
            },
            propers={
                "k1": torch.tensor([1.5], dtype=dtype),
                "k2": torch.tensor([3.0], dtype=dtype),
                "k3": torch.tensor([0.5], dtype=dtype),
                "k4": torch.tensor([0.1], dtype=dtype),
            },
        )
    )


def _rotation(rng: np.random.Generator) -> np.ndarray:
    """A uniformly random rotation matrix ``(3, 3)`` from a normalised quaternion."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def water_ion_geometry() -> tuple[
    list[str], np.ndarray, list[tuple[int, int]], list[tuple[int, int, int]]
]:
    """Place eight TIP3P waters and two ions in a cubic box using a fixed seed."""
    rng = np.random.default_rng(SEED)
    heavy: list[np.ndarray] = []
    span = BOX_A - 2 * MARGIN_A
    while len(heavy) < N_WATER + 2:
        candidate = MARGIN_A + rng.random(3) * span
        deltas = [candidate - other for other in heavy]
        if all(
            float(np.linalg.norm(d - BOX_A * np.round(d / BOX_A))) >= MIN_HEAVY_A for d in deltas
        ):
            heavy.append(candidate)

    labels: list[str] = []
    positions: list[np.ndarray] = []
    bonds: list[tuple[int, int]] = []
    angles: list[tuple[int, int, int]] = []
    half = math.radians(HOH_DEG) / 2.0
    for w in range(N_WATER):
        rotation = _rotation(rng)
        oxygen = heavy[w]
        arm1 = rotation @ (OH_A * np.array([math.cos(half), math.sin(half), 0.0]))
        arm2 = rotation @ (OH_A * np.array([math.cos(half), -math.sin(half), 0.0]))
        index = len(positions)
        positions += [oxygen, oxygen + arm1, oxygen + arm2]
        labels += ["O", "H", "H"]
        bonds += [(index, index + 1), (index, index + 2)]
        angles.append((index + 1, index, index + 2))
    for offset, name in enumerate(("Na", "Cl")):
        positions.append(heavy[N_WATER + offset])
        labels.append(name)

    xyz = np.asarray(positions, dtype=float)
    xyz += rng.normal(scale=DISTORT_A, size=xyz.shape)
    return labels, xyz, bonds, angles


def water_ion_frame() -> Frame:
    """One periodic frame for the entire water/ion system."""
    labels, xyz, bonds, angles = water_ion_geometry()
    frame = Frame(meta={"total_charge": 0.0})
    # The lattice is the frame's own: molpy holds the lattice vectors as the
    # columns of ``Box.matrix`` and the collate transposes them into the rows
    # of ``graphs.cell``.
    frame.box = Box(np.eye(3) * BOX_A)
    frame["atoms"] = {
        "number": np.array([SPECIES[t][4] for t in labels], dtype=np.int64),
        "x": np.ascontiguousarray(xyz[:, 0]),
        "y": np.ascontiguousarray(xyz[:, 1]),
        "z": np.ascontiguousarray(xyz[:, 2]),
    }
    # Per-atom float columns on the block the line above built.
    frame["atoms"]["charge"] = np.array([SPECIES[t][2] for t in labels], dtype=np.float64)
    frame["atoms"]["mass"] = np.array([SPECIES[t][3] for t in labels], dtype=np.float64)
    frame["bonds"] = {
        "atomi": np.array([b[0] for b in bonds], dtype=np.int64),
        "atomj": np.array([b[1] for b in bonds], dtype=np.int64),
        "type_id": np.zeros(len(bonds), dtype=np.int64),
    }
    frame["angles"] = {
        "atomi": np.array([a[0] for a in angles], dtype=np.int64),
        "atomj": np.array([a[1] for a in angles], dtype=np.int64),
        "atomk": np.array([a[2] for a in angles], dtype=np.int64),
    }
    return frame


def water_ion_batch(dtype: torch.dtype = torch.float64) -> TensorDict:
    """Place periodic neighbours at the cutoff used by the force field."""
    batch = collate_molecules([water_ion_frame()], dtype=dtype)
    # The frame declared its net charge; this only normalises the dtype.
    TotalCharge().execute(batch)
    neighbors = water_ion_ff(batch, dtype=dtype).neighbor_list(pbc=True)
    assert neighbors.cutoff == CUTOFF_A, f"unexpected neighbour cutoff {neighbors.cutoff} Å"
    neighbors.execute(batch)
    return batch


def water_ion_ff(
    batch: TensorDict,
    *,
    calculator: str = "pme",
    dtype: torch.dtype = torch.float64,
) -> ForceField:
    """Build the same force field with the selected lattice-sum calculator."""
    labels = _labels_of(batch)
    # ``bonds`` is the schema's ``(2, N)`` COO under ``batch_size=[]``, so the
    # bond count is that block's second axis; the valence namespaces keep their
    # 1-D columns and are sized by their own batch size.
    n_bonds = int(batch["bonds", "bond_index"].shape[1])
    n_angles = int(batch["angles"].batch_size[0])
    return (
        ForceField(
            name="water-ion",
            units="real",
            nonbonded_scaling=NonbondedScaling(
                charge=ExclusionScales(0.0, 0.0, 0.5),
                lj=ExclusionScales(0.0, 0.0, 0.5),
            ),
        )
        .def_atomstyle("full")
        .def_bondstyle("harmonic")
        .def_anglestyle("harmonic")
        .def_pairstyle("lj/cut", cutoff=CUTOFF_A, switch_start=SWITCH_START_A)
        .def_pairstyle(
            "coulomb",
            calculator=calculator,
            smearing=SMEARING_A,
            real_space_cutoff=CUTOFF_A,
            mesh_spacing=MESH_SPACING_A,
            lr_wavelength=LR_WAVELENGTH_A,
        )
        .with_params(
            bonds={
                "k": torch.full((n_bonds,), BOND_K, dtype=dtype),
                "r0": torch.full((n_bonds,), OH_A, dtype=dtype),
            },
            angles={
                "k": torch.full((n_angles,), ANGLE_K, dtype=dtype),
                "theta0": torch.full((n_angles,), math.radians(HOH_DEG), dtype=dtype),
            },
            atoms={
                "charge": batch["atoms", "charge"],
                "epsilon": torch.tensor([SPECIES[t][0] for t in labels], dtype=dtype),
                "sigma": torch.tensor([SPECIES[t][1] for t in labels], dtype=dtype),
            },
        )
    )


def _labels_of(batch: TensorDict) -> list[str]:
    """Species labels of the periodic batch, recovered from ``atoms.Z``."""
    by_z = {spec[4]: name for name, spec in SPECIES.items()}
    return [by_z[int(z)] for z in batch["atoms", "Z"].tolist()]


class EnergyTrace(MDHook):
    """Total MD energy at each completed NVE step."""

    def __init__(self) -> None:
        self.energies: list[float] = []

    def on_step_end(self, runner: MDRunner, step: int, obs: MDObservables) -> None:
        self.energies.append(float(obs.total.detach().cpu()))


def check_point(case: str, field: ForceField, batch: TensorDict) -> tuple[float, torch.Tensor]:
    potentials = field.to_potentials()
    energy = float(potentials.calc_energy(batch).detach())
    forces = _forces(potentials, batch).detach()
    values = energy, float(forces.abs().max())
    np.testing.assert_allclose(values, REFERENCES[case], rtol=1e-10, atol=0.0)
    print(f"{case}: E={energy:.16g} kcal/mol, max|F|={values[1]:.16g} kcal/(mol Å)")
    return energy, forces


def butane(steps: int, dt: float) -> None:
    batch = butane_batch()
    field = synthetic_opls_ff()
    check_point("butane", field, batch)
    dtype = torch.float64
    velocities = 1e-4 * torch.randn(4, 3, dtype=dtype, generator=torch.Generator().manual_seed(0))
    batch["atoms", "vel"] = velocities - velocities.mean(dim=0)
    batch["atoms", "mass"] = torch.full((4,), 12.011, dtype=dtype)
    trace = EnergyTrace()
    md = MD(dtype).set_forcefield(field).set_integrator(VelocityVerletIntegrator(dt))
    md.set_hooks([trace]).run(batch, steps)
    assert len(trace.energies) == steps and np.isfinite(trace.energies).all()
    print(
        f"{steps} NVE steps at {dt:g} fs, total energy span {np.ptp(trace.energies):.3g} amu Å²/fs²"
    )


def periodic() -> None:
    batch = water_ion_batch()
    energy, forces = check_point("periodic", water_ion_ff(batch, calculator="ewald"), batch)
    mesh = water_ion_ff(batch, calculator="pme").to_potentials()
    mesh_energy = float(mesh.calc_energy(batch).detach())
    mesh_forces = _forces(mesh, batch).detach()
    print(
        f"PME vs Ewald: ΔE={mesh_energy - energy:.6g} kcal/mol, "
        f"max|ΔF|={float((mesh_forces - forces).abs().max()):.6g} kcal/(mol Å)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("butane", "periodic"), required=True)
    parser.add_argument("--steps", type=int, default=200, help="NVE steps for butane")
    parser.add_argument("--dt", type=float, default=0.5, help="butane timestep in fs")
    args = parser.parse_args()
    if args.case == "butane":
        if args.steps < 1 or args.dt <= 0:
            parser.error("NVE steps and timestep must be positive")
        butane(args.steps, args.dt)
    else:
        periodic()
