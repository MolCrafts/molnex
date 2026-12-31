"""Reconstitute neutral isolated densities without reading any dimer targets."""

from __future__ import annotations

import functools
from pathlib import Path

import molpy as mp
import numpy as np
from pyscf import gto

from generalization import density, dft
from medium_contacts import ledger
from medium_contacts import quantum as qm
from rigid_force.references import digest, read

SPEC = "d5520d2ce70e75d241385bcfbdf924b7e5753d95bfd01a506748f7fc2dfac8da"
PLAN = "59a9c7dcd1f33b28e3fb6a63d3c326d30e588723f89258eaf7d6021fb2ff1097"
ISOLATED = "417ea31e6add50c5bb376384149111af52b20de9919c9b01933f8f116d14f0ab"
JOINT = "05d2f5df2e89a2ed042476d2810204c124b734a85a8c2d35b7d65301607d6445"
CHECK = "1ef0a3b8435bcd8ff5a4c9798a89f17c30bf4453d81ece38d739b33dfd8f15bb"
COUNTS = dict(fit=2432, dev=320, confirm=384)


def environment():
    versions = dft.versions(False)
    if (
        versions["pyscf"] != "2.15.1"
        or versions["threads"] != 1
        or digest(Path(density.__file__)) != JOINT
        or digest(Path(ledger.__file__)) != CHECK
        or not dft.KCAL == 627.5094740631
    ):
        raise ValueError("Changed reference implementation or threading")
    return versions


def molecule(z, x):
    mol = gto.M(
        atom=list(zip(z, x.tolist(), strict=True)),
        basis=dft.method()["basis"],
        unit="Angstrom",
        spin=0,
        charge=0,
        cart=False,
        verbose=0,
        max_memory=2500,
    )
    np.testing.assert_array_equal(mol.atom_charges(), z)
    np.testing.assert_allclose(mol.atom_coords(unit="Angstrom"), x, atol=1.0e-11, rtol=0.0)
    return mol


def check_dm(dm, overlap, n):
    if (
        not np.isfinite(dm).all()
        or dm.ndim != 2
        or dm.shape[0] != dm.shape[1]
        or dm.shape != overlap.shape
        or not np.isfinite(overlap).all()
    ):
        raise ValueError("Invalid AO ordering")
    errors = {
        "asymmetry": float(np.max(abs(dm.T - dm))),
        "electrons": float(abs(np.einsum("ij,ji", dm, overlap) - n)),
        "idempotency": float(np.max(abs(dm @ overlap @ dm - 2 * dm))),
    }
    if errors["asymmetry"] >= 1.0e-10 or max(errors.values()) >= 1.0e-7:
        raise ValueError(("Incorrect isolated density", errors))
    return errors


class Roster:
    def __init__(self, root, parent, split):
        self.versions = environment()
        self.parent = parent
        plan = read(parent / "evidence/plan.json", PLAN)
        status = read(parent / "qm/isolated.json", ISOLATED)
        if (
            digest(root / "evidence/spec.md") != SPEC
            or plan["counts"] != COUNTS
            or status["plan"] != PLAN
            or status["split"] != "isolated"
            or len(status["files"]) != 1795
        ):
            raise ValueError("Invalid label source")
        self.doc = qm.manifest(parent)
        groups, orientations = ledger.sources(self.doc, COUNTS)
        self.indices = groups[split]
        self.allowed = set(orientations[split])
        self.split = split
        self.files = status["files"]
        self.load = functools.lru_cache(maxsize=128)(self._load)

    def probes(self):
        if self.split != "fit":
            raise ValueError("Calibration requires fit only")
        positions = {self.doc["records"][i]["key"]: i for i in self.indices}
        return [(positions[k], j) for k, j in self.doc["probes"]]

    def _load(self, uid):
        if uid not in self.allowed:
            raise ValueError("Different split")
        folder = self.parent / "qm/isolated"
        orig = ledger.verify_mono(self.doc, folder, uid, PLAN, self.files[uid])
        dm = np.load(folder / (uid + ".npy"), allow_pickle=False)
        z, x, n = qm.geometry(self.doc, uid)
        mol = molecule(z, x)
        if mol.nao != n or dm.shape != (n, n) or orig["report"]["nao"] != n:
            raise ValueError("Wrong AO count")
        stats = check_dm(dm, mol.intor_symmetric("int1e_ovlp"), mol.nelectron)
        return dict(
            dm=dm,
            report=orig["report"],
            z=z,
            x=x,
            config=dft.method(),
            v=mol.intor_symmetric("int1e_nuc"),
            nuc=float(mol.energy_nuc()),
            errors=stats,
            source=orig["array"],
        )

    def frame(self, i, j):
        if i not in self.indices or j not in (0, 1, 2):
            raise ValueError("Unknown frame")
        record = self.doc["records"][i]
        pose = record["poses"][j]
        if record["split"] != self.split or any(
            self.doc["orientations"][pose[side]]["id"] != record[key]
            for side, key in (("a", "left"), ("b", "right"))
        ):
            raise ValueError("Misaligned identity")
        a, b = (self.load(pose[k]) for k in ("a", "b"))
        xa, xb = a["x"], mp.op.transform_points(b["x"], np.eye(3), pose["shift"])
        density.check(a, xa, dft.method())
        density.check(b, xb, dft.method())
        if (
            abs(
                mp.Box(mp.core.Cell.undefined()).pairwise_distances(xa, xb).min()
                - pose["nearest"]
            )
            >= 1.0e-10
        ):
            raise ValueError("Mismatched separation")
        mol = molecule(a["z"] + b["z"], np.concatenate((xa, xb)))
        if (
            mol.nao != record["basis"]
            or mol.nao != len(a["dm"]) + len(b["dm"])
            or mol.aoslice_by_atom()[len(a["z"]) - 1, -1] != len(a["dm"])
        ):
            raise ValueError("Basis mismatch")
        return a, b, mol
