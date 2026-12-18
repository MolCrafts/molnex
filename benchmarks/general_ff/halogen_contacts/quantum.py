"""Isolated CPU PySCF calls for rigid dimer energies including iodine def2 ECP."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import pyscf
from pyscf import dft, gto, lib
from scipy.linalg import block_diag

DESIGN = "95c53fece9cb7aba9f17f54f4c25c0bc77ad77e85c44463f3d03773c9fdf3d32"
PLAN = "8ae32aa82a6760d4f189d8aa3481fd3d5020252567f0b130754e43f907a7b02d"
KCAL = 627.5094740631
AO = {1: 9, 6: 37, 7: 37, 8: 40, 9: 40, 15: 43, 35: 57, 53: 59}
LEVELS = {"standard": (2, 1), "dense": (3, 2)}
THREADS = 4
BASIS = "def2-tzvpd"
DF = "def2-universal-jkfit"
XC = "wb97m-v"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, record):
    if path.exists():
        raise FileExistsError(path)
    data = (
        json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    )
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        tmp = Path(td) / "record"
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return digest(path)


def load(root):
    file = root / "records/design.json"
    if digest(file) != DESIGN or digest(root / "evidence/spec.md") != PLAN:
        raise ValueError("Changed protocol")
    book = json.loads(file.read_bytes())
    if book["spec"] != PLAN:
        raise ValueError("Wrong source")
    return book


def validate_workers():
    if pyscf.__version__ != "2.15.1" or lib.num_threads() != THREADS:
        raise ValueError("Unexpected PySCF runtime")
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1" or os.environ.get("MKL_NUM_THREADS") != "1":
        raise ValueError("Uncontrolled BLAS threads")
    ecp = gto.basis.load_ecp(BASIS, "I")
    if ecp[0] != 28 or ecp != gto.basis.load_ecp("def2-tzvp", "I"):
        raise ValueError("Missing or different embedded iodine ECP")


def molecule(z, x):
    x = np.asarray(x, float)
    if x.shape != (len(z), 3) or not np.isfinite(x).all() or sum(z) % 2 or set(z) - set(AO):
        raise ValueError("Invalid neutral closed-shell geometry")
    valence = np.asarray([25 if v == 53 else v for v in z])
    # The PySCF file def2-tzvpd.dat contains both the orbitals and def2 ECP.
    ecp = {"I": BASIS} if 53 in z else {}
    mol = gto.M(
        atom=list(zip(z, x.tolist(), strict=True)),
        basis=BASIS,
        ecp=ecp,
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=0,
        max_memory=4400,
        cart=False,
    )
    if (
        mol.nao_nr() != sum(AO[v] for v in z)
        or mol.nelectron != int(valence.sum())
        or not np.array_equal(mol.atom_charges(), valence)
        or any(mol.atom_nelec_core(i) != (28 if k == 53 else 0) for i, k in enumerate(z))
    ):
        raise ValueError("ECP, electron count, or basis mismatch")
    return mol


def solve(z, x, level="standard", first=None):
    start = time.monotonic()
    gc.collect()
    mol = molecule(z, x)
    if first is not None and first.shape != (mol.nao_nr(),) * 2:
        raise ValueError("Invalid initial density")
    engine = dft.RKS(mol, xc=XC).density_fit(auxbasis=DF)
    engine.conv_tol = 1e-9
    engine.max_cycle = 80
    engine.chkfile = None
    engine.grids.level, engine.nlcgrids.level = LEVELS[level]
    if not engine.do_nlc():
        raise ValueError("Non-local correlation disabled")
    energy = float(engine.kernel(**({} if first is None else {"dm0": first})))
    if not engine.converged or not math.isfinite(energy):
        raise ArithmeticError("Unconverged RKS")
    dm = np.array(engine.make_rdm1())
    s = mol.intor_symmetric("int1e_ovlp")
    err = abs(float(np.einsum("ij,ji", dm, s)) - mol.nelectron)
    if not err < 1e-7 or not np.isfinite(dm).all():
        raise ValueError("Electron check failed")
    j = mol.nelectron // 2
    homo, lumo = map(float, engine.mo_energy[j - 1 : j + 1])
    meta = dict(
        energy=energy,
        converged=True,
        electrons=mol.nelectron,
        core=sum(z) - mol.nelectron,
        error=err,
        basis=mol.nao_nr(),
        cycles=int(engine.cycles),
        homo=homo,
        gap=lumo - homo,
        grid=len(engine.grids.weights),
        nonlocal_grid=len(engine.nlcgrids.weights),
        level=level,
        initial="default" if first is None else "density_blocks",
        seconds=time.monotonic() - start,
        rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    )
    return meta, dm


def dimer(row, k, monomers, level="standard", default=False):
    p = row["poses"][k]
    n = row["n"]
    xyz = np.asarray(p["x"])
    z = row["z"]
    (a, u), (b, v) = monomers
    if u.shape != (sum(AO[i] for i in z[:n]),) * 2 or v.shape != (sum(AO[i] for i in z[n:]),) * 2:
        raise ValueError("Monomer AO or order mismatch")
    if a["level"] != level or b["level"] != level:
        raise ValueError("Different grids")
    start = None if default else block_diag(u, v)
    ab, _ = solve(z, xyz, level, start)
    if ab["electrons"] != a["electrons"] + b["electrons"] or ab["core"] != a["core"] + b["core"]:
        raise ValueError("Charge mismatch")
    value = (ab["energy"] - a["energy"] - b["energy"]) * KCAL
    return dict(
        key=row["key"],
        identity=row["identity"],
        pose=k,
        angle=p["angle"],
        distance=p["distance"],
        level=level,
        interaction=value,
        monomers=[a["energy"], b["energy"]],
        combined=ab,
    )
