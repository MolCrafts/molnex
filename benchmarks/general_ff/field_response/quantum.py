"""Isolated closed-shell linear response to three uniform fields and five field gradients."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import molpy as mp
import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.data.nist import BOHR
from pyscf.scf import cphf

from field_response import common as c

METHOD = dict(
    xc="PBE0",
    basis="def2-tzvpd",
    aux="def2-universal-jkfit",
    level=2,
    tol=1.0e-10,
    response=1.0e-10,
    limit=80,
    length_A=c.LENGTH,
)
PROBES = (0, 1)
STEP = 1.0e-4


def header(token):
    c.require(abs(BOHR - c.BOHR) < 1.0e-7, "Unexpected a.u. conversion")
    return dict(
        source=c.digest(__file__),
        common=c.digest(c.__file__),
        graphs=token,
        spec=c.SPEC,
        method=METHOD,
        bohr=BOHR,
        pyscf=pyscf.__version__,
        numpy=np.__version__,
        threads=lib.num_threads(),
    )


def electronic(row):
    x = np.asarray(row["xyz"], float)
    x, _ = mp.op.center_points(x)
    mol = gto.M(
        atom=list(zip(row["z"], x.tolist(), strict=True)),
        unit="Angstrom",
        charge=0,
        spin=0,
        basis=METHOD["basis"],
        cart=False,
        verbose=0,
        max_memory=3200,
    )
    mf = dft.RKS(mol, xc=METHOD["xc"]).density_fit(auxbasis=METHOD["aux"])
    mf.grids.level = METHOD["level"]
    mf.conv_tol = METHOD["tol"]
    mf.conv_tol_grad = 3.0e-7
    mf.max_cycle = METHOD["limit"]
    mf.chkfile = None
    val = float(mf.kernel())
    c.require(
        mf.converged and np.isfinite(val) and mol.nelectron == sum(row["z"]), "Unconverged RKS"
    )
    n = mol.nao_nr()
    r = mol.intor("int1e_r", comp=3)
    rr = mol.intor("int1e_rr", comp=9).reshape(3, 3, n, n)
    q = np.einsum("kij,ijab->kab", c.basis(), rr) * BOHR / (2 * c.LENGTH)
    probe = np.concatenate((r, q), 0)
    np.testing.assert_allclose(probe, probe.transpose(0, 2, 1), rtol=0, atol=1.0e-10)
    drift = abs(np.trace(mf.make_rdm1() @ mf.get_ovlp()) - mol.nelectron)
    c.require(drift < 1.0e-7, "Charge error")
    return mf, probe, dict(energy=val, electrons=float(drift), nao=n, cycles=mf.cycles)


def response(mf, operators):
    occ = mf.mo_occ
    c.require(set(occ) == {0.0, 2.0}, "Closed shells only")
    mo = mf.mo_coeff
    co, cv = mo[:, occ > 0], mo[:, occ == 0]
    excitation = mf.mo_energy[occ == 0, None] - mf.mo_energy[occ > 0][None, :]
    c.require(excitation.min() > 0.0, "Missing gap")
    vresp = mf.gen_response(hermi=1)

    def density(y):
        y = y.reshape(-1, cv.shape[1], co.shape[1])
        partial = cv @ y @ co.T
        return (partial + partial.transpose(0, 2, 1)) * 2

    def induced(y):
        return (cv.T @ vresp(density(y)) @ co).reshape(y.shape)

    perturb = cv.T @ operators @ co
    rotated, _ = cphf.solve(
        induced,
        mf.mo_energy,
        occ,
        perturb,
        tol=METHOD["response"],
        max_cycle=METHOD["limit"],
        verbose=0,
    )
    residual = excitation[None] * rotated + induced(rotated) + perturb
    dp = density(rotated)
    raw = -np.einsum("iab,jba->ij", operators, dp) * BOHR**3
    result = (raw + raw.T) * 0.5
    error = dict(
        asymmetry=float(abs(raw - raw.T).max()),
        residual=float(abs(residual).max()),
        charge=float(abs(np.einsum("iab,ba->i", dp, mf.get_ovlp())).max()),
        gap=float(excitation.min()),
        lowest=float(np.linalg.eigvalsh(result).min()),
    )
    c.require(
        error["asymmetry"] < 2.0e-6
        and error["residual"] < 1.0e-7
        and error["charge"] < 1.0e-8
        and error["lowest"] > 0.0
        and np.isfinite(result).all(),
        f"Unstable field response {error}",
    )
    return result, error


def probe(mf, operators, tensor):
    # The nuclear term is constant or linear in the perturbation. Its second derivative vanishes.
    start = mf.make_rdm1()
    h0 = mf.get_hcore()
    checks = []
    for vec in (
        np.array([1.0, 2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0, -1.0, 2.0, -2.0, 1.0]),
    ):
        vec = vec / np.linalg.norm(vec)
        dh = np.einsum("i,iab->ab", vec, operators)
        moments = []
        for sign in (-1.0, 1.0):
            hm = h0 + (sign * STEP) * dh
            mf.get_hcore = lambda *args, h=hm: h
            mf.conv_tol = 1.0e-13
            mf.conv_tol_grad = 1.0e-9
            mf.kernel(dm0=start.copy())
            c.require(mf.converged, "Finite-field convergence")
            moments.append(np.einsum("iab,ba->i", operators, mf.make_rdm1()))
        fd = -(moments[1] - moments[0]) * BOHR**3 / (2 * STEP)
        exact = tensor @ vec
        delta = float(abs(fd - exact).max())
        checks.append(
            dict(delta=delta, field=vec.tolist(), fd=fd.tolist(), linear=exact.tolist())
        )
    c.require(max(v["delta"] for v in checks) < 0.002, f"Wrong field curvature {checks}")
    return checks


def compute(row, meta):
    t = time.monotonic()
    mf, operators, trace = electronic(row)
    print("SCF", row["index"], trace, round(time.monotonic() - t, 2), flush=True)
    result, check = response(mf, operators)
    fd = probe(mf, operators, result) if row["index"] in PROBES else []
    print(
        "response",
        row["index"],
        check,
        [r["delta"] for r in fd],
        round(time.monotonic() - t, 2),
        flush=True,
    )
    return dict(
        index=row["index"],
        header=meta,
        scf=trace,
        numerics=check,
        fd=fd,
        tensor=result.tolist(),
        seconds=time.monotonic() - t,
    )


def run(root, token, index, count, approval):
    rows = c.roster(root, token)["records"]
    meta = header(token)
    if index < 0:
        ids = PROBES
        name = "pilot"
        c.require(approval is None, "Not a pilot")
    else:
        p = c.read(root / "records/pilot.json", approval)
        c.require(
            approval
            and p["header"] == meta
            and set(p["outputs"]) == {"00", "01"}
            and 0 <= index < count <= 4,
            "Unverified field pilot",
        )
        for k, h in p["outputs"].items():
            row = c.read(root / "qm" / (k + ".json"), h)
            c.require(
                len(row["fd"]) == 2 and max(t["delta"] for t in row["fd"]) < 0.002,
                "Failed pilot",
            )
        ids = list(range(2, len(rows)))[index::count]
        name = f"part-{count}-{index}"
    out = {}
    for i in ids:
        namei = f"{i:02d}"
        path = root / "qm" / (namei + ".json")
        if path.exists():
            earlier = c.read(path)
            c.require(
                earlier["index"] == i and earlier["header"] == meta,
                "Existing result incompatible",
            )
            out[namei] = c.digest(path)
        else:
            out[namei] = c.save(path, compute(rows[i], meta))
    print(
        c.save(
            root / "records" / (name + ".json"),
            dict(header=meta, outputs=out, approval=approval),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("token")
    p.add_argument("--index", type=int, default=-1)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--approval")
    run(**vars(p.parse_args()))
