"""Conventional (non-density-fitted) PBE0 control on one side of the symmetric scan."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from three_axis import labels

PLAN = "e7222d7135a7585c73acb1da6a672b5f096636b80b2ba1d779d9a063ab690b57"
SEALED = "097c6787dc0a595b4f803eef566f97b7d97878f36d03dd2812760bdbdf2421b3"


def solve(r):
    import time

    import pyscf
    from pyscf import dft, gto, lib
    from pyscf.data.nist import BOHR

    lib.num_threads(1)
    start = time.monotonic()
    z = np.asarray(r["z"])
    x = np.asarray(r["x"])
    mol = gto.M(
        atom=list(zip(r["z"], x, strict=True)),
        basis="def2-tzvpd",
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=0,
        max_memory=4800,
    )
    mf = dft.RKS(mol, xc="pbe0")
    mf.grids.level = 5
    mf.conv_tol = 1.0e-12
    mf.conv_tol_grad = 1.0e-8
    mf.direct_scf_tol = 1.0e-14
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    c.require(mf.converged and mol.nelectron == int(z.sum()), "Conventional SCF failed")
    dm = mf.make_rdm1()
    count = float(np.einsum("ij,ji->", mf.get_ovlp(), dm))
    c.require(abs(count - z.sum()) < 1.0e-7 and np.isfinite(mf.e_tot), "Wrong SCF count")
    dip = np.asarray(mf.dip_moment(unit="AU", verbose=0, origin=(0.0, 0.0, 0.0))) * BOHR
    calc = x.T @ z - np.einsum("aij,ji->a", mol.intor("int1e_r", comp=3), dm) * BOHR
    np.testing.assert_allclose(dip, calc, rtol=0, atol=1e-9)
    return dict(
        uid=r["uid"],
        energy=float(mf.e_tot),
        dipole=dip.tolist(),
        electron_error=abs(count - int(z.sum())),
        source=labels.LOCK,
        plan=PLAN,
        program=c.digest(__file__),
        version=pyscf.__version__,
        seconds=time.monotonic() - start,
    )


def run(root):
    c.require(
        c.digest(Path(__file__).with_name("CONTROL.md")) == PLAN
        and c.digest(root / "records/results.json") == SEALED,
        "Unsealed control",
    )
    _, rows = labels.load(root)
    items = [r for r in rows if r["h"] >= 0]
    c.require(len(items) == 28, "Incomplete hemisphere")
    receipts = {}
    for i, r in enumerate(sorted(items, key=lambda r: (r["h"] != 0.20, r["h"])), 1):
        path = root / "strict" / (r["uid"] + ".json")
        if not path.exists():
            print("starting", i, r["uid"])
            c.save(path, solve(r))
        rec = c.read(path)
        c.require(
            rec["program"] == c.digest(__file__)
            and rec["uid"] == r["uid"]
            and rec["plan"] == PLAN
            and rec["source"] == labels.LOCK
            and rec["version"] == "2.15.1"
            and rec["electron_error"] < 1.0e-7,
            "Unverified control",
        )
        receipts[r["uid"]] = c.digest(path)
        print("finished", i, r["uid"], round(rec["seconds"], 2), rec["dipole"][2])
    print(
        c.save(
            root / "records/strict.json",
            dict(plan=PLAN, source=SEALED, files=receipts, program=c.digest(__file__)),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
