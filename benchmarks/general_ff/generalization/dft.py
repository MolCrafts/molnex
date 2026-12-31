"""Bounded first-principles calibration outside the model or MD execution path.

All three RKS calculations use the same atom positions and charge convention.
No FF charges or geometries inferred by a model enter SCF.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyscf
from pyscf import dft, gto, lib

PILOT = "2114ed626722eb79788200a6ec627ce1a4404cba1d69284cd2af94a17aaadd51"
KCAL = 627.5094740631


def method(xc="wb97m-v", basis="def2-tzvpd", level=2, nlc=1):
    return dict(xc=xc, basis=basis, level=level, nlc=nlc, fit="def2-universal-jkfit", tol=1e-9)


def versions(gpu):
    status = dict(pyscf=pyscf.__version__, numpy=np.__version__, threads=lib.num_threads())
    if gpu:
        import cupy as cp
        import gpu4pyscf

        dev = cp.cuda.runtime.getDeviceProperties(0)
        status.update(
            package=gpu4pyscf.__version__,
            cupy=cp.__version__,
            model=dev["name"].decode(),
            memory=int(dev["totalGlobalMem"]),
            cards=cp.cuda.runtime.getDeviceCount(),
        )
        cp.cuda.Stream.null.synchronize()
        if status["cards"] != 1 or "A100" not in status["model"]:
            raise RuntimeError(status)
    return status


def scf(z, x, config, gpu=False, net=0, first=None, observe=None):
    t = time.monotonic()
    z = [int(v) for v in z]
    x = np.asarray(x, float)
    if x.shape != (len(z), 3) or not np.isfinite(x).all() or (sum(z) - net) % 2:
        raise ValueError("Need finite, closed-shell geometry")
    mol = gto.M(
        atom=list(zip(z, x.tolist(), strict=True)),
        basis=config["basis"],
        unit="Angstrom",
        charge=int(net),
        spin=0,
        verbose=0,
        max_memory=5200,
        cart=False,
    )
    m = dft.RKS(mol, xc=config["xc"]).density_fit(auxbasis=config["fit"])
    m.conv_tol = config["tol"]
    m.max_cycle = 80
    m.chkfile = None
    m.grids.level = config["level"]
    m.nlcgrids.level = config["nlc"]
    if gpu:
        import cupy as cp

        m = m.to_gpu()
        if first is not None:
            first = cp.asarray(first)
    if m.grids.level != config["level"] or m.nlcgrids.level != config["nlc"] or not m.do_nlc():
        raise ValueError("Missing non-local correlation or wrong grid")
    kw = {} if first is None else dict(dm0=first)
    value = float(m.kernel(**kw))
    if not m.converged or not np.isfinite(value):
        raise ValueError(("Non-converged RKS", z, value))
    dm = m.make_rdm1()
    if gpu:
        dm = cp.asnumpy(dm)
    overlap = mol.intor_symmetric("int1e_ovlp")
    drift = float(abs(np.einsum("ij,ji", dm, overlap) - mol.nelectron))
    if drift > 1e-7 or not np.isfinite(dm).all():
        raise ValueError("Invalid density")
    result = dict(
        energy=value,
        electron_error=drift,
        nao=mol.nao_nr(),
        cycles=int(m.cycles),
        grid=len(m.grids.weights),
        nlc=len(m.nlcgrids.weights),
        seconds=time.monotonic() - t,
    )
    if gpu:
        result["reserved"] = cp.get_default_memory_pool().total_bytes()
    if observe is not None:
        observe(mol, m, dm, result)
    return result, dm


def run(record, config, gpu=False):
    n = record["n"]
    z, x = record["z"], np.array(record["x"], float)
    if record["net"] != 0:
        raise ValueError("Neutral pilot only")
    t = time.monotonic()
    parts = []
    for sl in [slice(None, n), slice(n, None), slice(None)]:
        result, _ = scf(z[sl], x[sl], config, gpu)
        parts.append(result)
        print(len(z[sl]), result, flush=True)
    a, b, ab = [r["energy"] for r in parts]
    val = (ab - a - b) * KCAL
    return dict(
        components=parts,
        energy=val,
        reference=record["ref"],
        delta=val - record["ref"],
        seconds=time.monotonic() - t,
    )


def pilot(a):
    if not 1 <= len(a.index) <= 21 or not 1 <= a.level <= 4 or not 0 <= a.nlc <= 3:
        raise ValueError("Pilot bounds")
    src = a.root / "records/pilot.json"
    if hashlib.sha256(src.read_bytes()).hexdigest() != PILOT:
        raise ValueError("Wrong pilot")
    data = json.loads(src.read_bytes())["records"]
    cfg = method(level=a.level, nlc=a.nlc)
    cfg["basis"] = a.basis
    cfg["xc"] = a.xc
    info = versions(a.gpu)
    print(info, cfg, flush=True)
    results = []
    for idx in a.index:
        entry = run(data[idx], cfg, a.gpu)
        entry["index"] = idx
        results.append(entry)
        print("summary", idx, entry["seconds"], entry["energy"], entry["delta"], flush=True)
        gc.collect()
    output = dict(
        input=PILOT,
        version=info,
        config=cfg,
        program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        results=results,
    )
    a.output.write_text(json.dumps(output, sort_keys=True, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--level", type=int, default=2)
    p.add_argument("--nlc", type=int, default=1)
    p.add_argument(
        "--basis", choices=("def2-tzvpd", "def2-svpd", "def2-tzvp"), default="def2-tzvpd"
    )
    p.add_argument("--xc", choices=("wb97m-v", "wb97x-v"), default="wb97m-v")
    p.add_argument("index", nargs="+", type=int, choices=range(21))
    pilot(p.parse_args())
