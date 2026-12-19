"""CPU joint density fitting and conventional four-centre J, on fixed fit examples."""

from __future__ import annotations

import argparse
import resource
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from pyscf import df
from scipy.linalg import block_diag

from generalization import density, dft
from medium_coulomb import basis
from rigid_force.references import digest, write


def compute(a, b, mol, exact=False):
    fitting = df.DF(mol, auxbasis=dft.method()["fit"])
    m = SimpleNamespace(with_df=fitting)
    prediction = density.diagnostics(a, b, mol, m, block_diag(a["dm"], b["dm"]), False, exact)
    if max(abs(x) for x in prediction.pop("response")) > 1.0e-12:
        raise ValueError("Changed density")
    return prediction


def worker(root, parent, index, exact):
    roster = basis.Roster(root, parent, "fit")
    i, j = roster.probes()[index]
    start = perf_counter()
    a, b, mol = roster.frame(i, j)
    print("loaded", index, i, j, mol.nao, a["errors"], b["errors"], flush=True)
    prepared = perf_counter()
    result = compute(a, b, mol, exact)
    stop = perf_counter()
    record = dict(
        index=index,
        split="fit",
        versions=roster.versions,
        spec=basis.SPEC,
        source=basis.ISOLATED,
        basis=digest(Path(basis.__file__)),
        program=digest(Path(__file__)),
        i=i,
        j=j,
        nao=mol.nao,
        exact=exact,
        errors=[x["errors"] for x in (a, b)],
        result=result,
        load=prepared - start,
        seconds=stop - prepared,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print("completed", record["seconds"], record["rss_kib"], result, flush=True)
    folder = root / "pilot"
    folder.mkdir(exist_ok=True)
    print(write(folder / (("exact-" if exact else "joint-") + str(index) + ".json"), record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("index", type=int, choices=range(6))
    p.add_argument("--exact", action="store_true")
    worker(**vars(p.parse_args()))
