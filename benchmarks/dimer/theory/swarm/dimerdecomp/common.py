"""Shared helpers: data access, sample selection, molecule building. Analysis only (no potential model)."""
from pathlib import Path
import numpy as np
from pyscf import gto, scf

BOHR = 0.529177210903
KCAL = 627.5094740631
EV = 27.211386245988
ROOT = Path("/mdata/lijichen/physics-mlip/lab/projects/configurable-mlip/work/scaling-5090/data")
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
SYM = {1: "H", 6: "C", 8: "O"}
ROLE = {4: ["C(H2CO)", "O(H2CO)", "H(H2CO)", "H(H2CO)"],
        6: ["C(MeOH)", "O(MeOH)", "H(methyl)", "H(methyl)", "H(methyl)", "H(hydroxyl)"]}
NA = {1: 4, 5: 6}


def dmin_of(x, nA):
    D = np.linalg.norm(x[:, :nA, None] - x[:, None, nA:], axis=-1)
    return D.reshape(len(x), -1).min(1)


def sample(system, n_dev=96, n_stress=32, n_train=0, seed=0):
    """Deterministic sample: dev frames stratified over the closest contact distance (equal counts per
    quantile bin, so the original dev distribution is kept but evenly thinned), plus stress frames
    (half 'contact', half 'double'), optionally extra train frames stratified the same way.
    Returns list of (split, row)."""
    rng = np.random.default_rng(seed + system)
    out = []
    for split, n in (("dev", n_dev), ("stress", n_stress), ("train", n_train)):
        if n == 0:
            continue
        d = np.load(ROOT / f"{split}-{system}.npz")
        dm = dmin_of(d["x"], NA[system])
        order = np.argsort(dm)
        for chunk in np.array_split(order, n):
            out.append((split, int(rng.choice(chunk))))
    return out


def load(system, split, row):
    d = np.load(ROOT / f"{split}-{system}.npz")
    return d["z"], d["x"][row], {k: d[k][row] for k in ("EI", "E", "EA", "EB", "strong", "rho")}


def build(z, x, ghost=None, cart=False):
    atoms = []
    for i, (a, p) in enumerate(zip(z, x)):
        s = SYM[int(a)]
        if ghost is not None and ghost[i]:
            s = "ghost-" + s
        atoms.append((s, tuple(p)))
    return gto.M(atom=atoms, basis="6-31g*", unit="Angstrom", verbose=0, cart=cart)


def rhf(mol, dm0=None, hcore=None):
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.max_cycle = 150
    if hcore is not None:
        mf.get_hcore = lambda *a: hcore
    mf.kernel(dm0=dm0)
    if not mf.converged:
        mf = mf.newton()
        mf.conv_tol = 1e-11
        if hcore is not None:
            mf.get_hcore = lambda *a: hcore
        mf.kernel(dm0=mf.make_rdm1())
    return mf
