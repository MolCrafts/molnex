"""Analysis only (no potential model): how big, how long-ranged and how low-dimensional is the
penetration potential of an atom in a molecule?

For RHF/6-31G* monomers (formaldehyde, methanol; geometries from the dimer training set) the
density is split into Hirshfeld atoms. For each atom i, on spherical shells around it:

    chi_i(r) = phi_i(r) - phi_i^multipole(r; l <= L)

phi_i is the exact potential of the atom's nucleus and electron density, phi^multipole that of its
point multipoles about the nucleus. chi is the potential of the "electrostatically invisible" part
of the atomic density. Reported per chemical role: RMS of chi against distance, the share of its
power in the spherical average, and the singular values of the spherical-average radial profiles
over conformers (how many radial modes are needed).

Run: $QPY -IB penetration.py [frames]      (QPY = the QM interpreter with pyscf)
"""

import json
import sys
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf
from scipy import special

BOHR = 0.529177210903
ROOT = Path("/mdata/lijichen/physics-mlip/lab/projects/configurable-mlip/work/scaling-5090/data")
SYM = {1: "H", 6: "C", 8: "O"}
ROLE = {4: ["C(H2CO)", "O(H2CO)", "H(H2CO)", "H(H2CO)"], 6: ["C(MeOH)", "O(MeOH)", "H(methyl)", "H(methyl)", "H(methyl)", "H(hydroxyl)"]}
RADII = np.linspace(0.6, 5.0, 17) / BOHR  # shells, bohr
LMAX = 4


def ylm(l, m, theta, phi):
    if hasattr(special, "sph_harm_y"):
        return special.sph_harm_y(l, m, theta, phi)
    return special.sph_harm(m, l, phi, theta)


def shell():
    """Directions and weights exact for l <= 7: Gauss-Legendre in cos(theta) x uniform phi."""
    c, w = np.polynomial.legendre.leggauss(8)
    phi = np.arange(16) * 2 * np.pi / 16
    ct, ph = np.meshgrid(c, phi, indexing="ij")
    st = np.sqrt(1 - ct**2)
    return np.stack([st * np.cos(ph), st * np.sin(ph), ct], -1).reshape(-1, 3), np.repeat(w, 16) * (2 * np.pi / 16) / (4 * np.pi)


def angles(v):
    r = np.linalg.norm(v, axis=-1)
    return r, np.arccos(np.clip(v[..., 2] / r, -1, 1)), np.arctan2(v[..., 1], v[..., 0])


def atoms_of(z, x, level=3):
    """Per atom: chi on shells, (n_radii, n_dir), for multipole truncations L = 2 and LMAX."""
    mol = gto.M(atom=[(SYM[int(a)], tuple(p)) for a, p in zip(z, x)], basis="6-31g*", unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-10)
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    grid.build()
    ao = dft.numint.eval_ao(mol, grid.coords)
    rho = np.einsum("gi,ij,gj->g", ao, mf.make_rdm1(), ao)
    free = scf.hf.init_guess_by_atom(mol)
    sl = mol.aoslice_by_atom()
    pro = np.stack([np.einsum("gi,ij,gj->g", ao[:, a:b], free[a:b, a:b], ao[:, a:b]) for a, b in sl[:, 2:]])
    part = pro / pro.sum(0).clip(1e-300) * rho  # Hirshfeld atomic densities on the grid
    dirs, wd = shell()
    out = []
    R = mol.atom_coords()
    for i in range(mol.natm):
        d = grid.coords - R[i]
        r, th, ph = angles(d)
        rw = part[i] * grid.weights
        P = R[i] + RADII[:, None, None] * dirs[None]  # (nr, nd, 3)
        exact = np.stack([mol.atom_charge(i) / rr - (rw[None] / np.linalg.norm(p[:, None] - grid.coords[None], axis=-1)).sum(-1) for rr, p in zip(RADII, P)])
        _, tp, pp = angles(dirs)
        mult = {}
        acc = np.zeros(exact.shape, complex)
        for l in range(LMAX + 1):
            for m in range(-l, l + 1):
                q = -(rw * r**l * np.conj(ylm(l, m, th, ph))).sum() + (mol.atom_charge(i) if l == 0 else 0.0) * np.conj(ylm(0, 0, 0.0, 0.0))
                acc += 4 * np.pi / (2 * l + 1) * q * ylm(l, m, tp, pp)[None] / RADII[:, None] ** (l + 1)
            if l in (2, LMAX):
                mult[l] = acc.real.copy()
        out.append({L: exact - mult[L] for L in mult} | {"charge": mol.atom_charge(i) - rw.sum()})
    return out, wd


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rows = {}
    for system, cut in ((1, 4), (5, 6)):
        d = np.load(ROOT / f"train-{system}.npz")
        keep = np.arange(len(d["strong"]))[:: max(1, len(d["strong"]) // frames)][:frames]  # ordinary and strongly deformed
        for k in keep:
            for lo, hi in ((0, cut), (cut, len(d["z"]))):
                z, x = d["z"][lo:hi], d["x"][k, lo:hi]
                res, wd = atoms_of(z, x)
                print("done", system, int(k), lo, flush=True)
                for role, a in zip(ROLE[len(z)], res):
                    rows.setdefault(role, []).append(a)
    kcal = 627.5095
    report = {}
    for role, items in rows.items():
        rep = {"n": len(items), "charge_mean": float(np.mean([a["charge"] for a in items]))}
        for L in (2, LMAX):
            chi = np.stack([a[L] for a in items])  # (n, nr, nd)
            mean = (chi * wd).sum(-1)  # spherical average (n, nr)
            rms = np.sqrt((chi**2 * wd).sum(-1).mean(0))
            iso = np.sqrt((mean**2).mean(0))
            s = np.linalg.svd(mean, compute_uv=False)
            rep[f"L{L}"] = {
                "rms_kcal_per_e": {f"{r * BOHR:.1f}": round(float(v * kcal), 3) for r, v in zip(RADII[::2], rms[::2])},
                "isotropic_share": {f"{r * BOHR:.1f}": round(float(a**2 / max(b**2, 1e-300)), 3) for r, a, b in zip(RADII[::4], iso[::4], rms[::4])},
                "range_A_below_0.1kcal": float(next((r * BOHR for r, v in zip(RADII, rms) if (rms[RADII >= r] * kcal < 0.1).all()), np.nan)),
                "radial_modes_energy": [round(float(v), 4) for v in (np.cumsum(s**2) / (s**2).sum())[:4]],
            }
        # radial modes where contacts happen (1.1-2.8 A), centred on the role mean
        win = (RADII * BOHR > 1.0) & (RADII * BOHR < 2.9)
        prof = np.stack([(a[LMAX] * wd).sum(-1) for a in items])[:, win]
        s0 = np.linalg.svd(prof, compute_uv=False)
        s1 = np.linalg.svd(prof - prof.mean(0), compute_uv=False)
        rep["window_modes_uncentred"] = [round(float(v), 4) for v in (np.cumsum(s0**2) / (s0**2).sum())[:4]]
        rep["window_modes_about_mean"] = [round(float(v), 4) for v in (np.cumsum(s1**2) / max((s1**2).sum(), 1e-300))[:4]]
        rep["window_conformer_spread_over_mean"] = round(float(np.sqrt(((prof - prof.mean(0)) ** 2).mean() / (prof.mean(0) ** 2).mean())), 4)
        report[role] = rep
    Path(__file__).with_name("penetration.json").write_text(json.dumps(report, indent=1))
    for role, rep in report.items():
        print(role, "n", rep["n"], "q %.3f" % rep["charge_mean"], "window modes", rep["window_modes_uncentred"], "about mean", rep["window_modes_about_mean"], "spread/mean", rep["window_conformer_spread_over_mean"])
        for L in (2, LMAX):
            v = rep[f"L{L}"]
            print("  L<=%d range %.1f A  modes %s" % (L, v["range_A_below_0.1kcal"], v["radial_modes_energy"]))
            print("     rms kcal/mol/e:", v["rms_kcal_per_e"])
            print("     isotropic share:", v["isotropic_share"])


main()
