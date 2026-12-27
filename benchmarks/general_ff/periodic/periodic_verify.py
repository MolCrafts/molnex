"""Independent minimum-image all-atom reference for the 44 Å mixed box.

Reads the exported charges and site parameters. No generated potential
table, fitted coefficient, LAMMPS log parser or neural model enters the
reference calculation. Differentiation uses PyTorch double precision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from molpot.potentials.elec.slater import slater_overlap, slater_potential
from native_tables import frames

BOX = 44.0
DIEL = 1.0000346111527092
N = 7800


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def input_data(folder):
    frame = mp.io.read_lammps_data(folder / "system.data", atom_style="full")
    atoms = frames.sites(frame)
    np.testing.assert_array_equal(atoms[:, 0], np.arange(1, N + 1))
    bonds = mp.Topology.from_frame(frame).bonds().astype(np.int64)
    if bonds.shape != (6800, 2) or len(frame["bonds"]["atomi"]) != 6800:
        raise ValueError("Wrong bond count")
    return atoms, bonds


def topological_depth(n, bonds):
    topology = mp.Topology(n)
    edges = [tuple(row) for row in bonds]
    if any(not (0 <= i < n and 0 <= j < n and i != j) for i, j in edges):
        raise ValueError("Invalid bond")
    if len({tuple(sorted(e)) for e in edges}) != len(edges):
        raise ValueError("Duplicate bond")
    topology.add_bonds(edges)
    pairs = topology.pairs_block()
    return {
        (int(i), int(j)): int(d)
        for i, j, d in zip(pairs["atomi"], pairs["atomj"], pairs["n_bonds"], strict=True)
    }


def edges(x, rmax):
    neighbors = mp.core.NeighborList(rmax)
    neighbors.build(np.ascontiguousarray(x, dtype=float), mp.Box.cube(BOX))
    pairs = neighbors.neighbors()
    # MolPy displacement points from query to neighbor. The force here
    # differentiates x[i] - x[j], with the opposite sign.
    return (
        pairs.query_point_indices().astype(np.int64),
        pairs.point_indices().astype(np.int64),
        -pairs.disp(),
        np.sqrt(pairs.dist_sq()),
    )


def electrostatic_energy(r, par_a, par_b):
    """Use direct cancellation of the Coulomb term and autodiff, no spline."""
    a, c, k = par_a.T
    b, d, l = par_b.T
    u, v = a - c, b - d
    delta = (
        (c * d - a * b) / r
        + c * v * slater_potential(r, l)[0]
        + d * u * slater_potential(r, k)[0]
        + u * v * slater_overlap(r, k, l)
    )
    t = torch.clamp((r - 8.0) / 2.0, min=0.0, max=1.0)
    return delta * (332.06371 / DIEL) * (1.0 - 10.0 * t**3 + 15.0 * t**4 - 6.0 * t**5)


def reference(atoms, bonds, types):
    q = atoms[:, 3]
    mol = atoms[:, 1].astype(int)
    kinds = atoms[:, 2].astype(int)
    sites = np.array(
        [[types[str(k)][key] for key in ("q_e", "core_e", "k_inv_A")] for k in kinds]
    )
    np.testing.assert_array_equal(sites[:, 0], q)
    np.testing.assert_array_equal(mol[bonds[:, 0]], mol[bonds[:, 1]])
    i, j, d, r = edges(atoms[:, 4:7], 10.0)
    intramolecular = mol[i] == mol[j]
    depth = topological_depth(len(atoms), bonds)
    topo = np.zeros(len(i), dtype=int)
    topo[intramolecular] = [
        depth.get((min(a, b), max(a, b)), 4)
        for a, b in zip(i[intramolecular], j[intramolecular], strict=True)
    ]
    counts = np.bincount(topo, minlength=5)
    if int(counts[1:4].sum()) != len(depth):
        raise ValueError("Missing intramolecular pairs")
    weights = np.array([1.0, 0.0, 0.0, 5.0 / 6.0, 1.0])[topo]
    valid = weights != 0.0
    i, j, d, r, topo, weights = (v[valid] for v in (i, j, d, r, topo, weights))
    if r.min() < 0.55:
        raise ValueError("A contact is below the table domain")
    energy = np.empty_like(r)
    radial = np.empty_like(r)
    for start in range(0, len(i), 32768):
        sl = slice(start, start + 32768)
        rr = torch.from_numpy(r[sl]).requires_grad_()
        e = electrostatic_energy(
            rr, torch.from_numpy(sites[i[sl]]), torch.from_numpy(sites[j[sl]])
        )
        energy[sl] = e.detach().numpy()
        radial[sl] = -torch.autograd.grad(e.sum(), rr)[0].numpy()
    ff = (weights * radial / r)[:, None] * d
    force = np.array(
        [
            np.bincount(i, f, minlength=len(atoms)) - np.bincount(j, f, minlength=len(atoms))
            for f in ff.T
        ]
    ).T
    total = float((energy * weights).sum())
    np.testing.assert_allclose(force.sum(axis=0), 0.0, rtol=0, atol=1.0e-8)
    if not np.isfinite(total) or not np.isfinite(force).all():
        raise ValueError("Nonfinite reference")
    return force, dict(
        pairs=counts.tolist(),
        active=len(i),
        inter_min_A=float(r[topo == 0].min()) if counts[0] else None,
        min_A=float(r.min()),
        total=total,
        inter=float(energy[topo == 0].sum()),
        inside_14=float(energy[topo == 3].sum() * 5 / 6),
        inside_other=float(energy[topo == 4].sum()),
        bias_wrong_lj14=float(-energy[topo == 3].sum() / 3),
        taper_pairs=int((r > 8).sum()),
        max_force_component=float(abs(force).max()),
    )


def compare(decks, analysis):
    atoms, bonds = input_data(decks / "cloud")
    sites = read(decks / "cloud" / "sites.json")["types"]
    if len(sites) != 15:
        raise ValueError("Unexpected site types")
    base = [sites[str(int(k))]["base"] for k in atoms[:, 2]]
    ref, summary = reference(atoms, bonds, sites)
    signed = {}
    check = {}
    for flavor in ("point", "split", "cloud"):
        p = decks / flavor
        a, b = input_data(p)
        np.testing.assert_array_equal(b, bonds)
        expected = atoms.copy()
        if flavor == "point":
            expected[:, 2] = base
        np.testing.assert_array_equal(a, expected)
        q = analysis / flavor
        meta = read(q / "checks.json")
        if (
            digest(p / "manifest.json") != meta["files"]
            or digest(q / "forces.npz") != meta["static"]["forces"]
        ):
            raise ValueError("Unmatched native evidence")
        check[flavor] = meta["static"]["energy"]
        with np.load(q / "forces.npz") as fh:
            signed[flavor] = {k: fh[k] for k in fh.files}
    result = {"reference": summary}
    for style in ("ewald", "pppm"):
        np.testing.assert_array_equal(signed["point"][style], signed["split"][style])
        anchor = check["point"][style]
        if anchor != check["split"][style]:
            raise ValueError("LJ/type transformation changed a term")
        obs = check["cloud"][style]
        for term in anchor.keys() - {"PotEng", "E_vdwl"}:
            if abs(obs[term] - anchor[term]) > 1e-9:
                raise ValueError(f"{term} changed on adding table")
        native = obs["PotEng"] - anchor["PotEng"]
        if abs(obs["E_vdwl"] - anchor["E_vdwl"] - native) > 1e-9:
            raise ValueError("Incorrect energy bookkeeping")
        gap = native - summary["total"]
        residual = signed["cloud"][style] - signed["split"][style] - ref
        peak = float(abs(residual).max())
        if not (abs(gap) < 1e-3 and peak < 1e-4):
            raise ValueError(("Reference mismatch", style, summary, gap, peak))
        result[style] = dict(
            split_exact=True,
            delta=native,
            error=gap,
            force_max_component=peak,
            force_vector_rms=float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("decks", "analysis", "out"):
        ap.add_argument(key, type=Path)
    opts = ap.parse_args()
    result = compare(opts.decks, opts.analysis)
    opts.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)
