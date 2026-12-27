"""A rigid dimer panel for B, Si and oxidized sulfur. No energy filtering."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from field_response.common import digest, require, save

PLAN = "badf4ffc49642066382a14a16ab29f15f94a84b5a438899bb229719fc1f98da5"
TIE_ATOL = 1e-12
SPEC = "8d8433202e30e61ab2e7fad8fb5acc44725be8f50dea8577dfcbf5fb04a27dc5"
REFERENCE = "1edb182cf1612f5cac969baf91d2b24604d8cde5fd57e11e2c93f2223f7c7728"
SETS = {
    "B": ("OB(O)O", "FB(F)F", "CBO", "B(O)O", "CB(O)O", "B1OCCO1"),
    "Si": ("[SiH4]", "C[SiH3]", "F[Si](F)(F)F", "[SiH3]O", "C[SiH2]C", "O[SiH2]O"),
    "S.O": ("CS(C)=O", "NS(N)(=O)=O", "CS(C)(=O)=O", "CS(=O)(=O)O", "CS(N)(=O)=O", "CCS(C)=O"),
}
PROBES = ("O", "C", "N", "N#N")
SPLIT = ("fit", "fit", "fit", "dev", "held", "held")
RADII = {1: 1.2, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 14: 2.10, 16: 1.80}
SCALES = (0.82, 0.94, 1.06, 1.35)


def monomers(base, weights):
    import torch

    from bonded_profiles import models, tabulate, vdw

    torch.set_num_threads(1)
    atoms = [s for group in SETS.values() for s in group] + list(PROBES)
    table, _, coverage = models.pair_tables(base)
    require({k for k, n in coverage.items() if not n} == set(SETS), "Unexpected LJ support")
    smiles = [tabulate.mapped(s) for s in atoms]
    graphs = models.graphs(smiles, weights, table)
    keys = set()
    result = {}
    for label, s, (mol, g) in zip(atoms, smiles, graphs, strict=True):
        canonical = chemistry.read_graph(label)
        key = chemistry.canonical_text(canonical)
        keys.add(key)
        # mapped_mol sorts by the explicit map and clears the labels. Rebuild
        # the unmapped input independently to check both order and connectivity.
        original = mp.perceive.add_hydrogens(canonical)
        require(
            chemistry.canonical_text(mol) == key
            and np.array_equal(
                chemistry.adjacency(original, use_order=True),
                chemistry.adjacency(mol, use_order=True),
            ),
            "Graph reconstruction changed " + label,
        )
        chemistry.relax(mol, 155, method="UFF", max_steps=1200)
        z = chemistry.numbers(mol)
        types = [vdw.NAMES[i] for i in g.types]
        require(
            np.array_equal(g.z, z)
            and z == chemistry.numbers(original)
            and not any(mol.atoms["atom_map"])
            and np.array_equal(vdw.assign(original), g.types)
            and abs(sum(g.charge)) < 1e-9,
            "Map mismatch " + label,
        )
        missing = [i for i, t in enumerate(types) if t in SETS]
        require(len(missing) == int(label not in PROBES), "Ambiguous atom type")
        center = missing[0] if missing else 0
        require(z[center] != 1 and (not missing or label in SETS[types[center]]), "Wrong centre")
        x = mol.coords
        x = mp.op.transform_points(x, np.eye(3), -x[center])
        result[label] = dict(
            mapped=s, z=z, center=center, types=types, q=g.charge.tolist(), x=x.tolist()
        )
    require(len(keys) == len(atoms) == len(result) == 22, "Overlapping monomer identities")
    return result


def place(mols, row):
    a, b = (mols[row[k]] for k in ("target", "probe"))
    x = np.asarray(a["x"])
    y = mp.op.transform_points(np.asarray(b["x"]), np.asarray(row["matrix"]).T, row["shift"])
    return dict(n=len(x), z=a["z"] + b["z"], xyz=np.vstack([x, y]).tolist())


def signature(item):
    n = item["n"]
    x = np.asarray(item["xyz"])
    return tuple(
        np.round(
            np.sort(mp.Box(mp.core.Cell.undefined()).pairwise_distances(x[:n], x[n:]).ravel()),
            6,
        )
    )


def poses(a, b, seed):
    """Use identical scalar-last draws across runs. Stored matrices act on rows."""
    rng = np.random.default_rng([155, *seed])
    rays = rng.standard_normal((384, 3))
    draws = rng.standard_normal((len(rays), 4))
    rotation = np.stack([mp.op.quat_to_matrix(q).T for q in draws[:, [3, 0, 1, 2]]])
    scan = mp.builder.ContactScan(
        np.asarray(a["x"]),
        [RADII[k] for k in a["z"]],
        np.asarray(b["x"]),
        [RADII[k] for k in b["z"]],
    )
    contacts = scan.approach(rays, rotation, scale=0.94, site=a["center"])
    order = contacts.order(atol=TIE_ATOL)
    first = order[0]
    opposite = [i for i in order if rays[i] @ rays[first] < 0]
    require(opposite, "No directions in the opposite hemisphere")
    chosen = [first, opposite[round(0.8 * (len(opposite) - 1))]]
    # Only the two chosen directions are needed for the full distance scan.
    steps = [
        scan.approach(rays[chosen], rotation[chosen], scale=s, site=a["center"]) for s in SCALES
    ]
    for arm, direction in enumerate(chosen):
        for point, (scale, step) in enumerate(zip(SCALES, steps, strict=True)):
            yield dict(
                arm=arm,
                point=point,
                direction=direction,
                scale=scale,
                access=float(step.ratios[arm]),
                matrix=rotation[direction].T.tolist(),
                shift=step.translations[arm].tolist(),
            )


def build(a):
    from bonded_profiles import charges, contact_pilot, models, vdw

    require(
        digest(a.root / "evidence/spec.md") == SPEC
        and digest(a.root / "evidence/panel.md") == PLAN
        and digest(Path(__file__).with_name("contact_reference.py")) == REFERENCE,
        "Different protocol",
    )
    mols = monomers(a.table, a.weights)
    rows = []
    pilot = {signature(r) for _, r, _ in contact_pilot.cases()}
    for i, (kind, group) in enumerate(SETS.items()):
        for j, target in enumerate(group):
            for k, probe in enumerate(PROBES):
                pair = f"type{i}-{j}-{k}"
                left, right = mols[target], mols[probe]
                seen = set()
                for pose in poses(left, right, [i, j, k]):
                    uid = pair + f"-{pose['arm']}-{pose['point']}"
                    row = dict(
                        uid=uid,
                        pair=pair,
                        kind=kind,
                        target=target,
                        probe=probe,
                        split=SPLIT[j],
                        **pose,
                    )
                    item = place(mols, row)
                    sign = signature(item)
                    require(sign not in seen and sign not in pilot, "Repeated dimer")
                    seen.add(sign)
                    y = np.asarray(item["xyz"])[item["n"] :]
                    source = np.asarray(right["x"])
                    np.testing.assert_allclose(
                        mp.Box(mp.core.Cell.undefined()).pairwise_distances(y, y),
                        mp.Box(mp.core.Cell.undefined()).pairwise_distances(source, source),
                        atol=1e-12,
                        rtol=0,
                    )
                    separation = mp.Box(mp.core.Cell.undefined()).pairwise_distances(
                        np.asarray(left["x"]), y
                    )
                    radii = np.add.outer(
                        [RADII[z] for z in left["z"]], [RADII[z] for z in right["z"]]
                    )
                    ratios = separation / radii
                    np.testing.assert_allclose(ratios.min(), row["scale"], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(
                        ratios[left["center"]].min(), row["access"], atol=1e-12, rtol=0
                    )
                    rows.append(row)
                require(len(seen) == 8, "Incomplete curve")
    counts = dict(Counter(r["split"] for r in rows))
    require(
        len({r["uid"] for r in rows}) == len(rows) == 576
        and counts == dict(fit=288, dev=96, held=192),
        "Wrong split",
    )
    proof = dict(
        program=digest(__file__),
        spec=SPEC,
        plan=PLAN,
        reference=REFERENCE,
        molpy=mp.__version__,
        extension=digest(mp._core.__file__),
        tie_atol=TIE_ATOL,
        charge=charges.INDEX,
        table=digest(a.table),
        source={
            Path(m.__file__).name: digest(m.__file__)
            for m in (charges, models, vdw, contact_pilot, chemistry)
        },
    )
    print(
        counts,
        save(
            a.root / "records/panel.json",
            dict(proof=proof, counts=counts, molecules=mols, rows=rows),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "table", "weights"):
        parser.add_argument(key, type=Path)
    build(parser.parse_args())
