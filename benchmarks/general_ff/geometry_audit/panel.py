"""Re-evaluate prescribed geometry triggers and MMFF94s without reading reference energies."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
import scaffold_registry as registry
from chemistry import mapped_mol
from generalization import organic
from geometry_audit import guard
from nonbonded.identity import adj, digest, key, read, save
from split_readout.kernel import checked

SPEC = "c70e135c0992ef73ea5d65ad84309c1761e554557545a2434ed9c3aa344bd7e9"
DESIGN = "3a6f82bb9fca49a5bc1118465d5c9bd9156568ec3d4c6db2b7ef86ee561888d4"


def baseline(s, x):
    mol = mapped_mol(s)
    mol.coords = np.asarray(x, dtype=float)
    energy, force = chemistry.potential(mol).evaluate(mol.coords.ravel())
    g = -force
    checked(np.isfinite(g).all() and np.isfinite(energy), "Non-finite MMFF")
    return dict(energy=energy, max_grad=float(np.linalg.norm(g, axis=1).max()))


def replay(m):
    """Round-trip the authenticated input in map order, without generating geometry."""
    mol = mapped_mol(m["smiles"])
    x = np.asarray(m["x"], dtype=float)
    checked(
        chemistry.numbers(mol) == m["z"]
        and adj(mol.topology().bonds().tolist()) == adj(m["bonds"])
        and key(mol)
        == key(chemistry.read_graph(m["key"]))
        == key(chemistry.read_graph(m["raw"]))
        and m["relax"] == "MMFF94s"
        and x.shape == (mol.n_atoms, 3)
        and np.isfinite(x).all(),
        "Changed input graph, atom order or geometry",
    )
    mol.coords = x
    restored = mp.Atomistic.from_frame(mol.to_frame())
    checked(
        chemistry.numbers(restored) == m["z"]
        and adj(restored.topology().bonds().tolist()) == adj(m["bonds"])
        and chemistry.orders(restored) == chemistry.orders(mol)
        and np.array_equal(restored.coords, x),
        "Changed mapped geometry in MolPy",
    )
    return float(abs(restored.coords - x).max())


def compare(m, generated):
    """Measure a new conformer against the signed coordinates using a graph bijection."""
    original, fresh = (mapped_mol(row["smiles"]) for row in (m, generated))
    checked(key(original) == key(fresh), "Generated a different molecule")
    order = chemistry.correspondence(original, fresh)
    checked(order and sorted(order) == list(range(original.n_atoms)), "Changed stereo or graph")
    xyz = np.asarray(generated["x"], dtype=float)[order]
    ref = np.asarray(m["x"], dtype=float)
    heavy = np.asarray(m["z"]) > 1
    return dict(
        rmsd_A=mp.op.superpose(xyz, ref).rmsd,
        heavy_rmsd_A=mp.op.superpose(xyz[heavy], ref[heavy]).rmsd,
        forcefield=generated["relax"],
        attempt=generated.get("attempt", 0),
        requires_new_labels=True,
    )


def summary(group):
    out = {}
    for metric in (
        "sine",
        "angle_min",
        "angle_max",
        "volume",
        "energy",
        "max_grad",
        "reconstruction",
    ):
        values = [t[metric] for t in group if t[metric] is not None]
        out[metric] = np.percentile(values, [0, 50, 95, 100]).tolist()
    return dict(graphs=len(group), flagged=sum(bool(t["flags"]) for t in group), stats=out)


def audit(root, contacts):
    checked(digest(root / "evidence/spec.md") == SPEC, "Changed spec")
    data = read(contacts / "records/design.json", DESIGN)
    checked(
        registry.original(data),
        "Different source geometry provenance",
    )
    out = root / "records/geometry.json"
    checked(not out.exists(), "Existing geometry audit")
    rows = {}
    quarantine = {}
    replacements = {}
    generated = {}
    for tag, m in data["monomers"].items():
        reconstruction = replay(m)
        e = guard.inspect(m["smiles"], m["x"])
        r = rows[tag] = dict(
            **e,
            **baseline(m["smiles"], m["x"]),
            split=m["split"],
            reconstruction=reconstruction,
        )
        try:
            fresh = guard.structure(m["raw"])
        except ValueError as exc:
            generated[tag] = dict(failure=str(exc))
        else:
            generated[tag] = compare(m, fresh)
        if e["flags"]:
            indices = [
                i for i, d in enumerate(data["records"]) if tag in (d["left"], d["right"])
            ]
            quarantine[tag] = indices
            print(tag, m["split"], e["flags"], r["energy"], r["max_grad"], len(indices))
            attempts = []
            for idx in range(1, 9):
                try:
                    candidate = guard.retry(m["raw"], idx)
                except ValueError as exc:
                    attempts.append(dict(attempt=idx, failure=str(exc)))
                    continue
                attempts.append(
                    dict(
                        seed=candidate["seed"],
                        **compare(m, candidate),
                        **baseline(candidate["smiles"], candidate["x"]),
                        **guard.inspect(candidate["smiles"], candidate["x"]),
                    )
                )
            checked("failure" not in generated[tag], "No stable geometry for isolated graph")
            chosen = guard.structure(m["raw"])
            checked(
                compare(m, chosen) == generated[tag]
                and not guard.inspect(chosen["smiles"], chosen["x"])["flags"],
                "Unstable or non-deterministic new conformer",
            )
            path = root / f"evidence/{tag}-molpy.json"
            record = dict(chosen, x=chosen["x"].tolist(), requires_new_labels=True)
            if path.exists():
                checked(read(path) == record, "Regeneration changed")
            else:
                save(path, record)
            replacements[tag] = dict(attempts=attempts, first=digest(path))
    totals = {
        s: summary([r for r in rows.values() if r["split"] == s])
        for s in ("fit", "dev", "confirm")
    }
    print(totals, flush=True)
    checked(len(rows) == len(generated) == 512, "Incomplete geometry audit")
    print(
        save(
            out,
            dict(
                spec=SPEC,
                design=DESIGN,
                program=digest(__file__),
                original=digest(organic.__file__),
                policy=digest(guard.__file__),
                version=mp.__version__,
                summary=totals,
                records=rows,
                quarantine=quarantine,
                replacements=replacements,
                generated=generated,
                requires_new_labels=True,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts"):
        p.add_argument(k, type=Path)
    audit(**vars(p.parse_args()))
