"""Build and audit the rigid-template index. It contains only digests."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from chemistry import mapped_mol
from field_response import common as c
from isolated_contact import binding, blocks, electrostatic
from medium_contacts import panel


def register(doc, manifest):
    ids = {
        k
        for k, v in doc["monomers"].items()
        if blocks.identity(v["smiles"], np.asarray(v["x"])) in manifest["templates"]
    }
    atlas = {
        k: binding.fingerprint(doc["monomers"][k]["smiles"], doc["monomers"][k]["x"])
        for k in sorted(ids)
    }
    blocks.ensure(len(atlas) == len(set(atlas.values())) == 511, "Lost registered templates")
    return atlas


def verify(doc, atlas):
    permuted = mirrored = swaps = 0
    for k, h in atlas.items():
        row = doc["monomers"][k]
        x = np.asarray(row["x"])
        graph = mapped_mol(row["smiles"])
        mp.core.AtomMap.from_rows(range(len(x) - 1, -1, -1)).assign(graph)
        rev = mp.io.smiles.write_smiles(
            graph, canonical=False, hydrogens="explicit_all", include_stereo=True
        )
        blocks.ensure(binding.fingerprint(rev, x[::-1]) == h, ("Renumbering changed identity", k))
        permuted += 1
        if binding.fingerprint(row["smiles"], -x) != h:
            mirrored += 1
        # A swap is invalid unless an automorphism preserves the full stereochemical graph.
        graph.clear_atom_property("atom_map")
        ties = mp.perceive.perceive_atom_orbits(graph)
        for i in range(len(x)):
            for j in range(i + 1, len(x)):
                if row["z"][i] != row["z"][j] or ties[i] == ties[j]:
                    continue
                changed = x.copy()
                changed[[i, j]] = x[[j, i]]
                blocks.ensure(
                    binding.fingerprint(row["smiles"], changed) not in atlas.values(),
                    ("Wrong atom assignment accepted", k, i, j),
                )
                swaps += 1
    total = 0
    for item in doc["orientations"].values():
        k = item["id"]
        if k in atlas:
            blocks.ensure(
                binding.fingerprint(doc["monomers"][k]["smiles"], item["x"]) == atlas[k],
                ("Rigid pose rejected", k),
            )
            total += 1
    blocks.ensure(total >= len(atlas) and swaps > 1000, "Missing orientation or mapping negatives")
    return dict(
        rotations=total, reversed=permuted, reflections_distinguished=mirrored, swaps_rejected=swaps
    )


def run(a):
    doc = panel.inputs(a.dataset)
    manifest = c.read(a.weights / "114J/manifest.json", electrostatic.SIGN)
    atlas = register(doc, manifest)
    a.work.mkdir()
    sign = c.save(a.work / "geometry.json", sorted(atlas.values()))
    blocks.ensure(sign == binding.ATLAS, "Unexpected template signatures")
    print("ATLAS", sign)
    audit = verify(doc, atlas)
    print(audit)
    print(
        c.save(
            a.work / "proof.json",
            dict(
                audit,
                templates=len(atlas),
                atlas=sign,
                program=c.digest(__file__),
                binding=c.digest(binding.__file__),
                parent=electrostatic.SIGN,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "weights", "work"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
