"""Make a J-only extension and prove selection equivalence for every subset."""

from __future__ import annotations

import argparse
from itertools import combinations, combinations_with_replacement
from pathlib import Path

import numpy as np

from field_response import common as c
from isolated_contact import blocks
from isolated_contact.blocks import ensure
from medium_contacts import panel
from paired_overlap import train
from split_readout import kernel as k

LOCK = "8c52dfa5a4f8e5bac633fb446f5a5ee54384c0e4bed08a4ed09aad8b517b1fbc"
SCORES = "71b73f06543767563c4b8a0a3ddab2a9f9138caba59e8df7262d5bf1fe9cc598"
NATIVE = "cb043b9efde54b3036d6a942454a32a8494724db697f8edecbe12efbeae26a70"
WALL = "540d4c3f5ed047cb5b393e64e48935dcf5b8f2bb02663ada92f8ca38bae5be2c"


def split(folder, p, templates):
    # One packed direction per unordered feature pair. Convert its coefficient
    # to the corresponding entries of the symmetric bilinear matrix.
    w = p["contact"][:, 0].copy()
    first, second = np.triu_indices(k.WIDTH)
    v = w.reshape(4, k.TRI).T / np.sqrt(np.where(first == second, 1.0, 2.0))[:, None]
    matrix = np.zeros((k.WIDTH, k.WIDTH, 4))
    matrix[first, second] = matrix[second, first] = v
    columns = {0: list(range(16, 24)), **{z: [i, i + 8] for i, z in enumerate(k.ELEMENTS)}}
    folder.mkdir(parents=True)
    files = {}

    def save(name, a):
        file = folder / (name + ".npy")
        with file.open("xb") as f:
            np.save(f, a, allow_pickle=False)
        files[file.name] = c.digest(file)

    for i, z in enumerate(k.ELEMENTS):
        save("center-" + str(z), p["centers"][i])
    save("projection", p["transform"])
    for i, j in combinations_with_replacement(columns, 2):
        m = matrix[columns[i]][:, columns[j]]
        save(f"pair-{i}-{j}", m[np.triu_indices(len(m))] if i == j else m)
    ensure(sorted(files) == sorted(blocks.names(list(k.ELEMENTS))), "Unexpected J layout")
    sign = c.save(
        folder / "manifest.json",
        dict(
            spec=blocks.SPEC,
            source=LOCK,
            observation="J",
            parent=blocks.PARENT,
            templates=templates,
            files=files,
            radii=blocks.RADII,
            scales=blocks.SCALES,
        ),
    )
    return matrix, columns, sign


def inspect(root, p, reference, columns):
    count = 0
    for m in range(1, len(k.ELEMENTS) + 1):
        for el in combinations(k.ELEMENTS, m):
            z = list(el)
            keep = sum((columns[i] for i in [0, *z]), [])
            proj, centers, w = blocks.matrix(root, z)
            ensure(not (set(centers) - set(z)), "Unexpected extra rows")
            np.testing.assert_array_equal(w, reference[keep][:, keep])
            np.testing.assert_array_equal(proj, p["transform"])
            for j in el:
                np.testing.assert_array_equal(centers[j], p["centers"][k.ELEMENTS.index(j)])
            count += 1
    ensure(count == 255, "Not all subsets")
    return count


def run(a):
    ensure(c.digest(a.root / "evidence/spec.md") == blocks.SPEC, "Different manifest plan")
    for name, key in (("native", NATIVE), ("wall", WALL), ("evaluation", SCORES)):
        record = c.read(a.previous / "records" / (name + ".json"), key)
        ensure(record["pin"] == LOCK, "Unverified weights")
    ensure(
        not record["deploy"] and all(z["checks"]["j"]["passed"] for z in record["splits"].values()),
        "Unexpected admission",
    )
    w = train.sealed(a.previous, LOCK, "weights")
    retired = c.read(a.previous / "records/lock.json", LOCK)["selection"]["retired"]
    doc = panel.inputs(a.contacts)
    identities = {
        key: blocks.identity(row["smiles"], np.asarray(row["x"]))
        for key, row in doc["monomers"].items()
        if key not in retired
    }
    templates = sorted(set(identities.values()))
    ensure(len(templates) == 511, "Repeated or missing template")
    groups = {}
    for part, n in train.COUNTS.items():
        for _, row in panel.selected(doc, part, n):
            x = panel.cartesian(doc, row, True)
            first = len(doc["monomers"][row["left"]]["z"])
            z = set()
            for key, xyz in zip(
                (row["left"], row["right"]), (x[:, :first], x[:, first:]), strict=True
            ):
                item = doc["monomers"][key]
                z.update(item["z"])
                for f, coords in enumerate(xyz):
                    ensure(
                        blocks.identity(item["smiles"], coords) == identities[key],
                        ("Mismatched template", key, f),
                    )
            code = "-".join(map(str, sorted(z)))
            groups[code] = groups.get(code, 0) + 1
    matrix, columns, pin = split(a.out / "114J", w, templates)
    count = inspect(a.out, w, matrix, columns)
    print(pin, count, len(groups))
    print(
        c.save(
            a.root / "records/release.json",
            dict(
                identity=pin,
                previous=LOCK,
                eval=SCORES,
                native=NATIVE,
                wall=WALL,
                program=c.digest(__file__),
                blocks=c.digest(blocks.__file__),
                spec=blocks.SPEC,
                subsets=count,
                sets=groups,
                templates=len(templates),
                scored=len(groups),
                purpose="neutral gas16 J only",
                production=False,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "previous", "contacts", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
