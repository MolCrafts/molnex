"""Build rigid native tests on train-only geometries, with no model selection by outcomes."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
from spherical import cross_distances

from nonbonded.baseline import tables
from nonbonded.identity import save
from nonbonded.pair_export import export, make_tables
from nonbonded.sources import groups

COMPONENTS = {
    3621: "formaldehyde",
    1026: "ammonium",
    1070: "formate",
    1063: "glycolic",
    2166: "methanethiol",
}
TURN = np.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


def examples(root):
    t = tables(root)
    for g, x, _ in groups(root, "des", choose={"fit"}):
        if g["record"] not in COMPONENTS:
            continue
        a, b = t[g["left"]], t[g["right"]]
        n = len(a["q"])
        r = cross_distances(x, n)
        minimum = r.min((1, 2))
        name = COMPONENTS[g["record"]]
        j = int(np.argmin(abs(minimum - (1.9 if a["net"] or b["net"] else 2.3))))
        base = x[j]
        yield name, base, a, b, 512
        if name == "formaldehyde":
            yield "rotated", mp.op.transform_points(base, TURN.T, [1.2, -2.0, 0.3]), a, b, 3
            yield "swapped", np.concatenate([base[n:], base[:n]]), b, a, 3
            yield "compressed", x[np.argmin(minimum)], a, b, 0
            left = mp.op.center_points(base[:n])[1]
            right = mp.op.center_points(base[n:])[1]
            direction, separation = mp.op.normalize_vectors(right - left)
            shifted = mp.op.transform_points(base[n:], np.eye(3), (9.6 - separation) * direction)
            far = np.concatenate([base[:n], shifted])
            yield "taper", far, a, b, 3


def emit(root, path, only):
    for name, xyz, a, b, steps in examples(root):
        if only and name not in only:
            continue
        n = len(a["z"])
        for mode in ("static", "mutual"):
            folder = path / (name + "-" + mode)
            spec = dict(
                steps=steps,
                mode=mode,
                molecules=[
                    dict(smiles=row["smiles"], xyz=x.tolist())
                    for row, x in ((a, xyz[:n]), (b, xyz[n:]))
                ],
            )
            export(folder, make_tables(root, (a, b), mode), xyz, steps)
            save(folder / "request.json", spec)
            print(folder.name, steps, float(cross_distances(xyz[None], n).min()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    emit(a.root, a.path, a.only)
