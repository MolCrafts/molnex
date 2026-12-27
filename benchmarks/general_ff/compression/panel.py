"""Receipt-checked, historical two-pose PBE0 panel. Read-only after preparation."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from field_response.common import require
from nonbonded.identity import digest, read, save
from paired_response.pairs import METHODS, PROOFS
from production import quantum
from reference import DEBYE


def run(root, base):
    catalog = quantum.panels(base)
    index = {r["key"]: r for r in read(base / "analysis/records.json", PROOFS["records"])}
    names = ("independent", "alternate")
    graphs = []
    frames = []
    grids = {"1.6": [], "2.0": []}
    starts = {k: 0 for k in grids}
    with ExitStack() as stack:
        points = {
            name: stack.enter_context(np.load(base / name / "points.npz", allow_pickle=False))
            for name in names
        }
        for j, (uid, r) in enumerate(sorted(catalog["independent"].items())):
            item = {k: r[k] for k in ("uid", "group", "net", "z", "smiles", "graph")}
            item["poses"] = []
            graphs.append(item)
            for name in names:
                if uid not in catalog[name]:
                    continue
                row = catalog[name][uid]
                stem = uid + "_base"
                path = base / name / (stem + ".npz")
                entry = index[name + "/" + stem]
                require(
                    entry["reference"] == digest(path)
                    and all(entry[k] == r[k] for k in ("uid", "group", "net")),
                    "Changed reference",
                )
                with np.load(path, allow_pickle=False) as f:
                    vals = dict(f)
                maps = {
                    str(scale): points[name][stem + "_" + str(scale)] for scale in quantum.SCALES
                }
                quantum.inspect(name, row, maps, vals)
                pose = dict(
                    subset=name,
                    x=row["x"],
                    target_D=(vals["dipole"] * DEBYE).tolist(),
                    old={k: entry["scores"][k] for k in METHODS},
                )
                for scale, data in grids.items():
                    chunk = np.column_stack([maps[scale], vals[scale]])
                    data.append(chunk)
                    pose[scale] = [starts[scale], starts[scale] + len(chunk)]
                    starts[scale] += len(chunk)
                item["poses"].append(len(frames))
                frames.append(pose)
            if j % 128 == 0:
                print(j, len(frames), flush=True)
    require(len(graphs) == 1152 and len(frames) == 1440, "Truncated 22 panel")
    dst = root / "records/panel.npz"
    np.savez(dst, **{k: np.concatenate(v) for k, v in grids.items()})
    print(
        save(
            dst.with_suffix(".json"),
            dict(
                program=digest(__file__),
                source=PROOFS["records"],
                panels=quantum.PANELS,
                arrays=digest(dst),
                graphs=graphs,
                frames=frames,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    run(a.root, a.base)
