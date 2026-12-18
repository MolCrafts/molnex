"""Test exact rank-one native graph moments with arbitrary coefficients, without labels."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import axes
from chemistry import features, mapped_mol
from native_flexible import axes_native as native
from native_rank import frames
from nonbonded.identity import digest, read, save
from offline import graph_axes
from split_readout.kernel import checked

PLAN = "00db59660151d3022545e1177e3b5340dbb41694489983be0217e7653378716c"
INPUT = "3a6f82bb9fca49a5bc1118465d5c9bd9156568ec3d4c6db2b7ef86ee561888d4"
IMPLEMENTATION = "40b76b33190ddbe58971d01d2e2acbd2e6f4cf236023814c9e6da5cca15584e6"


def prepare(m):
    f = features(mapped_mol(m["smiles"]))
    z = m["z"]
    code = axes.recipes(np.asarray(z), f["pairs"], f["equivalent"], f["node"])
    return dict(z=z, recipe=code.tolist(), bonds=f["pairs"].tolist())


def native_error(row, x, rng):
    # For one random scalar contraction compare every coordinate, not only rigid motion.
    n = len(x)
    desired = torch.from_numpy(x).requires_grad_()
    m, t = frames.original(row, desired)
    a, b = (
        torch.from_numpy(rng.normal(size=m.shape)),
        torch.from_numpy(rng.normal(size=t.shape)),
    )
    (g,) = torch.autograd.grad((a * m).sum() + (b * t).sum(), desired)
    step = 2.0e-6
    shift = np.eye(3 * n).reshape(-1, n, 3) * step
    pm = np.concatenate((x[None] + shift, x[None] - shift))
    mm, tt = native.laboratory(row, pm)
    loss = np.einsum("bni,ni->b", mm, a.numpy()) + np.einsum("bnij,nij->b", tt, b.numpy())
    fd = (loss[: n * 3] - loss[n * 3 :]) / (2 * step)
    absolute = np.abs(fd.reshape(n, 3) - g.numpy())
    return float(np.max(absolute))


def collect(root, source):
    checked(
        digest(root / "evidence/spec.md") == PLAN and digest(graph_axes.__file__) == IMPLEMENTATION,
        "Changed program",
    )
    molecules = read(source / "records/design.json", INPUT)["monomers"]
    rng = np.random.default_rng(101)
    summary = {}
    for split in ("fit", "dev", "confirm"):
        cases = [m for m in molecules.values() if m["split"] == split]
        kinds = Counter()
        sites = old = projected = graphs = blocked = after = 0
        unstable = []
        val = der = 0.0
        for m in cases:
            row = prepare(m)
            x = np.asarray(m["x"], dtype=float)
            code = row["recipe"]
            n = len(x)
            sites += n
            kinds.update(r[0] for r in code)
            affected = sum(r[0] not in graph_axes.KINDS for r in code)
            old += affected
            graphs += int(affected > 0)
            # Generic fully populated second-order head (no exact coefficient zeros).
            high = [graph_axes.effective(r, [0.1] * 5, i, n)[0] for i, r in enumerate(code)]
            blocked += int(any(k not in graph_axes.KINDS for k in high))
            # Deliberately include nonzero inactive dipole entries.
            row["coeff"] = rng.normal(size=(n, 2)).tolist()
            row["frames"] = frames.project(row, x)
            audit = graph_axes.graph_table(dict(template=row), x, "auto")
            projected += len(audit["projected"])
            after += len(audit["reduced"])
            val = max(val, *native.errors(row, x[None]))
            if audit["projected"]:
                flagged = audit["projected"]
                checked(
                    all(p["rule"] in graph_axes.KINDS for p in flagged),
                    "Missed algebraic reduction",
                )
                unsafe = dict(key=m["key"], sites=flagged)
                for p in flagged:
                    j = p["atom_id"] - 1
                    _, a, b, _ = code[j]
                    space = mp.Box(mp.core.Cell.undefined())
                    sine = float(space.bond_angle_components(x, [(a, j, b)])[0][0])
                    checked(sine < 1.0e-3, "Non-degenerate fallback")
                    p["sine"] = sine
                row["frames"] = frames.project(row, x)
                try:
                    graph_axes.graph_table(dict(template=row), x, "graph")
                except ValueError as error:
                    checked(
                        "no stable exact native frame" in str(error),
                        "Unexpected strict failure",
                    )
                else:
                    raise ValueError("Degeneracy accepted")
                unstable.append(unsafe)
            else:
                der = max(der, native_error(row, x, rng))
        checked(
            projected == (1 if split == "fit" else 0)
            and old == after
            and val < 1.0e-10
            and der < 1.0e-6
            and blocked == graphs,
            "Coverage or derivative",
        )
        summary[split] = dict(
            graphs=len(cases),
            sites=sites,
            kinds=dict(kinds),
            before=graphs,
            rank2=blocked,
            reduced=after,
            projected=projected,
            rejected=unstable,
            checked_graphs=len(cases) - len(unstable),
            values=val,
            gradient=der,
        )
        print(split, summary[split])
    checked(sum(v["graphs"] for v in summary.values()) == 512, "Incomplete graph panel")
    output = root / "records/coverage.json"
    checked(not output.exists(), "Prior record")
    print(
        save(
            output,
            dict(
                spec=PLAN,
                source=INPUT,
                implementation=IMPLEMENTATION,
                program=digest(__file__),
                axes=digest(axes.__file__),
                engine_frames=digest(native.__file__),
                summary=summary,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    torch.set_num_threads(1)
    collect(**vars(p.parse_args()))
