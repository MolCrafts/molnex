"""Run official FF-26 and Pol-25 predictions in their own checked environment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import official
from official_pairs import DATA

from nonbonded.identity import digest, read, save
from rigid_force import upstream

INPUT = "72ea5463b161190c1424478d364e339821d0065a040619c1bd7192b22f3e41be"


def check(root, prior, stamp):
    src = root / "records"
    plan = read(src / "official-input.json", INPUT)
    old = prior / "records"
    history = read(old / "active-official.meta.json", plan["parent"])
    original = read(old / "active-official.json", history["records"])
    now = upstream.prepare(root, "active", stamp)
    controls = plan["controls"]
    if (
        now["catalog"] != plan["catalog"]
        or len(DATA["catalog"]) != 136
        or len(set(controls)) != 8
        or controls != sorted(original)[:8]
        or now["code"] != digest(Path(official.__file__))
        or any(
            now[k] != history[k]
            for k in ("assets", "torch", "numpy", "rdkit", "release", "commit", "code")
        )
        or any(original[k] != DATA["tables"][k] for k in controls)
        or digest(src / "official-input.npz") != plan["arrays"]
    ):
        raise ValueError("New official models, software, template controls or coordinates")
    return plan


def evaluate(root, prior, stamp):
    plan = check(root, prior, stamp)
    values = []
    coverage = {}
    worst = np.zeros(7)
    with np.load(root / "records/official-input.npz", allow_pickle=False) as src:
        names = src["names"].tolist()
        ids = {k for pair in names for k in pair}
        if (
            len(ids) != plan["graphs"]
            or len(names) != plan["pairs"]
            or ids != set(DATA["catalog"]) - set(plan["controls"])
            or len({tuple(sorted(r)) for r in names}) != len(names)
        ):
            raise ValueError("Unmatched graph or pair list")
        for method in ("ff", "pol"):
            coverage[method] = sorted(k for k in ids if "params" not in DATA["tables"][k][method])
        if coverage["ff"]:
            raise ValueError(("Missing FF-26 data", coverage["ff"]))
        for i, pair in enumerate(names):
            score, diagnostics = upstream.evaluate(pair, src[f"x{i}"])
            expected = not set(pair).intersection(coverage["pol"])
            ok = np.isfinite(score)
            if (
                score.shape != (3, 13)
                or not ok[:, [0, 7, 8, 9]].all()
                or not (ok[:, [1, 2, 3, 4, 5, 6, 10, 11, 12]] == expected).all()
            ):
                raise ValueError(("Missing predictions", i))
            values.append(score)
            worst = np.maximum(worst, diagnostics)
            if (i + 1) % 64 == 0:
                print(i + 1, worst, flush=True)
        data = np.stack(values)
        path = root / "records/byteff.npz"
        if path.exists():
            raise FileExistsError(path)
        np.savez(
            path,
            keys=src["keys"],
            names=src["names"],
            nearest=src["nearest"],
            ff=data[:, :, 0],
            pol=data[:, :, 1],
            f_ff=data[:, :, 7:10],
            f_pol=data[:, :, 10:],
            terms=data[:, :, 2:7],
        )
    print(
        save(
            path.with_suffix(".json"),
            dict(
                plan=INPUT,
                metadata=stamp,
                arrays=digest(path),
                protocol=plan["protocol"],
                fields=upstream.FIELDS,
                source=digest(Path(__file__)),
                controls=len(plan["controls"]),
                missing=coverage,
                graphs=len(ids),
                pairs=len(names),
                checks=worst.tolist(),
                official=digest(Path(official.__file__)),
                solver=digest(Path(upstream.__file__)),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("stamp")
    evaluate(**vars(p.parse_args()))
