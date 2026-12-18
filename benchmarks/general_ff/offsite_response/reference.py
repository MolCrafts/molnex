"""New isolated electronic linear-response blocks, gated by the sealed prediction record."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from field_response.common import require
from local_readout import quantum_data as qm

PROGRAM = "24f5737e9c197daa37201cbbac7bd1cbfad782d45d829a14d9d95b5d8d805147"
SEEDS = (104137, 104138, 104139, 104140)


def run(root, forecast, seed):
    data = c.read(root / "records/forecast.json", forecast)
    sig = data["signature"]
    require(
        seed in SEEDS
        and sig["seeds"] == list(SEEDS)
        and sig["radii"] == [2.85, 3.15, 3.65, 5.50]
        and sig["quantum"] == c.digest(__file__)
        and c.digest(root / "evidence/spec.md") == PROGRAM
        and sig["source"] == c.digest(Path(__file__).with_name("holdout.py"))
        and sig["table"] == c.digest(root / "records/table.json"),
        "Predict before evaluating",
    )
    selected = data["sets"][str(seed)]
    header = qm.header()
    x = np.array(data["origin"], float)
    mf, operators, meta = qm.quantum.electronic(dict(z=[8, 1, 1], xyz=x.tolist()))
    base = mf, mf.make_rdm1(), meta
    uniform, diag = qm.quantum.response(mf, operators[:3])
    folder = root / f"qm/{seed}"
    stamps = []
    for index, (radius, z) in enumerate(zip(sig["radii"], selected["sources"], strict=True)):
        path = folder / f"{index}.json"
        if path.exists():
            previous = c.read(path)
            require(
                previous["header"] == header
                and previous["seed"] == seed
                and previous["sources"] == z
                and previous["distance"] == radius
                and previous["forecast"] == forecast,
                "Incompatible partial result",
            )
            stamps.append(c.digest(path))
            continue
        matrices = []
        cases = []
        for y in np.array(z):
            matrix, info = qm.probe(base, x, y)
            matrices.append(matrix)
            cases.append(info)
            print(index, len(cases), info["reciprocity"], flush=True)
        matrix, report = qm.quantum.response(mf, np.stack(matrices))
        unit = qm.s.KCAL / qm.BOHR**3
        target = matrix * unit
        require(
            report["asymmetry"] * unit < 1.0e-5
            and report["residual"] < 1.0e-7
            and report["charge"] < 1.0e-8
            and np.linalg.eigvalsh(target).min() > 0
            and len(cases) == 8,
            "Unstable reference",
        )
        stamps.append(
            c.save(
                path,
                dict(
                    seed=seed,
                    forecast=forecast,
                    distance=radius,
                    header=header,
                    sources=z,
                    cases=cases,
                    diagnostics=report,
                    target=target.tolist(),
                ),
            )
        )
    print(
        c.save(
            folder / "labels.json",
            dict(
                seed=seed,
                forecast=forecast,
                cases=stamps,
                reader=c.digest(__file__),
                isolated=meta,
                uniform=uniform.tolist(),
                diagnostics=diag,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("forecast")
    parser.add_argument("seed", type=int, choices=SEEDS)
    run(**vars(parser.parse_args()))
