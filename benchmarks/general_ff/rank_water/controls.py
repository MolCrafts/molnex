"""Re-bin the previously completed charge/LJ swaps on 66's exact time interval."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit.contract import require
from liquid_check import audit, structure
from liquid_check import system as water
from nonbonded.identity import digest, read, save
from polar_liquid import matched
from rank_water import prepare, results
from water_control import analysis, control

PREVIOUS = "c4996763935a5f4e07e96beca378c12986ca3e83a82ae8163492b2dbd906bcdc"


def run(root, source, base, swap, stamps):
    original = results.original(source)
    c, pilot, ancestor = analysis.inputs(swap, base)
    receipt = read(swap / "evidence/liquid.json", PREVIOUS)
    sim = read(swap / "records/simulation.json", receipt["simulation"])
    require(
        receipt["source"] == control.SOURCE
        and receipt["program"] == digest(analysis.__file__)
        and receipt["preflight"] == sim["check"] == analysis.CHECK
        and receipt["reference"] == original["reference"] == ancestor["reference"]
        and all(pilot[k] == sim[k] for k in ("code", "runner", "decks", "library", "binary"))
        and len(set(stamps)) == len(water.SEEDS),
        "Changed baseline checks",
    )
    with np.load(swap / "records/start.npz", allow_pickle=False) as f:
        start = dict(f)
    initial = {}
    for seed, token in zip(water.SEEDS, stamps, strict=True):
        path = root / "records" / f"S36-np8-{seed}.npz"
        record = read(path.with_suffix(".json"), token)
        require(
            record["program"] == digest(results.__file__)
            and record["arrays"] == digest(path)
            and record["trial"]["mode"] == "S"
            and record["trial"]["seed"] == seed
            and record["record"]["stable"],
            "Unverified initial conditions",
        )
        with np.load(path, allow_pickle=False) as f:
            initial[seed] = f["first"][:, :, 4:10]
    curves = {"radius_A": structure.MID}
    summary, items = {}, {}
    for mode in control.MODELS:
        rows = []
        for seed in water.SEEDS:
            key = f"{mode}-{seed}"
            require(
                read(swap / "simulation" / key / "completed.json") == sim["details"][key],
                "Missing completion",
            )
            check, t, first, x = matched.statics(swap, c, sim, key, start)
            audit.close(first[:, :, 4:10], initial[seed], 1e-10)
            meta = receipt["metadata"][key]
            del check["milliseconds_long"]
            fpath = swap / "records" / (key + ".npz")
            require(
                meta["arrays"] == digest(fpath) and check == meta["integrity"],
                "Baseline trajectory changed",
            )
            with np.load(fpath, allow_pickle=False) as f:
                audit.close(t, f["thermo"][: len(t)], 0.0)
            row = matched.split(t, x)
            rows.append(row)
            curves[key + "_rdf"] = structure.rdf(row["counts"])
            curves[key + "_thermo"] = t
            items[key] = matched.combine([row], False)
        curves[mode + "_rdf"] = structure.rdf(np.concatenate([row["counts"] for row in rows]))
        summary[mode] = matched.combine(rows, False)
        print(mode, {k: summary[mode]["all"][k] for k in results.OBS}, flush=True)
    path = root / "records/controls.npz"
    require(not path.exists() and not path.with_suffix(".json").exists(), "Previous control record")
    np.savez_compressed(path, **curves)
    print(
        save(
            path.with_suffix(".json"),
            dict(
                source=digest(__file__),
                parent=prepare.PARENT,
                swap=PREVIOUS,
                trials=stamps,
                start_exclusive=matched.BURN,
                end_inclusive=matched.END,
                block=matched.BLOCK,
                seeds=list(water.SEEDS),
                summary=summary,
                individual=items,
                arrays=digest(path),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "base", "swap"):
        p.add_argument(name, type=Path)
    p.add_argument("stamps", nargs=3)
    run(**vars(p.parse_args()))
