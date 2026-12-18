"""Check sealed J predictions, complete atom derivatives and reindexing in LAMMPS."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_axis_compare as native
from molecular_anchor import delivery as model
from molecular_anchor import evaluate as locked
from nonbonded.identity import digest, read, save
from offline.outputs import readback
from rank_cluster.export import reference_zero
from rank_coulomb.selection import settings
from split_readout.kernel import checked


def run(root, work, out, binary, pin):
    roster = read(work / "inputs.json", pin)
    checked(
        roster["pin"] == locked.PIN
        and roster["lock"] == locked.LOCK
        and roster["program"] == digest(model.__file__)
        and len(roster["cases"]) >= 16,
        "Wrong model lock",
    )
    results = {}
    worst = {}
    out.mkdir()
    for key, r in roster["cases"].items():
        path = work / key
        checked(r["signature"] == digest(path / "inference.json"), "Changed input")
        info, deck = readback(path)
        p = read(path / "parameters.json", deck["parameters"])
        checked(
            info["variant"]["operator"] == locked.PIN
            and not info["md_enabled"]
            and not info["variant"]["release"]
            and not info["axes"]["projected"]
            and not deck["steps"]
            and p["interaction"] == reference_zero(p)
            and p["settings"] == settings(2)
            and info["settings"] == p["settings"],
            "Non-static branch",
        )
        sites = read(path / "sites.json", info["sites"])
        for pos, row in zip(sites["index"], p["molecules"].values(), strict=True):
            checked(row["coeff"] == sites["molecules"][pos - 1]["coeff"], "Stale site table")
        got = native.compare(path, out / key, binary)
        f = np.array(got["forces"])
        net = 0.5 * (f[r["left"] :].sum(0) - f[: r["left"]].sum(0))
        d = abs(np.r_[got["interaction"], net] - r["expected"])
        got["errors"].update(sealed_energy=float(d[0]), sealed_force=float(d[1:].max()))
        for k, e in got["errors"].items():
            checked(
                e < (1.0e-5 if k in ("energy", "terms", "sealed_energy") else 1.0e-4), (key, k, e)
            )
            worst[k] = max(worst.get(k, 0.0), e)
        results[key] = got
        print(key, got["errors"]["force"], got["errors"]["sealed_force"], flush=True)
    symmetry = {}
    for phase in ("dev", "confirm"):
        for variant in model.VARIANTS:
            a = results[phase + "0-" + variant]
            b = results[phase + "perm-" + variant]
            diff = {
                k: float(abs(np.asarray(a[k])[::-1] - np.asarray(b[k])).max())
                for k in ("coordinates", "original", "forces")
            }
            diff["energy"] = abs(a["interaction"] - b["interaction"])
            checked(max(diff.values()) < 1.0e-6, ("Permutation drift", diff))
            symmetry[phase + "-" + variant] = diff
    summary = dict(
        native=worst,
        cases=len(results),
        symmetry=symmetry,
        graphs=roster["graph_calls"],
        max_replay=roster["max_replay"],
    )
    print(summary)
    target = root / "records/native.json"
    checked(not target.exists(), "Prior results")
    print(
        save(
            target,
            dict(
                origin=pin,
                runner=digest(__file__),
                binary=digest(binary),
                reader=digest(native.__file__),
                summary=summary,
                results=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "out", "binary"):
        p.add_argument(k, type=Path)
    p.add_argument("pin")
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
