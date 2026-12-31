"""Compare actual engine forces with the derivative of the requested graph axes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_angle_release as engine
import native_short_range as reader
from native_rank.validation import bodies, peak
from nonbonded.identity import digest, read, save
from rank_cluster import validation

BINARY = "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910"


def compare(src, out, binary):
    if digest(binary) != BINARY or out.exists():
        raise ValueError("Use the validated LAMMPS engine and fresh output")
    info = read(src / "inference.json")
    deck = read(src / "deck.json", info["deck"])
    p = read(src / "parameters.json", deck["parameters"])
    if info["graph_calls_per_step"] or deck["network_calls_per_step"] or deck["steps"]:
        raise ValueError("Unexpected dynamics")
    log, proof = engine.engine_case(binary, src, out, deck["files"], 1)
    x, f, t = reader.frames(out / "frames.dump", log, len(p["initial"]), 0, deck["amoeba"])
    np.testing.assert_allclose(x[0], p["initial"], atol=1e-10, rtol=0)
    e, g, detail = validation.evaluate(p, x, original=True)
    rigid = peak(t[:, 1] - e.sum(1))
    split = t[:, [7, 8, 3]] if deck["amoeba"] else np.column_stack((t[:, 2], t[:, 2] * 0, t[:, 3]))
    net, moment = bodies(p, x, f - g)
    errors = dict(
        energy=rigid,
        terms=peak(split - e),
        force=peak(f - g),
        net=peak(net),
        torque=peak(moment),
        system_force=peak(f.sum(1)),
        system_torque=peak(np.cross(x, f).sum(1)),
    )
    printed = [
        v.split()[-1] for v in log.splitlines() if v.startswith("Rigid interaction kcal/mol ")
    ]
    interaction = t[0, 1] - p["interaction"]["reference_pe"]
    if (
        len(printed) != 1
        or abs(float(printed[0]) - interaction) > 1e-9
        or "Total wall time:" not in log
    ):
        raise ValueError("Wrong native interaction or incomplete execution")
    return dict(
        inference=digest(src / "inference.json"),
        deck=info["deck"],
        output=proof,
        axes=info.get("axes"),
        graph_count=info["graphs"],
        steps=0,
        errors=errors,
        terms=split[0].tolist(),
        pe=float(t[0, 1]),
        interaction=float(interaction),
        coordinates=x[0].tolist(),
        forces=f[0].tolist(),
        original=g[0].tolist(),
        detail=detail,
    )


def reorder(records):
    abc, changed = records["abc"], records["remap"]

    def diff(key):
        base = np.array(abc[key])
        return peak(np.concatenate((base[12:16][::-1], base[6:12][::-1], base[:6])) - changed[key])

    if diff("coordinates") > 1e-10:
        raise ValueError("Coordinates not matched")
    return dict(
        force=diff("forces"), expected=diff("original"), energy=abs(abc["pe"] - changed["pe"])
    )


def legacy(root, work, binary):
    torch.set_num_threads(1)
    records = {k: compare(work / k, work / (k + "-run"), binary) for k in ("abc", "remap")}
    symmetry = reorder(records)
    print(symmetry)
    if (
        symmetry["energy"] > 1e-5
        or symmetry["expected"] > 1e-4
        or any(
            max(r["errors"][k] for k in ("net", "torque", "energy")) > 1e-4
            for r in records.values()
        )
    ):
        raise ValueError("Unexplained baseline difference")
    print(
        save(
            root / "records/legacy.json",
            dict(program=digest(__file__), binary=BINARY, records=records, symmetry=symmetry),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "binary"):
        parser.add_argument(name, type=Path)
    legacy(**vars(parser.parse_args()))
