"""Replay J, S and P through MolPy and stock LAMMPS, with independent J derivatives."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_axis_compare as engine
from field_response import common as c
from isolated_contact import electrostatic, standalone
from native_rank.validation import bodies, peak
from paired_overlap import export
from rank_cluster import validation
from split_readout.kernel import checked


def one(src, out, binary, stamp, mode, expected, remap):
    info = c.read(src / "inference.json", stamp)
    deck = c.read(src / "deck.json", info["deck"])
    params = c.read(src / "parameters.json", deck["parameters"])
    tables = params["molecules"]
    site, other = tables.values()
    result = engine.compare(src, out, binary)
    checked(
        info["graphs"] == 2
        and info["copies"] == 2
        and not info["graph_calls_per_step"]
        and not deck["network_calls_per_step"]
        and not deck["steps"]
        and params["settings"]
        == dict(
            permanent_rank=2,
            penetration=True,
            polarization=mode == "P",
            short_range="off" if mode == "J" else "78A",
        )
        and all(
            ("alpha" in r) == (mode == "P") and ("abcd" in r) == (mode != "J")
            for r in tables.values()
        )
        and ("contact" in params) == (mode == "J")
        and all(
            (mode == "J") == k.startswith("114J/")
            for k in info["files"]
            if k.startswith(("114J/", "78A/"))
        ),
        "Disabled observable leaked",
    )
    xyz = np.asarray(result["coordinates"])[None]
    atom = np.asarray(result["forces"])[None]
    ref, f, _ = validation.evaluate(params, xyz, original=True)
    if mode == "J":
        contact = params["contact"]
        checked(
            contact["manifest"] == electrostatic.SIGN and contact["observable"] == "J",
            "Wrong J head",
        )
        v, df = export.analytic(xyz, dict(site, contact_readout=contact["coefficients"]), other)
        f += df
        ref[:, 2] += v
    n = len(site["z"])
    moved = 0.5 * (atom[0, n:].sum(0) - atom[0, :n].sum(0))
    normalized = np.r_[result["interaction"], -moved if remap else moved]
    rigid = bool(info["axes"]["projected"])
    net, moment = bodies(params, xyz, atom - f)
    error = dict(
        terms=peak(ref[0] - result["terms"]),
        energy=abs(float(ref.sum()) - result["pe"]),
        net=peak(net),
        torque=peak(moment),
        force=peak(atom - f),
        system_force=result["errors"]["system_force"],
        system_torque=result["errors"]["system_torque"],
        predictive_energy=abs(float(normalized[0] - expected[0])),
        predictive_force=peak(normalized[1:] - expected[1:]),
    )
    for k, v in error.items():
        if k == "force" and rigid:
            continue
        limit = (
            1.0e-5 if k in ("terms", "energy", "predictive_energy", "predictive_force") else 1.0e-4
        )
        checked(0 <= v < limit, ("Engine mismatch", src.name, k, v))
    values = dict(
        mode=mode,
        remap=remap,
        rigid=rigid,
        inference=stamp,
        terms=result["terms"],
        engine=result["output"],
        error=error,
        normalized=normalized.tolist(),
        per_frame=0,
    )
    return values, (atom[0, ::-1].copy() if remap else atom[0])


def run(a):
    torch.set_num_threads(1)
    fixtures = c.read(a.fixture, standalone.DATA)["records"]
    cases = c.read(a.suite / "record.json", a.pin)
    checked(
        cases["task"] == "decks"
        and cases["program"] == c.digest(standalone.__file__)
        and cases["fixture"] == standalone.DATA,
        "Different export",
    )
    records = {}
    prior = {}
    a.work.mkdir(parents=True)
    for label, row in cases["records"].items():
        tag, mode = row["tag"], row["mode"]
        checked(row["exact_v3"] == (None if mode == "J" else True), "Different paired outputs")
        expected = np.asarray(fixtures[tag]["expected"][mode][0])
        data, atom = one(
            a.suite / label, a.work / label, a.binary, row["info"], mode, expected, row["change"]
        )
        if row["change"]:
            v0, p0 = prior[(mode, tag)]
            delta = peak(np.asarray(data["normalized"]) - v0)
            checked(delta < 2.0e-5, ("Remap changed the interaction", tag, delta))
            df = peak(atom - p0)
            if not (data["rigid"] or records[mode + "-" + tag]["rigid"]):
                checked(df < 1.0e-4, ("Remap changed the atom forces", tag, df))
            data.update(swap=delta, atomic_swap=df)
        else:
            prior[(mode, tag)] = (np.array(data["normalized"]), atom)
        records[label] = data
        print(len(records), label, data["error"]["predictive_force"])
    modes = {}
    for key in "JSP":
        part = [d for d in records.values() if d["mode"] == key]
        checked(len(part) == (62 if key == "J" else 27), "Incomplete mode")
        modes[key] = dict(
            count=len(part),
            rigid=sum(v["rigid"] for v in part),
            peak={
                k: max(v["error"][k] for v in part if k != "force" or not v["rigid"])
                for k in part[0]["error"]
            },
            swap=max(v.get("swap", 0.0) for v in part),
            swaps=sum(v["remap"] for v in part),
        )
    print(modes)
    print(
        c.save(
            a.root / "records/native.json",
            dict(
                program=c.digest(__file__),
                source=a.pin,
                fixture=standalone.DATA,
                engine=engine.BINARY,
                per_frame=0,
                modes=modes,
                records=records,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "suite", "fixture", "binary", "work"):
        p.add_argument(key, type=Path)
    p.add_argument("pin")
    run(p.parse_args())
