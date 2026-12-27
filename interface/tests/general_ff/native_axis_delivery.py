"""Validate the unpacked finite-cluster kit in MolPy / stock LAMMPS."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_axis_compare as check
import run_export
from native_rank.validation import peak
from nonbonded.identity import digest, read, save

SPEC = "abe68e05ea78af07f94345a719a585f0a44f4f32e6dd5aafc48517b8dbf50154"
BEFORE = "527cac6c391e91d2bd0a39406573410cf42c6946aa2549693be253ededd91b0c"
PROBE = "1d9bbfa69fc93411ce3c852ac002f49ce0938c69ee5447979d2d2a8db2c2a075"
READER = "48a35b694057d67a63061a80d003f475993cebb7f596590885e8ac0d0ed9d592"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def same(a, b):
    return max(
        peak(np.asarray(a[k]) - np.asarray(b[k])) for k in ("pe", "terms", "interaction", "forces")
    )


def evaluate(root, work, out, binary, pin, manifest):
    torch.set_num_threads(1)
    require(
        digest(root / "evidence/spec.md") == SPEC and digest(check.__file__) == READER,
        "Changed axis policy or engine reader",
    )
    pre = read(root / "records/calibrate.json", PROBE)
    old = read(root / "records/legacy.json", BEFORE)
    listing = read(work / "exports.json", pin)
    require(
        pre["parents"] == BEFORE
        and listing["approval"] == PROBE
        and listing["manifest"] == manifest
        and len(listing["results"]) == 28
        and len(pin) == len(manifest) == 64,
        "Unverified kit",
    )
    out.mkdir()
    records = {}
    worst = {}
    for name, saved in listing["results"].items():
        src = work / name / "deck"
        info = read(src / "inference.json", saved["output"])
        deck = read(src / "deck.json", info["deck"])
        if saved["subset"]:
            options = run_export.sections(src, deck)
            require(len(options) == len(deck["files"]), "Incomplete sections")
        r = check.compare(src, out / name, binary)
        strict = not (name.endswith("-projected") or name == "rigid-limit")
        for k, v in r["errors"].items():
            if k == "force" and not strict:
                continue
            require(v < (1e-5 if k in ("terms", "energy") else 1e-4), (name, k, v))
            if strict:
                worst[k] = max(worst.get(k, 0.0), v)
        if strict and info["settings"]["permanent_rank"]:
            require(
                r["axes"]["graph_sites"] == len(r["forces"]) and not r["axes"]["projected"],
                "Projected rather than exact",
            )
        if name == "rigid-limit":
            require(bool(r["axes"]["projected"]), "Missing projection warning")
        records[name] = r
        print(name, strict, r["errors"]["energy"], r["errors"]["force"], flush=True)
    equality = {}
    for name, ref in (
        ("cluster-65A-P", "cluster-65A-P"),
        ("energy-72A-r2", "energy-72A-r2"),
        ("abc", "abc-r2p0"),
    ):
        equality[name] = same(records[name + "-subset"], records[ref])
    for key in ("abc", "remap"):
        equality[key + "-auto"] = same(records[key + "-r2p0"], records[key + "-exact"])
        equality[key + "-pilot"] = same(records[key + "-exact"], pre["records"][key])
        equality[key + "-legacy"] = same(records[key + "-projected"], old["records"][key])
        require(
            abs(records[key + "-exact"]["pe"] - old["records"][key]["pe"]) < 1e-5,
            "Changed target energy",
        )
    require(max(equality.values()) < 1e-8, ("Mode mismatch", equality))
    symmetry = {}
    for rank in range(3):
        for pol in (0, 1):
            setting = f"r{rank}p{pol}"
            delta = check.reorder({k: records[k + "-" + setting] for k in ("abc", "remap")})
            require(
                delta["energy"] < 1e-5 and max(delta["force"], delta["expected"]) < 1e-4,
                ("Map dependence", setting, delta),
            )
            symmetry[setting] = delta
    report = dict(
        spec=SPEC,
        reader=READER,
        driver=digest(__file__),
        engine=check.BINARY,
        old=BEFORE,
        probe=PROBE,
        exports=pin,
        manifest=manifest,
        results=records,
        equality=equality,
        maxima=worst,
        symmetry=symmetry,
    )
    print(worst, symmetry, equality)
    dest = root / "records/results.json"
    require(not dest.exists(), "Previous deployment")
    print(save(dest, report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "out", "binary"):
        parser.add_argument(name, type=Path)
    parser.add_argument("pin")
    parser.add_argument("manifest")
    evaluate(**vars(parser.parse_args()))
