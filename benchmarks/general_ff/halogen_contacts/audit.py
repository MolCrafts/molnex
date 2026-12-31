"""Verify raw quantum artifacts, withholding all confirmation energies from development."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save

APPROVED = "1ab12baeb2a2335a0fae80f90a9c9ac50ad604d0a4c87a8c6fafd5ce4c80e560"
BATCH = "272457254b58c8f5b68d14f9591e62dc628fb48defd097a85c0d5de4780bfa44"
ENGINE = "a1073c6bcbc6207df08e7add7587720f8f17c222af7321758477da3f7024c4b1"
DESIGN = "95c53fece9cb7aba9f17f54f4c25c0bc77ad77e85c44463f3d03773c9fdf3d32"
PILOT = "308324bb718f8ca037b90355cfa90a3bec48c081606301bb8695bebf03298386"
KCAL = 627.5094740631
AO = {1: 9, 6: 37, 7: 37, 8: 40, 9: 40, 15: 43, 35: 57, 53: 59}


def check(info, z, isolated):
    core = 28 * z.count(53)
    electron = sum(z) - core
    required = dict(
        electrons=electron,
        core=core,
        basis=sum(AO[v] for v in z),
        level="standard",
        initial="default" if isolated else "density_blocks",
    )
    if (
        any(info[k] != v for k, v in required.items())
        or not info["converged"]
        or electron % 2
        or not all(math.isfinite(info[k]) for k in ("energy", "gap", "homo", "seconds", "error"))
        or not 0 <= info["error"] < 1.0e-7
        or not 0 < info["cycles"] <= 80
        or min(info[k] for k in ("seconds", "grid", "nonlocal_grid", "rss_kib")) <= 0
    ):
        raise ValueError("Incorrect electronic calculation")


def get(path, name, stamp):
    obj = read(path / (name + ".json"), stamp)
    if obj["tag"] != name or obj["engine"] != ENGINE or obj["source"] != DESIGN:
        raise ValueError("Wrong calculation ID")
    return obj


def verify(root, stamp):
    src = root / "reference"
    conf = read(root / "evidence/approved.json", APPROVED)
    pilot = root / "pilot" / conf["pilot"]
    legacy = read(pilot / "index.json", PILOT)
    book = read(root / "records/design.json", DESIGN)
    record = read(src / "manifest.json", stamp)
    if (
        digest(root / "src/halogen_contacts/batch.py") != BATCH
        or digest(root / "src/halogen_contacts/quantum.py") != ENGINE
        or record["approval"] != APPROVED
        or record["workers"] != 20
        or record["source"] != DESIGN
        or conf["index"] != PILOT
        or conf["code"] != BATCH
        or conf["decision"] != digest(root / "evidence/labels.md")
        or len(record["monomers"]) != 36
        or len(record["records"]) != 640
        or not legacy["passed"]
    ):
        raise ValueError("Changed approval or inputs")
    mono = {}
    items = []
    for name, h in record["monomers"].items():
        data = get(src / "mono", name, h)
        info = mono[name] = data["info"]
        check(info, book["monomers"][name.split("-")[0]]["z"], True)
        f = src / "mono" / (name + ".npz")
        if digest(f) != data["density"]:
            raise ValueError("Density changed")
        with np.load(f, allow_pickle=False) as archive:
            dm = archive["density"]
            if (
                dm.shape != (info["basis"],) * 2
                or not np.isfinite(dm).all()
                or abs(dm - dm.T).max() > 1e-9
            ):
                raise ValueError("Invalid density")
        items.append(info)
    curves = {}
    seen = set()
    drift = []
    counts = Counter()
    monomers = set()
    for r in book["records"]:
        profile = []
        if len(r["poses"]) != 10:
            raise ValueError("Incomplete design")
        for j, p in enumerate(r["poses"]):
            role = r["role"]
            k = r["key"] + "-" + str(j)
            if k in seen:
                raise ValueError("Repeated case")
            seen.add(k)
            obs = get(src / role, k, record["records"][k])
            a, b = obs["left"], obs["right"]
            if a != f"{r['left']}-{p['angle']}" or b != r["right"]:
                raise ValueError("Monomer assignment")
            monomers.update((a, b))
            result = obs["result"]
            info = result["combined"]
            check(info, r["z"], False)
            if (
                result["identity"] != r["identity"]
                or result["key"] != r["key"]
                or result["pose"] != j
                or result["distance"] != p["distance"]
                or result["angle"] != p["angle"]
                or result["level"] != "standard"
                or result["monomers"] != [mono[a]["energy"], mono[b]["energy"]]
            ):
                raise ValueError("Dimer assignment")
            x = np.array(p["x"])
            n = r["n"]
            delta = x[n:][None, :, :] - x[:n][:, None, :]
            if abs(np.linalg.norm(delta, axis=2).min() - p["distance"]) > 1e-10:
                raise ValueError("Contact changed")
            target = math.fsum((info["energy"], -mono[a]["energy"], -mono[b]["energy"])) * KCAL
            if not abs(target - result["interaction"]) < 1e-8:
                raise ValueError("Subtraction mismatch")
            if r["pilot"] and j in (0, 4):
                name = r["key"] + ("-blocks.json" if j == 0 else "-translate.json")
                before = read(pilot / name, legacy["files"][name])
                drift.append(abs(target - before["interaction"]))
            if role in ("fit", "dev"):
                profile.append(result["interaction"])
            counts[role] += 1
            items.append(info)
        if r["role"] in ("fit", "dev"):
            curves[r["key"]] = dict(role=r["role"], identity=r["identity"], values=profile)
    if (
        len(drift) != 8
        or max(drift) > 1.0e-3
        or set(record["monomers"]) != monomers
        or set(record["records"]) != seen
        or counts != {"fit": 320, "dev": 160, "confirm": 160}
        or len(curves) != 48
    ):
        raise ValueError("Pilot discrepancy or incomplete panel")
    stats = dict(
        counts=dict(counts),
        replay=drift,
        max_error=max(v["error"] for v in items),
        nonpositive_gaps=sum(v["gap"] <= 0 for v in items),
        positive_homo=sum(v["homo"] > 0 for v in items),
        gap_min=min(v["gap"] for v in items),
        cycles=max(v["cycles"] for v in items),
        monomers=len(mono),
        computations=len(items),
        wall=record["seconds"],
        rss=record["peak_rss_kib"],
    )
    print(stats, flush=True)
    file = root / "records/development.json"
    if file.exists():
        raise FileExistsError(file)
    h = save(file, curves)
    print(
        save(
            root / "evidence/complete.json",
            dict(
                manifest=stamp,
                source=DESIGN,
                approval=APPROVED,
                stats=stats,
                code=digest(Path(__file__)),
                development=h,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    verify(**vars(p.parse_args()))
