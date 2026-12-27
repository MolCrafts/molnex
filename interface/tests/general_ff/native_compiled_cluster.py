"""Run compiled 88 cluster tables in the same stock engine as the dimer calibration."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_angle_release as engine
import native_short_range as reader
from compiled_cluster import assemble, fixtures, mapping, validation
from nonbonded.identity import digest, read, save
from split_readout import assemble as features
from split_readout import fit, predict, routed, sliced
from split_readout.kernel import checked

BINARY = "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910"
CALIBRATION = "596d786cddec717c4e1381257f9475b9014524d8f9b7492e99132ddc49567d2c"


def mini(args, folder, elements, arm, w, book):
    """Build a named six-pose *probe* subset, never a release of the full fit."""
    plan, _, files = routed.planning(args.weights, elements, [arm])
    selected = sliced.validate(routed.select(w, book, elements, arm), elements, arm)
    folder.mkdir(parents=True)
    routed.inference.copy_selection(args.weights, folder / "weights", dict(files=files))
    np.savez(folder / "head.npz", **selected)
    return save(
        folder / "subset.json",
        dict(
            settings=sliced.contract(elements, arm),
            release=CALIBRATION,
            head=digest(folder / "head.npz"),
            files=files,
            retained_graph=plan["retained_r1_parameters"],
            weight_bytes=sum((folder / "weights" / f).stat().st_size for f in files)
            + (folder / "head.npz").stat().st_size,
            origin="six-pose calibration only",
        ),
    )


def run_one(args, folder, req, subset, pin, release):
    src = folder / "input"
    dst = folder / "engine"
    folder.mkdir()
    save(folder / "request.json", req)
    job = mapping.decode(req)
    result = assemble.execute(folder / "request.json", subset, pin, release, src)
    info = read(src / "inference.json", result["inference"])
    deck = read(src / "deck.json", info["deck"])
    p = read(src / "parameters.json", deck["parameters"])
    checked(
        info["subset"] == pin
        and info["parents"]["readout"] == release
        and info["plan"] == job.plan()
        and info["graph_calls"] == len(job.templates)
        and info["pair_calls"] == len(job.pairs)
        and p["mapping"] == job.records
        and deck["sites"] == digest(src / "sites.tsv")
        and deck["network_calls_per_step"] == info["graph_calls_per_step"] == deck["steps"] == 0
        and len(deck["files"]) == 5,
        "Unknown native assembly",
    )
    log, output = engine.engine_case(args.binary, src, dst, deck["files"], 1)
    x, f, t = reader.frames(dst / "frames.dump", log, len(p["initial"]), 0, True)
    report = validation.compare(job, p, x, f, t)
    printed = [
        v.split()[-1] for v in log.splitlines() if v.startswith("Rigid interaction kcal/mol ")
    ]
    checked(
        len(printed) == 1
        and abs(float(printed[0]) - report["interaction"]) < 1e-9
        and report["pairs"] == deck["pairs"],
        "Incorrect energy origin or pair count",
    )
    report.update(
        proof=output,
        deck=info["deck"],
        inference=result["inference"],
        plan=job.plan(),
        tables=deck["curves"],
        subset=pin,
    )
    return report


def run(args):
    torch.set_num_threads(1)
    checked(
        digest(args.binary) == BINARY and not args.work.exists(),
        "Need original binary and a new output",
    )
    cases, rot = fixtures.groups(args.root)
    probe = args.release is None
    label = "probe" if probe else "full"
    code = {
        Path(m.__file__).name: digest(m.__file__)
        for m in (engine, reader, assemble, fixtures, mapping, validation)
    }
    code["native_compiled_cluster.py"] = digest(__file__)
    code.update(assemble.local_frames.version())
    if probe:
        checked(args.approval is None and args.pilot, "Missing calibration source")
        approved = read(args.pilot / "report.json", predict.CHECKS)
        checked(approved["probe"] == CALIBRATION and approved["passed"], "Missing calibration")
        raw = read(args.pilot / "probe.json", CALIBRATION)
        checked(raw["design"] == fit.DESIGN, "Different design")
        w = np.array(raw["weights"])
        book = features.load(args.model, fit.DESIGN)
        release = CALIBRATION
    else:
        prior = read(args.root / "records/probe.json", args.approval)
        checked(
            args.approval
            and prior["code"] == code
            and prior["origin"] == CALIBRATION
            and prior["binary"] == BINARY
            and prior["passed"],
            "Missing multi-template calibration",
        )
        release = args.release
        checked(
            read(args.model / "release/result.json", release)["md_enabled"] is False,
            "Not a static evaluation",
        )
    args.work.mkdir()
    packed = {}
    results = {}
    contrasts = {}
    for arm in routed.MODES:
        scores = {}
        for name, group in cases.items():
            req = fixtures.request(group, arm)
            job = mapping.decode(req)
            key = arm + "-" + "-".join(map(str, job.elements))
            folder = args.work / "subsets" / key
            if key not in packed:
                pin = (
                    mini(args, folder, job.elements, arm, w, book)
                    if probe
                    else sliced.create(args.model, args.weights, folder, release, job.elements, arm)
                )
                packed[key] = pin
            scores[name] = run_one(
                args, args.work / (arm + "-" + name), req, folder, packed[key], release
            )
            print(
                arm,
                name,
                scores[name]["interaction"],
                scores[name]["controls"]["maximum"],
                flush=True,
            )
        results[arm] = scores
        contrasts[arm] = dict(
            symmetry=validation.symmetry(scores, rot), closure=validation.nonadditive(scores, arm)
        )
    for name in cases:
        same = [results[a][name]["correction"][0] for a in routed.MODES]
        checked(np.ptp(same) < 1e-10, "Changed shared permanent readout")
    maxima = {
        k: max(row["controls"]["maximum"][k] for z in results.values() for row in z.values())
        for k in validation.LIMITS
    }
    print(contrasts, maxima)
    out = args.root / "records" / (label + ".json")
    checked(not out.exists(), "Existing result")
    print(
        save(
            out,
            dict(
                label=label,
                spec=mapping.PLAN,
                origin=release,
                approval=args.approval,
                code=code,
                binary=BINARY,
                subsets=packed,
                records=results,
                contrasts=contrasts,
                maxima=maxima,
                passed=True,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "model", "weights", "work", "binary"):
        p.add_argument(name, type=Path)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--pilot", type=Path)
    choice.add_argument("--release")
    p.add_argument("--approval")
    run(p.parse_args())
