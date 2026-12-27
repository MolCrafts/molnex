"""Validate rank-specific cluster and periodic input from physically isolated CPU packages."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_angle_release
import run_with_molpy
from cluster_transfer import data
from native_rank import selection
from native_shef import SERIAL
from native_short_range import frames as cluster_frames
from nonbonded.identity import digest, read, save
from rank_box import audit, export, reader
from rank_cluster import validation
from rank_delivery import stage


def cluster(src, work, program, request, deck, params):
    if params["short_range_release"] != selection.READOUTS[request["short_range"]] or params[
        "settings"
    ] != selection.flags(request):
        raise ValueError("Different cluster readout")
    steps = deck["steps"]
    if not steps and (
        deck.get("profile") != "gas16" or deck["taper"] != 16.0 or deck["cut"] != 19.0
    ):
        raise ValueError("Missing extended single point")
    text, outputs = native_angle_release.engine_case(program, src, work, deck["files"], steps + 1)
    x, f, t = cluster_frames(
        work / "frames.dump", text, len(params["initial"]), steps, deck["amoeba"]
    )
    np.testing.assert_allclose(x[0], params["initial"], atol=1.0e-10, rtol=0)
    report = validation.compare(params, x, f, t, steps)
    if report["checked"] != steps // 8 + 1 or not np.isfinite(t).all():
        raise ValueError("Incomplete finite trajectory")
    return dict(
        report=report,
        outputs=outputs,
        drift=float(abs(t[:, 6] - t[0, 6]).max()),
        samples=len(x),
        atoms=x.shape[1],
    )


def periodic(src, work, program, request, deck, params, frames, tag):
    cfg, items, _ = export.decode(request)
    if (
        params["frozen"] != selection.READOUTS[request["short_range"]]
        or deck["mesh"] != list(export.MESH)
        or not cfg["penetration"]
        or cfg["permanent_rank"] != 2
        or cfg["polarization"] != params["polarization"]
    ):
        raise ValueError("Periodic settings mismatch")
    start = np.concatenate([coords.reshape(-1, 3) for _, coords in items.values()])
    run_with_molpy.run(src, work, str(program))
    obs = reader.frames(work, deck, params)
    report, arrays = audit.compute(params, start, obs, False)
    if (
        not report["passed"]
        or report["frames"] != deck["steps"] // 8 + 1
        or deck["save_every"] != 8
    ):
        raise ValueError((tag, report["errors"]))
    frames[tag] = (arrays, params)
    return dict(
        report=report,
        outputs=dict(
            summary=digest(work / "summary.json"),
            dump=digest(work / "frames.dump"),
            log=digest(work / "log.lammps"),
        ),
        drift=report["errors"]["drift"],
        samples=report["frames"],
        atoms=len(start),
        molecules=len(params["instances"]),
    )


def run(a):
    torch.set_num_threads(1)
    if (
        digest(a.root / "evidence/spec.md") != stage.SPEC
        or digest(a.cluster) != data.ENGINE
        or digest(a.box) != SERIAL
    ):
        raise ValueError("Different protocol or engines")
    plan = read(a.source / "index.json", a.stamp)
    if len(plan["records"]) != 12 or len(plan["legacy"]) != 15:
        raise ValueError("Insufficient archive validation")
    a.dest.mkdir()
    records = {}
    frames = {}
    for k, item in sorted(plan["records"].items()):
        src = a.source / k / "isolated"
        if item["outputs"] != {p.name: digest(p) for p in src.iterdir()}:
            raise ValueError("Changed exported input")
        info = read(src / "inference.json")
        req = read(src / "request.json", info["request"])
        deck = read(src / "deck.json", info["deck"])
        params = read(src / "parameters.json", deck["parameters"])
        label, version, mode = k.split("-")
        steps = 128 if label in ("water", "mix", "cluster") else 0
        if (
            version != req["short_range"]
            or version != a.version
            or req["polarization"] != (mode == "P")
            or req["permanent_rank"] != 2
            or not req["penetration"]
            or req["steps"] != steps
            or deck["steps"] != steps
            or info["graph_calls_per_step"]
            or deck["network_calls_per_step"]
            or info["short_range"] != selection.READOUTS[version]
            or info != item["report"]
        ):
            raise ValueError("Incompatible settings or model call")
        work = a.dest / k
        if item["target"] == "cluster":
            records[k] = cluster(src, work, a.cluster, req, deck, params)
        elif item["target"] == "box":
            records[k] = periodic(
                src, work, a.box, req, deck, params, frames, label + "-r2-" + mode
            )
        else:
            raise ValueError("Unsupported test")
        print(k, steps, records[k]["samples"], records[k]["drift"], flush=True)
    if len(frames) != 8:
        raise ValueError("Missing periodic data")
    symmetry = audit.symmetry(frames, modes=("r2-S", "r2-P"))
    print(
        save(
            a.dest / "index.json",
            dict(
                spec=stage.SPEC,
                check=a.stamp,
                records=records,
                symmetry=symmetry,
                engines=dict(cluster=data.ENGINE, box=SERIAL),
                source=digest(Path(__file__)),
                version=selection.READOUTS[a.version],
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dest", "cluster", "box"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    p.add_argument("--version", choices=("30A", "60A"), default="60A")
    run(p.parse_args())
