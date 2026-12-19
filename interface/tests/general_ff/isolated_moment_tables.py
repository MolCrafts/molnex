"""Exercise the installed harmonic options and compare the unchanged six legacy tables."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import native_classical_delivery as cli
from field_response.common import digest, read, require, save
from native_bonded_profiles import ENGINE


def check(a, folder):
    root = a.kit.resolve()
    entry = root / "classical_ff.py"
    verify, isolated, compiler = cli.launch(a, entry)
    cli.command(verify, folder)
    compiler += ["--projection", "moments"]
    legacy = read(a.baseline)
    now = read(a.recheck)
    require(
        legacy.keys() == now.keys()
        and now["files"] == digest(root / "SHA256SUMS")
        and legacy["program"] == now["program"] == digest(cli.__file__)
        and all(v == now[k] for k, v in legacy.items() if k not in ("manifest", "files")),
        "Regression in previous commands",
    )
    topo, poses = [root / "examples" / name for name in ("topology.json", "poses.json")]
    backwards = read(poses)
    for instance in backwards["instances"]:
        instance["atoms"].reverse()
    altered = folder / "reordered.json"
    save(altered, backwards)
    sdf, calibration, held = cli.molecule(folder)
    results = {}
    for version in ("spice", "joint"):
        for profile in ("gaff2", "opls-aa"):
            key = version + "-" + profile
            args = [*compiler, "--readout", version, "--profile", profile]
            for mode, inputs, geometry in (
                ("graph", ["--topology", topo, "--poses", poses], altered),
                ("calibrated", ["--sdf", sdf, "--calibration", calibration], held),
            ):
                label = key + "-" + mode
                dest = folder / label
                receipt = json.loads(cli.command([*args, *inputs, "--out", dest], folder))
                require(
                    receipt["readout"] == version
                    and receipt["experimental"]
                    and receipt["native"]
                    and receipt["projection"] == "moments"
                    and ("caution" in receipt) == (version == "joint")
                    and receipt["table"]
                    == digest(dest / "table.json")
                    != legacy["readouts"][key]["table"],
                    "Conversion not exercised",
                )
                data = read(dest / "table.json")
                require(
                    data["moment_source"] == digest(root / "models/moments.json")
                    and all(
                        v["projection"]["projection"] == "moments"
                        for v in data["templates"].values()
                    ),
                    "Wrong metadata",
                )
                cli.command(
                    [
                        *isolated,
                        "render",
                        "--table",
                        dest,
                        "--poses",
                        geometry,
                        "--out",
                        dest / "replay",
                    ],
                    folder,
                )
                original = cli.energy(a.lmp, dest / "native")
                test = cli.energy(a.lmp, dest / "replay")
                if mode == "graph":
                    require(
                        original == test
                        and all(
                            digest(dest / "native" / k) == digest(dest / "replay" / k)
                            for k in ("system.in", "system.data")
                        ),
                        "Order dependence",
                    )
                else:
                    row = data["templates"]["molecule"]
                    require(
                        row["projection"]["calibration_frames"] == 3
                        and row["z"] == [6, 6, 8, 1, 1, 1, 1, 1, 1],
                        "Bad SDF map",
                    )
                print(label, original, test, flush=True)
                results[label] = dict(table=receipt["table"], first=original, replay=test)
    dest = folder / "reject"
    for trial in (
        ["--smiles", "CCO"],
        ["--smiles", "[NH4+]", "--profile", "opls-aa"],
        ["--smiles", "CC.O", "--profile", "gaff2"],
        ["--topology", topo, "--calibration", calibration, "--profile", "gaff2"],
    ):
        cli.command([*compiler, *trial, "--out", dest], folder, reject=True)
        require(not dest.exists(), "Partial rejected export")
    return dict(
        program=digest(__file__),
        baseline=digest(a.baseline),
        legacy=digest(a.recheck),
        files=now["files"],
        results=results,
        negatives=4,
        engine=ENGINE,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "site", "lmp", "baseline", "recheck", "out"):
        parser.add_argument(name, type=Path)
    cli.dependencies(parser)
    args = parser.parse_args()
    require(digest(args.lmp) == ENGINE, "Unexpected engine")
    with tempfile.TemporaryDirectory(prefix="isolated-moment-") as tmp:
        proof = check(args, Path(tmp))
    print(save(args.out, proof))
