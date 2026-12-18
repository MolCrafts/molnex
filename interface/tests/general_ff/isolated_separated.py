"""Check calibrated projection in independent build and MolPy-only replay processes."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import native_classical_delivery as cli
from field_response.common import digest, read, require, save
from native_bonded_profiles import ENGINE


def check(a, work):
    root = a.kit.resolve()
    verify, replay, build = cli.launch(a, root / "classical_ff.py")
    manifest = cli.command(verify, work).strip()
    sdf, calibration, held = cli.molecule(work)
    forward = read(held)
    forward["instances"][0]["atoms"].reverse()
    ordered = work / "ordered.json"
    save(ordered, forward)
    origin = digest(root / "models/separated.json")
    build += ["--projection", "separated", "--sdf", sdf]
    results = {}
    for branch in ("spice", "joint"):
        for key in ("gaff2", "opls-aa"):
            label = branch + "-" + key
            dest = work / label
            info = json.loads(
                cli.command(
                    [
                        *build,
                        "--readout",
                        branch,
                        "--profile",
                        key,
                        "--calibration",
                        calibration,
                        "--out",
                        dest,
                    ],
                    work,
                )
            )
            table = read(dest / "table.json", info["table"])
            row = table["templates"]["molecule"]
            meta = row["projection"]
            require(
                info["native"]
                and info["experimental"]
                and info["caution"]
                and info["readout"] == branch
                and info["profile"] == table["profile"] == key
                and info["projection"] == meta["projection"] == "separated"
                and meta["calibration_frames"] == 3
                and table["separated_source"] == origin
                and row["z"] == [6, 6, 8, 1, 1, 1, 1, 1, 1],
                "Wrong input mapping or projection metadata",
            )
            values = []
            for name, source in (("forward", ordered), ("reverse", held)):
                path = dest / name
                cli.command(
                    [*replay, "render", "--table", dest, "--poses", source, "--out", path], work
                )
                values.append(cli.energy(a.lmp, path))
            require(
                values[0] == values[1]
                and all(
                    digest(dest / "forward" / k) == digest(dest / "reverse" / k)
                    for k in ("system.in", "system.data")
                ),
                "Pose atom order changed the exported system",
            )
            results[label] = dict(
                table=info["table"],
                first=cli.energy(a.lmp, dest / "native"),
                held=values[0],
                reverse=values[1],
            )
            print(label, results[label], flush=True)
    invalid = work / "too-few.json"
    save(invalid, {"molecule": read(calibration)["molecule"][:1]})
    bad = work / "reject"
    trials = [
        ["--profile", "gaff2"],
        ["--profile", "internal", "--calibration", calibration],
        ["--profile", "opls-aa", "--calibration", invalid],
        ["--profile", "gaff2", "--calibration", held],
    ]
    for attempt in trials:
        cli.command([*build, *attempt, "--out", bad], work, reject=True)
        require(not bad.exists(), "Partial table after invalid calibration")
    return dict(
        program=digest(__file__),
        harness=digest(cli.__file__),
        files=digest(root / "SHA256SUMS"),
        manifest=manifest,
        engine=ENGINE,
        source=origin,
        results=results,
        negatives=len(trials),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "site", "lmp", "out"):
        p.add_argument(name, type=Path)
    cli.dependencies(p)
    args = p.parse_args()
    require(digest(args.lmp) == ENGINE, "Unexpected engine")
    with tempfile.TemporaryDirectory(prefix="isolated-separated-") as tmp:
        result = check(args, Path(tmp))
    print(save(args.out, result))
