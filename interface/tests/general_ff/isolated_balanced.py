"""Replay the selected 152 files, including research-only results, outside the source tree."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import native_classical_delivery as cli
from field_response.common import digest, read, require, save
from native_bonded_profiles import ENGINE


def run(a, work):
    folder = a.experiment / "models"
    proof = read(a.experiment / "records/lock.json", a.lock)
    native = read(a.experiment / "records/native-readout.json")
    require(
        digest(a.lmp) == native["engine"] == ENGINE
        and digest(folder / "settings.json") == proof["table"] == native["models"]
        and digest(folder / "contact.json") == proof["lj"]
        and all(digest(folder / k) == v for k, v in proof["models"].items()),
        "Unexpected model or engine",
    )
    models = work / "coefficients"
    # Exercise the custom model directory without changing either installed set of defaults.
    models.mkdir()
    for name in ("contact.json", "settings.json", *proof["models"]):
        subprocess.run(["rsync", "-pc", "--", str(folder / name), str(models / name)], check=True)
        require(digest(folder / name) == digest(models / name), "Model copy mismatch")
    entry = a.kit.resolve() / "classical_ff.py"
    verify, isolated, compiler = cli.launch(a, entry)
    compiler += ["--models", models]
    manifest = cli.command(verify, work).strip()
    examples = entry.parent / "examples"
    topo = examples / "topology.json"
    poses = examples / "poses.json"
    backwards = read(poses)
    for inst in backwards["instances"]:
        inst["atoms"].reverse()
    save(work / "reordered.json", backwards)
    results = {}
    for profile in ("internal", "gaff2", "opls-aa"):
        dest = work / profile
        report = json.loads(
            cli.command(
                [
                    *compiler,
                    "--topology",
                    topo,
                    "--profile",
                    profile,
                    "--poses",
                    poses,
                    "--out",
                    dest,
                ],
                work,
            )
        )
        table = read(dest / "table.json", report["table"])
        require(
            report["native"] and table["profile"] == profile and table["source"] == proof["table"],
            "Wrong branch or table source",
        )
        results[profile] = dict(table=report["table"], first=cli.energy(a.lmp, dest / "native"))
    models.rename(work / "unavailable")
    for profile in results:
        dest = work / profile
        replay = dest / "again"
        cli.command(
            [
                *isolated,
                "render",
                "--table",
                dest,
                "--poses",
                work / "reordered.json",
                "--out",
                replay,
            ],
            work,
        )
        value = cli.energy(a.lmp, replay)
        require(
            value == results[profile]["first"]
            and all(
                digest(dest / "native" / name) == digest(replay / name)
                for name in ("system.in", "system.data")
            ),
            "Replay changed",
        )
        results[profile]["replay"] = value
    bad = work / "bad"
    cli.command([*compiler, "--topology", topo, "--out", bad], work, reject=True)
    require(not bad.exists(), "Missing parameters caused partial export")
    return dict(
        source=proof["table"],
        lock=a.lock,
        admitted=proof["passed"],
        program=digest(__file__),
        native=digest(a.experiment / "records/native-readout.json"),
        harness=digest(cli.__file__),
        engine=ENGINE,
        delivery=digest(entry.parent / "SHA256SUMS"),
        manifest=manifest,
        results=results,
        missing_model_rejected=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cli.dependencies(p)
    for name in ("kit", "experiment", "site", "lmp"):
        p.add_argument(name, type=Path)
    p.add_argument("--lock", required=True)
    a = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="test-152-") as tmp:
        result = run(a, Path(tmp))
    print(result["results"], save(a.experiment / "records/isolated.json", result))
