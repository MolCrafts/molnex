"""Prepare version two from the exact original bundle and a new effective point reader."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np

from compact_response import export, subset
from effective_point import effective, entry
from field_response.common import digest, require, save
from permanent_export import topology
from surface_profiles import predict_profiles as profiles

ORIGINAL = "aa5aa44ea174dfb152c232d6e1587e068cd24065991a02f67e32f6a316015806"
NAME = "general-ff-compact-research"
HERE = Path(__file__).resolve().parent
SPEC = "968376cca461efa6a2670bfa8f218b366a6a8d3442dfd6879268e971e76a24a5"
HISTORY = "2aaf715e8806fc73bf8380a41c72ccf750832694fe91ee0fe0693c72e4820e9a"
DEMO = "effective-0-off"


def prepare(archive, dest):
    require(digest(archive) == ORIGINAL and not dest.exists(), "Wrong original or output")
    dest.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        for file in z.namelist():
            rel = Path(file).relative_to(NAME)
            if rel.as_posix() in ("SHA256SUMS", "manifest.json", "README.md", "compact_ff.py"):
                continue
            if rel.as_posix() == "src/compact_parts.py":
                rel = Path("src/compact_delivery/parts.py")
            if rel.as_posix() == "validation.json":
                rel = Path("validation-physical.json")
            target = dest / rel
            require(
                not target.exists() and target.resolve().is_relative_to(dest.resolve()), "Bad file"
            )
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(z.read(file))
    (dest / "compact_ff.py").write_bytes(Path(entry.__file__).read_bytes())
    point = dest / "src/effective_point"
    point.mkdir()
    (point / "effective.py").write_bytes(Path(effective.__file__).read_bytes())


def example(dest):
    base = dest / "examples"
    demo = base / DEMO
    demo.mkdir()
    spec = demo / "topology.json"
    spec.write_bytes((base / "physical-0-off/topology.json").read_bytes())
    top = topology.decode(topology.load(spec))
    net = effective.load(dest / "weights", entry.INDEX, top.elements)
    book = effective.generate(top, net)
    table = demo / "table"
    stamp = export.write(table, book)
    decks = effective.output(table, topology.load(base / "poses.json"), demo / "off", on=False)
    return dict(
        inputs=decks,
        topology=digest(spec),
        table=stamp,
        bytes=(table / "parameters.json").stat().st_size,
        weights=subset.state_count(net, {}),
    )


def examine(a):
    # Fully compare every supported neutral historical graph to the joint unsliced model.
    rows, tables, data = profiles.histories(a.prune, a.student)
    from nonbonded.identity import read

    sealed = read(a.profiles / "replay/records/historical.json", HISTORY)
    cut = tables["prior"]
    begin = 0
    checked = 0
    counts = {}
    reused = {}
    diff = charge = raw = 0.0
    for i, (r, old) in enumerate(zip(rows, sealed["cases"], strict=True)):
        x, _ = data(i)
        selected = profiles.supported(r, x)
        require(r["group"] == old["group"] and selected == old["status"], "Changed subset")
        n = len(r["z"])
        ref = cut[begin : begin + n]
        begin += n
        if selected != "eligible":
            continue
        top = profiles.topology_for(r, 0)
        key = tuple(top.elements)
        if key not in reused:
            reused[key] = effective.load(a.dest / "weights", entry.INDEX, key)
        net = reused[key]
        result = effective.generate(top, net)
        out = next(iter(result["permanent"].values()))
        q = np.asarray(out["q"])
        diff = max(diff, float(abs(q - ref[:, 0]).max()))
        raw = max(raw, float(abs(q - ref[:, 1]).max()))
        charge = max(charge, float(abs(q.sum())))
        checked += len(q)
        counts[str(key)] = counts.get(str(key), 0) + 1
    require(
        begin == len(cut) and sum(counts.values()) == 373 and diff < 1e-11 and raw > 1e-4,
        "Wrong effective charge or subset",
    )
    return dict(
        graphs=sum(counts.values()),
        atoms=checked,
        unique=len(reused),
        by_elements=counts,
        prior_error=diff,
        peak_net=charge,
        physical_gap=raw,
        cohort=HISTORY,
    )


def run(a):
    require(digest(a.root / "evidence/spec.md") == SPEC, "Wrong protocol")
    prepare(a.kit, a.dest)
    demo = example(a.dest)
    print(demo, flush=True)
    check = examine(a)
    print(check["graphs"], check["atoms"], check["unique"], check["prior_error"], flush=True)
    files = {p.relative_to(a.dest).as_posix(): digest(p) for p in a.dest.rglob("*") if p.is_file()}
    print(
        save(
            a.root / "records" / (a.dest.name + ".json"),
            dict(
                program=digest(__file__),
                spec=SPEC,
                source=ORIGINAL,
                example=demo,
                comparison=check,
                contents=files,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "kit", "prune", "student", "profiles", "dest"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
