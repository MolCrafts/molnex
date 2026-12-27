"""Build small reproducible research add-ons from verified native readbacks."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

from field_response import common as c
from graph_frame import build, convert

J = "general-ff-isolated-j"
AXES = "general-ff-graph-frames"
V3 = "24fed094f34c330cd996461e1b05708b3e419aa57e4a4a79fe4b4d61649c7f38"
PINS = {
    "release": "38c270a525e60555f3cabf01091bae36f09c55a3f97e6b958b7823664232d217",
    "geometry": "633487c12b367b4691a23bb3303349e2bcaf1da0fcce00a8af3cc9369fc02eaa",
    "rejection": "1f63cf9fe60a64661dd3a02fa804d0f407c381a632da8489c9d92b8a08f1c1b8",
    "registered": "6e779cdaa6c46e546d4a819b099d7b39573d89d81926a76d62a9b6173df0e2cf",
    "bound_decks": "9782aeebeef9397bf056e40b41f04b24cc5a0878d954ca7a8fbb41b440ef26af",
    "all": "8a9d4448f128d570bd533d1358ef7be7c21ca3d8dad16b4cf7a95ed71b81ded7",
    "decks": "6d1c09549a669fb1f2923581821add1bbfd06ada738d2d797b0186b92d234da8",
    "native": "928f9d39d3eae543ed867c067bcc1722e9e9d0e92155e794d487b51d9e01f06a",
}
GRAPH = {
    "build": "99a28c02d7fb0bf8ffc2a5c1d89b91431f0e36fbbd10dd1ac0fab6f0f3e4a157",
    "kernel": "2876f1e0b16b2f0e2be30d5b117bc9286d7cf361e38c6b9d325159d396230740",
    "engine": "ec5cdf3110c18d4f3db20b73af8738b7485acd6c7b8a84fa7263136daf57cb86",
    "work": "eea2e4e9a12e53a950cdfeaed84141f45c81a6f5eb0a8a0be1e603661b41d1b6",
    "rules": "123916148a73ae7e7be4a377eb1fe089051f2e0cc2951bec11da382cbc3dcf0a",
    "compare": "9b19148425495969d7ab80f7a061bd527448e6a94382376a31c26d4d83035b79",
}


def records(root, pins):
    return {k: c.read(root / "records" / (k + ".json"), h) for k, h in pins.items()}


def archive(target, data, receipt):
    files = {k: p.read_bytes() for k, p in data.items()}
    files["validation.json"] = (
        json.dumps(receipt, sort_keys=True, allow_nan=False, indent=2) + "\n"
    ).encode()
    sums = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())}
    files["SHA256SUMS"] = "".join(v + "  " + k + "\n" for k, v in sums.items()).encode()
    with zipfile.ZipFile(target, "x") as f:
        for k, raw in sorted(files.items()):
            member = zipfile.ZipInfo(k, (2026, 12, 15, 0, 0, 0))
            member.external_attr = 0o100644 << 16
            f.writestr(member, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        with zipfile.ZipFile(target) as f:
            c.require(f.testzip() is None and set(f.namelist()) == set(files), "Broken bundle")
            f.extractall(tmp)
        c.require(
            all(c.digest(Path(tmp) / k) == v for k, v in sums.items()), "Archive did not round trip"
        )
    return dict(
        entries=len(files),
        size=target.stat().st_size,
        sha256=c.digest(target),
        manifest=hashlib.sha256(files["SHA256SUMS"]).hexdigest(),
    )


def addons(a):
    stored = records(a.parent, PINS)
    d = stored["bound_decks"]
    cases = d["records"]
    all_cases = stored["registered"]
    neg = stored["rejection"]
    geo = stored["geometry"]
    c.require(
        d["extension"] == all_cases["extension"]
        and all(c.digest(a.addon / k) == v for k, v in d["extension"].items())
        and {k for k in d if d[k] != stored["decks"][k]} == {"extension"}
        and {k for k in all_cases if all_cases[k] != stored["all"][k]} == {"extension"}
        and geo["binding"] == d["extension"]["isolated_contact/binding.py"]
        and geo["atlas"] == c.digest(a.addon / "isolated_contact/geometry.json") == neg["template"]
        and d["kit"] == c.digest(a.kit / "SHA256SUMS")
        and len(cases) == 116
        and len(neg["rejected"]) == 50
        and not neg["disabled_reads"]
        and not stored["release"]["production"]
        and stored["native"]["source"] == PINS["decks"],
        "Unverified J extension",
    )
    for label, row in cases.items():
        c.require(
            row["info"] == stored["native"]["records"][label]["inference"]
            and row["exact_v3"] == (True if row["mode"] != "J" else None),
            "Unverified deck",
        )
        for root in (a.original, a.bound):
            folder = root / label
            info = c.read(folder / "inference.json", row["info"])
            deck = c.read(folder / "deck.json", info["deck"])
            c.read(folder / "parameters.json", deck["parameters"])
            c.require(
                all(c.digest(folder / k) == v for k, v in deck["files"].items()),
                "Altered native inputs",
            )
    manifest = c.read(a.addon / "weights/114J/manifest.json", stored["release"]["identity"])
    source = {k: a.addon / k for k in d["extension"]}
    for k, h in manifest["files"].items():
        path = "weights/114J/" + k
        c.require(c.digest(a.addon / path) == h, "Wrong J block")
        source[path] = a.addon / path
    for k in (
        "weights/114J/manifest.json",
        "isolated_contact/geometry.json",
        *[f"requests/case-{i}.json" for i in (2599, 2863, 2913)],
    ):
        source[k] = a.addon / k
    for label in ("J-dev-2599", "J-dev-2863", "J-confirm-2913"):
        p = c.read(a.bound / label / "input.json")
        c.require(
            p == dict(c.read(source["requests/case-" + label[-4:] + ".json"]), permanent_rank=2),
            "Different example",
        )
    c.require(len(source) == 65, "Wrong bundle layout")
    source["README.md"] = Path(__file__).with_name("README.md")
    source["LICENSE"] = a.kit / "LICENSE"
    notes = dict(
        kit=V3,
        records=PINS,
        rotations=geo["rotations"],
        templates=geo["templates"],
        rejected_swaps=geo["swaps_rejected"],
        subsets=stored["release"]["subsets"],
        cases=len(cases),
        examples=neg["records"],
        negative_cases=len(neg["rejected"]),
        maximum_reconstruction_error=all_cases["maximum"],
        poses=all_cases["rows"],
        observed_element_sets=all_cases["sets"],
        modes=stored["native"]["modes"],
        unchanged_total=sum(v["exact_v3"] is True for v in cases.values()),
        calls_per_step=0,
        disabled_reads=neg["disabled_reads"],
        production=False,
    )
    return archive(a.dest / (J + ".zip"), source, notes)


def graph(a):
    d = records(a.graph, GRAPH)
    proof = d["compare"]
    sig = d["engine"]["signature"]
    c.require(
        proof["stock"] == PINS["native"]
        and proof["exact"] == GRAPH["engine"]
        and proof["passed"] == 116
        and d["build"]["program"] == c.digest(build.__file__)
        and sig["converter"] == c.digest(convert.__file__)
        and d["build"]["header"] == c.digest(build.HEADER)
        and d["kernel"]["probe"]["probe"] == c.digest(build.HEADER.with_name("probe.cpp")),
        "Changed extension",
    )
    data = {
        k: build.HEADER.with_name(k)
        for k in ("build.py", "convert.py", "mnx_frame.h", "probe.cpp", "README.md")
    }
    data["LICENSE"] = a.kit / "LICENSE"
    notes = dict(
        version="30 Sep 2026",
        records=GRAPH,
        original_sources=build.SOURCE,
        summary={
            m: {k: v for k, v in row.items() if k != "example"}
            for m, row in proof["summary"].items()
        },
        work=d["work"]["maximum"],
        extra=d["rules"]["maximum"],
        standard_frames=d["work"]["frames"],
        additional_frames=d["rules"]["frames"],
        rejected=len(d["rules"]["rejected"]),
        executable=sig["engine"],
        calls_per_step=0,
        production=False,
    )
    return archive(a.dest / (AXES + ".zip"), data, notes)


def run(a):
    a.dest.mkdir()
    files = {J: addons(a), AXES: graph(a)}
    print(files)
    for k, v in files.items():
        (a.dest / (k + ".zip.sha256")).write_text(v["sha256"] + "  " + k + ".zip\n")
    print(
        c.save(
            a.dest / "record.json",
            dict(files=files, kit=V3, graph=GRAPH, observable=PINS, program=c.digest(__file__)),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "graph", "kit", "addon", "original", "bound", "dest"):
        parser.add_argument(field, type=Path)
    run(parser.parse_args())
