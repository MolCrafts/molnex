"""Compile an externally signed set of nonbonded failure diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from contact_check import panel
from native_release import export
from nonbonded.identity import digest, read, save

INDEX = "06ed40da6df04e814ddd42c711ed3b2948782807662464247a2cffe8c94e4ce3"


def cases(root):
    signed = read(root / "records/cases.json", INDEX)
    if (
        signed["program"] != digest(Path(panel.__file__))
        or signed["spec"] != panel.SPEC
        or digest(root / "evidence/protocol.md") != panel.SPEC
        or signed["release"] != panel.RELEASE
        or signed["results"] != panel.SCORES
    ):
        raise ValueError("Changed sample or model")
    for case in signed["selected"]:
        if case["reason"]:
            continue
        for mode in ("mutual", "static"):
            yield str(case["number"]) + "-" + mode, case, dict(case["request"], mode=mode)


def compile_cases(root, weights):
    torch.set_num_threads(1)
    signatures = {}
    for name, case, req in cases(root):
        dest = root / "decks" / name
        if dest.exists():
            info = read(dest / "inference.json")
            if read(dest / "request.json", info["request"]) != req or info["deck"] != digest(
                dest / "deck.json"
            ):
                raise ValueError("Changed existing input")
        else:
            info = export.execute(weights, req, "27A", dest)
        if (
            info["signed"] != panel.RELEASE
            or info["mode"] != req["mode"]
            or info["graph_calls_per_step"]
        ):
            raise ValueError("Invalid readout")
        signatures[name] = digest(dest / "inference.json")
        print(name, info["graphs"], info["retained_r1_parameters"], signatures[name], flush=True)
    print(
        save(
            root / "records/decks.json",
            dict(cases=INDEX, files=signatures, code=digest(Path(__file__))),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    compile_cases(**vars(p.parse_args()))
