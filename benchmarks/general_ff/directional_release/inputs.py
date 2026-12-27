"""Generate the preregistered center fixtures with an isolated copy of the 57 CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PLAN = "99563ee97d849228767cb764636e8c798f722c9c53359a2f3e5b52ab5f507048"
PROFILE = "f32fafa9c7d4c3ab0fac2bf59f01df279e4a3115b28dfe3afde30f302527e0b8"
SEAL = "78b00a83ed279e4b3eeb020b737238e92b1a2d0fc9c4d8eafbf1072bc3afc3a6"
RESULTS = "da6206d8859ceacb1dc8a7d4605736bf8365dede160ce8d8665cf02be62aae30"
TABLES = "b0d2d866fea32d72762db50b2f0c304df22b06bf843107de8c8a5ee80df2bbe9"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, expected):
    if digest(path) != expected:
        raise ValueError(("Input changed", path))
    return json.loads(path.read_bytes())


def main(root, source, study, package, out):
    import torch

    torch.set_num_threads(1)
    if digest(root / "evidence/spec.md") != PLAN:
        raise ValueError("Different definitions")
    scores = read(study / "evaluation/report.json", RESULTS)
    if scores["release"] != SEAL or not scores["verdict"]["joint_passed"]:
        raise ValueError("Not confirmed")
    data = read(source / "index.json", PROFILE)
    manifest = read(package / "sources.json", TABLES)
    if any(digest(package / k) != h for k, h in manifest["files"].items()):
        raise ValueError("Exporter changed")
    src = package / "src"
    sys.path[:0] = [
        str(package),
        *[
            str(src / k)
            for k in ("", "amoeba", "response", "penetration", "periodic", "scaling", "routed")
        ],
    ]
    import ff

    if Path(ff.__file__).resolve() != package / "ff.py":
        raise ValueError("Not the bundled CLI")
    out.mkdir()
    records = {}
    for label in scores["ids"]:
        tag = label + "-element_4"
        case = source / tag
        path = case / "observed.npz"
        if data["records"][tag]["arrays"] != digest(path):
            raise ValueError("Changed geometry")
        with np.load(path, allow_pickle=False) as archive:
            xyz = archive["x"][30]
        deck = json.loads((case / "first/deck.json").read_bytes())
        params = read(case / "first/parameters.json", deck["parameters"])
        for kind, extra in [("point", dict(steps=0, profile="gas14")), ("nve", dict(steps=128))]:
            folder = out / label / kind
            folder.mkdir(parents=True)
            left, right = [params["molecules"][n] for n in ("left", "right")]
            n = len(left["z"])
            molecules = [
                dict(smiles=v["smiles"], xyz=x.tolist())
                for v, x in [(left, xyz[:n]), (right, xyz[n:])]
            ]
            req = dict(molecules=molecules, **params["settings"], **extra)
            user = folder / "request.json"
            user.write_text(json.dumps(req, indent=2, allow_nan=False) + "\n")
            args = ff.parse(["cluster", str(user), "--out", str(folder / "base")])
            result = ff.execute(args)
            info = folder / "base/inference.json"
            if (
                result["graph_calls_per_step"]
                or result["graphs"] != 2
                or json.loads(info.read_bytes()) != result
            ):
                raise ValueError("Unexpected export")
            records[f"{label}/{kind}"] = dict(request=digest(user), inference=digest(info))
        print(label, len(records), flush=True)
    path = out / "index.json"
    path.write_text(
        json.dumps(
            dict(
                plan=PLAN,
                src=TABLES,
                report=RESULTS,
                records=records,
                program=digest(Path(__file__)),
            ),
            sort_keys=True,
        )
        + "\n"
    )
    print(digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "study", "package", "out"):
        p.add_argument(k, type=Path)
    main(**{k: v.resolve() for k, v in vars(p.parse_args()).items()})
