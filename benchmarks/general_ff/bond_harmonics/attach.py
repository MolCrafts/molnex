"""Add the experimental, frozen bonded branch to an exported flexible 60A P2 system."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from bond_harmonics import export, head, inputs
from torsion_scan import common as c

FILES = {"system.in", "system.data", "system.prm", "system.key", "system.table"}
CFG = dict(permanent_rank=2, penetration=True, polarization=True, short_range="60A")


def baseline(src):
    info = c.read(src / "inference.json")
    d = c.read(src / "deck.json", info["deck"])
    params = c.read(src / "parameters.json", d["parameters"])
    request = c.read(src / "request.json", info["request"])
    c.require(
        info["settings"] == CFG
        and all(request[k] == v for k, v in CFG.items())
        and info["short_range"] == head.BASE
        and info["base"] == head.R1
        and "torsion_residual" not in info
        and "torsion_residual" not in d
        and set(d["files"]) == FILES
        and int(d["dihedrals"]) > 0
        and d["charges"] == c.digest(src / "charges.tsv")
        and info["graphs"] == len(params["templates"])
        and info["copies"] == len(params["instances"]) == d["molecules"]
        and request["steps"] == d["steps"]
        and request["save_every"] == d["save_every"]
        and request["scale14"] == d["scale14"] == info["scale14"] == export.FIXED
        and info["graph_calls_per_step"] == d["network_calls_per_step"] == 0,
        "Expected an unmodified 60A P2 flexible export",
    )
    return info, d, params


def write(src, dest, weights, mode="multiple"):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    info, d, p = baseline(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "new"
        params, files = export.write(src, path, p, d["files"], weights, mode)
        for k, h in (("request.json", info["request"]), ("charges.tsv", d["charges"])):
            shutil.copyfile(src / k, path / k)
            c.require(c.digest(path / k) == h, "Concurrent export change")
        item = dict(
            weights=export.FIT,
            protocol=inputs.SPEC,
            mode=mode,
            style="multi/harmonic",
            input_deck=info["deck"],
            additional_graph_calls=0,
            status="experimental",
        )
        manifest = c.save(
            path / "deck.json", dict(d, files=files, parameters=params, torsion_residual=item)
        )
        h = c.save(path / "inference.json", dict(info, deck=manifest, torsion_residual=item))
        path.rename(dest)
    return h


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--mode", default="multiple", choices=head.MODES)
    print(write(**vars(p.parse_args())))
