"""Generate complete and sliced 30A periodic multipoles, and check MolPy/LAMMPS runs."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

import run_with_molpy
from native_rank import selection
from native_rank.validation import peak
from native_shef import SERIAL
from nonbonded.identity import digest, read, save
from polar_box.pins import PROOFS
from rank_box import audit, export, fixtures, reader

SPEC = "b0717bcfcab951a5bbfda505c47a8ae46d1e16284b97c1e44b436b8164ac28b8"


def verify(root, polar, prior, weights, binary, dest):
    torch.set_num_threads(1)
    previous = read(prior / "cases/test1/index.json", audit.TEST)
    older = polar / "cases/30A/check"
    base = read(older / "direct.json", PROOFS["30A"])
    keys = {label + "-" + name for label in fixtures.FINAL for name in fixtures.MODES}
    if (
        digest(root / "evidence/spec.md") != SPEC
        or digest(binary) != SERIAL
        or set(previous["cases"]) != keys
    ):
        raise ValueError("Version, binary or coverage mismatch")
    dest.mkdir()
    records = {}
    frames = {}
    for key in sorted(keys):
        src = prior / "cases/test1" / key
        old = read(src / "inference.json", previous["cases"][key])
        old_deck = read(src / "deck.json", old["deck"])
        req = read(src / "request.json", old["request"])
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            check = Path(tmp) / "regression"
            export.execute(weights, req, check)
            for name, h in old_deck["files"].items():
                if digest(check / name) != h:
                    raise ValueError(("27A export changed", key, name))
        req["short_range"] = "30A"
        _, items, _ = export.decode(req)
        start = np.concatenate([x.reshape(-1, 3) for _, x in items.values()])
        folder = dest / key
        target = folder / "input"
        obs = folder / "engine"
        info = export.execute(weights, req, target)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            sub = Path(tmp) / "slice"
            check = Path(tmp) / "staged"
            small = export.execute(weights, req, sub, slice_only=True)
            if small != export.execute(weights, req) or info != export.execute(sub, req, check):
                raise ValueError("Weights changed during specialization")
        deck = read(target / "deck.json", info["deck"])
        params = read(target / "parameters.json", deck["parameters"])
        if (
            params["frozen"] != selection.READOUTS["30A"]
            or info["short_range"] != params["frozen"]
            or info["graph_calls_per_step"]
            or deck["network_calls_per_step"]
            or deck["mesh"] != list(export.MESH)
            or info["settings"]
            != selection.flags(
                dict(steps=req["steps"], molecules=[], **{k: req[k] for k in selection.SETTINGS})
            )
        ):
            raise ValueError("Release or switch mismatch")
        run_with_molpy.run(target, obs, str(binary))
        observed = reader.frames(obs, deck, params)
        report, arrays = audit.compute(params, start, observed, False)
        if not report["passed"]:
            raise ValueError((key, report["errors"]))
        control = {}
        if key.endswith("-r0-P"):
            name = key.split("-")[0]
            path = older / name / "direct.npz"
            if digest(path) != base["cases"][name]["archive"]:
                raise ValueError("Wrong prior comparison")
            with np.load(path, allow_pickle=False) as z:
                for k in ["x", "f", "thermo"]:
                    control[k] = peak(arrays[k] - z[k][: len(arrays[k])])
            if max(control.values()) > 1e-6:
                raise ValueError(("Unmatched P0 run", key, control))
        frames[key] = (arrays, params)
        np.savez_compressed(folder / "traces.npz", **arrays)
        records[key] = dict(
            source=digest(target / "inference.json"),
            log=digest(obs / "log.lammps"),
            summary=digest(obs / "summary.json"),
            dump=digest(obs / "frames.dump"),
            report=report,
            control=control,
            archive=digest(folder / "traces.npz"),
        )
        print(key, report["frames"], report["errors"]["site"], control, flush=True)
    print(
        save(
            dest / "index.json",
            dict(
                spec=SPEC,
                engine=SERIAL,
                version=selection.READOUTS["30A"],
                program=digest(Path(__file__)),
                modules=fixtures.modules(),
                records=records,
                symmetry=audit.symmetry(frames),
                thresholds=audit.LIMITS,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "polar", "prior", "weights", "binary", "dest"):
        p.add_argument(k, type=Path)
    verify(**vars(p.parse_args()))
