"""SHEF geometry replay using the native LAMMPS AMOEBA and spline pair styles."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
import torch

import native_rank_probe
from native_rank import contact, export, selection, validation
from nonbonded.identity import digest, read, save


def evaluate(a):
    torch.set_num_threads(1)
    sample = read(a.root / "examples/matrix4/index.json", contact.FIXTURES)
    for mod, sha in sample["modules"].items():
        if digest(Path(importlib.import_module(mod).__file__)) != sha:
            raise ValueError("Unexpected code")
    if digest(a.binary) != native_rank_probe.SERIAL:
        raise ValueError("Unexpected engine")
    cases = contact.cases(a.root, a.contacts)
    tasks = {}
    for name, num, mode, req, target in contact.requests(cases):
        cfg, items, elements = selection.decode(req)
        tasks.setdefault((mode, tuple(elements)), []).append((name, num, req, target, cfg, items))
    if not a.path.name.isalnum():
        raise ValueError("Bad tag")
    a.path.mkdir()
    results = {}
    for (mode, elements), batch in tasks.items():
        info = selection.plan(a.weights, batch[0][4], list(elements))
        model = selection.load(a.weights, info)
        for name, num, req, target, cfg, items in batch:
            entry = a.path / name
            entry.mkdir()
            source = entry / "input"
            dest = entry / "engine"
            try:
                report = export.render(source, req, items, model, info)
                if cfg != report["settings"] or target is not None and not np.isfinite(target):
                    raise ValueError(name)
                sha = digest(source / "inference.json")
                params, x, f, t = native_rank_probe.engine(source, dest, a.binary, sha)
                np.savez(entry / "observed.npz", x=x, f=f, thermo=t)
                energy = float(t[0, 1])
                comp = validation.compare(params, x, f, t, 0)
                if target is not None and abs(energy - target) > 1e-5:
                    raise ValueError(("Reference energy", energy, target))
                results[name] = dict(
                    number=num,
                    mode=mode,
                    passed=True,
                    energy=energy,
                    comparison=comp,
                    source=sha,
                    log=digest(dest / "log.lammps"),
                    dump=digest(dest / "frames.dump"),
                    arrays=digest(entry / "observed.npz"),
                )
            except (
                ValueError,
                AssertionError,
                RuntimeError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as exc:
                results[name] = dict(number=num, mode=mode, passed=False, error=str(exc)[-1300:])
                print("FAILED", name, str(exc)[-540:], flush=True)
        del model
        print("processed", len(results), mode, flush=True)
    print(
        save(
            a.path / "index.json",
            dict(
                spec=contact.SPEC,
                study=contact.STUDY,
                review=digest(Path(contact.__file__)),
                program=digest(Path(__file__)),
                validation=digest(Path(validation.__file__)),
                binary=digest(a.binary),
                probe=digest(Path(native_rank_probe.__file__)),
                records=results,
            ),
        )
    )
    if len(results) != 816 or not all(r["passed"] for r in results.values()):
        raise ValueError("Review failures")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "weights", "binary", "path"):
        p.add_argument(k, type=Path)
    evaluate(p.parse_args())
