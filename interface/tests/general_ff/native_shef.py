"""Replay actual 27A text tables for the signed SHEF case list, with native run 0."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from contact_check import decks
from native_release import reference
from native_rigid_cost import BINARY, LIBRARY
from native_short_range import frames
from native_switches import run_engine
from nonbonded.identity import digest, read, save

SERIAL = "bd383267fc82e7df026037a32ad92abcc9671ec74bc4a4672e87b5e4626fc9e7"


def peak(a):
    return float(np.abs(a).max())


def compare(path, text, params, case):
    on = params["polarization"]
    method = "p27" if on else "s27"
    x, f, t = frames(path / "frames.dump", text, len(params["initial"]), 0, on)
    np.testing.assert_allclose(x[0], params["initial"], atol=1.0e-12, rtol=0.0)
    target, force, check = reference.reference(params, x, False)
    pol = t[0, 8] if on else 0.0
    got = np.array([t[0, 2] - pol, pol, t[0, 3]])
    errors = dict(
        energy=abs(float(t[0, 1] - target[0].sum())),
        parts=peak(got - target[0]),
        atomic_force=peak(f - force),
        net=peak(f[0].sum(0)),
    )
    idx = case["n"]
    if len(params["molecules"]["left"]["q"]) != idx:
        raise ValueError("Molecule order")
    right = f[0, idx:].sum(axis=0)
    interaction = float(t[0, 1] - params["bare_internal"])
    result = dict(
        errors=errors,
        passed=max(errors.values()) <= 1.0e-5,
        check=check,
        engine_components=got.tolist(),
        matched_components=target[0].tolist(),
        offset=params["bare_internal"],
        engine=interaction,
        untruncated=case[method],
        fragment_force=right.tolist(),
        untruncated_force=case["f_" + method],
        delta_cut=interaction - case[method],
        delta_cut_right=float(np.linalg.norm(right - case["f_" + method])),
        target=case["total"],
        model_error=case[method] - case["total"],
    )
    if not all(np.isfinite(list(errors.values()))):
        raise ValueError("Nonfinite error")
    return result


def one(a, name, request, case, sha):
    src = a.root / "decks" / name
    folder = a.root / "trial" / a.stage / name
    folder.mkdir(parents=True)
    meta = read(src / "inference.json", sha)
    deck = read(src / "deck.json", meta["deck"])
    params = read(src / "parameters.json", deck["parameters"])
    if (
        meta["signed"] != decks.panel.RELEASE
        or params["frozen"] != decks.panel.RELEASE
        or request != read(src / "request.json", meta["request"])
        or request["mode"] != meta["mode"]
        or params["polarization"] != (meta["mode"] == "mutual")
        or deck["steps"]
        or deck["network_calls_per_step"]
        or meta["graph_calls_per_step"]
        or any(digest(src / k) != v for k, v in deck["files"].items())
    ):
        raise ValueError("Stale table")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        try:
            text = run_engine(src, work, list(deck["files"]), a.binary, a.lib)
        finally:
            for fname in ("log.lammps", "frames.dump"):
                if (work / fname).is_file():
                    (folder / fname).write_bytes((work / fname).read_bytes())
    out = compare(folder, text, params, case)
    out.update(
        source=sha, log=digest(folder / "log.lammps"), snapshot=digest(folder / "frames.dump")
    )
    stamp = save(folder / "audit.json", out)
    print(
        name,
        out["passed"],
        out["engine"],
        out["delta_cut"],
        out["delta_cut_right"],
        out["errors"],
        flush=True,
    )
    return dict(digest=stamp, passed=out["passed"])


def run(a):
    torch.set_num_threads(1)
    if (
        not a.stage.isalnum()
        or digest(a.binary) != (SERIAL if a.kind == "fftw" else BINARY)
        or (a.kind == "direct" and digest(a.binary.parent / "liblammps.so") != LIBRARY)
    ):
        raise ValueError("Unverified binary or invalid run name")
    index = read(a.root / "records/decks.json", a.index)
    if index["cases"] != decks.INDEX or index["code"] != digest(Path(decks.__file__)):
        raise ValueError("Unverified protocol")
    checks = {}
    for name, case, req in decks.cases(a.root):
        if a.kind == "direct" and case["number"] != 1325:
            continue
        try:
            checks[name] = one(a, name, req, case, index["files"][name])
        except (ValueError, RuntimeError, AssertionError) as exc:
            print("failed", name, str(exc)[-420:], flush=True)
            checks[name] = dict(passed=False, error=str(exc)[-1000:])
    passed = len(checks) == (2 if a.kind == "direct" else len(index["files"])) and all(
        r["passed"] for r in checks.values()
    )
    print(
        save(
            a.root / "evidence" / (a.stage + ".json"),
            dict(
                program=digest(Path(__file__)),
                binary=digest(a.binary),
                kind=a.kind,
                checks=checks,
                passed=passed,
                index=a.index,
            ),
        )
    )
    if not passed:
        raise ValueError("Native comparison failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("index")
    p.add_argument("binary", type=Path)
    p.add_argument("kind", choices=("direct", "fftw"))
    p.add_argument("stage")
    p.add_argument("--lib", default="")
    run(p.parse_args())
