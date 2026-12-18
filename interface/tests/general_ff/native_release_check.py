"""Native LAMMPS replay of signed general nonbonded tables, no model callbacks."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from native_release import examples, reference, weights
from native_release.parity import SPEC
from native_rigid_cost import BINARY, LIBRARY
from native_short_range import frames
from native_switches import run_engine
from native_table_molecular import assess
from nonbonded.identity import digest, read, save


def peak(x):
    return float(np.max(np.abs(x)))


def finite(folder, work, text, deck, params):
    on = params["polarization"]
    initial = np.array(params["initial"])
    x, f, t = frames(work / "frames.dump", text, len(initial), deck["steps"], on)
    np.testing.assert_allclose(x[0], initial, atol=1e-12, rtol=0.0)
    y, force, checks = reference.reference(params, x, folder.name.startswith("water3-"))
    pol = t[:, 8] if on else np.zeros(len(x))
    permanent = t[:, 2] - pol
    errors = dict(
        total=peak(y.sum(1) - t[:, 1]),
        permanent=peak(y[:, 0] - permanent),
        polarization=peak(y[:, 1] - pol),
        short=peak(y[:, 2] - t[:, 3]),
        force=peak(f - force),
        net=peak(f.sum(1)),
    )
    count = [len(q["z"]) for q in params["molecules"].values()]
    drift = peak(t[:, 6] - t[0, 6]) / len(count)
    passed = (
        max(errors.values()) <= 1e-5
        and drift < 1e-3
        and checks["rigid_A"] < 1e-7
        and checks.get("residual", 0.0) < 1e-10
        and checks.get("pivot", 1.0) > 0.0
    )
    np.savez_compressed(folder / "audit.npz", x=x, f=f, thermo=t, independent=y, forces=force)
    out = dict(
        samples=len(t),
        passed=passed,
        errors=errors,
        drift_per_molecule=drift,
        checks=checks,
        trajectory=digest(folder / "audit.npz"),
    )
    print(folder.name, passed, errors, drift, flush=True)
    return out, (initial, f[0], t[0, 1], count)


def validate(a, version, request, index, folder):
    key = folder.name
    meta = read(folder / "inference.json", index["decks"][key])
    deck = read(folder / "deck.json", meta["deck"])
    params = read(folder / "parameters.json", deck["parameters"])
    mode = request["mode"]
    if (
        meta["version"] != version
        or meta["signed"] != index["release"]
        or read(folder / "request.json", meta["request"]) != request
        or meta["mode"] != mode
        or params["input"] != meta["freeze"]
        or params["frozen"] != meta["signed"]
        or params["polarization"] != (mode == "mutual")
        or deck["network_calls_per_step"]
        or any(digest(folder / k) != v for k, v in deck["files"].items())
    ):
        raise ValueError("Changed input or mode")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        try:
            text = run_engine(folder, work, list(deck["files"]), a.lmp, a.lib)
        finally:
            if (work / "log.lammps").is_file():
                (folder / "engine.log").write_bytes((work / "log.lammps").read_bytes())
        if "molecules" in request:
            result, base = finite(folder, work, text, deck, params)
        else:
            result, _ = assess(folder, work, text)
            if "independent" not in result or result["independent"]["total_checks"] < 2:
                raise ValueError("Missing periodic reference")
            base = None
    result.update(
        log=digest(folder / "engine.log"),
        inference=index["decks"][key],
        parameters=deck["parameters"],
        deck=meta["deck"],
    )
    save(folder / "report.json", result)
    return result, base


def reorder(old, new):
    x, f, e, count = old
    y, g, r, other = new
    if count != other[::-1]:
        raise ValueError("Different atom groups")
    idx = np.concatenate(np.split(np.arange(len(x)), np.cumsum(count[:-1]))[::-1])
    np.testing.assert_allclose(x[idx] + [1.2, -0.75, 3.8], y, atol=1e-12, rtol=0.0)
    return dict(energy=peak(r - e), force=peak(f[idx] - g))


def run(a):
    v = a.version
    path = a.root / "cases" / v
    index = read(path / "index.json", a.index)
    measured = read(a.root / "evidence" / ("parity-" + v + ".json"), a.parity)
    if (
        index["code"] != digest(Path(examples.__file__))
        or digest(a.lmp) != BINARY
        or digest(a.lmp.parent / "liblammps.so") != LIBRARY
        or digest(a.root / "evidence/acceptance.md") != SPEC
        or index["spec"] != SPEC
        or measured["selection"] != weights.SEALED[v]
        or index["release"] != weights.SEALED[v]
    ):
        raise ValueError("Changed input or engine")
    requests = examples.casebook()
    if set(requests) != set(index["decks"]):
        raise ValueError("Incomplete case list")
    outcomes = {}
    initial = {}
    for k, req in requests.items():
        results, base = validate(a, v, req, index, path / k)
        outcomes[k] = results
        if base is not None:
            initial[k] = base
    checks = {m: reorder(initial["ionic-" + m], initial["moved-" + m]) for m in weights.MODES}
    passed = all(h["passed"] for h in outcomes.values()) and all(
        max(d.values()) <= 1e-5 for d in checks.values()
    )
    print("transform", checks, "passed", passed, flush=True)
    print(
        save(
            path / "report.json",
            dict(
                spec=SPEC,
                parity=a.parity,
                index=a.index,
                code=digest(Path(__file__)),
                oracle=digest(Path(reference.__file__)),
                binary=BINARY,
                library=LIBRARY,
                passed=passed,
                transform=checks,
                cases=outcomes,
            ),
        ),
        flush=True,
    )
    if not passed:
        raise ValueError("One or more native checks failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "lmp"):
        p.add_argument(k, type=Path)
    for k in ("lib", "version", "index", "parity"):
        p.add_argument(k)
    torch.set_num_threads(1)
    run(p.parse_args())
