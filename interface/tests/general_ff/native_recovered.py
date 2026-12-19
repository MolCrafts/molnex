"""Re-run the archived compact decks on two fresh, source-verified engine builds."""

from __future__ import annotations

import argparse
import copy
import subprocess
from pathlib import Path

import numpy as np

import native_compact_response as physical
import native_effective_point as point
from compact_response import export
from effective_point import effective, release, stage
from field_response.common import digest, read, require, save

# New machine, fresh builds. Each has its own receipt. No dependency on the old binaries.
STOCK = "404aa95a56f27f2a9a862a7ba17cf555828dc0b35d2525eb11f24b0d2bc742ca"
EXTENDED = "d4fbcb68786df88ce67614cc9aa769381316d7a5f04532ecc8d898dc59f82e67"


def check_points(engine, folder, poses, output, *, cartesian):
    reader = physical.test.parent.check.reader
    load = effective if cartesian else export
    results = []

    def single(request):
        rows, *_, xyz, files = load.inputs(folder / "table", request, on=False)
        if not results:
            require(
                all((folder / "off" / k).read_text() == v for k, v in files.items()),
                "Wrong point input",
            )
        path = output / f"pose-{len(results):03d}"
        errors, _ = physical.point(engine, path, rows, xyz, files)
        path = path / "output"
        _, f, t = reader.frames(
            path / "frames.dump", (path / "log.lammps").read_text(), sum(map(len, xyz)), 0, False
        )
        results.append(errors)
        return float(t[0, 1]), f[0]

    energy, force = single(poses)
    max_diff = 0.0
    if cartesian:
        offset = 0
        for number, mol in enumerate(poses["instances"]):
            for i, atom in enumerate(mol["atoms"]):
                for axis in range(3):
                    energies = []
                    for sign in (-1, 1):
                        request = copy.deepcopy(poses)
                        request["instances"][number]["atoms"][i][axis + 2] += sign * point.STEP
                        energies.append(single(request)[0])
                    df = (energies[1] - energies[0]) / (2 * point.STEP)
                    max_diff = max(max_diff, float(abs(df + force[offset + atom[0] - 1, axis])))
            offset += len(mol["atoms"])
    errors = {k: max(r[k] for r in results) for k in results[0]}
    require(
        len(results) == (229 if cartesian else 1)
        and max(errors.values()) < 1e-9
        and max_diff < 1e-6,
        "Non-reproducible point energy or force",
    )
    if cartesian:
        errors["finite_force"] = max_diff
    return dict(frames=len(results), energy=energy, errors=errors)


def check_moments(a, folder, poses, switch, path):
    test = physical.test
    rows, params, xyz, files = export.inputs(folder / "table", poses, on=switch == "on")
    require(
        all((folder / switch / k).read_text() == v for k, v in files.items()),
        "Wrong multipole input",
    )
    poses, op, perm, n = test.frames(rows, xyz, False)
    raw, _ = test.parent.native(a.extended, path, files, poses)
    errors = test.compare(rows, params, raw, op, perm, n)
    require(
        len(poses) == 259
        and errors["energy"] < 1e-7
        and errors["force"] < 1e-6
        and max(errors.values()) < 1e-5,
        "Work or energy mismatch",
    )
    # Also execute the pristine single point verbatim.
    single = path / "verbatim"
    check = test.parent.check
    hashes = {k: digest(folder / switch / k) for k in files}
    text, _ = check.runner.engine_case(a.extended, folder / switch, single, hashes, 1)
    _, f, t = check.reader.frames(single / "frames.dump", text, len(poses[0]), 0, True)
    expected_e, expected_f = test.validation.derivatives(rows, params, poses[5])
    np.testing.assert_allclose(f[0], expected_f, atol=1e-7, rtol=0)
    np.testing.assert_allclose(t[0, 1], expected_e, atol=1e-7, rtol=0)
    if folder.name == "shared-2-all":
        reject = path / "reject"
        reject.mkdir()
        for k, v in files.items():
            (reject / k).write_text(v)
        p = subprocess.run(
            [a.stock, "-in", "system.in"],
            cwd=reject,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        require(p.returncode > 0 and "ERROR" in p.stdout + p.stderr, "Stock accepted extension")
    return dict(frames=len(poses), energy=float(t[0, 1]), errors=errors)


def verify_inputs(a):
    if a.manifest_sha256 is None:
        snapshot = read(a.snapshot, release.STAGING)
        require(
            all(
                digest(a.kit / k) == v
                for k, v in snapshot["contents"].items()
                if k != "validation-physical.json"
            ),
            "Different recovered inputs",
        )
        return release.STAGING
    root = a.kit.resolve(strict=True)
    require(a.snapshot.resolve(strict=True) == root / "manifest.json", "Wrong manifest path")
    manifest = read(a.snapshot, a.manifest_sha256)
    require(manifest.keys() == {"files"} and manifest["files"], "Invalid manifest")
    files = manifest["files"]
    actual = set()
    for path in root.rglob("*"):
        require(not path.is_symlink(), "Symlink in kit")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    require(
        actual - {"manifest.json", "SHA256SUMS"} == files.keys(),
        "Missing or unregistered kit file",
    )
    for k, v in files.items():
        require(digest(root / k) == v, f"Different registered input {k}")
    sums = dict(files, **{"manifest.json": a.manifest_sha256})
    require(
        (root / "SHA256SUMS").read_bytes()
        == "".join(f"{sums[k]}  {k}\n" for k in sorted(sums)).encode(),
        "Changed kit checksums",
    )
    return a.manifest_sha256


def run(a):
    require(
        digest(a.stock) == STOCK and digest(a.extended) == EXTENDED, "Different pinned engine build"
    )
    original = verify_inputs(a)
    a.dest.mkdir(parents=True)
    base = a.kit / "examples"
    poses = read(base / "poses.json")
    records = {}
    for t in sorted(base.glob("*/table/parameters.json")):
        folder = t.parent.parent
        special = folder.name == stage.DEMO
        if special or read(t)["meta"]["rank"] == 0:
            key = folder.name + "-off"
            path = a.dest / key
            path.mkdir()
            records[key] = check_points(a.stock, folder, poses, path, cartesian=special)
            print(key, records[key], flush=True)
        else:
            for switch in ("off", "on") if read(t)["response"] else ("off",):
                key = folder.name + "-" + switch
                records[key] = check_moments(a, folder, poses, switch, a.dest / key)
                print(key, records[key], flush=True)
    require(
        len(records) == 20 and sum(r["frames"] for r in records.values()) == 4892, "Wrong coverage"
    )
    summary = dict(
        program=digest(__file__),
        original=original,
        engines=dict(stock=STOCK, extended=EXTENDED),
        cases=records,
        units=dict(energy="kcal/mol", force="kcal/(mol angstrom)", strain="kcal/mol"),
    )
    print(save(a.dest / "summary.json", summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "snapshot", "stock", "extended", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--manifest-sha256", help="Verify a complete, freshly signed kit")
    run(p.parse_args())
