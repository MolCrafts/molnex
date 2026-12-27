"""Compare recorded energy, site forces and molecular wrenches in two frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_rank import fixtures, parity, reference, selection
from native_release import finite
from nonbonded.identity import digest, read, save

BASELINE = "12f79cbe137c1cc20df138aa1ceebe66077b43c9f590f535d150127f7844ee3d"
LIMITS = dict(
    energy=1e-5,
    terms=1e-5,
    force=1e-4,
    model_energy=1e-5,
    rigid=1e-8,
    net=1e-4,
    torque=1e-4,
    system_force=1e-4,
    system_torque=1e-4,
    difference_site=1e-4,
    difference_translation=1e-4,
    difference_rotation=1e-4,
)


def peak(x):
    a = np.abs(x)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite comparison")
    return float(a.max())


def bodies(params, x, f):
    total = []
    torque = []
    pos = 0
    for t in params["molecules"].values():
        idx = slice(pos, pos + len(t["z"]))
        relative, _ = mp.op.center_points(x[:, idx])
        total.append(f[:, idx].sum(1))
        torque.append(np.cross(relative, f[:, idx]).sum(1))
        pos = idx.stop
    return np.stack(total, 1), np.stack(torque, 1)


def finite_difference(params, x, f):
    n = len(next(iter(params["molecules"].values()))["z"])
    y = x[:n]
    relative, center = mp.op.center_points(y)
    axis = np.array([2.0, -1.0, 3.0]) / np.sqrt(14.0)
    h = 1e-5
    shifted = []
    for step in (h, -h):
        test = x.copy()
        test[0] += axis * step
        shifted.append(test)
        test = x.copy()
        test[:n] += axis * step
        shifted.append(test)
        test = x.copy()
        test[:n] = mp.op.transform_points(relative, mp.op.axis_angle(axis, step), center)
        shifted.append(test)

    def derivative(a, original):
        total, _, _ = reference.evaluate(params, np.stack(a), original=original, grad=False)
        return -np.diff(total.sum(1)[::-1])[0] / (2 * h)

    return dict(
        difference_site=abs(float(f[0] @ axis) - derivative(shifted[0::3], False)),
        difference_translation=abs(
            float(f[:n].sum(0) @ axis) - derivative(shifted[1::3], True)
        ),
        difference_rotation=abs(
            float(np.cross(relative, f[:n]).sum(0) @ axis) - derivative(shifted[2::3], True)
        ),
    )


def compare(params, xyz, force, thermo, steps):
    cfg = params["settings"]
    if xyz.shape != force.shape or len(xyz) != steps + 1 or not np.all(np.isfinite(xyz)):
        raise ValueError("Missing frames")
    # Inspect all internal distances, including intervals between force checks.
    original = np.asarray(params["initial"])
    count = [len(v["z"]) for v in params["molecules"].values()]
    groups = np.repeat(np.arange(len(count)), count)
    i, j = np.triu_indices(len(groups), 1)
    intra = mp.Box(mp.core.Cell.undefined())
    paths = np.column_stack((i, j))
    distances = intra.bond_lengths(xyz, paths)
    native = intra.bond_lengths(original, paths)
    rigid = peak((distances - native)[:, groups[i] == groups[j]])
    limit = finite.distance_limit(params)
    if distances.min() <= 0.45 or distances.max() >= limit or rigid > LIMITS["rigid"]:
        raise ValueError("Rigid geometry or table range failed")
    x, f, t = xyz[::8], force[::8], thermo[::8]
    expected, g, a = reference.evaluate(params, x)
    oriented, g0, b = reference.evaluate(params, x, original=True)
    polar = t[:, 8] if cfg["polarization"] else np.zeros(len(t))
    pieces = np.stack([t[:, 2] - polar, polar, t[:, 3]], axis=1)
    if not cfg["polarization"] and t.shape[1] > 7 and np.any(t[:, 8]):
        raise ValueError("Inactive induction energy is nonzero")
    net, torque = bodies(params, x, f - g0)
    checks = dict(
        energy=peak(t[:, 1] - expected.sum(1)),
        terms=peak(pieces - expected),
        force=peak(f - g),
        model_energy=peak(t[:, 1] - oriented.sum(1)),
        rigid=rigid,
        net=peak(net),
        torque=peak(torque),
        system_force=peak(f.sum(1)),
        system_torque=peak(np.cross(x, f).sum(1)),
        **finite_difference(params, x[0], f[0]),
    )
    if not all(0 <= v <= LIMITS[k] for k, v in checks.items()):
        raise ValueError(("Outside tolerance", checks))
    translation, rotation = bodies(params, x[:1], f[:1])
    return dict(
        checked=len(x),
        frames=len(xyz),
        steps=steps,
        maximum=checks,
        settings=cfg,
        change_internal_force=peak(f - g0),
        origin=pieces[0].tolist(),
        net=translation[0].tolist(),
        torque=rotation[0].tolist(),
        details=dict(native=a, model=b),
        minimum=float(distances.min()),
        maximum_A=float(distances.max()),
    )


def invariance(records):
    result = {}
    for key in ("r2-S-cp-27", "r2-P-cp-27"):
        base = records["neutral-" + key]
        for action in ("turned", "swapped", "reordered"):
            case = records[action + "-" + key]
            errors = {"terms": peak(np.subtract(case["origin"], base["origin"]))}
            for quantity in ("net", "torque"):
                target = np.asarray(base[quantity])
                if action == "reordered":
                    target = target[::-1]
                if action == "turned":
                    target = target @ fixtures.TURN
                errors[quantity] = peak(case[quantity] - target)
            if max(errors.values()) > 1e-5:
                raise ValueError((key, action, errors))
            result[action + "-" + key] = errors
    return result


def analyze(root, ordinary, tag, source_sha, trial, sha):
    torch.set_num_threads(1)
    path, idx, requests = parity.inputs(root, tag, source_sha)
    result = root / "trial" / trial
    book = read(result / "index.json", sha)
    prior = ordinary / "cases/27A"
    proofs = read(prior / "report.json", BASELINE)
    if (
        not proofs["passed"]
        or book["source"] != source_sha
        or set(book["records"]) != set(requests)
    ):
        raise ValueError("Missing or changed record")
    records = {}
    same = {}
    for key, req in requests.items():
        found = book["records"][key]
        if not found["passed"] or found["source"] != idx["files"][key]:
            raise ValueError("Invalid trial " + key)
        folder = result / key
        if any(
            digest(folder / k) != found[v]
            for k, v in (
                ("log.lammps", "log"),
                ("frames.dump", "dump"),
                ("observed.npz", "arrays"),
            )
        ):
            raise ValueError("Changed observation")
        src = path / key
        meta = read(src / "inference.json", found["source"])
        deck = read(src / "deck.json", meta["deck"])
        params = read(src / "parameters.json", deck["parameters"])
        if (
            params["settings"] != selection.flags(req)
            or read(src / "request.json", meta["request"]) != req
        ):
            raise ValueError("Wrong settings")
        with np.load(folder / "observed.npz", allow_pickle=False) as f:
            records[key] = compare(params, f["x"], f["f"], f["thermo"], req["steps"])
            if key in ("ionic-r0-S-cp-27", "ionic-r0-P-cp-27"):
                original = "ionic-" + meta["mode"]
                prev = prior / original / "audit.npz"
                if digest(prev) != proofs["cases"][original]["trajectory"]:
                    raise ValueError("Changed old trajectory")
                with np.load(prev, allow_pickle=False) as before:
                    same[original] = {k: peak(f[k] - before[k]) for k in ("x", "f", "thermo")}
                    if max(same[original].values()) > 1e-9:
                        raise ValueError("Regression at rank zero")
        print(key, records[key]["checked"], max(records[key]["maximum"].values()), flush=True)
    inv = invariance(records)
    maximum = {name: max(r["maximum"][name] for r in records.values()) for name in LIMITS}
    frames = sum(r["frames"] for r in records.values())
    checked = sum(r["checked"] for r in records.values())
    if len(same) != 2 or frames != 1600 or checked != 256:
        raise ValueError("Wrong coverage")
    data = dict(
        program=digest(Path(__file__)),
        reference=digest(Path(reference.__file__)),
        cases=records,
        source=source_sha,
        index=sha,
        parity=book["parity"],
        release=selection.READOUT,
        controls=same,
        baseline=BASELINE,
        maximum=maximum,
        bounds=LIMITS,
        invariance=inv,
        frames=frames,
        checked=checked,
    )
    print(maximum, same)
    print(save(root / "evidence" / (trial + ".json"), data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("ordinary", type=Path)
    for name in ("tag", "source_sha", "trial", "sha"):
        p.add_argument(name)
    analyze(**vars(p.parse_args()))
