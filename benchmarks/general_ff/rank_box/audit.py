"""Independent checks for each archived trajectory and the original rank-zero control."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_rank import selection
from native_rank.validation import peak
from nonbonded.identity import digest, read, save
from polar_box.pins import PROOFS
from rank_box import ewald, export, fixtures, reader, reference

LOCK = "c5b76e176fc6d1380422eaa28853867e5c49619c6ca4e02b7c0a642502684dd5"
PILOT = "d8c5b0e604a608d4a5fa6123aaa9636c64363c65e3653a07e3855a53eb1b3fbf"
TEST = "5e1cb123b75ac66e3d37bfe56ee2e4604b8516678550ab7c3777a1fda5d41634"
LIMITS = dict(
    permanent=0.0002,
    induction=0.0002,
    short=0.0002,
    total=0.0002,
    site=0.0005,
    translation=0.002,
    rotation=0.003,
    net=0.002,
    rigid=1.0e-7,
    drift=0.001,
    axes_energy=1.0e-7,
    axes_force=1.0e-7,
    axes_torque=1.0e-7,
)


def coverage(root, stage, tag, stamp):
    d = root / "records" / tag
    h = read(d / "index.json", stamp)
    pilot = stage == "pilot1"
    if (
        h["stage"] != stage
        or h["source"] != (PILOT if pilot else TEST)
        or h["spec"] != export.SPEC
        or digest(root / "evidence/mesh.md") != LOCK
        or digest(root / "evidence/spec.md") != export.SPEC
    ):
        raise ValueError("Different study or stage")
    idx = read(root / "cases" / stage / "index.json", h["source"])
    labels = fixtures.DRY if pilot else fixtures.FINAL
    if (
        idx["spec"] != export.SPEC
        or idx["mesh"] != list(export.MESH)
        or idx["modules"] != fixtures.modules()
        or idx["program"] != digest(Path(fixtures.__file__))
        or idx["pilot"] != pilot
        or set(h["records"]) != set(idx["cases"])
        or set(h["records"]) != {k + "-" + v for v in fixtures.MODES for k in labels}
    ):
        raise ValueError("Incomplete test matrix")
    for key, v in h["records"].items():
        if (
            not v["passed"]
            or v["source"] != idx["cases"][key]
            or v["log"] != digest(d / key / "log.lammps")
            or v["dump"] != digest(d / key / "frames.dump")
        ):
            raise ValueError(("Unverified output", tag, key))
        if h["molpy"]:
            summary = read(d / key / "summary.json", v["summary"])
            if summary["molpy"] != "0.20.1" or not summary["engine"].startswith(
                "LAMMPS (22 Jul"
            ):
                raise ValueError("Invalid wrapper")
    return h, idx


def inputs(folder, key, stamp, previous, pilot):
    label, mode = key.split("-", 1)
    src = folder / key
    info = read(src / "inference.json", stamp)
    deck = read(src / "deck.json", info["deck"])
    req = read(src / "request.json", info["request"])
    params = read(src / "parameters.json", deck["parameters"])
    expected = fixtures.sample(
        previous, label, mode, 0 if pilot or label not in fixtures.DRY else 16
    )
    cfg, items, elements = export.decode(req)
    if (
        req != expected
        or info["settings"] != cfg
        or info["elements"] != elements
        or info["periodic_spec"] != export.SPEC
        or info["base"] != selection.R1
        or info["short_range"] != selection.READOUT
        or deck["network_calls_per_step"]
        or info["graphs"] != len(items)
        or info["graph_calls_per_step"]
        or deck["steps"] != req["steps"]
        or deck["mesh"] != list(export.MESH)
        or deck["charges"] != digest(src / "charges.tsv")
        or any(digest(src / name) != h for name, h in deck["files"].items())
        or any(
            params[k] != req[k]
            for k in ("permanent_rank", "polarization", "penetration", "box_A")
        )
    ):
        raise ValueError(("Controls changed", key))
    start = np.concatenate([x.reshape(-1, 3) for _, x in items.values()])
    return deck, params, start


def control(parent, base, key, obs):
    path = parent / "cases/27A/check"
    label = key.split("-")[0]
    p = path / label / "direct.npz"
    if digest(p) != base["cases"][label]["archive"]:
        raise ValueError("Baseline changed")
    delta = {}
    with np.load(p) as old:
        for k, v in zip(("x", "f", "thermo"), obs[:3], strict=True):
            delta[k] = peak(v - old[k][: len(v)])
    if max(delta.values()) > 1.0e-6:
        raise ValueError((key, "Rank zero regression", delta))
    return delta


def compute(params, start, obs, compile_checks):
    x, f, t, _ = obs
    np.testing.assert_allclose(x[0], start, atol=1e-10, rtol=0.0)
    rigid = 0.0
    for inst in params["instances"]:
        i = inst["start_id"] - 1
        z = x[:, i : i + len(params["templates"][inst["name"]]["z"])]
        d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(z, z)
        rigid = max(rigid, peak(d - d[0]))
    target = []
    alternate = []
    probes = {}
    for idx, frame in enumerate(x):
        e, g, a = reference.values(params, frame, fullgraph=(idx == 0 and compile_checks))
        w, y, b = reference.values(params, frame, original=True)
        target.append((e, g))
        alternate.append((w, y))
        if not idx:
            probes["first"] = a
            probes["original"] = b
            probes["consistency"] = reference.probe(params, frame, e, g)
            if len(params["instances"]) == 3:
                probes["vacuum"] = reference.check_vacuum(params, frame)
    u, h = map(np.stack, zip(*target, strict=True))
    v, k = map(np.stack, zip(*alternate, strict=True))
    net, torque = reference.molecular(params, x, f - k)
    a, b = reference.molecular(params, x, h - k)
    errors = {
        n: peak(t[:, col] - u[:, i])
        for i, (col, n) in enumerate(
            zip((7, 8, 3), ("permanent", "induction", "short"), strict=True)
        )
    }
    errors.update(
        total=peak(t[:, 1] - u.sum(1)),
        site=peak(f - h),
        translation=peak(net),
        rotation=peak(torque),
        net=peak(f.sum(1)),
        rigid=rigid,
        drift=peak(t[:, 6] - t[0, 6]) / len(params["instances"]),
        axes_energy=peak(u - v),
        axes_force=peak(a),
        axes_torque=peak(b),
    )
    return dict(
        passed=all(0 <= val < LIMITS[n] for n, val in errors.items()),
        frames=len(x),
        checks=probes,
        errors=errors,
        internal_change=peak(h - k),
    ), dict(x=x, f=f, thermo=t, energy=u, force=h, original=k)


def symmetry(frames, modes=fixtures.MODES):
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(fixtures.MODES):
        raise ValueError("Unknown periodic symmetry checks")
    stats = {}
    for mode in modes:
        data, params = frames["mix-" + mode]
        mapping = {}
        count = {}
        for g in params["instances"]:
            name = g["name"]
            n = len(params["templates"][name]["z"])
            j = count.get(name, 0)
            i = g["start_id"] - 1
            mapping[(name, j)] = np.arange(i, i + n)
            count[name] = j + 1
        for label in ("shifted", "reordered"):
            tag = label + "-" + mode
            alt, meta = frames[tag]
            indices = []
            offset = {}
            for r in meta["instances"]:
                key = r["name"]
                idx = offset.get(key, 0)
                pos = idx if label == "shifted" else count[key] - 1 - idx
                indices.extend(mapping[key, pos])
                offset[key] = idx + 1
            terms = [1, 3, 7, 8]
            stats[tag] = dict(
                energy=peak(data["thermo"][0, terms] - alt["thermo"][0, terms]),
                force=peak(data["f"][0, indices] - alt["f"][0]),
                reference=peak(data["force"][0, indices] - alt["force"][0]),
            )
            if (
                stats[tag]["energy"] > 4e-4
                or stats[tag]["force"] > 1.0e-3
                or stats[tag]["reference"] > 1.0e-7
            ):
                raise ValueError(("Permutation or translation", tag, stats[tag]))
    return stats


def run(a):
    torch.set_num_threads(1)
    root = a.root
    pilot = a.stage == "pilot1"
    parent = read(a.parent / "cases/27A/check/direct.json", PROOFS["27A"])
    index, book = coverage(root, a.stage, a.tag, a.sha)
    record = root / "records" / a.tag
    linked = dict(v.split("=", 1) for v in a.compare)
    others = {name: coverage(root, a.stage, name, sha)[0] for name, sha in linked.items()}
    for tag, h in others.items():
        if h["molpy"] and h["engine"] != index["engine"]:
            raise ValueError("Use the same executable for MolPy")
    dest = root / "records" / a.out
    dest.mkdir()
    results = {}
    samples = {}
    for key, source in book["cases"].items():
        deck, params, x = inputs(root / "cases" / a.stage, key, source, a.previous, pilot)
        obs = reader.frames(record / key, deck, params)
        report, arrays = compute(params, x, obs, pilot and key in ("water-r2-P", "water-r2-S"))
        report["loop_s"] = obs[-1]
        if not params["permanent_rank"]:
            report["parent"] = control(a.parent, parent, key, obs)
        report["comparison"] = {}
        for tag, h in others.items():
            second = reader.frames(root / "records" / tag / key, deck, params)
            err = {
                col: peak(u - v)
                for col, u, v in zip(("x", "f", "thermo"), obs[:3], second[:3], strict=True)
            }
            if max(err.values()) > (1.0e-10 if h["molpy"] else 1.0e-6):
                raise ValueError((key, tag, err))
            report["comparison"][tag] = dict(
                maximum=err,
                loop_s=second[-1],
                identical_dump=h["records"][key]["dump"] == index["records"][key]["dump"],
            )
        file = dest / (key + ".npz")
        np.savez_compressed(file, **arrays)
        report["arrays"] = digest(file)
        results[key] = report
        samples[key] = (arrays, params)
        print(
            key,
            report["passed"],
            max(v / LIMITS[n] for n, v in report["errors"].items()),
            flush=True,
        )
    sym = {} if pilot else symmetry(samples)
    print(
        save(
            root / "evidence" / (a.out + ".json"),
            dict(
                records=results,
                source=a.sha,
                index=index["source"],
                compare=linked,
                files={
                    m.__name__: digest(Path(m.__file__)) for m in (ewald, reader, reference)
                },
                program=digest(Path(__file__)),
                spec=export.SPEC,
                lock=LOCK,
                limits=LIMITS,
                maximum={k: max(t["errors"][k] for t in results.values()) for k in LIMITS},
                frames=sum(t["frames"] for t in results.values()),
                symmetry=sym,
            ),
        )
    )
    if not all(r["passed"] for r in results.values()):
        raise ValueError("Review bounds")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "parent"):
        p.add_argument(k, type=Path)
    for k in ("stage", "tag", "sha", "out"):
        p.add_argument(k)
    p.add_argument("compare", nargs="*")
    run(p.parse_args())
