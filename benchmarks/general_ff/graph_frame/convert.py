"""Convert a validated gas16 deck, without evaluating a neural network."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

ANGSTROM = 0.52917721067
LABEL = {4: "pair", 5: "three", 6: "normal", 7: "line"}
FILES = {"system.table", "system.in", "system.data", "system.prm", "system.key"}
SPEC = "85fe4b5ce01c72be3e7a3af31d70c0e40891a1984f5690fd167d6bc7d55cc4d0"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, token=None):
    require(
        not path.is_symlink() and (token is None or digest(path) == token),
        "Unverified deck file " + path.name,
    )
    return json.loads(path.read_bytes())


def store(path, value):
    with path.open("x") as f:
        json.dump(value, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    return digest(path)


def rule(row, i, xyz):
    kind, *refs = row["recipe"][i]
    require(
        kind in LABEL and len(refs) == 3 and len(row["coeff"][i]) == 5,
        "Unrecognized graph projection",
    )
    require(kind != 7 or refs[2] == i, "Unexpected LINE reference")
    refs = refs[: 2 if kind == 7 else 3]
    n = len(row["z"])
    require(
        all(type(j) is int and 0 <= j < n and j != i for j in refs)
        and len(set(refs)) == len(refs),
        "Invalid atom references",
    )
    edges = {tuple(sorted(edge)) for edge in row["bonds"]}

    def bonded(j, k):
        return tuple(sorted((j, k))) in edges

    adjacent = [bonded(i, j) for j in refs]
    require(
        all(adjacent)
        or (
            kind == 4
            and adjacent == [True, False, False]
            and all(bonded(refs[0], j) for j in refs[1:])
        ),
        "Graph references outside AMOEBA bond-neighbor rules",
    )

    vectors = xyz[refs] - xyz[i]
    if kind == 6:
        mp.op.pyramidal_projection(vectors)
    else:
        directions, _ = mp.op.normalize_vectors(vectors)
        a, b = directions[:2]
        if kind == 4:
            mp.op.orthonormal_frame(a, b - directions[2])
        elif kind == 7:
            mp.op.normalize(a - b)
        else:
            mp.op.normalize(a + b + directions[2])
    coeff = np.asarray(row["coeff"][i], float)
    require(coeff.shape == (5,) and np.isfinite(coeff).all(), "Invalid local coefficients")
    _, mu, q, h, _ = coeff
    if kind in (6, 7):
        mu = 0.0
    if kind != 4:
        h = 0.0
    return dict(
        atoms=refs,
        axis="mnx-" + LABEL[kind],
        mu=[0.0, 0.0, float(mu)],
        theta=np.diag([-q / 3 + h, -q / 3 - h, 2 * q / 3]).tolist(),
    )


def frame_moment(row, i, frame):
    return mp.io.lammps.TinkerMultipole(
        row["tinker"][i],
        [row["tinker"][j] for j in frame["atoms"]],
        row["q"][i],
        frame["mu"],
        frame["theta"],
        keyword="multipole-" + frame["axis"],
    )


def rewrite(params, prm):
    policy = params["axis_policy"]
    require(
        params["convention"] == "Buckingham"
        and params["dipole_unit"] == "e angstrom"
        and params["quadrupole_unit"] == "e angstrom^2"
        and params["units"] == ["angstrom", "e", "kcal/mol"]
        and params["profile"] == "gas16"
        and params["settings"]["permanent_rank"] == 2
        and policy["requested"] in ("auto", "graph")
        and params["interaction"]["rigid_only"],
        "Need rank-2 v3 graph/auto gas16 input and Buckingham units",
    )
    moments = mp.io.lammps.TinkerMultipoles.read(mp.io.Text(prm))
    xyz = np.asarray(params["initial"], dtype=float)
    require(
        np.isfinite(xyz).all()
        and xyz.shape == (policy["atoms"], 3)
        and sorted(moments.type_ids) == list(range(1, len(xyz) + 1))
        and all(moments[i].keyword == "multipole" for i in moments.type_ids),
        "Wrong atomic order",
    )
    pending = {x["atom_id"]: x for x in policy["projected"]}
    require(len(pending) == len(policy["projected"]), "Repeated projection")
    done = []
    start = 0
    for name, row in params["molecules"].items():
        n = len(row["z"])
        require(
            row["tinker"] == list(range(start + 1, start + n + 1))
            and n == len(row["coeff"]) == len(row["frames"]) == len(row["recipe"]),
            "Unmatched type IDs",
        )
        for i, t in enumerate(row["tinker"]):
            kind = row["recipe"][i][0]
            if t not in pending:
                if kind in LABEL:
                    require(
                        any(q["atom_id"] == t for q in policy["reduced"]),
                        "Missing unrepresentable site",
                    )
                continue
            item = pending.pop(t)
            require(
                item == dict(atom_id=t, rule=kind, molecule=name) and kind in LABEL,
                "Only registered graph axis deficits can be repaired",
            )
            old = row["frames"][i]
            original = mp.io.lammps.TinkerMultipole(
                t,
                [row["tinker"][j] for j in old["atoms"]],
                row["q"][i],
                old["mu"],
                old["theta"],
            )
            require(original == moments[t], "Inconsistent old multipole")
            frame = rule(row, i, xyz[start : start + n])
            moments.replace(frame_moment(row, i, frame))
            row["frames"][i] = frame
            done.append(item)
        start += n
    require(not pending and start == len(xyz), "Missing sites")
    updated = dict(
        policy,
        requested="graph-mnx",
        graph_sites=len(xyz),
        projected=[],
        recovered=done,
        forces="graph derivatives",
        base=policy["requested"],
        spec=SPEC,
        converter=digest(__file__),
    )
    params["axis_policy"] = updated
    raw = bytearray()
    moments.write(raw)
    return raw.decode("utf-8"), updated


def convert(src, dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    info = load(src / "inference.json")
    deck = load(src / "deck.json", info["deck"])
    params = load(src / "parameters.json", deck["parameters"])
    require(
        set(deck["files"]) == FILES
        and deck["steps"] == 0
        and info["graph_calls_per_step"] == deck["network_calls_per_step"] == 0
        and deck["amoeba"]
        and info["axes"] == params["axis_policy"]
        and info["settings"] == params["settings"],
        "Only uncompressed graph/auto single points",
    )
    for k, pin in deck["files"].items():
        require(
            not (src / k).is_symlink() and digest(src / k) == pin, "Modified native file " + k
        )
    text, axes = rewrite(params, (src / "system.prm").read_text())
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        path = Path(work) / "ready"
        path.mkdir()
        for name in FILES - {"system.prm"}:
            shutil.copyfile(src / name, path / name)
            require(digest(path / name) == deck["files"][name], "Changed host input")
        (path / "system.prm").write_text(text)
        deck["files"]["system.prm"] = digest(path / "system.prm")
        for key, name in (("request", "request.json"), ("input", "input.json")):
            if key in info:
                require(digest(src / name) == info[key], "Unverified request")
                shutil.copyfile(src / name, path / name)
        deck["parameters"] = store(path / "parameters.json", params)
        info.update(
            axes=axes,
            graph_frame_parent=digest(src / "inference.json"),
            deck=store(path / "deck.json", deck),
            requires_graph_frame=bool(axes["recovered"]),
        )
        result = store(path / "inference.json", info)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        path.rename(dest)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    print(convert(args.src, args.dest))
