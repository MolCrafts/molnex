"""Attach one bonded readout to an existing R1/60A P2 table without running the network."""

from __future__ import annotations

import shutil
from pathlib import Path

import molpy as mp
import numpy as np

from bond_harmonics import head, inputs
from native_tables import frames
from torsion_scan import common as c

FIXED = {"permanent_and_penetration": 5.0 / 6.0, "repulsion_and_dispersion": 0.5}
FIT = "964bb8d3ffbdde43ebb905d774e9b71bbc9b46ca9c521b96817a124af4e453ea"


def readout(path, mode):
    m = c.read(path, FIT)
    mask = head.selection(mode)
    c.require(
        m["sources"]["head"] == c.digest(head.__file__)
        and m["sources"]["spec"] == inputs.SPEC
        and m["points"] == 120,
        "Unexpected torsion calibration",
    )
    w = np.array(m["heads"][mode]["weights"], float)
    c.require(
        w.shape == head.SHAPE and np.isfinite(w).all() and not w[~mask].any(), "Wrong weights"
    )
    return w


def extend(params, w):
    """Augment the host metadata. Preserve all original host terms for verification."""
    c.require(
        params["base"] == head.R1
        and params["frozen"] == head.BASE
        and params["permanent_rank"] == 2
        and params["penetration"] is True
        and params["polarization"] is True
        and params["scale14"] == FIXED
        and "torsion_residual" not in params,
        "Correction requires unmodified 60A P2 and the original exclusions",
    )
    values = {}
    for name, template in params["templates"].items():
        host = params["harmonic"][name]["dihedrals"]
        if not host:
            c.require(
                len(template["z"]) == 3 and sorted(template["z"]) == [1, 1, 8],
                "Unsupported spectator",
            )
            values[name] = []
            continue
        spec = head.paths(template, host)
        v = head.coefficients(spec, w)
        c.require(v.shape == (len(host), 5) and np.isfinite(v).all(), "Invalid polynomial")
        values[name] = v.tolist()
    c.require(any(values.values()), "No proper paths")
    return values


def rewrite(params, data, script, w):
    """Validate original per-copy paths and coefficients before replacing type IDs."""
    terms = extend(params, w)
    lines = script.splitlines()
    refs = [i for i, t in enumerate(lines) if t.startswith("dihedral_coeff ")]
    c.require(
        refs
        and refs == list(range(refs[0], refs[-1] + 1))
        and lines.count("dihedral_style harmonic") == 1,
        "Wrong dihedral input",
    )
    old = {}
    for j, i in enumerate(refs, 1):
        pre, idx, k, d, n = lines[i].split()
        c.require(pre == "dihedral_coeff" and int(idx) == j, "Incomplete coefficients")
        old[j] = [float(k), int(d), int(n)]
    frame = mp.io.read_lammps_data(data.encode(), atom_style="amoeba")
    a = frame["atoms"]
    c.require(
        "dihedrals" in frame
        and frames.TINKER in a
        and set(frames.VELOCITY) <= set(a.keys())
        and np.array_equal(a["id"], np.arange(1, len(a["id"]) + 1)),
        "Unknown native layout",
    )
    proper = frame["dihedrals"]
    paths = np.column_stack([proper[k] for k in ("atomi", "atomj", "atomk", "atoml")]) + 1
    source = proper["type_id"]
    c.require(
        set(source.tolist()) == set(old) and frames.counts(frame)["dihedral_types"] == len(old),
        "Incorrect host coefficient count",
    )
    out = []
    types = {}
    next_id = 1
    for num, rec in enumerate(params["instances"], 1):
        name = rec["name"]
        c.require(
            next_id == rec["start_id"] and rec["molecule"] == num, "Wrong template offset"
        )
        host = params["harmonic"][name]["dihedrals"]
        for h, coefficient in zip(host, terms[name], strict=True):
            index = len(out) + 1
            c.require(index <= len(source), "Missing native path")
            tid = int(source[index - 1])
            ids = paths[index - 1].tolist()
            c.require(
                ids == [i + next_id - 1 for i in h[:4]]
                and all(a["mol_id"][i - 1] == num for i in ids)
                and old.get(tid) == h[4:],
                "Changed dihedral atom order or host coefficient",
            )
            label = types.setdefault(tuple(coefficient), len(types) + 1)
            out.append(label)
        next_id += len(params["templates"][name]["z"])
    c.require(
        len(source) == len(out) > 0 and len(a["id"]) == next_id - 1,
        "Missing topology records",
    )
    proper["type_id"] = np.asarray(out, dtype=np.uint64)
    updated = frames.encode(frame, amoeba=True).decode()
    lines[lines.index("dihedral_style harmonic")] = "dihedral_style multi/harmonic"
    lines[refs[0] : refs[-1] + 1] = [
        "dihedral_coeff " + str(idx) + " " + " ".join(f"{v:.17g}" for v in p)
        for p, idx in types.items()
    ]
    return (
        updated,
        "\n".join(lines) + ("\n" if script.endswith("\n") else ""),
        terms,
    )


def write(src, dest, params, files, weights, mode):
    c.require(
        len(files) > 0
        and set(files).issuperset(
            {"system.in", "system.data", "system.key", "system.table", "system.prm"}
        )
        and all(Path(k).name == k and c.digest(src / k) == v for k, v in files.items()),
        "Changed input",
    )
    w = readout(weights, mode)
    data, script, table = rewrite(
        params, (src / "system.data").read_text(), (src / "system.in").read_text(), w
    )
    dest.mkdir(parents=True)
    for k in files:
        if k not in {"system.in", "system.data"}:
            shutil.copyfile(src / k, dest / k)
            c.require(c.digest(dest / k) == files[k], "Nonbonded table or geometry changed")
    (dest / "system.data").write_text(data)
    (dest / "system.in").write_text(script)
    extension = dict(
        spec=inputs.SPEC,
        head=FIT,
        mode=mode,
        terms=table,
        order="1 cos(phi) cos^2(phi) cos^3(phi) cos^4(phi)",
        style="multi/harmonic",
    )
    stamp = c.save(dest / "parameters.json", dict(params, torsion_residual=extension))
    return stamp, {k: c.digest(dest / k) for k in files}


def scan(row, dest, weights, mode):
    case = row["meta"]
    c.require(set(case["files"]) == inputs.FILES, "Unexpected isolated files")
    token, files = write(row["source"], dest, row["params"], case["files"], weights, mode)
    meta = dict(
        case,
        source=c.digest(__file__),
        parent=row["ticket"],
        profile=mode,
        parameters=token,
        files=files,
        spec=inputs.SPEC,
        head=FIT,
    )
    return c.save(dest / "case.json", meta)
