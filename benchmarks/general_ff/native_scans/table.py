"""Write rigid scan snapshots and the native rerun command for a 46 parameter set."""

from __future__ import annotations

import shutil

import molpy as mp
import numpy as np

from native_rank import selection
from native_release import finite
from nonbonded.identity import digest, read, save
from rank_cluster import export

SPEC = "ca0f0648c96632a5b282053bf54f350dcb31125bc2c23d7e31b0dd0a3412f739"
DESIGN = "95c53fece9cb7aba9f17f54f4c25c0bc77ad77e85c44463f3d03773c9fdf3d32"
MODES = ("s0", "p0", "s1", "p1", "s2", "p2")


def request(book, r, mode, k):
    if mode not in MODES:
        raise ValueError(mode)
    p = r["poses"][k]
    n = r["n"]
    left, right = (book["monomers"][r[z]] for z in ("left", "right"))
    if left["z"] + right["z"] != r["z"] or len(left["z"]) != n:
        raise ValueError("Incorrect site order")
    return dict(
        steps=0,
        profile="gas14",
        short_range="27A",
        penetration=True,
        permanent_rank=int(mode[1]),
        polarization=mode[0] == "p",
        molecules=[
            dict(smiles=left["smiles"], xyz=p["x"][:n]),
            dict(smiles=right["smiles"], xyz=p["x"][n:]),
        ],
    )


def bounds(data, *, atom_sections=None):
    frame = mp.io.read_lammps_data(data.encode(), atom_sections=atom_sections)
    if frame.box is None or not np.array_equal(
        frame.box.matrix, np.diag(np.diag(frame.box.matrix))
    ):
        raise ValueError("Need an orthogonal box")
    lo = frame.box.origin
    return np.column_stack([lo, lo + np.diag(frame.box.matrix)])


def dump(x, box):
    if (
        x.ndim != 3
        or x.shape[-1] != 3
        or box.shape != (3, 2)
        or not np.isfinite(x).all()
        or not np.isfinite(box).all()
    ):
        raise ValueError("Invalid snapshot array")
    if np.any(x <= box[:, 0]) or np.any(x >= box[:, 1]):
        raise ValueError("Outside the exported box")
    cell = mp.Box.ortho(
        np.ascontiguousarray(box[:, 1] - box[:, 0]),
        origin=np.ascontiguousarray(box[:, 0]),
        pbc=[False] * 3,
    )
    buf = bytearray()
    if not len(x) or not x.shape[1]:
        raise ValueError("Empty snapshot array")
    frame = mp.Frame(
        blocks={
            "atoms": dict(
                id=np.arange(1, x.shape[1] + 1), x=x[0, :, 0], y=x[0, :, 1], z=x[0, :, 2]
            )
        },
        box=cell,
    )
    with mp.io.lammps.LammpsDumpWriter(buf) as writer:
        writer.set_columns(["id", "x", "y", "z"])
        writer.set_lossless(True)
        for index, coords in enumerate(x):
            frame.coords = np.ascontiguousarray(coords, dtype=float)
            frame.meta["timestep"] = index
            writer.write(frame)
    return buf.decode("ascii")


def rerun(script):
    prefix, body = script.split("thermo_style custom ", 1)
    source, tail = body.split("run 0\n", 1)
    if not tail.startswith("unfix evaluate\n") or not tail.endswith(
        'print "Rigid interaction kcal/mol $(v_interaction:%.17g)"\n'
    ):
        raise ValueError("Different interaction convention")
    commands = tail.splitlines()[1:-1]
    if (
        len(commands) != 2
        or not commands[0].startswith("variable isolated equal ")
        or commands[1] != "variable interaction equal pe-v_isolated"
    ):
        raise ValueError("Missing isolated monomer constant")
    cols, rest = source.split("\n", 1)
    return (
        prefix
        + "\n".join(commands)
        + "\nthermo_style custom "
        + cols
        + " v_interaction\n"
        + rest
        + "rerun poses.dump dump x y z box no\nunfix evaluate\n"
    )


def prepare(src, dst, xyz):
    info = read(src / "inference.json")
    deck = read(src / "deck.json", info["deck"])
    params = read(src / "parameters.json", deck["parameters"])
    req = read(src / "request.json", info["request"])
    if (
        info["cluster_spec"] != export.SPEC
        or info["base"] != selection.R1
        or not info["interaction"]["rigid_only"]
        or info["graph_calls_per_step"]
        or deck["network_calls_per_step"]
        or req["steps"] != 0
        or info["settings"] != selection.flags(req)
        or params["interaction"] != info["interaction"]
    ):
        raise ValueError("Wrong table mode")
    coordinates = np.array(xyz)
    np.testing.assert_array_equal(coordinates[0], params["initial"])
    if finite.gas_window(req):
        if req["profile"] != params.get("profile") or req["profile"] != deck.get("profile"):
            raise ValueError("Gas profile changed")
        for frame in coordinates:
            finite.check_distances(frame, finite.distance_limit(req))
    dst.mkdir()
    for name, s in deck["files"].items():
        if digest(src / name) != s:
            raise ValueError("Changed exported file")
        if name != "system.in":
            shutil.copyfile(src / name, dst / name)
    (dst / "system.in").write_text(rerun((src / "system.in").read_text()))
    (dst / "poses.dump").write_text(
        dump(coordinates, bounds((src / "system.data").read_text()))
    )
    files = {p.name: digest(p) for p in dst.iterdir()}
    return save(
        dst / "scan.json",
        dict(
            spec=SPEC,
            source=digest(src / "inference.json"),
            files=files,
            frames=len(xyz),
            amoeba=deck["amoeba"],
            network_calls_per_frame=0,
            interaction=info["interaction"],
        ),
    )
