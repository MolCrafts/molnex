"""Attach the optional frozen 55A coefficients to an offline 57 cluster export.

Use the paired MolPy runtime. Run the resulting files with LAMMPS 30 Sep 2026.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

RELEASE = "78b00a83ed279e4b3eeb020b737238e92b1a2d0fc9c4d8eafbf1072bc3afc3a6"
R1 = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
SHORT = "9cbe41566d53aee58d8fa43dae0f4d5a113ab57b55a62887dd120f3b42d31fec"
CLUSTER = "49ba57288e00675570c6ecf812ca5f4c8490b8ba2a4be61b4a14acae102c48e8"
SETTINGS = dict(penetration=True, permanent_rank=2, polarization=True, short_range="27A")
NATIVE = {"system.in", "system.data", "system.prm", "system.key", "system.table"}
FILES = NATIVE | {"inference.json", "deck.json", "parameters.json", "request.json"}
STYLE = (
    "pair_style hybrid/overlay amoeba include mpole/rspace polar/rspace "
    "bond dihedral table spline 32769"
)
# Actual double precision deployment coefficients. The archive builder re-derives both
# rows from the signed checkpoint and rejects a difference in any bit.
PARAMETERS = {
    "Br": dict(
        amplitude=32.82422909505934,
        beta=2.1097442216258315,
        depth=102.16041123426412,
        alpha=1.8637511181830657,
        center=3.45,
        power=4,
    ),
    "I": dict(
        amplitude=49.03751789925825,
        beta=1.9623964310918058,
        depth=133.80742316211368,
        alpha=1.7595614000180706,
        center=3.65,
        power=4,
    ),
}


def require(ok, description):
    if not ok:
        raise ValueError(description)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, stamp=None):
    require(path.is_file() and not path.is_symlink(), f"Invalid input {path.name}")
    if stamp is not None:
        require(digest(path) == stamp, f"Changed {path.name}")
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n")
    return digest(path)


def neighbors(table, idx):
    bonds = table["bonds"]
    graph = mp.Topology(len(table["z"]))
    require(
        all(type(i) is int and type(j) is int and min(i, j) >= 0 and i != j for i, j in bonds),
        "Invalid bond",
    )
    graph.add_bonds(bonds)
    require(graph.n_bonds == len(bonds), "Duplicate bond")
    return graph.neighbors(idx)


def sites(params):
    bodies = params["molecules"]
    require(set(bodies) == {"left", "right"}, "Need exactly two rigid molecules")
    a, b = bodies["left"], bodies["right"]
    u, v = a["z"], b["z"]
    require(a["net"] == b["net"] == 0, "Require two neutral molecules")
    require(set(u) <= {1, 6, 8, 9, 35, 53} and set(v) == {1, 6, 15}, "Unsupported chemical domain")
    require(u.count(35) + u.count(53) == 1 and v.count(15) == 1, "Need exactly one Br/I and one P")
    x = next(j for j, z in enumerate(u) if z in (35, 53))
    p = v.index(15)
    end = neighbors(a, x)
    require(len(end) == 1 and u[end[0]] == 6, "Require a terminal carbon-bound Br or I")
    adjacent = [v[j] for j in neighbors(b, p)]
    require(
        len(adjacent) == 3 and set(adjacent) == {1, 6},
        "Require three-coordinate P bonded to C and H",
    )
    return ("Br" if u[x] == 35 else "I"), (end[0], x, len(u) + p), len(u)


def geometry(xyz, ids, cut):
    require(all(len(s) == 3 and all(map(math.isfinite, s)) for s in xyz), "Invalid coordinates")
    c, x, p = ids
    coords = np.asarray(xyz, dtype=np.float64)
    space = mp.Box(mp.core.Cell.undefined())
    a, b = space.bond_lengths(coords, [(c, x), (x, p)])
    require(1.5 <= a <= 2.5 and 2.5 - 1e-9 <= b <= 5 + 1e-9, "C–X or X–P outside supported range")
    _, (cos,) = space.bond_angle_components(coords, [ids])
    require(cos <= math.cos(math.radians(100)) + 1e-10, "C–X–P below 100 degrees")
    shortest, longest = space.pair_distance_bounds(coords)
    require(0.45 < shortest and longest < cut, "Outside table range")
    return dict(distance_A=float(b), angle_deg=math.degrees(math.acos(max(-1, cos))))


def typed_data(path, params, n):
    frame = mp.io.read_lammps_data(path, atom_style="amoeba")
    a = frame["atoms"]
    xyz = params["initial"]
    ids = list(range(1, len(xyz) + 1))
    require(
        a["id"].tolist() == ids
        and a["mol_id"].tolist() == [1] * n + [2] * (len(xyz) - n)
        and a["type_id"].tolist() == ids
        and str(mp.core.keys.TINKER_TYPE) in a
        and a[str(mp.core.keys.TINKER_TYPE)].tolist() == ids,
        "Need one type per atom and stable molecule IDs",
    )
    require(np.all(mp.op.vector_lengths(frame.coords - xyz) <= 1e-10), "Changed position")
    bonds = [
        (off + i + 1, off + j + 1)
        for group, off in (("left", 0), ("right", n))
        for i, j in params["molecules"][group]["bonds"]
    ]
    require(
        len(frame["bonds"]["atomi"]) == len(bonds)
        and sorted(
            sorted((int(i) + 1, int(j) + 1)) for i, j in mp.Topology.from_frame(frame).bonds()
        )
        == sorted(sorted(b) for b in bonds),
        "Changed connectivity",
    )


def inspect(src):
    require(
        all((src / k).is_file() and not (src / k).is_symlink() for k in FILES),
        "Incomplete or linked export",
    )
    report = read(src / "inference.json")
    require(
        not (src / "directional.json").exists() and "directional" not in report,
        "Already applied",
    )
    deck = read(src / "deck.json", report["deck"])
    params = read(src / "parameters.json", deck["parameters"])
    req = read(src / "request.json", report["request"])
    require(
        set(deck["files"]) == NATIVE
        and all(digest(src / k) == v for k, v in deck["files"].items()),
        "Modified LAMMPS input",
    )
    require(
        report["base"] == params["base"] == R1
        and report["short_range"] == params["short_range_release"] == SHORT
        and deck["cluster_spec"] == report["cluster_spec"] == params["cluster_spec"] == CLUSTER
        and report["arm"] == "fine50_mutual"
        and report["settings"] == params["settings"] == SETTINGS
        and {k: req[k] for k in SETTINGS} == SETTINGS
        and report["graph_calls_per_step"] == deck["network_calls_per_step"] == 0
        and deck["amoeba"]
        and report["graphs"] == report["copies"] == 2,
        "Need a clean 57 cluster export of 27A P2",
    )
    steps = deck["steps"]
    gas = req.get("profile") == "gas14"
    require(
        type(steps) is int
        and req["steps"] == steps
        and 0 <= steps <= 128
        and (not gas or steps == 0)
        and (req.get("profile") == params.get("profile") == deck.get("profile") in (None, "gas14"))
        and (deck["taper"], deck["cut"]) == ((14, 17) if gas else (9, 12)),
        "Expected a bounded 57 single point or a short rigid trajectory",
    )
    element, ids, n = sites(params)
    xyz = params["initial"]
    require(
        len(req["molecules"]) == 2
        and [r["smiles"] for r in req["molecules"]]
        == [params["molecules"][k]["smiles"] for k in ("left", "right")]
        and [x for m in req["molecules"] for x in m["xyz"]] == xyz,
        "Input order or geometry changed",
    )
    contact = geometry(xyz, ids, 14 if gas else 12)
    typed_data(src / "system.data", params, n)
    text = (src / "system.in").read_text()
    commands = text.splitlines()
    require(
        [r for r in commands if r.startswith("run ")] == [f"run {steps}"]
        and ("fix bodies all rigid/nve molecule" if steps else "fix evaluate all nve") in commands
        and "timestep 0.1" in commands
        and not any(l.startswith("rerun ") for l in commands),
        "Unexpected integration commands",
    )
    return (
        report,
        deck,
        text,
        dict(
            element=element,
            ids=[i + 1 for i in ids],
            contact=contact,
            coefficients=PARAMETERS[element],
            source=RELEASE,
            parent=digest(src / "inference.json"),
            name="55A",
            calls_per_step=0,
        ),
    )


def patch(text, ids, params):
    """Set C–P Morse with X as the angular site and X–P Born repulsion."""
    c, x, p = ids
    require(
        len(set(ids)) == 3 and 0 < min(ids) and max(c, x) < p and params in PARAMETERS.values(),
        "Invalid selected triplet",
    )
    lines = text.splitlines()
    require(
        lines.count(STYLE) == 1
        and "boundary f f f" in lines
        and "hbond/dreiding" not in text
        and " born " not in text,
        "Unsupported pair style or active overlay",
    )
    lines[lines.index(STYLE)] += " hbond/dreiding/morse 4 14 17 90 born 17.0"
    where = max(j for j, line in enumerate(lines) if line.startswith("pair_coeff ")) + 1
    lines[where:where] = [
        f"pair_coeff {c} {p} hbond/dreiding/morse {x} i "
        f"{params['depth']:.17g} {params['alpha']:.17g} {params['center']:.17g}",
        f"pair_coeff {x} {p} born {params['amplitude']:.17g} {1 / params['beta']:.17g} 2.5 0 0",
    ]
    return "\n".join(lines) + "\n"


def execute(src, out, mode):
    require(mode in ("off", "55A"), "Specify off or 55A")
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    report, deck, text, selection = inspect(src)
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dst = Path(tmp) / "export"
        dst.mkdir()
        for name in FILES:
            shutil.copyfile(src / name, dst / name)
        if mode == "55A":
            updated = patch(text, selection["ids"], selection["coefficients"])
            (dst / "system.in").write_text(updated)
            deck["files"]["system.in"] = digest(dst / "system.in")
            report["directional"] = deck["directional"] = save(dst / "directional.json", selection)
            report["deck"] = save(dst / "deck.json", deck)
            save(dst / "inference.json", report)
        require(all(digest(dst / k) == v for k, v in deck["files"].items()), "Changed output")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        dst.rename(out)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=("off", "55A"), required=True)
    args = p.parse_args()
    try:
        result = execute(args.source, args.output, args.mode)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2))
