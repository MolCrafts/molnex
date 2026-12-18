"""Give the 79 table a finite, nonperiodic LAMMPS rerun schedule without changing internal terms."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import molpy as mp
import numpy as np

from native_scans import table
from native_torsion import export, fixtures, topology
from nonbonded.pair_export import TAPER
from torsion_scan import common as c

GEOMETRY = "828720bce473720653e3afeafb3bc453870d1f84695800380d8a2b60408c9006"
PROFILES = ("P2", "S2", "P0", "S1", "P1", "off14")
LEFT = np.array([7.0, 7.0, 7.0])
RIGHT = np.array([21.0, 21.0, 21.0])
SCAN_FILES = (
    "system.data",
    "system.in",
    "system.prm",
    "system.key",
    "system.table",
    "poses.dump",
)


def copy_distances(xyz):
    """Minimum intercopy and maximum internal distance in a free cell."""
    free = mp.Box(mp.core.Cell.undefined())
    nearest = min(free.pairwise_distances(x + LEFT, x + RIGHT).min() for x in xyz)
    diameter = free.pair_distance_bounds(np.asarray(xyz, dtype=float))[:, 1].max()
    return float(nearest), float(diameter)


def settings(info, name, profile):
    base = "P2" if profile == "off14" else profile
    short, rank, mutual = fixtures.stars.export.MODES[base]
    x = np.asarray(info["xyz"][0])
    copies = [(x + v).tolist() for v in (LEFT, RIGHT)]
    return dict(
        templates=[dict(name=name, smiles=info["molecule"]["smiles"], copies=copies)],
        box_A=28.0,
        steps=0,
        save_every=1,
        short_range=short,
        penetration=True,
        permanent_rank=rank,
        polarization=mutual,
        timestep_fs=0.05,
        harmonic={name: info["harmonic"]},
        scale14=dict(topology.OMITTED if profile == "off14" else topology.SCALED),
    )


def poses(systems, name):
    keys = [k for k in c.PATHS if k.split("-")[0] == name]
    c.require(keys, "Unknown template")
    first = systems[keys[0]]
    for key in keys:
        c.require(
            systems[key]["molecule"] == first["molecule"]
            and systems[key]["harmonic"] == first["harmonic"],
            "Different templates",
        )
    xyz = np.concatenate([systems[k]["xyz"] for k in keys])
    x = np.concatenate([xyz + LEFT, xyz + RIGHT], axis=1)
    d, diameter = copy_distances(xyz)
    c.require(d > 16 and diameter < TAPER, "Image or taper in finite scan")
    return keys, x, float(d)


def schedule(script):
    text = export.unique(script, "boundary p p p", "boundary f f f")
    text = export.unique(text, "include mpole ", "include mpole/rspace ")
    if "mpole/rspace polar " in text:
        text = export.unique(text, "mpole/rspace polar ", "mpole/rspace polar/rspace ")
    head, command, tail = text.partition("\nrun 0\n")
    c.require(
        command
        and not re.search(r"^\s*(?:run|rerun)\s+", head, re.M)
        and tail.strip() in ("", "unfix advance", "unfix evaluate")
        and "thermo 1\n" in head
        and "dump audit all custom 1 " in head
        and "fix advance all nve" in head,
        "Wrong LAMMPS point",
    )
    return head + "\nrerun poses.dump dump x y z box no\nunfix advance\n"


def build(weights, folder, systems, name, profile):
    keys, x, d = poses(systems, name)
    req = settings(systems[keys[0]], name, profile)
    src, dst = folder / "periodic", folder / "input"
    plan = export.execute(weights, req, src)
    deck = c.read(src / "deck.json", plan["deck"])
    c.require(
        all(c.digest(src / k) == v for k, v in deck["files"].items())
        and deck["molecules"] == 2
        and plan["graphs"] == 1
        and plan["graph_calls_per_step"] == 0,
        "Wrong number of graphs or copies",
    )
    dst.mkdir()
    for f in ("system.data", "system.prm", "system.table"):
        shutil.copyfile(src / f, dst / f)
    code = schedule((src / "system.in").read_text())
    (dst / "system.in").write_text(code)
    option = (
        "polarization MUTUAL\npolar-iter 250\npolar-eps 1e-10\n"
        if profile.startswith("P") or profile == "off14"
        else ""
    )
    (dst / "system.key").write_text("cutoff 14\ntaper 12\n" + option)
    box = table.bounds((src / "system.data").read_text())
    (dst / "poses.dump").write_text(table.dump(x, box))
    info = dict(
        name=name,
        profile=profile,
        scans=keys,
        spec=c.SPEC,
        geometry=GEOMETRY,
        deck=plan["deck"],
        min_cross_A=d,
        frames=len(x),
        network_calls_per_frame=0,
        source=c.digest(Path(__file__)),
        files={k: c.digest(dst / k) for k in SCAN_FILES},
    )
    c.save(dst / "case.json", info)
    return info
