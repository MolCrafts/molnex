"""Build molecular parameter tables offline or render an existing table with MolPy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if not SRC.is_dir():
    SRC = ROOT.parent
sys.path.insert(0, str(SRC))

from bonded_profiles import render  # noqa: E402


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(root):
    items = render.load(root / "manifest.json")["files"]
    for name, wanted in items.items():
        path = (root / name).resolve()
        render.require(
            path.is_relative_to(root.resolve()) and sha(path) == wanted, "Failed file check " + name
        )
    return len(items)


def prepare(compact):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    render.require(
        (compact / "compact_ff.py").is_file(), "Set --compact to the compact-v2 directory"
    )
    verify(compact)
    sys.path.insert(0, str(compact))
    import compact_ff

    render.require(
        Path(compact_ff.__file__).resolve() == (compact / "compact_ff.py").resolve(),
        "Unexpected compact compiler",
    )
    compact_ff.init()
    sys.path.insert(0, str(SRC))


def read_sdf(path):
    import molpy as mp

    from chemistry import mapped_text, sdf_graph

    with mp.io.sdf.SdfReader(path) as values:
        render.require(len(values) == 1, "Expected one SDF molecule")
        mol = sdf_graph(values[0], require_3d=True, add_hydrogens=True)
    smiles = mapped_text(mol)
    atoms = [
        [i + 1, z, *v.tolist()]
        for i, (z, v) in enumerate(zip(mol.atomic_numbers().tolist(), mol.coords, strict=True))
    ]
    return dict(templates={"molecule": smiles}), dict(
        instances=[dict(template="molecule", atoms=atoms)]
    )


def sample(data):
    from bonded_profiles import models
    from chemistry import coordinates

    render.require(len(data["templates"]) == 1, "Use explicit poses for a mixture")
    key, row = next(iter(data["templates"].items()))
    mol = models.parse(row["smiles"])
    xyz = coordinates(mol, seed=140)
    atoms = [[i + 1, z, *r.tolist()] for i, (z, r) in enumerate(zip(row["z"], xyz, strict=True))]
    return dict(instances=[dict(template=key, atoms=atoms)])


def build(a):
    if (ROOT / "manifest.json").is_file():
        verify(ROOT)
    prepare(a.compact)
    from bonded_profiles import tabulate

    poses = None
    if a.sdf:
        top, poses = read_sdf(a.sdf)
        render.require(not (a.example or a.poses), "SDF already provides positions")
    elif a.topology:
        top = render.load(a.topology)
    else:
        top = dict(templates={"molecule": a.smiles})
    calibration = render.load(a.calibration) if a.calibration else None
    export = tabulate.export
    if a.projection == "moments":
        from bonded_profiles import moment_export

        render.require(a.profile != "internal", "Moments require --profile gaff2 or opls-aa")
        export = moment_export.export
    elif a.projection == "separated":
        from bonded_profiles import separated_export

        render.require(
            a.profile != "internal" and calibration is not None,
            "Use separated with --profile gaff2 or opls-aa and --calibration",
        )
        export = separated_export.export
    data = export(top, a.compact / "weights", a.models, a.profile, calibration, readout=a.readout)
    if a.poses:
        poses = render.load(a.poses)
    if a.example:
        poses = sample(data)
    files = render.render(data, poses) if poses else None
    token = render.save_table(a.out, data)
    if files:
        render.write(a.out / "native", files)
    unsupported = {
        k: t["uncalibrated_lj"] for k, t in data["templates"].items() if t["uncalibrated_lj"]
    }
    notes = {}
    if a.projection == "moments":
        notes["projection"] = "moments"
        notes["experimental"] = True
        if a.readout == "joint":
            notes["caution"] = (
                "SPICE energy ranges worsened with the joint readout. "
                "Relative energy also worsened for joint OPLS-AA."
            )
    elif a.projection == "separated":
        notes.update(projection="separated", experimental=True)
        notes["caution"] = (
            "Calibrated on supplied poses. Validate on separate conformations. "
            "The GAFF2 conversion missed the 1.25x target."
        )
    print(
        json.dumps(
            dict(
                profile=a.profile,
                readout=a.readout,
                templates=len(data["templates"]),
                table=token,
                native=bool(files),
                uncalibrated_lj=unsupported,
                example_geometry=a.example,
                **notes,
            ),
            sort_keys=True,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="verb", required=True)
    default = ROOT.parent / "general-ff-compact-v2"
    check = sub.add_parser("verify", help="Check both directory manifests")
    check.add_argument("--compact", type=Path, default=default)
    get = sub.add_parser("build", help="Produce a parameter table and optional native single point")
    get.add_argument(
        "--readout",
        choices=("spice", "joint"),
        default="spice",
        help="Frozen SPICE or joint readout",
    )
    get.add_argument("--profile", choices=tuple(render.CONVENTIONS), default="internal")
    projections = ["standard"]
    for key in ("moments", "separated"):
        module = "moment_export" if key == "moments" else "separated_export"
        if (SRC / "bonded_profiles" / (module + ".py")).is_file():
            projections.append(key)
    get.add_argument(
        "--projection",
        choices=projections,
        default="standard",
        help="Harmonic conversion for gaff2 or opls-aa. Separated requires --calibration.",
    )
    g = get.add_mutually_exclusive_group(required=True)
    g.add_argument("--smiles", help="One neutral SMILES (hydrogens will be added if unmapped)")
    g.add_argument("--topology", type=Path, help="JSON object with a templates dictionary")
    g.add_argument("--sdf", type=Path, help="One 3D structure in SDF atom order")
    x = get.add_mutually_exclusive_group()
    x.add_argument("--poses", type=Path, help="Map-indexed Cartesian instances in angstrom")
    x.add_argument("--example", action="store_true", help="Generate one unrelaxed 3D example")
    get.add_argument("--compact", type=Path, default=default)
    get.add_argument("--models", type=Path, default=ROOT / "models")
    get.add_argument(
        "--calibration", type=Path, help="Optional pose ensemble for a target projection"
    )
    get.add_argument("--out", required=True, type=Path)
    put = sub.add_parser(
        "render", help="Use saved table and coordinates, without model dependencies"
    )
    for key in ("table", "poses", "out"):
        put.add_argument("--" + key, required=True, type=Path)
    contact = sub.add_parser(
        "contacts", help="Intermolecular energy only, in vacuum, on specified coordinates"
    )
    for key in ("table", "poses"):
        contact.add_argument("--" + key, required=True, type=Path)
    contact.add_argument("--core", choices=("lj", "inner"), default="lj")
    contact.add_argument("--forces", action="store_true")
    a = parser.parse_args()
    if a.verb == "verify":
        print("Verified", verify(ROOT), "classical files and", verify(a.compact), "compact files")
    elif a.verb == "contacts":
        from bonded_profiles import contacts

        result = contacts.evaluate(
            render.read_table(a.table), render.load(a.poses), a.core, a.forces
        )
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    elif a.verb == "render":
        render.write(a.out, render.render(render.read_table(a.table), render.load(a.poses)))
    else:
        build(a)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, FileExistsError, FileNotFoundError) as exc:
        sys.exit("Input rejected: " + str(exc))
