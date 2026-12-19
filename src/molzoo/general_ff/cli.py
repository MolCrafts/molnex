"""Fit, generate and reuse classical or isolated electrostatic tables on CPU."""

from __future__ import annotations

import argparse
import os
from itertools import product
from pathlib import Path

from . import assets, render
from .compiler import Parameterizer
from .spec import PROFILES, PROJECTIONS, READOUTS, Target
from .validation import encode, publish, read, require


def _pose(name, numbers, xyz):
    atoms = [
        [i, z, *row.tolist()] for i, (z, row) in enumerate(zip(numbers, xyz, strict=True), start=1)
    ]
    return dict(instances=[dict(template=name, atoms=atoms)])


def read_sdf(path):
    """Preserve input SDF labels and positions while MolPy appends missing H atoms."""
    import molpy as mp

    from . import chemistry

    with mp.io.sdf.SdfReader(path) as frames:
        require(len(frames) == 1, "Expected one SDF molecule")
        mol = chemistry.sdf_graph(frames[0], require_3d=True, add_hydrogens=True)
    data = dict(templates={"molecule": chemistry.mapped_text(mol)})
    return data, _pose("molecule", chemistry.numbers(mol), mol.coords)


def example(table):
    """A seeded example geometry, never used to select coefficients."""
    from . import chemistry

    require(len(table["templates"]) == 1, "Use explicit poses for a mixture")
    name, row = next(iter(table["templates"].items()))
    mol = chemistry.mapped_mol(row["smiles"])
    return _pose(name, row["z"], chemistry.coordinates(mol, seed=140))


def _inputs(args):
    if args.sdf:
        require(not (args.poses or args.example), "SDF already provides positions")
        return read_sdf(args.sdf)
    top = read(args.topology) if args.topology else {"templates": {"molecule": args.smiles}}
    poses = read(args.poses) if args.poses else None
    require(not args.poses or isinstance(poses, dict), "Invalid poses")
    return top, poses


def _receipt(target, table, stamp, args, native):
    rows = table["templates"]
    report = dict(
        profile=target.profile,
        readout=target.readout,
        projection=target.projection,
        batched=args.batched,
        templates=len(rows),
        table=stamp,
        native=native,
        example_geometry=args.example,
        uncalibrated_lj={
            k: row["uncalibrated_lj"] for k, row in rows.items() if row["uncalibrated_lj"]
        },
    )
    if args.candidate:
        report.update(readout="candidate", experimental=True, model_sha256=table["source"])
    if target.projection != "standard":
        report["experimental"] = True
    if target.projection == "moments" and target.readout == "joint":
        report["caution"] = (
            "Expect worse SPICE energy ranges with joint, and worse relative energy for OPLS-AA."
        )
    if target.projection == "separated":
        report["caution"] = (
            "Validate on separate conformations. GAFF2 missed the 1.25x conversion target."
        )
    return report


def _build(args):
    if args.candidate:
        require(
            not any((args.readout, args.profile, args.projection, args.calibration)),
            "Candidates use internal coefficients only. Omit readout, profile and projection",
        )
    targets = [
        Target(*combination)
        for combination in product(
            args.readout or ["spice"],
            args.profile or ["internal"],
            args.projection or ["standard"],
        )
    ]
    with publish(args.out) as root:
        request, poses = _inputs(args)
        calibration = read(args.calibration) if args.calibration else None
        require(not args.calibration or isinstance(calibration, dict), "Invalid calibration")
        compiler = Parameterizer(args.kit, atom_limit=args.atom_limit, batched=args.batched)
        if args.candidate:
            from .fit import load_readout

            tables = {targets[0]: compiler.build_candidate(request, load_readout(args.candidate))}
        else:
            tables = compiler.build_many(request, targets, calibration=calibration)
        if args.example:
            poses = example(tables[targets[0]])
        reports = {}
        for t, table in tables.items():
            dest = root if len(targets) == 1 else root / t.key
            stamp = render.save_table(dest, table)
            if poses is not None:
                render.write(dest / "native", render.render(table, poses))
            reports[t.key] = _receipt(t, table, stamp, args, poses is not None)
    return reports[targets[0].key] if len(targets) == 1 else reports


def _fit(args):
    from .fit import Config, Trainer
    from .supervision import decode_labels, fingerprint

    require(args.steps > 0, "Choose a positive number of additional steps")
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Output already exists at {args.out}")
    require(args.out.parent.is_dir(), "Supply an existing checkpoint directory")
    options = {
        k: getattr(args, k)
        for k in ("seed", "batch_size", "learning_rate")
        if getattr(args, k) is not None
    }
    require(not args.resume or not options, "Resume uses the stored training configuration")
    config = Config(**options)
    compiler = Parameterizer(args.kit, atom_limit=args.atom_limit, batched=args.batched)
    data = decode_labels(read(args.labels))
    samples = compiler.training_samples(read(args.topology), data)
    if args.resume:
        trainer = Trainer.resume(args.resume, samples)
    else:
        model = None if args.from_scratch else compiler.initial_readout()
        trainer = Trainer(samples, model, config=config)
    first = last = trainer.step()
    for _ in range(args.steps - 1):
        last = trainer.step()
    report = dict(
        experimental=True,
        templates=len(samples),
        frames=sum(int(s.keep.sum()) for s in samples.values()),
        excluded=sum(len(s.keep) - int(s.keep.sum()) for s in samples.values()),
        first_batch=first,
        last_batch=last,
        model_sha256=fingerprint(trainer.model),
    )
    trainer.save(args.out)
    return report


def _render(args):
    with publish(args.out) as root:
        data = render.read_table(args.table)
        files = render.render(data, read(args.poses), steps=args.steps, forces=args.forces)
        render.write(root, files)
    return dict(files=sorted(files), steps=args.steps)


def _contacts(args):
    from .contacts import evaluate

    return evaluate(render.read_table(args.table), read(args.poses), args.core, args.forces)


def _electrostatics(args):
    from .electrostatics import Electrostatics, tables
    from .electrostatics.spec import BY_KEY

    if args.verb == "electrostatic-render":
        with publish(args.out) as root:
            book = tables.read_table(args.table)
            files = tables.render(book, read(args.poses), on=args.motion == "on")
            render.write(root, files)
        return dict(files=sorted(files), motion=args.motion, steps=0)
    modes = tuple(BY_KEY[k] for k in args.mode or ["effective-0-off"])
    compiler = Electrostatics(args.kit, atom_limit=args.atom_limit, batched=args.batched)
    top = read(args.topology)
    if args.verb == "plan":
        return compiler.plan(top, modes)
    with publish(args.out) as root:
        result = {}
        for m, book in compiler.build_many(top, modes).items():
            dest = root if len(modes) == 1 else root / m.key
            result[m.key] = dict(
                table=tables.save_table(dest, book),
                graphs=book["graphs"],
                batched=args.batched,
                requires_extension=bool(m.rank),
                intermolecular_only=True,
            )
    return result


def _add_model_options(sub):
    sub.add_argument("--kit", type=Path, default=argparse.SUPPRESS, help="Frozen model root")
    sub.add_argument("--atom-limit", type=int, default=1024, help="Maximum atoms per graph batch")
    sub.add_argument("--batched", action="store_true", help="Use reordered matrix operations")


def _parser():
    from .electrostatics.spec import BY_KEY

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=os.getenv("MOLNEX_FF_KIT", "."))
    commands = parser.add_subparsers(dest="verb", required=True)
    verify = commands.add_parser("verify", help="Check all weights and the native MolPy runtime")
    verify.add_argument("--kit", type=Path, default=argparse.SUPPRESS)
    verify.set_defaults(action=lambda args: assets.verify(args.kit))

    build = commands.add_parser("build", help="Parameterize one or more classical targets")
    build.set_defaults(action=_build)
    _add_model_options(build)
    for name, choices in (
        ("readout", READOUTS),
        ("profile", PROFILES),
        ("projection", PROJECTIONS),
    ):
        build.add_argument(
            "--" + name,
            action="append",
            choices=choices,
            help=f"Repeat to generate several targets. Default {choices[0]}",
        )
    inputs = build.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--smiles", help="One SMILES string")
    inputs.add_argument("--topology", type=Path, help="Named SMILES templates in JSON")
    inputs.add_argument("--sdf", type=Path, help="One 3D SDF record")
    geometry = build.add_mutually_exclusive_group()
    geometry.add_argument("--poses", type=Path, help="Mapped Cartesian coordinates in angstrom")
    geometry.add_argument("--example", action="store_true", help="Embed a single molecule")
    build.add_argument("--calibration", type=Path, help="Harmonic calibration ensembles in JSON")
    build.add_argument("--candidate", type=Path, help="Export a local experimental fit checkpoint")
    build.add_argument("--out", type=Path, required=True)

    fit = commands.add_parser("fit", help="Fit a local bonded readout from map-ordered labels")
    fit.set_defaults(action=_fit)
    _add_model_options(fit)
    fit.add_argument("--topology", type=Path, required=True)
    fit.add_argument("--labels", type=Path, required=True, help="Energies and forces in JSON")
    fit.add_argument("--steps", type=int, required=True, help="Additional AdamW updates")
    fit.add_argument("--out", type=Path, required=True, help="New checkpoint filename")
    start = fit.add_mutually_exclusive_group()
    start.add_argument("--from-scratch", action="store_true", help="Start with a seeded readout")
    start.add_argument("--resume", type=Path, help="Resume a local checkpoint on identical samples")
    fit.add_argument("--seed", type=int)
    fit.add_argument("--batch-size", type=int)
    fit.add_argument("--learning-rate", type=float)

    deck = commands.add_parser("render", help="Write a classical native deck without a network")
    deck.set_defaults(action=_render)
    deck.add_argument("--out", type=Path, required=True)
    deck.add_argument("--steps", type=int, default=0, help="NVE smoke test, 0 to 4096 steps")
    contacts = commands.add_parser("contacts", help="Intermolecular energy in vacuum")
    contacts.set_defaults(action=_contacts)
    contacts.add_argument("--core", choices=("lj", "inner"), default="lj")
    for command in (contacts, deck):
        command.add_argument("--table", type=Path, required=True)
        command.add_argument("--poses", type=Path, required=True)
        command.add_argument("--forces", action="store_true")
    plan = commands.add_parser("plan", help="List electrostatic shards without loading weights")
    static = commands.add_parser("electrostatics", help="Compile isolated electrostatic tables")
    static.add_argument("--out", type=Path, required=True)
    for command in (plan, static):
        command.set_defaults(action=_electrostatics)
        _add_model_options(command)
        command.add_argument("--topology", type=Path, required=True)
        command.add_argument(
            "--mode",
            choices=tuple(BY_KEY),
            action="append",
            help="Repeat to share the graph pass. Default effective-0-off",
        )
    native = commands.add_parser(
        "electrostatic-render", help="Export an isolated permanent electrostatic single point"
    )
    native.set_defaults(action=_electrostatics)
    native.add_argument("--motion", choices=("on", "off"), default="off")
    for name in ("poses", "table", "out"):
        native.add_argument("--" + name, type=Path, required=True)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    # Apply thread defaults to the CLI only, before importing model dependencies.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    try:
        result = args.action(args)
        print(encode(result).decode(), end="")
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        OSError,
        OverflowError,
        RuntimeError,
    ) as exc:
        parser.error(str(exc))
