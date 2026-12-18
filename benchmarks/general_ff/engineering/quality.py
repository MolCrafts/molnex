"""Reproduce the published R140 and R144 statistics on the two frozen R156 panels.

Use --data-root with the corpus runtime directory. Each HDF5 record is read once.
With --batched, evaluate the opt-in CPU schedule alongside the default on those
same records. All three conventions use graph-only coefficients. Neither poses
nor quantum labels are passed to the encoder, readouts or projection.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True
import harness

PANEL = "general-ff-156-20261216T1827Z/records/fresh-panel.json"
PANEL_SHA = "fa02ef4ba4a0e031fcd922fdc93ac1645b463548c9b6b06d506333f56e63bbe3"
HISTORY = "general-ff-157-20261216T1840Z/records/molpy-20261217-r2/force"
HISTORY_SHA = {
    "spice": "7cd0c49fc137ca949888e517396b1613ede7e389f51191bce99d5ec5047c4cf3",
    "scan": "7f4eec0e9ff669c94bea8b91c62b90312af442a05d260ba75c799a75dc7a6d9e",
}
SOURCES = {
    "spice": ("spice2/SPICE-2.0.1.hdf5", 37_479_271_148),
    "scan": ("census/TorsionScan-46/torsion_46.h5", 6_890_588_464),
}
FRAMES = {"spice": 102_310, "scan": 45_343}
READOUTS = {"140": "spice", "144": "joint"}
PROFILES = ("gaff2", "opls-aa")
METHODS = tuple(key + suffix for key in READOUTS for suffix in ("", *("-" + p for p in PROFILES)))
FIELDS = ("relative_energy", "force_component", "barrier")
STATS = ("mean", "median", "p95", "worst")
TOLERANCE = 2e-9
ATOM_LIMIT = 1024
BOHR = 0.529177210903
KCAL = 627.5094740631


def inputs(root, panel, key):
    """Match source receipts to the frozen panel. Fingerprint actual labels while scoring."""
    from molzoo.general_ff.validation import read, require

    history = read(root / HISTORY / f"new-{key}-comparison.json", HISTORY_SHA[key])
    rows = panel[key]["rows"]
    require(
        history["source"] == "new-" + key
        and history["targets"] == PANEL_SHA
        and tuple(history["fields"]) == FIELDS
        and len({r["uid"] for r in rows}) == len(rows) == history["full"]["graphs"] == 2048
        and sum(r["frames"] for r in rows) == history["full"]["frames"] == FRAMES[key],
        "Different frozen panel or coverage",
    )
    name, size = SOURCES[key]
    path = root / name
    if key == "spice":
        stamp, filename = path.with_name("source.sha256").read_text().split()
    else:
        receipt = read(path.with_name("source.json"))
        stamp, filename = receipt["hdf5_sha256"], receipt["hdf5"]
    require(
        filename == path.name and stamp == panel["proof"][key] and path.stat().st_size == size,
        "Source receipt or size does not match the registered HDF5 file",
    )
    return path, rows, history


def spice_labels(group, row):
    """Convert SPICE PubChem coordinates, energies and gradients using the R156 units."""
    import molpy as mp
    import numpy as np

    from molzoo.general_ff.validation import require

    def field(name, shape, unit):
        d = group[name]
        require(d.shape == shape and d.attrs["units"] == unit, "Unexpected SPICE shape or unit")
        data = d[:].astype(np.float64, copy=False)
        require(np.isfinite(data).all(), "Invalid SPICE values")
        return data

    n = row["frames"]
    require(
        group["smiles"].asstr()[0] == row["smiles"]
        and group["subset"].asstr()[0].startswith("SPICE PubChem ")
        and np.array_equal(group["atomic_numbers"][:], row["z"]),
        "SPICE molecule or map changed",
    )
    x = field("conformations", (n, len(row["z"]), 3), "bohr")
    x = mp.op.center_points(x)[0] * BOHR
    require(
        hashlib.sha256(np.ascontiguousarray(x, dtype="<f8")).hexdigest() == row["coordinates"],
        "SPICE coordinate digest changed",
    )
    energy = field("dft_total_energy", (n,), "hartree")
    gradient = field("dft_total_gradient", x.shape, "hartree/bohr")
    if "formation_energy" in group:
        form = field("formation_energy", (n,), "hartree")
        require(np.ptp(energy - form) < 1e-8, "Inconsistent SPICE energies")
    return x, KCAL * (energy - energy.mean()), (-KCAL / BOHR) * gradient


def scan_labels(group, row):
    """THEMol scan 46 stores coordinates in Å and signed Cartesian forces directly."""
    import molpy as mp
    import numpy as np

    from molzoo.general_ff.validation import require

    n = row["frames"]
    require(
        group["mapped_isomeric_smiles"].asstr()[()] == row["smiles"]
        and np.array_equal(group["atomic_numbers"][()].ravel(), row["z"])
        and np.array_equal(group["torsion_atom_indices"][()], row["axis"])
        and len(group) == n + 4,
        "Scan molecule, map or constraint series changed",
    )
    frames = [group[f"constraint {j}"] for j in range(n)]
    x, energy, force = (
        np.asarray([frame[name][()] for frame in frames]) for name in ("coords", "energy", "forces")
    )
    require(
        x.shape == force.shape == (n, len(row["z"]), 3)
        and energy.shape == (n,)
        and all(a.dtype == np.float64 and np.isfinite(a).all() for a in (x, energy, force)),
        "Invalid scan coordinates or labels",
    )
    return mp.op.center_points(x)[0], energy - energy.mean(), force


def errors(energy, force, result):
    """R157 comparison.errors. Remove one constant energy offset per molecule."""
    import numpy as np

    from molzoo.general_ff.validation import require

    parts, predicted = result
    total = parts.sum(1)
    require(
        total.shape == energy.shape and predicted.shape == force.shape, "Wrong prediction shape"
    )
    return (
        (total - energy).std(),
        np.sqrt(np.mean((predicted - force) ** 2)),
        abs(np.ptp(total) - np.ptp(energy)),
    )


def score(g, coefficients, options, alternative, labels):
    """Share the geometry cache of physics.evaluate across all six predictions."""
    from molzoo.general_ff import physics, projection

    x, energy, force = labels
    poses = physics.Geometry(g, x)
    for tag, coeff in coefficients.items():
        yield tag, errors(energy, force, poses.evaluate(g, coeff, physics.INTERNAL))
        for name in PROFILES:
            profile = physics.PROFILES[name]
            target, values, _ = projection.project(
                g, coeff, profile, alternative, options[tag][name]
            )
            output = poses.evaluate(target, values, profile)
            yield tag + "-" + name, errors(energy, force, output)


def predict(block, model, heads, table, batched):
    """Use the compiler's own atom blocks and readout sharing, in registered order."""
    from molzoo.general_ff import compiler, readout

    graphs = compiler._graphs(block, model, table, ATOM_LIMIT, batched)
    result = readout.predict_many(heads, graphs, batched=batched)
    return graphs, result


def evaluate(path, rows, key, models, *, batched):
    """Read each registered record once. Only scalar errors survive each pose ensemble."""
    import h5py
    import numpy as np

    from molzoo.general_ff import chemistry, physics, projection, schedule, vdw
    from molzoo.general_ff.validation import require

    model = models.encoder(sorted({z for row in rows for z in row["z"]}))
    heads, options = {}, {}
    for tag, name in READOUTS.items():
        heads[tag], settings, _ = models.head(name)
        options[tag] = {p: projection.Settings(**settings[p]) for p in PROFILES}
    table, alternative, support = models.pair_tables
    labels = spice_labels if key == "spice" else scan_labels
    modes = ("default", "batched") if batched else ("default",)
    values = {
        mode: {k: np.full((len(rows), len(FIELDS)), np.nan) for k in METHODS} for mode in modes
    }
    sources = (schedule.Source(r["smiles"], chemistry.prepare(r["smiles"])[1]) for r in rows)
    token = hashlib.sha256()
    count = frames = flagged = unfitted = 0
    before = path.stat()
    with h5py.File(path, "r", rdcc_nbytes=64 << 20) as db:
        for block in schedule.blocks(sources, ATOM_LIMIT):
            predictions = {
                mode: predict(block, model, heads, table, mode == "batched") for mode in modes
            }
            for j in range(len(block)):
                row = rows[count]
                x, e, f = labels(db[row["uid"]], row)
                for a in (x, e, f):
                    token.update(np.ascontiguousarray(a, dtype="<f8"))
                frames += len(e)
                # R157 used these as diagnostics only. All frames enter every error.
                flagged += int((~physics.label_quality(x, f)).sum())
                first = predictions["default"][0][j]
                unfitted += int(any(not support[vdw.NAMES[t]] for t in first.types))
                for mode, (graphs, result) in predictions.items():
                    g = graphs[j]
                    require(
                        np.array_equal(g.z, row["z"]) and np.array_equal(g.types, first.types),
                        "Changed atom map or LJ type",
                    )
                    coeff = {tag: by_graph[j] for tag, by_graph in result.items()}
                    for method, error in score(g, coeff, options, alternative, (x, e, f)):
                        values[mode][method][count] = error
                count += 1
                if count % 512 == 0:
                    print(
                        f"{key} {count}/{len(rows)} graphs, {frames} frames",
                        file=sys.stderr,
                        flush=True,
                    )
    after = path.stat()
    require(
        os.path.samestat(before, after)
        and before.st_mtime_ns == after.st_mtime_ns
        and before.st_size == after.st_size,
        "Source changed while scoring",
    )
    coverage = dict(
        graphs=count, frames=frames, flagged_frames=flagged, unfitted_lj_graphs=unfitted
    )
    return coverage, values, token.hexdigest()


def summary(rows, values):
    """Weight molecules equally, including series of different lengths."""
    import numpy as np

    from molzoo.general_ff.validation import require

    out = {}
    for method, x in values.items():
        require(
            x.shape == (len(rows), len(FIELDS)) and np.isfinite(x).all() and x.min() >= 0,
            "Invalid or missing error rows",
        )
        out[method] = dict(
            mean=x.mean(0).tolist(),
            median=np.median(x, 0).tolist(),
            p95=np.quantile(x, 0.95, axis=0).tolist(),
            worst=x.max(0).tolist(),
            worst_ids=[rows[i]["uid"] for i in x.argmax(0)],
        )
    return out


def comparison(metrics, reference, *, against):
    """Only aggregate errors and identity checks leave the process."""
    import numpy as np

    differences = {}
    for stat in STATS:
        delta = [np.subtract(metrics[k][stat], reference[k][stat]) for k in METHODS]
        differences[stat] = np.max(np.abs(delta), axis=0).tolist()
    return dict(
        against=against,
        metrics={k: {stat: metrics[k][stat] for stat in STATS} for k in METHODS},
        max_abs_by_statistic=differences,
        max_abs=float(np.max(list(differences.values()))),
        worst_ids_match=all(metrics[k]["worst_ids"] == reference[k]["worst_ids"] for k in METHODS),
    )


def panel_report(root, panel, key, models, batched):
    import numpy as np

    from molzoo.general_ff.validation import require

    start = perf_counter()
    path, rows, history = inputs(root, panel, key)
    coverage, values, stamp = evaluate(path, rows, key, models, batched=batched)
    require(
        coverage["graphs"] == history["full"]["graphs"]
        and coverage["frames"] == history["full"]["frames"]
        and coverage["flagged_frames"] == history["flagged_frames"]
        and coverage["unfitted_lj_graphs"] == history["unfitted_lj_graphs"],
        f"Different {key} coverage or diagnostics",
    )
    exact = summary(rows, values["default"])
    default = comparison(exact, history["full"]["metrics"], against="R157 full")
    require(default["worst_ids_match"], f"Changed worst-case identities in {key}")
    require(default["max_abs"] < TOLERANCE, f"Changed {key} statistics by {default['max_abs']}")
    result = dict(
        **coverage,
        history_sha256=HISTORY_SHA[key],
        source=SOURCES[key][0],
        source_bytes=SOURCES[key][1],
        declared_source_sha256=panel["proof"][key],
        evaluated_labels_sha256=stamp,
        default=default,
    )
    if batched:
        other = summary(rows, values["batched"])
        result["batched"] = comparison(other, exact, against="default")
        # Summary agreement can hide offsetting changes on individual graphs.
        result["batched"]["max_abs_graph_error_change"] = np.max(
            [abs(values["batched"][k] - values["default"][k]) for k in METHODS], axis=(0, 1)
        ).tolist()
    result["seconds"] = perf_counter() - start
    return result


def run(args):
    os.environ.update(harness.THREADS, BLIS_NUM_THREADS="1")
    harness.setup(args)
    import h5py
    import molpy
    import torch

    from molzoo.general_ff import assets, physics
    from molzoo.general_ff.validation import read, require

    for module, root in ((molpy, args.runtime), (physics, args.src)):
        require(Path(module.__file__).resolve().is_relative_to(root), "Unexpected module origin")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = (args.data_root or args.kit.parent).resolve(strict=True)
    panel = read(root / PANEL, PANEL_SHA)
    require(
        len({r["group"] for key in SOURCES for r in panel[key]["rows"]}) == 4096,
        "Duplicate registered group",
    )
    models = assets.Models(args.kit)
    datasets = {k: panel_report(root, panel, k, models, args.batched) for k in SOURCES}
    return dict(
        environment=dict(**harness.environment(args), h5py=h5py.__version__),
        panel_sha256=PANEL_SHA,
        encoder_index_sha256=assets.INDEX,
        contact_sha256=assets.CONTACT,
        readouts={
            tag: dict(name=name, settings_sha256=models.head(name)[2])
            for tag, name in READOUTS.items()
        },
        atom_limit=ATOM_LIMIT,
        projection="standard, no calibration",
        fields=FIELDS,
        units=["kcal/mol", "kcal/(mol Å)", "kcal/mol"],
        per_graph=["std(E_pred - E_ref)", "rms(F_pred - F_ref)", "abs(ptp(E_pred) - ptp(E_ref))"],
        aggregation="Equal graph weights, all registered frames, including flagged frames",
        labels_digest="Centered Å coordinates, relative energies, forces in panel order, LE FP64",
        default_absolute_tolerance=TOLERANCE,
        datasets=datasets,
    )


def main():
    parser = harness.parser(__doc__)
    parser.add_argument(
        "--data-root", type=Path, help="Directory with R156, R157, spice2 and census"
    )
    parser.add_argument("--batched", action="store_true", help="Also compare batched with default")
    args = parser.parse_args()
    if args.out:
        root = (args.data_root or args.kit.parent).resolve()
        if any(
            args.out.resolve().is_relative_to(root / Path(p).parts[0])
            for p in (PANEL, HISTORY, *(v[0] for v in SOURCES.values()))
        ):
            parser.error("Write the report outside the frozen inputs")
    harness.finish(run(args), args)


if __name__ == "__main__":
    main()
